// ===========================================================================
// Stage ukernel: T_TC_step  -- the W8 (MMA engine) per-block issue cadence of
// fwd_for_small_topk prefill (head128). §5 model's `T_TC_step`.
//
//   PURE    : W8 issues QK;PV back-to-back, consumer barriers pre-satisfied ->
//             the TC-resource floor (no cross-stage coupling).
//   COUPLED : W8 runs the REAL offset loop issue_P(k); issue_O(k-1), while WG3
//             actually consumes P from tmem, stores S to smem, waits SV_done, and
//             arrives bar_P_empty / bar_S_O_full. No artificial spin.
//   COUPLED_CONTEND : same W8/WG3 path while the otherwise-idle warps generate
//             real shared-memory traffic, approximating full-kernel background pressure.
//
// Output cycles on W8 cta0.
//
// Platforms: B200 (sm_100a), Thor (sm_110a), other b200-like via the Makefile ARCH.
// ===========================================================================
#include <cstdio>
#include <cstdint>
#include <vector>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cute/tensor.hpp>
#include <cutlass/arch/reg_reconfig.h>
#include <cutlass/arch/arch.h>

#include "params.h"
#include "utils.h"
#include "sm100/prefill/sparse/common_subroutine.h"
#include "sm100/helpers.h"
#include "kerutils/host/host.h"
#include "sm100/prefill/sparse/fwd_for_small_topk/head128/config.h"

#include "../common/stage_harness.cuh"

using namespace cute;
using Kernel = sm100::fwd_for_small_topk::head128::KernelTemplate<SparseAttnFwdMode::Prefill, 512>;

static constexpr int H_Q    = Kernel::H_Q;     // 128
static constexpr int B_TOPK = Kernel::B_TOPK;  // 64
static constexpr int D_Q    = Kernel::D_Q;     // 512
static constexpr int D_K    = Kernel::D_K;     // 512
static constexpr int D_V    = Kernel::D_V;     // 512
static constexpr int NUM_K_BUFS = Kernel::NUM_K_BUFS;
static constexpr int NUM_INDEX_BUFS = Kernel::NUM_INDEX_BUFS;
static constexpr int NUM_ELEMS_PER_THREAD = B_TOPK / 2;  // 32
static constexpr int S_KV = 16384;
static constexpr int D_QK = 512;
static constexpr int NUM_ROWS_PER_GATHER_THREAD = B_TOPK / 4;
using SMP        = Kernel::SharedMemoryPlan;
using tmem_cols  = Kernel::tmem_cols;
using barrier_ids = Kernel::barrier_ids;
using TiledMMA_P = Kernel::TiledMMA_P;
using TiledMMA_O = Kernel::TiledMMA_O;
static constexpr size_t CLK_OFFSET = (sizeof(SMP) + sizeof(unsigned long long) - 1)
                                   & ~(sizeof(unsigned long long) - 1);

enum Mode { PURE = 0, COUPLED = 1, COUPLED_CONTEND = 2 };

static constexpr float SM_SCALE = 0.06376f;

__device__ volatile int g_stop;

__device__ __forceinline__ void contend_smem(SMP& smem) {
    float* sp = (float*)smem.P_exchange;
    constexpr int N = 4096;
    int idx = threadIdx.x & (N - 1);
    while (g_stop == 0) {
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; j++) acc += sp[(idx + j * 257) & (N - 1)];
        sp[idx] = acc;
    }
}

__global__ void __launch_bounds__(Kernel::NUM_THREADS, 1, 2)
tc_step_stage_kernel(unsigned long long* out, const __grid_constant__ CUtensorMap tmap,
                     const int* gIndices, int n_iters, int mode) {
#ifdef KERUTILS_ENABLE_SM100A
    extern __shared__ char wksp[];
    SMP& smem = *reinterpret_cast<SMP*>(wksp);
    unsigned long long* shared_clk = reinterpret_cast<unsigned long long*>(wksp + CLK_OFFSET);
    unsigned long long& qk_issue_clk = shared_clk[0];
    unsigned long long& pv_issue_clk = shared_clk[1];
    const int warp_idx = cutlass::canonical_warp_idx_sync();
    const int warpgroup_idx = warp_idx / 4;
    const int idx_in_warpgroup = threadIdx.x % 128;
    const int lane_idx = threadIdx.x % 32;
    const int cta_idx  = block_id_in_cluster().x;

    if (warp_idx == 1 && elect_one_sync()) {
        if (mode == PURE) {
            smem.bar_QK_done.init(256); smem.bar_SV_done.init(256);
        } else {
            // Match the real kernel feedback barriers: all 128 WG3 threads in both CTAs arrive.
            smem.bar_QK_done.init(1); smem.bar_SV_done.init(1);
            smem.bar_P_empty.init(256); smem.bar_S_O_full.init(256);
        }
        fence_barrier_init();
        if (cta_idx == 0) { qk_issue_clk = 0; pv_issue_clk = 0; }
    } else if (warp_idx == 2) {
        cute::TMEM::Allocator2Sm().allocate(512, smem.tmem_start_addr.data());
        cute::TMEM::Allocator2Sm().release_allocation_lock();
    } else if (warp_idx == 3 && elect_one_sync()) {
        CUTE_UNROLL
        for (int i = 0; i < NUM_K_BUFS; ++i) {
            smem.bar_KV_full[i].init(mode == PURE ? 256 : 1);
            smem.bar_KV_empty[i].init(mode == PURE ? 256 : 1);
        }
        CUTE_UNROLL
        for (int i = 0; i < NUM_INDEX_BUFS; ++i) {
            smem.bar_valid_coord_scales_full[i].init(B_TOPK / 8);
            smem.bar_valid_coord_scales_empty[i].init(128);
        }
        fence_barrier_init();
    }
    ku::barrier_cluster_arrive_relaxed();
    ku::barrier_cluster_wait_acquire();

    const bool w8       = (warp_idx == 8  && cta_idx == 0);   // MMA-issuing warp
    const bool consumer = (warpgroup_idx == 3);                // synthetic softmax WG3
    const bool mask_prod = (warp_idx == 9);                    // valid-mask producer stand-in
    const bool gather_thread = (warp_idx >= 4 && warp_idx < 8 && elect_one_sync());

    const bool coupled = (mode == COUPLED || mode == COUPLED_CONTEND);

    if (gather_thread && coupled) {
        int64_t cache_hint = ku::create_simple_cache_policy<ku::CacheHint::EVICT_LAST>();
        for (int k = 0; k < n_iters; k++) {
            const int k_buf_idx = k % NUM_K_BUFS;
            const int k_bar_phase = (k / NUM_K_BUFS) & 1;

            CUTE_ALIGNAS(16) int cur_indices[NUM_ROWS_PER_GATHER_THREAD];
            CUTE_UNROLL
            for (int r = 0; r < NUM_ROWS_PER_GATHER_THREAD; r++) {
                int row = (warp_idx - 4) * NUM_ROWS_PER_GATHER_THREAD + r;
                cur_indices[r] = gIndices[k * B_TOPK + row];
            }

            smem.bar_KV_empty[k_buf_idx].wait(k_bar_phase ^ 1);
            CUTE_UNROLL
            for (int local_row = 0; local_row < NUM_ROWS_PER_GATHER_THREAD / 4; local_row += 1) {
                int row = (warp_idx - 4) * 8 + (local_row / 2) * (4 * 8) + (local_row % 2) * 4;
                int* src = cur_indices + local_row * 4;
                int4 indices = make_int4(src[0], src[1], src[2], src[3]);
                CUTE_UNROLL
                for (int local_col = 0; local_col < (D_K / 64) / 2; ++local_col) {
                    ku::tma_gather4_cta_group_2<true>(
                        &tmap,
                        smem.bar_KV_full[k_buf_idx],
                        smem.K[k_buf_idx].data() + row * 64 + local_col * 64 * B_TOPK,
                        local_col * 64 + cta_idx * (D_K / 2),
                        indices,
                        cache_hint);
                }
            }
        }
    } else if (w8 && elect_one_sync()) {
        TiledMMA tiled_mma_P = TiledMMA_P{};
        Tensor tP = partition_fragment_C(tiled_mma_P, Shape<Int<H_Q/2>, Int<B_TOPK*2>>{});
        Tensor tQ = tiled_mma_P.get_slice(_0{}).make_fragment_A(
            partition_shape_A(tiled_mma_P, Shape<Int<H_Q/2>, Int<D_Q/2>>{}));
        tQ.data().get() = tmem_cols::Q;
        TiledMMA tiled_mma_O = TiledMMA_O{};
        Tensor tO = partition_fragment_C(tiled_mma_O, Shape<Int<H_Q/2>, Int<D_V>>{});
        Tensor sS = make_tensor(make_smem_ptr(smem.S.data()),
            ku::make_umma_canonical_k_major_layout<H_Q/2, B_TOPK, 0>());

        tP.data().get() = tmem_cols::P;
        tO.data().get() = tmem_cols::O;

        unsigned long long sum = 0, prev_issue = 0, last_pv_issue = 0;
        unsigned long long p_wait_sum = 0, so_wait_sum = 0, qk_win_sum = 0, pv_win_sum = 0;
        int qk_win_n = 0, pv_win_n = 0;
        int pp = 0, sp = 0;
        const int N = n_iters;
        // issue_P(k) ; issue_O(k-1)  (the real W8 offset loop), k in [0, N].
        for (int k = 0; k <= N; k++) {
            if (k < N) {  // issue_P(k): QK = Q*K^T
                const int k_buf_idx = k % NUM_K_BUFS;
                const int k_bar_phase = (k / NUM_K_BUFS) & 1;
                if (coupled && k > 0) {
                    unsigned long long w0 = stageharness::clk();
                    smem.bar_P_empty.wait(pp); pp ^= 1;                                  // env1
                    p_wait_sum += stageharness::clk() - w0;
                }
                if (coupled) {
                    smem.bar_KV_full[k_buf_idx].arrive_and_expect_tx(B_TOPK * D_K * sizeof(bf16));
                    smem.bar_KV_full[k_buf_idx].wait(k_bar_phase);
                }
                ku::tcgen05_after_thread_sync();
                Tensor sK = make_tensor(make_smem_ptr(smem.K[k_buf_idx].data()),
                    ku::make_umma_canonical_k_major_layout<B_TOPK, D_K/2, 128>());
                unsigned long long issue = stageharness::clk();                          // ISSUE_P[k]
                qk_issue_clk = issue;
                if (last_pv_issue && k >= 8) { pv_win_sum += issue - last_pv_issue; ++pv_win_n; }
                if (prev_issue && k >= 8) sum += issue - prev_issue;
                prev_issue = issue;
                ku::utcmma_ts(tiled_mma_P, tQ, sK, tP, true);
                ku::umma_arrive_multicast_2x1SM_noelect(smem.bar_QK_done, 1|2);
            }
            if (k > 0) {  // issue_O(k-1): PV = O += S*V
                const int v_buf_idx = (k - 1) % NUM_K_BUFS;
                if (coupled) {
                    unsigned long long w0 = stageharness::clk();
                    smem.bar_S_O_full.wait(sp); sp ^= 1;                                 // env3
                    so_wait_sum += stageharness::clk() - w0;
                }
                ku::tcgen05_after_thread_sync();
                Tensor sV = make_tensor(make_smem_ptr(smem.K[v_buf_idx].data()),
                    ku::make_umma_canonical_mn_major_layout<D_V/2, B_TOPK, 128>());
                pv_issue_clk = stageharness::clk();
                if (qk_issue_clk && k >= 8) { qk_win_sum += pv_issue_clk - qk_issue_clk; ++qk_win_n; }
                last_pv_issue = pv_issue_clk;
                ku::utcmma_ss(tiled_mma_O, sS, sV, tO, k == 1);
                ku::umma_arrive_multicast_2x1SM_noelect(smem.bar_SV_done, 1|2);
                if (coupled) ku::umma_arrive_multicast_2x1SM_noelect(smem.bar_KV_empty[v_buf_idx], 1|2);
            }
        }
        ku::tcgen05_before_thread_sync();
        out[0] = sum / (unsigned)(N - 8);
        out[1] = p_wait_sum / (unsigned)(N - 1);
        out[2] = so_wait_sum / (unsigned)N;
        out[7] = qk_win_n ? qk_win_sum / (unsigned)qk_win_n : 0;
        out[8] = pv_win_n ? pv_win_sum / (unsigned)pv_win_n : 0;
        if (mode == COUPLED_CONTEND) { g_stop = 1; __threadfence(); }
    } else if (consumer && coupled) {
        const int local_warp_idx = warp_idx - 12;
        bf16* sS_base = smem.S.data() + (local_warp_idx >= 2 ? (H_Q/2)*(B_TOPK/2) : 0)
                        + (idx_in_warpgroup % 64) * 8;
        int qp = 0, vp = 0;
        const bool prof_consumer = (cta_idx == 0 && idx_in_warpgroup == 0);
        unsigned long long qk_obs_sum = 0, pv_obs_sum = 0, sm_a_sum = 0, sm_late_sum = 0;
        float mi = Kernel::MAX_INIT_VAL, li = 0.0f, real_mi = -CUDART_INF_F;
        for (int k = 0; k < n_iters; k++) {
            const int indices_buf_idx = k % NUM_INDEX_BUFS;
            const int indices_phase = (k / NUM_INDEX_BUFS) & 1;
            smem.bar_valid_coord_scales_full[indices_buf_idx].wait(indices_phase);
            smem.bar_QK_done.wait(qp); qp ^= 1;        // QK_k commit
            unsigned long long qk_done = stageharness::clk();
            if (prof_consumer) qk_obs_sum += qk_done - qk_issue_clk;

            unsigned long long sm_a0 = stageharness::clk(), sm_a1 = 0;
            float p[NUM_ELEMS_PER_THREAD];
            ku::tcgen05_after_thread_sync();
            sm100::retrieve_mask_and_reduce_p<
                NUM_ELEMS_PER_THREAD, tmem_cols::P,
                barrier_ids::WG2_WARP02_SYNC, barrier_ids::WG2_WARP13_SYNC, false>(
                smem.is_k_valid[indices_buf_idx], local_warp_idx, lane_idx,
                [&]() { if (prof_consumer) sm_a1 = stageharness::clk(); smem.bar_P_empty.arrive(0u); },
                smem.P_exchange, p);
            if (prof_consumer) sm_a_sum += sm_a1 - sm_a0;

            // The Q/K operands are dummy for timing; keep scalar softmax math finite
            // while preserving the real tmem->register retrieve path above.
            CUTE_UNROLL
            for (int i = 0; i < NUM_ELEMS_PER_THREAD; ++i) {
                p[i] = 0.1f * (float)((lane_idx + i) & 7) - 0.4f;
            }
            float cur_pi_max = sm100::get_max<NUM_ELEMS_PER_THREAD>(p) * SM_SCALE;
            smem.rowwise_max_buf[idx_in_warpgroup] = cur_pi_max;
            NamedBarrier::arrive_and_wait(64, barrier_ids::WG2_WARP02_SYNC + (local_warp_idx & 1));
            cur_pi_max = max(cur_pi_max, smem.rowwise_max_buf[idx_in_warpgroup ^ 64]);
            real_mi = max(real_mi, cur_pi_max);

            float scale_for_old = 1.0f;
            float new_max = mi;                         // steady no-rescale path
            mi = new_max;
            nv_bfloat162 s[NUM_ELEMS_PER_THREAD / 2];
            float cur_sum = sm100::get_s_from_p<NUM_ELEMS_PER_THREAD>(s, p, SM_SCALE, new_max);
            li = fmaf(li, scale_for_old, cur_sum);

            if (k > 0) { smem.bar_SV_done.wait(vp); vp ^= 1; }   // PV_{k-1} commit (none for k=0)
            unsigned long long sm_late0 = stageharness::clk();
            if (prof_consumer && k > 0) pv_obs_sum += sm_late0 - pv_issue_clk;
            CUTE_UNROLL
            for (int i = 0; i < NUM_ELEMS_PER_THREAD / 8; ++i) {
                ku::st_shared(sS_base + i * 8 * (H_Q/2), *(__int128_t*)(s + i * 4));
            }
            fence_view_async_shared();
            if (prof_consumer && k > 0) sm_late_sum += stageharness::clk() - sm_late0;
            smem.bar_S_O_full.arrive(0u);              // S/O ready -> PV_k
            smem.bar_valid_coord_scales_empty[indices_buf_idx].arrive();
        }
        if (prof_consumer) {
            out[3] = qk_obs_sum / (unsigned)n_iters;
            out[4] = pv_obs_sum / (unsigned)(n_iters - 1);
            out[5] = sm_a_sum / (unsigned)n_iters;
            out[6] = sm_late_sum / (unsigned)(n_iters - 1);
        }
    } else if (mask_prod && coupled) {
        if (lane_idx < B_TOPK / 8) {
            for (int k = 0; k < n_iters; k++) {
                const int indices_buf_idx = k % NUM_INDEX_BUFS;
                const int indices_phase = (k / NUM_INDEX_BUFS) & 1;
                smem.bar_valid_coord_scales_empty[indices_buf_idx].wait(indices_phase ^ 1);
                smem.is_k_valid[indices_buf_idx][lane_idx] = (char)0xff;
                smem.bar_valid_coord_scales_full[indices_buf_idx].arrive();
            }
        }
    } else if (mode == COUPLED_CONTEND) {
        contend_smem(smem);
    }

    ku::barrier_cluster_arrive_relaxed();
    ku::barrier_cluster_wait_acquire();
    if (warp_idx == 0) cute::TMEM::Allocator2Sm().free(0, 512);
#else
    if (threadIdx.x == 0 && out) out[0] = 0;
#endif
}

int main(int argc, char** argv) {
    using namespace stageharness;
    int n_iters = int_arg(argc, argv, 2000);
    bool js = has_flag(argc, argv, "--json");
    const bool pure_only = has_flag(argc, argv, "--mode=pure");
    const bool coupled_only = has_flag(argc, argv, "--mode=coupled");
    const bool contended_only = has_flag(argc, argv, "--mode=contended");

    size_t smem = CLK_OFFSET + 2 * sizeof(unsigned long long);
    if (!js) {
        printf("# TC-step stage ukernel | device=%s | smem=%zu B | tmem=512 cols | cluster=2 CTA\n",
               device_name(), smem);
        printf("# T_TC_step = W8 issue_P;issue_O cadence ; COUPLED uses real WG3 softmax stand-in\n");
    }
    double ghz = calibrate_ghz();
    size_t kvn = (size_t)S_KV * D_QK;
    bf16* dkv; SH_CUDA_CHECK(cudaMalloc(&dkv, kvn * sizeof(bf16)));
    SH_CUDA_CHECK(cudaMemset(dkv, 0, kvn * sizeof(bf16)));
    CUtensorMap tmap = ku::make_tensor_map(
        {(uint64_t)D_QK, (uint64_t)S_KV},
        {(uint64_t)D_QK * sizeof(bf16)},
        {64, 1},
        dkv,
        CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B);

    std::vector<int> hindices((size_t)n_iters * B_TOPK);
    for (int k = 0; k < n_iters; ++k) {
        for (int r = 0; r < B_TOPK; ++r) {
            int base = (k * B_TOPK + r) * 131;
            hindices[(size_t)k * B_TOPK + r] = (base & 0x7fffffff) % S_KV;
        }
    }
    int* dindices;
    SH_CUDA_CHECK(cudaMalloc(&dindices, hindices.size() * sizeof(int)));
    SH_CUDA_CHECK(cudaMemcpy(dindices, hindices.data(), hindices.size() * sizeof(int), cudaMemcpyHostToDevice));

    unsigned long long* d; SH_CUDA_CHECK(cudaMalloc(&d, 16 * sizeof(unsigned long long)));
    auto run = [&](Mode m, unsigned long long* h) -> unsigned long long {
        for (int i = 0; i < 16; ++i) h[i] = 0;
        cudaMemcpy(d, h, 16 * sizeof(unsigned long long), cudaMemcpyHostToDevice);
        int zero = 0; SH_CUDA_CHECK(cudaMemcpyToSymbol(g_stop, &zero, sizeof(int)));
        launch_cluster(tc_step_stage_kernel, 1, Kernel::NUM_THREADS, smem, d, tmap, dindices, n_iters, (int)m);
        cudaMemcpy(h, d, 16 * sizeof(unsigned long long), cudaMemcpyDeviceToHost);
        return h[0];
    };
    unsigned long long hp[16] = {0}, hc[16] = {0}, hcc[16] = {0};
    unsigned long long pure = 0, coupled = 0, coupled_cont = 0;
    if (!coupled_only && !contended_only) pure = run(PURE, hp);
    if (!pure_only && !contended_only) coupled = run(COUPLED, hc);
    if (!pure_only && !coupled_only) coupled_cont = run(COUPLED_CONTEND, hcc);
    if (js) printf("{\"stage\":\"tc_step\",\"tc_step_pure\":%llu,"
                   "\"tc_step_coupled\":%llu,\"tc_step_coupled_contended\":%llu,"
                   "\"qk_issue_window_pure\":%llu,\"pv_issue_window_pure\":%llu,"
                   "\"p_empty_wait\":%llu,\"s_o_full_wait\":%llu,"
                   "\"qk_issue_window\":%llu,\"pv_issue_window\":%llu,"
                   "\"qk_obs\":%llu,\"pv_obs\":%llu,\"t_sma_meas\":%llu,\"t_smlate_meas\":%llu,"
                   "\"p_empty_wait_cont\":%llu,\"s_o_full_wait_cont\":%llu,"
                   "\"qk_issue_window_cont\":%llu,\"pv_issue_window_cont\":%llu,"
                   "\"qk_obs_cont\":%llu,\"pv_obs_cont\":%llu,"
                   "\"t_sma_meas_cont\":%llu,\"t_smlate_meas_cont\":%llu}\n",
                   pure, coupled, coupled_cont,
                   hp[7], hp[8],
                   hc[1], hc[2], hc[7], hc[8], hc[3], hc[4], hc[5], hc[6],
                   hcc[1], hcc[2], hcc[7], hcc[8], hcc[3], hcc[4], hcc[5], hcc[6]);
    else {
        printf("tc_step (pure)     : %4llu cyc/block   [W8 QK+PV issue floor, no coupling]\n", pure);
        printf("breakdown (pure)   : QK->PV window=%llu PV->QK window=%llu cyc\n", hp[7], hp[8]);
        printf("tc_step (coupled)  : %4llu cyc/block   [real WG3 softmax stand-in]\n", coupled);
        printf("breakdown (coupled): P_empty_wait=%llu S_O_full_wait=%llu | QK->PV=%llu PV->QK=%llu | qk_obs=%llu pv_obs=%llu t_sma=%llu t_smlate=%llu cyc\n",
               hc[1], hc[2], hc[7], hc[8], hc[3], hc[4], hc[5], hc[6]);
        printf("tc_step (contended): %4llu cyc/block   [coupled + smem background traffic]\n", coupled_cont);
        printf("breakdown (contend): P_empty_wait=%llu S_O_full_wait=%llu | QK->PV=%llu PV->QK=%llu | qk_obs=%llu pv_obs=%llu t_sma=%llu t_smlate=%llu cyc\n",
               hcc[1], hcc[2], hcc[7], hcc[8], hcc[3], hcc[4], hcc[5], hcc[6]);
    }
    cudaFree(d); cudaFree(dindices); cudaFree(dkv);
    return 0;
}
