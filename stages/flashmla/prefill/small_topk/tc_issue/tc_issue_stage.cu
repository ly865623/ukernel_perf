// ===========================================================================
// Stage ukernel: W8 local TC issue primitive for small_topk.
//
// This is intentionally NOT the tc_step integration probe. It has no WG1 gather
// or W9 mask producer. The SOLO mode measures the local W8 program-order windows
// needed by the max-plus model:
//   ISSUE_P(k) -> ISSUE_O(k-1)
//   ISSUE_O(k-1) -> ISSUE_P(k+1)
//
// COUPLED_ENV modes add a lightweight WG3 surrogate that produces P_empty/S_O_full
// feedback around those two W8 issue windows. COUPLED_ENV_CONTENDED is the current
// preferred model input for the missing issue/commit bubble: it keeps the W8/WG3
// feedback while adding background smem pressure, without adding KV gather, index
// producer, or the full source kernel.
//
// The QK/PV operations themselves are the same per-stage helpers as qk_mma and
// pv_mma. Cross-stage waits are measured separately by tc_barrier/softmax/kv.
// ===========================================================================
#include <cstdio>
#include <cstdint>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cute/tensor.hpp>
#include <cutlass/arch/reg_reconfig.h>
#include <cutlass/arch/arch.h>

#include "params.h"
#include "utils.h"
#include "sm100/prefill/sparse/common_subroutine.h"
#include "sm100/helpers.h"
#include "sm100/prefill/sparse/fwd_for_small_topk/head128/config.h"

#include "../common/stage_harness.cuh"

using namespace cute;
using Kernel = sm100::fwd_for_small_topk::head128::KernelTemplate<SparseAttnFwdMode::Prefill, 512>;

static constexpr int H_Q    = Kernel::H_Q;
static constexpr int B_TOPK = Kernel::B_TOPK;
static constexpr int D_Q    = Kernel::D_Q;
static constexpr int D_K    = Kernel::D_K;
static constexpr int D_V    = Kernel::D_V;
static constexpr int NUM_ELEMS_PER_THREAD = B_TOPK / 2;
using SMP        = Kernel::SharedMemoryPlan;
using tmem_cols  = Kernel::tmem_cols;
using barrier_ids = Kernel::barrier_ids;
using TiledMMA_P = Kernel::TiledMMA_P;
using TiledMMA_O = Kernel::TiledMMA_O;

enum Mode { SOLO = 0, CONTENDED = 1, COUPLED_ENV = 2, COUPLED_ENV_CONTENDED = 3 };

static constexpr float SM_SCALE = 0.06376f;

__device__ volatile int g_stop;

__device__ __forceinline__ void contend_smem(SMP& smem) {
    float* sp = (float*)smem.P_exchange;
    constexpr int N = 4096;
    int idx = threadIdx.x & (N - 1);
    while (g_stop == 0) {
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) acc += sp[(idx + j * 257) & (N - 1)];
        sp[idx] = acc;
    }
}

__device__ __forceinline__ void contend_source_like_smem(SMP& smem, int n_iters,
                                                         int warp_idx, int lane_idx) {
    volatile uint32_t* k_words = reinterpret_cast<volatile uint32_t*>(smem.K[0].data());
    volatile uint32_t* valid_words = reinterpret_cast<volatile uint32_t*>(smem.is_k_valid[0]);
    constexpr int K_WORDS = (B_TOPK * D_K * (int)sizeof(bf16)) / (int)sizeof(uint32_t);
    constexpr int SCALE = 4;
    const int base = (warp_idx * 97 + lane_idx * 13) & (K_WORDS - 1);
    uint32_t acc = 0x9e3779b9u ^ (uint32_t)(warp_idx * 0x45d9f3bu + lane_idx);

    CUTE_NO_UNROLL
    for (int it = 0; it < n_iters * SCALE; ++it) {
        if (warp_idx >= 4 && warp_idx < 8 && elect_one_sync()) {
            // Source WG1 has one elected TMA producer per warp. Touch K-shaped
            // smem, not P_exchange, so it perturbs the same neighborhood as KV
            // producer issue without overwhelming WG3's softmax exchange path.
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                int off = (base + it * 131 + j * 257) & (K_WORDS - 1);
                acc ^= k_words[off] + (uint32_t)j;
                k_words[off] = acc;
            }
        } else if (warp_idx == 9) {
            // Source W9 is a full-warp index/mask producer. Keep the footprint
            // small and valid-mask-like; the dedicated index_mask stage owns its
            // latency, this is only the W8/WG3 environment pressure.
            int off = lane_idx & 31;
            uint32_t v = 0xffffffffu ^ ((uint32_t)it << (lane_idx & 7));
            valid_words[off] = v;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int koff = (base + it * 67 + j * 521) & (K_WORDS - 1);
                acc += k_words[koff];
            }
        } else if (warp_idx == 10 && elect_one_sync()) {
            // Prefill CLC producer is light but present in the source WG2.
            acc ^= valid_words[it & 31];
            valid_words[(it + 16) & 31] = acc;
        }
    }
}

__global__ void __launch_bounds__(Kernel::NUM_THREADS, 1, 2)
tc_issue_stage_kernel(unsigned long long* out, int n_iters, int mode) {
#ifdef KERUTILS_ENABLE_SM100A
    extern __shared__ char wksp[];
    __shared__ unsigned long long issue_ts_storage[2];
    SMP& smem = *reinterpret_cast<SMP*>(wksp);
    const int warp_idx = cutlass::canonical_warp_idx_sync();
    const int warpgroup_idx = warp_idx / 4;
    const int idx_in_warpgroup = threadIdx.x % 128;
    const int lane_idx = threadIdx.x % 32;
    const int cta_idx = block_id_in_cluster().x;
    const bool coupled_env = (mode == COUPLED_ENV || mode == COUPLED_ENV_CONTENDED);

    if (warp_idx == 1 && elect_one_sync()) {
        if (coupled_env) {
            smem.bar_QK_done.init(1);
            smem.bar_SV_done.init(1);
            smem.bar_P_empty.init(256);
            smem.bar_S_O_full.init(256);
        } else {
            // High counts keep the commit barriers non-binding while preserving the
            // W8 multicast-arrive instructions in the measured local issue path.
            smem.bar_QK_done.init(256);
            smem.bar_SV_done.init(256);
        }
        fence_barrier_init();
    } else if (warp_idx == 2) {
        cute::TMEM::Allocator2Sm().allocate(512, smem.tmem_start_addr.data());
        cute::TMEM::Allocator2Sm().release_allocation_lock();
    } else if (warp_idx == 3 && lane_idx < 2) {
        *(uint32_t*)(smem.is_k_valid[0] + lane_idx * 4) = 0xffffffffu;
    }
    ku::barrier_cluster_arrive_relaxed();
    ku::barrier_cluster_wait_acquire();

    if (warpgroup_idx == 1 || warpgroup_idx == 2) {
        cutlass::arch::warpgroup_reg_dealloc<80>();
    } else if (warpgroup_idx == 3) {
        cutlass::arch::warpgroup_reg_alloc<176>();
    }

    if (warp_idx == 8 && cta_idx == 0 && elect_one_sync()) {
        volatile unsigned long long* issue_ts = issue_ts_storage;
        TiledMMA tiled_mma_P = TiledMMA_P{};
        Tensor tP = partition_fragment_C(tiled_mma_P, Shape<Int<H_Q/2>, Int<B_TOPK*2>>{});
        Tensor tQ = tiled_mma_P.get_slice(_0{}).make_fragment_A(
            partition_shape_A(tiled_mma_P, Shape<Int<H_Q/2>, Int<D_Q/2>>{}));
        Tensor sK = make_tensor(make_smem_ptr(smem.K[0].data()),
            ku::make_umma_canonical_k_major_layout<B_TOPK, D_K/2, 128>());
        tQ.data().get() = tmem_cols::Q;
        tP.data().get() = tmem_cols::P;

        TiledMMA tiled_mma_O = TiledMMA_O{};
        Tensor tO = partition_fragment_C(tiled_mma_O, Shape<Int<H_Q/2>, Int<D_V>>{});
        Tensor sS = make_tensor(make_smem_ptr(smem.S.data()),
            ku::make_umma_canonical_k_major_layout<H_Q/2, B_TOPK, 0>());
        Tensor sV = make_tensor(make_smem_ptr(smem.K[1].data()),
            ku::make_umma_canonical_mn_major_layout<D_V/2, B_TOPK, 128>());
        tO.data().get() = tmem_cols::O;

        unsigned long long step_sum = 0, qk_win_sum = 0, pv_win_sum = 0;
        unsigned long long p_wait_sum = 0, so_wait_sum = 0;
        unsigned long long prev_qk_issue = 0, cur_qk_issue = 0, last_pv_issue = 0;
        int qk_win_n = 0, pv_win_n = 0, step_n = 0, p_wait_n = 0, so_wait_n = 0;
        int pp = 0, sp = 0;

        for (int k = 0; k <= n_iters; ++k) {
            if (k < n_iters) {
                if (coupled_env && k > 0) {
                    unsigned long long w0 = stageharness::clk();
                    smem.bar_P_empty.wait(pp);
                    pp ^= 1;
                    if (k >= 8) {
                        p_wait_sum += stageharness::clk() - w0;
                        ++p_wait_n;
                    }
                }
                ku::tcgen05_after_thread_sync();
                cur_qk_issue = stageharness::clk();
                issue_ts[0] = cur_qk_issue;
                if (last_pv_issue && k >= 8) {
                    pv_win_sum += cur_qk_issue - last_pv_issue;
                    ++pv_win_n;
                }
                if (prev_qk_issue && k >= 8) {
                    step_sum += cur_qk_issue - prev_qk_issue;
                    ++step_n;
                }
                prev_qk_issue = cur_qk_issue;
                ku::utcmma_ts(tiled_mma_P, tQ, sK, tP, true);
                ku::umma_arrive_multicast_2x1SM_noelect(smem.bar_QK_done, 1|2);
            }

            if (k > 0) {
                if (coupled_env) {
                    unsigned long long w0 = stageharness::clk();
                    smem.bar_S_O_full.wait(sp);
                    sp ^= 1;
                    if (k >= 8) {
                        so_wait_sum += stageharness::clk() - w0;
                        ++so_wait_n;
                    }
                }
                ku::tcgen05_after_thread_sync();
                unsigned long long pv_issue = stageharness::clk();
                issue_ts[1] = pv_issue;
                if (cur_qk_issue && k >= 8) {
                    qk_win_sum += pv_issue - cur_qk_issue;
                    ++qk_win_n;
                }
                last_pv_issue = pv_issue;
                ku::utcmma_ss(tiled_mma_O, sS, sV, tO, k == 1);
                ku::umma_arrive_multicast_2x1SM_noelect(smem.bar_SV_done, 1|2);
            }
        }
        ku::tcgen05_before_thread_sync();

        out[0] = step_n ? step_sum / (unsigned)step_n : 0;
        out[1] = qk_win_n ? qk_win_sum / (unsigned)qk_win_n : 0;
        out[2] = pv_win_n ? pv_win_sum / (unsigned)pv_win_n : 0;
        out[3] = p_wait_n ? p_wait_sum / (unsigned)p_wait_n : 0;
        out[4] = so_wait_n ? so_wait_sum / (unsigned)so_wait_n : 0;
        if (mode == CONTENDED || mode == COUPLED_ENV_CONTENDED) { g_stop = 1; __threadfence(); }
    } else if (coupled_env && warpgroup_idx == 3) {
        volatile unsigned long long* issue_ts = issue_ts_storage;
        const int local_warp_idx = warp_idx - 12;
        const bool prof_rec = (cta_idx == 0 && idx_in_warpgroup == 0);
        bf16* sS_base = smem.S.data() + (local_warp_idx >= 2 ? (H_Q/2) * (B_TOPK/2) : 0)
                        + (idx_in_warpgroup % 64) * 8;
        int qp = 0, vp = 0;
        float mi = Kernel::MAX_INIT_VAL, li = 0.0f;
        unsigned long long qk_lat_sum = 0, pv_lat_sum = 0;
        int qk_lat_n = 0, pv_lat_n = 0;
        for (int k = 0; k < n_iters; ++k) {
            smem.bar_QK_done.wait(qp);
            qp ^= 1;
            if (prof_rec && k >= 8) {
                qk_lat_sum += stageharness::clk() - issue_ts[0];
                ++qk_lat_n;
            }

            float p[NUM_ELEMS_PER_THREAD];
            ku::tcgen05_after_thread_sync();
            sm100::retrieve_mask_and_reduce_p<
                NUM_ELEMS_PER_THREAD, tmem_cols::P,
                barrier_ids::WG2_WARP02_SYNC, barrier_ids::WG2_WARP13_SYNC, false>(
                smem.is_k_valid[0], local_warp_idx, lane_idx,
                [&]() { smem.bar_P_empty.arrive(0u); },
                smem.P_exchange, p);

            CUTE_UNROLL
            for (int i = 0; i < NUM_ELEMS_PER_THREAD; ++i) {
                p[i] = 0.1f * (float)((lane_idx + i) & 7) - 0.4f;
            }
            float cur_pi_max = sm100::get_max<NUM_ELEMS_PER_THREAD>(p) * SM_SCALE;
            smem.rowwise_max_buf[idx_in_warpgroup] = cur_pi_max;
            NamedBarrier::arrive_and_wait(64, barrier_ids::WG2_WARP02_SYNC + (local_warp_idx & 1));
            cur_pi_max = max(cur_pi_max, smem.rowwise_max_buf[idx_in_warpgroup ^ 64]);

            float new_max = mi;
            mi = new_max;
            nv_bfloat162 s[NUM_ELEMS_PER_THREAD / 2];
            float cur_sum = sm100::get_s_from_p<NUM_ELEMS_PER_THREAD>(s, p, SM_SCALE, new_max);
            li = fmaf(li, 1.0f, cur_sum);

            if (k > 0) {
                smem.bar_SV_done.wait(vp);
                vp ^= 1;
                if (prof_rec && k >= 8) {
                    pv_lat_sum += stageharness::clk() - issue_ts[1];
                    ++pv_lat_n;
                }
            }
            CUTE_UNROLL
            for (int i = 0; i < NUM_ELEMS_PER_THREAD / 8; ++i) {
                ku::st_shared(sS_base + i * 8 * (H_Q/2), *(__int128_t*)(s + i * 4));
            }
            fence_view_async_shared();
            smem.bar_S_O_full.arrive(0u);
        }
        if (prof_rec) {
            out[5] = qk_lat_n ? qk_lat_sum / (unsigned)qk_lat_n : 0;
            out[6] = pv_lat_n ? pv_lat_sum / (unsigned)pv_lat_n : 0;
        }
    } else if (mode == COUPLED_ENV_CONTENDED) {
        contend_source_like_smem(smem, n_iters, warp_idx, lane_idx);
    } else if (mode == CONTENDED) {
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
    size_t smem = sizeof(SMP);
    if (!js) {
        printf("# TC-issue primitive | device=%s | smem=%zu B | cluster=2 CTA\n",
               device_name(), smem);
        printf("# W8 issue_P/issue_O with optional lightweight WG3 P_empty/S_O_full feedback; no WG1/W9\n");
    }

    double ghz = calibrate_ghz();
    (void)ghz;
    unsigned long long* d;
    SH_CUDA_CHECK(cudaMalloc(&d, 8 * sizeof(unsigned long long)));
    auto run = [&](Mode mode, unsigned long long* h) {
        for (int i = 0; i < 8; ++i) h[i] = 0;
        SH_CUDA_CHECK(cudaMemcpy(d, h, 8 * sizeof(unsigned long long), cudaMemcpyHostToDevice));
        int zero = 0; SH_CUDA_CHECK(cudaMemcpyToSymbol(g_stop, &zero, sizeof(int)));
        launch_cluster(tc_issue_stage_kernel, 1, Kernel::NUM_THREADS, smem, d, n_iters, (int)mode);
        SH_CUDA_CHECK(cudaMemcpy(h, d, 8 * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    };

    unsigned long long h[8], hc[8], he[8], hec[8];
    run(SOLO, h);
    run(CONTENDED, hc);
    run(COUPLED_ENV, he);
    run(COUPLED_ENV_CONTENDED, hec);

    if (js) {
        printf("{\"stage\":\"tc_issue\",\"tc_issue_step\":%llu,"
               "\"qk_issue_window\":%llu,\"pv_issue_window\":%llu,"
               "\"tc_issue_step_cont\":%llu,\"qk_issue_window_cont\":%llu,"
               "\"pv_issue_window_cont\":%llu,"
               "\"tc_issue_step_env\":%llu,\"qk_issue_window_env\":%llu,"
               "\"pv_issue_window_env\":%llu,\"p_empty_wait_env\":%llu,"
               "\"s_o_full_wait_env\":%llu,\"qk_done_latency_env\":%llu,"
               "\"pv_done_latency_env\":%llu,"
               "\"tc_issue_step_env_cont\":%llu,\"qk_issue_window_env_cont\":%llu,"
               "\"pv_issue_window_env_cont\":%llu,\"p_empty_wait_env_cont\":%llu,"
               "\"s_o_full_wait_env_cont\":%llu,\"qk_done_latency_env_cont\":%llu,"
               "\"pv_done_latency_env_cont\":%llu,\"tc_issue_env_overhead\":%lld,"
               "\"tc_issue_coupled_overhead\":%lld}\n",
               h[0], h[1], h[2], hc[0], hc[1], hc[2],
               he[0], he[1], he[2], he[3], he[4], he[5], he[6],
               hec[0], hec[1], hec[2], hec[3], hec[4], hec[5], hec[6],
               (long long)hc[0] - (long long)h[0],
               (long long)hec[0] - (long long)h[0]);
    } else {
        printf("tc_issue_step  : %4llu cyc/block   [ISSUE_P(k+1) - ISSUE_P(k), W8 local only]\n", h[0]);
        printf("qk_issue_window: %4llu cyc         [ISSUE_P(k) -> ISSUE_O(k-1)]\n", h[1]);
        printf("pv_issue_window: %4llu cyc         [ISSUE_O(k-1) -> ISSUE_P(k+1)]\n", h[2]);
        printf("tc_issue_step + contention  : %4llu cyc/block   [other warps hammer smem]\n", hc[0]);
        printf("qk/pv windows + contention : %4llu / %4llu cyc\n", hc[1], hc[2]);
        printf("tc_issue_step + WG3 env     : %4llu cyc/block   [lightweight P_empty/S_O_full feedback]\n", he[0]);
        printf("qk/pv windows + WG3 env    : %4llu / %4llu cyc ; waits P=%llu S/O=%llu\n",
               he[1], he[2], he[3], he[4]);
        printf("tc_issue_step + WG3 env+cont: %4llu cyc/block   [WG3 feedback + background smem]\n", hec[0]);
        printf("qk/pv windows + env+cont   : %4llu / %4llu cyc ; waits P=%llu S/O=%llu\n",
               hec[1], hec[2], hec[3], hec[4]);
        printf("qk/pv done latency + env   : %4llu / %4llu cyc   [W8 issue -> WG3 observes done]\n",
               he[5], he[6]);
        printf("qk/pv done latency + env+cont: %4llu / %4llu cyc [W8 issue -> WG3 observes done]\n",
               hec[5], hec[6]);
    }

    cudaFree(d);
    return 0;
}
