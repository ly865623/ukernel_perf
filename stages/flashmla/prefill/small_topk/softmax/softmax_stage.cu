// ===========================================================================
// Stage ukernel: S3 softmax  of fwd_for_small_topk prefill (head128)
//
// The "Scale & Exp" warpgroup (WG3, warps 12..15) per-tile body, byte-faithful to
// phase1.cuh lines ~856-952 -- EXCEPT the two MMA waits (smem.bar_QK_done.wait /
// smem.bar_SV_done.wait), which are the QK/PV latencies measured by the qk_mma /
// pv_mma ukernels. This isolates the *softmax compute* itself:
//
//   sm100::retrieve_mask_and_reduce_p<32, tmem_cols::P, ...>(...)  (tmem_ld P, mask,
//        P_exchange cluster-reduce, arrive bar_P_empty)
//   sm100::get_max<32>(p) * sm_scale_div_log2 ; rowwise-max reduce (NamedBarrier)
//   exp2f scale/li bookkeeping ; sm100::get_s_from_p<32>(s,p,...)  (exp2f + sum)
//   ku::st_shared(S) ; [cond] sm100::rescale_O<D_V,32,tmem_cols::O>() ; arrive bar_S_O_full
//
// Resource fidelity: full SharedMemoryPlan smem, 512-col 2-SM tmem, 2-CTA cluster.
// tmem P[384..448) and O[0..256) are pre-filled with finite representative scores so
// retrieve/rescale read real data (softmax timing is mostly data-independent; exp2f on
// representative values gives representative cost). is_k_valid = all-valid.
//
// Modes (clock64 cycles, per tile, stamped on idx_in_warpgroup==0 of cta0, like prof_rec):
//   STEADY        : faithful body, rescale_O fires only when data triggers it (== never
//                   after warmup) -> softmax WITHOUT rescale (the common steady-state path).
//   RESCALE       : should_scale_o forced true every tile -> softmax WITH rescale_O every
//                   tile (so rescale_O cost ~= RESCALE - STEADY).
//   STEADY_CONTEND: STEADY while the other warpgroups hammer smem (~ real-kernel contention).
//
// Platforms: B200 (sm_100a), Thor (sm_110a), other b200-like sm_10x/11x via the Makefile ARCH.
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

static constexpr int H_Q    = Kernel::H_Q;     // 128
static constexpr int B_TOPK = Kernel::B_TOPK;  // 64
static constexpr int D_V    = Kernel::D_V;     // 512
static constexpr int NUM_ELEMS_PER_THREAD = B_TOPK / 2;   // 32  (matches the kernel)
using SMP        = Kernel::SharedMemoryPlan;
using tmem_cols  = Kernel::tmem_cols;
using barrier_ids = Kernel::barrier_ids;

// Representative softmax scale (1/sqrt(512) * log2(e)); only weakly affects timing.
static constexpr float SM_SCALE = 0.06376f;

enum Mode { STEADY = 0, RESCALE = 1, STEADY_CONTEND = 2 };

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

// Fill this warp's P (cols 384..448) and O (cols 0..256) tmem rows with finite scores.
__device__ __forceinline__ void prefill_tmem(int lane_idx) {
    float pinit[NUM_ELEMS_PER_THREAD];
    CUTE_UNROLL
    for (int i = 0; i < NUM_ELEMS_PER_THREAD; i++)
        pinit[i] = 0.1f * (float)((lane_idx + i) & 7) - 0.4f;   // small finite Q.K^T scores
    ku::tmem_st_32dp32bNx<NUM_ELEMS_PER_THREAD>(tmem_cols::P, pinit);
    ku::tmem_st_32dp32bNx<NUM_ELEMS_PER_THREAD>(tmem_cols::P + NUM_ELEMS_PER_THREAD, pinit);
    float oinit[32];
    CUTE_UNROLL
    for (int i = 0; i < 32; i++) oinit[i] = 0.5f;
    CUTE_UNROLL
    for (int c = 0; c < (D_V/2); c += 32)
        ku::tmem_st_32dp32bNx<32>(tmem_cols::O + c, oinit);
    cutlass::arch::fence_view_async_tmem_store();
}

__global__ void __launch_bounds__(Kernel::NUM_THREADS, 1, 2)
softmax_stage_kernel(unsigned long long* out, int n_iters, int mode) {
#ifdef KERUTILS_ENABLE_SM100A
    extern __shared__ char wksp[];
    SMP& smem = *reinterpret_cast<SMP*>(wksp);
    const int warp_idx        = cutlass::canonical_warp_idx_sync();
    const int lane_idx        = threadIdx.x % 32;
    const int warpgroup_idx   = cutlass::canonical_warp_group_idx();
    const int idx_in_warpgroup = threadIdx.x % 128;
    const int cta_idx         = block_id_in_cluster().x;

    // --- faithful resource setup: barrier init + 512-col 2-SM tmem alloc + mask ---
    if (warp_idx == 1 && elect_one_sync()) {
        // Same init(256) as the real kernel: all 128 WG3 threads x 2 CTAs arrive(0u) onto
        // cta0 each tile = exactly 256 arrivals -> one clean phase completion + auto-reset.
        // (In the full kernel the QK/PV producers wait these phases; isolated here, nobody
        // waits, which is fine -- the arrive() instructions stay faithful and never underflow.
        // Using a count != 256 would over/under-flow the 20-bit mbarrier count and trap.)
        smem.bar_P_empty.init(256);    // softmax frees P (arrived inside retrieve)
        smem.bar_S_O_full.init(256);   // softmax signals S + rescaled-O ready
        fence_barrier_init();
    } else if (warp_idx == 2) {
        cute::TMEM::Allocator2Sm().allocate(512, smem.tmem_start_addr.data());
        cute::TMEM::Allocator2Sm().release_allocation_lock();
    }
    if (warp_idx == 3 && lane_idx < 2) {
        *(uint32_t*)(smem.is_k_valid[0] + lane_idx * 4) = 0xffffffffu;   // all 8 tokens-bytes valid
    }
    ku::barrier_cluster_arrive_relaxed();
    ku::barrier_cluster_wait_acquire();

    const bool softmax_wg = (warpgroup_idx == 3);     // WG3 = the Scale & Exp warps (12..15)
    const bool prof_rec   = (cta_idx == 0 && idx_in_warpgroup == 0);

    if (softmax_wg) {
        const int local_warp_idx = warp_idx - 12;     // 0..3
        bf16* sS_base = smem.S.data() + (local_warp_idx >= 2 ? (H_Q/2)*(B_TOPK/2) : 0)
                        + (idx_in_warpgroup % 64) * 8;
        prefill_tmem(lane_idx);
        NamedBarrier::arrive_and_wait(128, barrier_ids::WG2_SYNC);

        const bool force_rescale = (mode == RESCALE);
        float mi = Kernel::MAX_INIT_VAL, li = 0.0f, real_mi = -CUDART_INF_F;
        unsigned long long t0 = 0, sm_a = 0, sm_tail = 0, sm_late = 0;   // T_SMa / mid-tail / T_SMlate

        for (int k = 0; k < n_iters; k++) {
            if (prof_rec && k == 1) t0 = stageharness::clk();   // skip tile 0 (warmup / no rescale)

            // --- T_SMa: like the real kernel, ends at bar_P_empty.arrive (= P_EMPTY) which fires
            //     INSIDE retrieve right after the tmem_ld of P (before the P_exchange reduce). So we
            //     stamp the end-time in the arrival lambda, not after retrieve returns. Matches
            //     in-kernel T_SMa = P_EMPTY - QK_DONE (the reduce happens after P is freed). ---
            unsigned long long _ta = prof_rec ? stageharness::clk() : 0, _ta_end = 0;
            float p[NUM_ELEMS_PER_THREAD];
            ku::tcgen05_after_thread_sync();
            sm100::retrieve_mask_and_reduce_p<
                NUM_ELEMS_PER_THREAD, tmem_cols::P,
                barrier_ids::WG2_WARP02_SYNC, barrier_ids::WG2_WARP13_SYNC, false>(
                smem.is_k_valid[0], local_warp_idx, lane_idx,
                [&]() { if (prof_rec) _ta_end = stageharness::clk(); smem.bar_P_empty.arrive(0u); },
                smem.P_exchange, p);
            if (prof_rec && k >= 1) sm_a += _ta_end - _ta;

            // --- rowwise max ---
            float cur_pi_max = sm100::get_max<NUM_ELEMS_PER_THREAD>(p) * SM_SCALE;
            smem.rowwise_max_buf[idx_in_warpgroup] = cur_pi_max;
            NamedBarrier::arrive_and_wait(64, barrier_ids::WG2_WARP02_SYNC + (local_warp_idx & 1));
            cur_pi_max = max(cur_pi_max, smem.rowwise_max_buf[idx_in_warpgroup ^ 64]);
            real_mi = max(real_mi, cur_pi_max);
            bool should_scale_o = __any_sync(0xffffffff, cur_pi_max - mi > 6.0f) || force_rescale;

            // --- scale bookkeeping ---
            float new_max, scale_for_old;
            if (!should_scale_o) { scale_for_old = 1.0f; new_max = mi; }
            else { new_max = max(cur_pi_max, mi); scale_for_old = exp2f(mi - new_max); }
            mi = new_max;

            // --- S = exp2f(p*scale - new_max) ---
            nv_bfloat162 s[NUM_ELEMS_PER_THREAD / 2];
            float cur_sum = sm100::get_s_from_p<NUM_ELEMS_PER_THREAD>(s, p, SM_SCALE, new_max);
            li = fmaf(li, scale_for_old, cur_sum);

            // --- T_SMlate: store S + rescale_O -> bar_S_O_full ---
            unsigned long long _tl = prof_rec ? stageharness::clk() : 0;
            if (prof_rec && k >= 1) sm_tail += _tl - _ta_end;
            CUTE_UNROLL
            for (int i = 0; i < NUM_ELEMS_PER_THREAD / 8; ++i)
                ku::st_shared(sS_base + i * 8 * (H_Q/2), *(__int128_t*)(s + i * 4));

            // --- rescale O (data-driven, like the kernel) ---
            if (k > 0 && should_scale_o) {
                ku::tcgen05_after_thread_sync();
                sm100::rescale_O<D_V, 32, tmem_cols::O>(scale_for_old);
                ku::tcgen05_before_thread_sync();
            }
            fence_view_async_shared();
            smem.bar_S_O_full.arrive(0u);
            if (prof_rec && k >= 1) sm_late += stageharness::clk() - _tl;
        }
        if (prof_rec) {
            unsigned long long dt = stageharness::clk() - t0;
            out[0] = dt / (unsigned)(n_iters - 1);
            out[1] = out[0];
            out[2] = sm_a / (unsigned)(n_iters - 1);      // T_SMa  (retrieve -> bar_P_empty)
            out[3] = sm_late / (unsigned)(n_iters - 1);   // T_SMlate (store S + rescale -> bar_S_O_full)
            out[4] = sm_tail / (unsigned)(n_iters - 1);   // P_empty -> SMlate start (retrieve tail + max/exp)
            if (mode == STEADY_CONTEND) { g_stop = 1; __threadfence(); }
        }
    } else if (mode == STEADY_CONTEND) {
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
        printf("# softmax stage ukernel | device=%s | smem=%zu B (sizeof SharedMemoryPlan) | tmem=512 cols | cluster=2 CTA\n",
               device_name(), smem);
        printf("# WG3 Scale&Exp body: retrieve_mask_and_reduce_p + get_max + get_s_from_p + [rescale_O] ; B_TOPK=%d\n", B_TOPK);
    }

    double ghz = calibrate_ghz();
    unsigned long long* d; SH_CUDA_CHECK(cudaMalloc(&d, 10 * sizeof(unsigned long long)));
    unsigned long long hh[10];
    auto run = [&](Mode m) -> unsigned long long {
        unsigned long long z[10] = {0}; cudaMemcpy(d, z, sizeof(z), cudaMemcpyHostToDevice);
        int zero = 0; SH_CUDA_CHECK(cudaMemcpyToSymbol(g_stop, &zero, sizeof(int)));
        launch_cluster(softmax_stage_kernel, 1, Kernel::NUM_THREADS, smem, d, n_iters, (int)m);
        cudaMemcpy(hh, d, sizeof(hh), cudaMemcpyDeviceToHost);
        return hh[0];
    };

    unsigned long long steady = run(STEADY);
    unsigned long long t_sma = hh[2], t_smlate_base = hh[3], t_smtail_base = hh[4];   // sub-segments from STEADY
    unsigned long long resc = run(RESCALE);
    unsigned long long t_smlate_rsc = hh[3];                   // T_SMlate with rescale_O
    unsigned long long t_smtail_rsc = hh[4];
    unsigned long long cont = run(STEADY_CONTEND);
    unsigned long long t_sma_cont = hh[2], t_smlate_cont = hh[3], t_smtail_cont = hh[4];
    if (js) {
        printf("{\"stage\":\"softmax\",\"steady\":%llu,\"rescale\":%llu,\"rescale_O\":%lld,\"contended\":%llu,"
               "\"t_sma\":%llu,\"t_smtail_base\":%llu,\"t_smlate_base\":%llu,"
               "\"t_smtail_rsc\":%llu,\"t_smlate_rsc\":%llu,"
               "\"t_sma_cont\":%llu,\"t_smtail_cont\":%llu,\"t_smlate_cont\":%llu}\n",
               steady, resc, (long long)resc - (long long)steady, cont,
               t_sma, t_smtail_base, t_smlate_base, t_smtail_rsc, t_smlate_rsc,
               t_sma_cont, t_smtail_cont, t_smlate_cont);
    } else {
        printf("softmax (steady)      : %4llu cyc/tile   [retrieve+reduce+exp, no rescale -- common path]\n", steady);
        printf("softmax (+rescale_O)  : %4llu cyc/tile   [rescale_O every tile -> rescale_O ~= %lld cyc]\n",
               resc, (long long)resc - (long long)steady);
        printf("softmax (+contention) : %4llu cyc/tile   [steady + other warps hammer smem]\n", cont);
        printf("softmax segments      : SMa=%llu SMtail=%llu SMlate=%llu | contended SMa=%llu SMtail=%llu SMlate=%llu cyc\n",
               t_sma, t_smtail_base, t_smlate_base, t_sma_cont, t_smtail_cont, t_smlate_cont);
    }
    cudaFree(d);
    return 0;
}
