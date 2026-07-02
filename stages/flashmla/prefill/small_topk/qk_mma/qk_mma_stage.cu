// ===========================================================================
// Stage ukernel: S2 QK-MMA  (P = Q * K^T)  of fwd_for_small_topk prefill (head128)
//
// Isolated single-stage micro-kernel, faithful to the real kernel's handoff:
//   * reuses the REAL KernelTemplate types (SharedMemoryPlan, tmem_cols, TiledMMA_P,
//     transac_bar_t) -> smem (= sizeof(SharedMemoryPlan)), tmem (512 cols), 2-CTA cluster
//     all match the original.
//   * the QK MMA call is byte-identical to issue_P:
//        ku::utcmma_ts(tiled_mma_P, tQ, sK, tP, /*clear_accum=*/true)
//   * a PRODUCER warp (W8, cta0) issues + multicast-commits bar_QK_done, and a separate
//     CONSUMER warp (WG3 / warp12, cta0) does the real suspending wait() on bar_QK_done --
//     exactly how softmax observes QK in the kernel -- with the single-buffer P recurrence
//     (consumer arrives bar_P_empty, producer waits it before the next QK). So the measured
//     latency is the *observed completion latency* that actually gates the pipeline (= obs_QK),
//     NOT an abstract probe number.
//
// MMA timing is data-independent, so operands (tmem Q, smem K) are left as-is.
//
// Modes (clock64 cycles):
//   THRU          : back-to-back QK to 3 rotating accumulators -> TC throughput / occupancy.
//   XWARP         : producer->consumer observed latency (faithful handoff), isolated.
//   XWARP_ENV     : same, with the real full WG3 consumer path: warps 12..15 in both CTAs
//                   wait QK_done, retrieve P from tmem, and arrive P_empty.
//   XWARP_SRC_ENV : XWARP_ENV plus finite source-role background from WG1/W9.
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
#include "sm100/helpers.h"
#include "sm100/prefill/sparse/common_subroutine.h"
#include "sm100/prefill/sparse/fwd_for_small_topk/head128/config.h"

#include "../common/stage_harness.cuh"

using namespace cute;
using Kernel = sm100::fwd_for_small_topk::head128::KernelTemplate<SparseAttnFwdMode::Prefill, 512>;

static constexpr int H_Q    = Kernel::H_Q;     // 128
static constexpr int B_TOPK = Kernel::B_TOPK;  // 64
static constexpr int D_Q    = Kernel::D_Q;     // 512
static constexpr int D_K    = Kernel::D_K;     // 512
static constexpr int NUM_ELEMS_PER_THREAD = B_TOPK / 2;
using SMP        = Kernel::SharedMemoryPlan;
using tmem_cols  = Kernel::tmem_cols;
using barrier_ids = Kernel::barrier_ids;
using TiledMMA_P = Kernel::TiledMMA_P;

enum Mode { THRU = 0, XWARP = 1, XWARP_ENV = 2, XWARP_SRC_ENV = 3 };

// Throughput rotates among 3 accumulators (128 cols) avoiding the Q operand (tmem 256..384):
// O-region slots 0 and 128, plus the real P slot (384).
__device__ __forceinline__ int acc_col(int slot) {
    return slot == 0 ? 0 : slot == 1 ? 128 : tmem_cols::P;
}

__device__ __forceinline__ void source_env_smem(SMP& smem, int n_iters,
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
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                int off = (base + it * 131 + j * 257) & (K_WORDS - 1);
                acc ^= k_words[off] + (uint32_t)j;
                k_words[off] = acc;
            }
        } else if (warp_idx == 9) {
            valid_words[lane_idx & 31] = 0xffffffffu ^ ((uint32_t)it << (lane_idx & 7));
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int off = (base + it * 67 + j * 521) & (K_WORDS - 1);
                acc += k_words[off];
            }
        } else if (warp_idx == 10 && elect_one_sync()) {
            acc ^= valid_words[it & 31];
            valid_words[(it + 16) & 31] = acc;
        }
    }
}

__global__ void __launch_bounds__(Kernel::NUM_THREADS, 1, 2)
qk_mma_stage_kernel(unsigned long long* out, int n_iters, int mode) {
#ifdef KERUTILS_ENABLE_SM100A
    extern __shared__ char wksp[];
    SMP& smem = *reinterpret_cast<SMP*>(wksp);
    const int warp_idx         = cutlass::canonical_warp_idx_sync();
    const int warpgroup_idx    = warp_idx / 4;
    const int idx_in_warpgroup = threadIdx.x % 128;
    const int lane_idx         = threadIdx.x % 32;
    const int cta_idx          = block_id_in_cluster().x;
    const bool wg3_env         = (mode == XWARP_ENV || mode == XWARP_SRC_ENV);
    const bool src_env         = (mode == XWARP_SRC_ENV);

    // --- faithful resource setup: barrier init + 512-col 2-SM tmem alloc ---
    if (warp_idx == 1 && elect_one_sync()) {
        smem.bar_QK_done.init(1);     // arrived by the QK MMA's tcgen05.commit
        smem.bar_P_empty.init(wg3_env ? 256 : 1); // full WG3 in env, one warp stand-in otherwise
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

    const bool producer = (warp_idx == 8  && cta_idx == 0);   // W8 = the MMA warp (as in issue_P)
    const bool consumer = (warp_idx == 12 && cta_idx == 0);   // WG3 softmax stand-in
    // t_issue double-buffer in a buffer the contenders never touch (rowwise_max_buf).
    volatile unsigned long long* t_issue = (volatile unsigned long long*)smem.rowwise_max_buf;

    if (producer && elect_one_sync()) {
        TiledMMA tiled_mma_P = TiledMMA_P{};
        Tensor tP = partition_fragment_C(tiled_mma_P, Shape<Int<H_Q/2>, Int<B_TOPK*2>>{});
        Tensor tQ = tiled_mma_P.get_slice(_0{}).make_fragment_A(
            partition_shape_A(tiled_mma_P, Shape<Int<H_Q/2>, Int<D_Q/2>>{}));
        tQ.data().get() = tmem_cols::Q;
        Tensor sK = make_tensor(make_smem_ptr(smem.K[0].data()),
            ku::make_umma_canonical_k_major_layout<B_TOPK, D_K/2, 128>());

        if (mode == THRU) {
            int slot = 0;
            unsigned long long t0 = stageharness::clk();
            for (int i = 0; i < n_iters; i++) {
                tP.data().get() = acc_col(slot);
                ku::utcmma_ts(tiled_mma_P, tQ, sK, tP, true);
                slot = (slot == 2) ? 0 : slot + 1;
            }
            ku::umma_arrive_multicast_2x1SM_noelect(smem.bar_QK_done, 1|2);
            while (!smem.bar_QK_done.try_wait(0)) {}
            out[0] = (stageharness::clk() - t0) / (unsigned)n_iters;
            out[1] = out[0];
        } else {
            // XWARP producer: issue QK, multicast-commit; single-buffer P recurrence with consumer.
            tP.data().get() = tmem_cols::P;
            int pp = 0;
            for (int i = 0; i < n_iters; i++) {
                if (i > 0) { smem.bar_P_empty.wait(pp); pp ^= 1; }   // wait consumer freed P
                t_issue[i & 1] = stageharness::clk();                 // producer stamps issue time
                ku::utcmma_ts(tiled_mma_P, tQ, sK, tP, true);
                ku::umma_arrive_multicast_2x1SM_noelect(smem.bar_QK_done, 1|2);
            }
        }
    } else if (wg3_env && warpgroup_idx == 3) {
        const int local_warp_idx = warp_idx - 12;
        const bool prof_rec = (cta_idx == 0 && idx_in_warpgroup == 0);
        int qp = 0;
        unsigned long long mn = ~0ull, sum = 0;
        for (int i = 0; i < n_iters; i++) {
            smem.bar_QK_done.wait(qp);
            qp ^= 1;
            if (prof_rec) {
                unsigned long long d = stageharness::clk() - t_issue[i & 1];
                if (i >= 8) { if (d < mn) mn = d; sum += d; }
            }
            ku::tcgen05_after_thread_sync();
            float p[NUM_ELEMS_PER_THREAD];
            sm100::retrieve_mask_and_reduce_p<
                NUM_ELEMS_PER_THREAD, tmem_cols::P,
                barrier_ids::WG2_WARP02_SYNC, barrier_ids::WG2_WARP13_SYNC, false>(
                smem.is_k_valid[0], local_warp_idx, lane_idx,
                [&]() { smem.bar_P_empty.arrive(0u); },
                smem.P_exchange, p);
        }
        if (prof_rec) {
            out[0] = mn;
            out[1] = sum / (unsigned)(n_iters - 8);
        }
    } else if (consumer && elect_one_sync() && mode != THRU) {
        // CONSUMER: the real way softmax observes QK -- suspending wait() on the multicast barrier.
        int qp = 0;
        unsigned long long mn = ~0ull, sum = 0;
        for (int i = 0; i < n_iters; i++) {
            smem.bar_QK_done.wait(qp); qp ^= 1;                       // observe QK completion
            unsigned long long d = stageharness::clk() - t_issue[i & 1];
            if (i >= 8) { if (d < mn) mn = d; sum += d; }
            smem.bar_P_empty.arrive(0u);                              // free P -> producer proceeds
        }
        out[0] = mn; out[1] = sum / (unsigned)(n_iters - 8);
    } else if (src_env && (warpgroup_idx == 1 || warp_idx == 9 || warp_idx == 10)) {
        source_env_smem(smem, n_iters, warp_idx, lane_idx);
    }

    ku::barrier_cluster_arrive_relaxed();
    ku::barrier_cluster_wait_acquire();
    if (warp_idx == 0) cute::TMEM::Allocator2Sm().free(0, 512);
#else
    if (threadIdx.x == 0 && out) out[0] = 0;  // arch without sm100a tcgen05
#endif
}

int main(int argc, char** argv) {
    using namespace stageharness;
    int n_iters = int_arg(argc, argv, 2000);
    bool js = has_flag(argc, argv, "--json");
    size_t smem = sizeof(SMP);
    if (!js) {
        printf("# QK-MMA stage ukernel | device=%s | smem=%zu B (sizeof SharedMemoryPlan) | tmem=512 cols | cluster=2 CTA\n",
               device_name(), smem);
        printf("# H_Q=%d B_TOPK=%d D_K=%d ; MMA = ku::utcmma_ts(tiled_mma_P, tQ, sK, tP, true)\n", H_Q, B_TOPK, D_K);
    }

    double ghz = calibrate_ghz();
    unsigned long long* d; SH_CUDA_CHECK(cudaMalloc(&d, 2 * sizeof(unsigned long long)));
    auto run = [&](Mode m, unsigned long long* avg) -> unsigned long long {
        unsigned long long h[2] = {0, 0}; cudaMemcpy(d, h, sizeof(h), cudaMemcpyHostToDevice);
        launch_cluster(qk_mma_stage_kernel, 1, Kernel::NUM_THREADS, smem, d, n_iters, (int)m);
        cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost);
        if (avg) *avg = h[1];
        return h[0];
    };

    unsigned long long iso_avg, env_avg, src_env_avg;
    unsigned long long thru = run(THRU, &iso_avg);
    unsigned long long xw = run(XWARP, &iso_avg);
    unsigned long long xwe = run(XWARP_ENV, &env_avg);
    unsigned long long xwse = run(XWARP_SRC_ENV, &src_env_avg);
    if (js) {
        printf("{\"stage\":\"qk_mma\",\"throughput\":%llu,\"obs_iso\":%llu,\"obs_env\":%llu,"
               "\"obs_wg3_env\":%llu,\"obs_src_env\":%llu}\n",
               thru, iso_avg, env_avg, env_avg, src_env_avg);
    } else {
        printf("throughput            : %4llu cyc/mma     [TC occupancy / resource cost; theory ~542]\n", thru);
        printf("observed-latency      : min=%4llu avg=%4llu cyc   [producer->consumer wait(), isolated]\n", xw, iso_avg);
        printf("observed-latency+env  : min=%4llu avg=%4llu cyc   [full WG3 wait + retrieve P + P_empty]\n", xwe, env_avg);
        printf("observed-latency+src  : min=%4llu avg=%4llu cyc   [WG3 env + source-role WG1/W9 background]\n", xwse, src_env_avg);
        printf("# obs_src_env is the source-role QK completion path used by the model when available.\n");
    }
    cudaFree(d);
    return 0;
}
