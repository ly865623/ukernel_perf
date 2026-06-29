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
//   XWARP_CONTEND : same, while the other warps hammer smem (closest to the real kernel,
//                   where softmax/gather contend) -> compare to in-kernel obs_QK (~1142).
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
#include "sm100/prefill/sparse/fwd_for_small_topk/head128/config.h"

#include "../common/stage_harness.cuh"

using namespace cute;
using Kernel = sm100::fwd_for_small_topk::head128::KernelTemplate<SparseAttnFwdMode::Prefill, 512>;

static constexpr int H_Q    = Kernel::H_Q;     // 128
static constexpr int B_TOPK = Kernel::B_TOPK;  // 64
static constexpr int D_Q    = Kernel::D_Q;     // 512
static constexpr int D_K    = Kernel::D_K;     // 512
using SMP        = Kernel::SharedMemoryPlan;
using tmem_cols  = Kernel::tmem_cols;
using TiledMMA_P = Kernel::TiledMMA_P;

enum Mode { THRU = 0, XWARP = 1, XWARP_CONTEND = 2 };

// grid-wide stop flag for contention warps (1 cluster -> a simple global is fine).
__device__ volatile int g_stop;

// Emulate the other warpgroups (softmax/gather) competing for smem ports/banks. Runs on every
// warp that is neither producer nor consumer, only in XWARP_CONTEND.
__device__ __forceinline__ void contend_smem(SMP& smem) {
    float* sp = (float*)smem.P_exchange;          // 4 x 1024 floats = 16 KB (all banks)
    constexpr int N = 4096;
    int idx = threadIdx.x & (N - 1);
    while (g_stop == 0) {
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; j++) acc += sp[(idx + j * 257) & (N - 1)];
        sp[idx] = acc;
    }
}

// Throughput rotates among 3 accumulators (128 cols) avoiding the Q operand (tmem 256..384):
// O-region slots 0 and 128, plus the real P slot (384).
__device__ __forceinline__ int acc_col(int slot) {
    return slot == 0 ? 0 : slot == 1 ? 128 : tmem_cols::P;
}

__global__ void __launch_bounds__(Kernel::NUM_THREADS, 1, 2)
qk_mma_stage_kernel(unsigned long long* out, int n_iters, int mode) {
#ifdef KERUTILS_ENABLE_SM100A
    extern __shared__ char wksp[];
    SMP& smem = *reinterpret_cast<SMP*>(wksp);
    const int warp_idx = cutlass::canonical_warp_idx_sync();
    const int cta_idx  = block_id_in_cluster().x;

    // --- faithful resource setup: barrier init + 512-col 2-SM tmem alloc ---
    if (warp_idx == 1 && elect_one_sync()) {
        smem.bar_QK_done.init(1);     // arrived by the QK MMA's tcgen05.commit
        smem.bar_P_empty.init(1);     // arrived by the consumer (frees P for the next QK)
        fence_barrier_init();
    } else if (warp_idx == 2) {
        cute::TMEM::Allocator2Sm().allocate(512, smem.tmem_start_addr.data());
        cute::TMEM::Allocator2Sm().release_allocation_lock();
    }
    ku::barrier_cluster_arrive_relaxed();
    ku::barrier_cluster_wait_acquire();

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
        if (mode == XWARP_CONTEND) { g_stop = 1; __threadfence(); }   // release contenders
    } else if (mode == XWARP_CONTEND) {
        contend_smem(smem);                                           // other warps hammer smem
    }

    ku::barrier_cluster_arrive_relaxed();
    ku::barrier_cluster_wait_acquire();
    if (warp_idx == 0) cute::TMEM::Allocator2Sm().free(0, 512);
#else
    if (threadIdx.x == 0 && out) out[0] = 0;  // arch without sm100a tcgen05
#endif
}

int main(int argc, char** argv) {
    int n_iters = (argc > 1) ? atoi(argv[1]) : 2000;
    using namespace stageharness;
    size_t smem = sizeof(SMP);
    printf("# QK-MMA stage ukernel | device=%s | smem=%zu B (sizeof SharedMemoryPlan) | tmem=512 cols | cluster=2 CTA\n",
           device_name(), smem);
    printf("# H_Q=%d B_TOPK=%d D_K=%d ; MMA = ku::utcmma_ts(tiled_mma_P, tQ, sK, tP, true)\n", H_Q, B_TOPK, D_K);

    double ghz = calibrate_ghz();
    unsigned long long* d; SH_CUDA_CHECK(cudaMalloc(&d, 2 * sizeof(unsigned long long)));
    auto run = [&](Mode m, unsigned long long* avg) -> unsigned long long {
        unsigned long long h[2] = {0, 0}; cudaMemcpy(d, h, sizeof(h), cudaMemcpyHostToDevice);
        int zero = 0; SH_CUDA_CHECK(cudaMemcpyToSymbol(g_stop, &zero, sizeof(int)));
        launch_cluster(qk_mma_stage_kernel, 1, Kernel::NUM_THREADS, smem, d, n_iters, (int)m);
        cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost);
        if (avg) *avg = h[1];
        return h[0];
    };

    unsigned long long a;
    unsigned long long thru = run(THRU, &a);
    printf("throughput            : %4llu cyc/mma     [TC occupancy / resource cost; theory ~542]\n", thru);
    unsigned long long xw = run(XWARP, &a);
    printf("observed-latency      : min=%4llu avg=%4llu cyc   [producer->consumer wait(), isolated]\n", xw, a);
    unsigned long long xwc = run(XWARP_CONTEND, &a);
    printf("observed-latency+cont : min=%4llu avg=%4llu cyc   [+ other warps contending; ~real-kernel obs_QK]\n", xwc, a);
    printf("# (in-kernel obs_QK ~1142 cyc had full softmax/gather/PV contention; this isolates QK's handoff.)\n");
    cudaFree(d);
    return 0;
}
