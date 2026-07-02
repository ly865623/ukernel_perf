// ===========================================================================
// Stage ukernel: S0 Q-load + UTCCP  of fwd_for_small_topk prefill (head128)
//
// Faithful to phase1.cuh lines ~340-378 (the WG0 producer):
//   * TMA: SM100_TMA_2SM_LOAD_5D_NOSPLIT::copy(&tensor_map_q, &bar_sQ_full, ...)  -- both
//     CTAs issue, cta0's barrier accumulates the transaction bytes; expect_tx = H_Q*D_Q*2.
//   * UTCCP: SM100_UTCCP_128dp256bit_2cta::copy(sQ_desc(+lo), tmem_cols::Q + ...) x (4x4)
//     moving the dual-gemm-grouped Q from smem.Q to tmem; commit bar_tQ_full.
//
// tensor_map_q is built host-side with the *exact* prefill make_tensor_map() args and
// passed as a __grid_constant__ CUtensorMap. The global Q buffer holds s_q distinct tiles;
// s_q_idx is rotated per iteration so the load is not purely L2-hot. A per-iteration cluster
// sync keeps the two CTAs' 2SM TMA issues aligned (kept OUT of the timed region).
//
// Measures (clock64 cycles, on cta0 warp0-elect):
//   TMA-load   : issue -> bar_sQ_full (Q in smem)         [HBM/L2 load latency for a Q tile]
//   UTCCP      : issue -> bar_tQ_full (Q in tmem)         [smem->tmem tcgen05 copy + commit]
//
// Platforms: B200 (sm_100a), Thor (sm_110a), other b200-like sm_10x/11x via the Makefile ARCH.
// ===========================================================================
#include <cstdio>
#include <cstdint>
#include <vector>
#include <cuda_runtime.h>
#include <cute/tensor.hpp>
#include <cutlass/arch/reg_reconfig.h>
#include <cutlass/arch/arch.h>

#include "params.h"
#include "utils.h"
#include "sm100/helpers.h"
#include "kerutils/host/host.h"
#include "sm100/prefill/sparse/fwd_for_small_topk/head128/config.h"

#include "../common/stage_harness.cuh"

using namespace cute;
using Kernel = sm100::fwd_for_small_topk::head128::KernelTemplate<SparseAttnFwdMode::Prefill, 512>;

static constexpr int H_Q   = Kernel::H_Q;   // 128
static constexpr int D_Q   = Kernel::D_Q;   // 512
static constexpr int S_Q   = 256;           // # distinct Q tiles in the global buffer (rotation range)
using SMP        = Kernel::SharedMemoryPlan;
using tmem_cols  = Kernel::tmem_cols;

enum Mode { SOLO = 0 };

__global__ void __launch_bounds__(Kernel::NUM_THREADS, 1, 2)
qload_utccp_stage_kernel(unsigned long long* out, const __grid_constant__ CUtensorMap tmap,
                         int n_iters, int mode) {
#ifdef KERUTILS_ENABLE_SM100A
    extern __shared__ char wksp[];
    SMP& smem = *reinterpret_cast<SMP*>(wksp);
    const int warp_idx = cutlass::canonical_warp_idx_sync();
    const int cta_idx  = block_id_in_cluster().x;

    if (warp_idx == 1 && elect_one_sync()) {
        smem.bar_sQ_full.init(1);     // completed by the TMA transaction bytes (cta0)
        smem.bar_tQ_full.init(1);     // completed by the UTCCP commit (multicast)
        fence_barrier_init();
    } else if (warp_idx == 2) {
        cute::TMEM::Allocator2Sm().allocate(512, smem.tmem_start_addr.data());
        cute::TMEM::Allocator2Sm().release_allocation_lock();
    }
    ku::barrier_cluster_arrive_relaxed();
    ku::barrier_cluster_wait_acquire();

    const bool producer = (warp_idx == 0 && elect_one_sync());
    uint64_t cache_hint = (uint64_t)cute::TMA::CacheHintSm90::EVICT_FIRST;

    unsigned long long sum_load = 0, sum_utccp = 0;
    int sph = 0, tph = 0;

    for (int it = 0; it < n_iters; it++) {
        int s_q_idx = it % S_Q;
        if (producer) {
            // both CTAs issue the 2SM TMA load (peer bit -> cta0's barrier accumulates bytes)
            unsigned long long t0 = stageharness::clk();
            cute::SM100_TMA_2SM_LOAD_5D_NOSPLIT::copy(
                &tmap, (uint64_t*)&smem.bar_sQ_full, cache_hint, smem.Q.data(),
                0, cta_idx * (H_Q/2), 0, 0, s_q_idx);
            if (cta_idx == 0) {
                smem.bar_sQ_full.arrive_and_expect_tx(H_Q*D_Q*sizeof(bf16));
                smem.bar_sQ_full.wait(sph); sph ^= 1;
                if (it >= 4) sum_load += stageharness::clk() - t0;

                // --- UTCCP: smem.Q -> tmem Q (dual-gemm grouped), commit bar_tQ_full ---
                unsigned long long t1 = stageharness::clk();
                ku::tcgen05_after_thread_sync();
                UMMA::SmemDescriptor sQ_desc = UMMA::make_umma_desc<UMMA::Major::K>(
                    make_tensor(make_smem_ptr(smem.Q.data()),
                                ku::make_umma_canonical_k_major_layout<(H_Q/2)*2, 64, 128>()));
                CUTE_UNROLL
                for (int tile_idx = 0; tile_idx < D_Q/64/2; ++tile_idx) {
                    CUTE_UNROLL
                    for (int subtile_idx = 0; subtile_idx < 4; ++subtile_idx) {
                        UMMA::SmemDescriptor cur = sQ_desc;
                        cur.lo += ((tile_idx*((H_Q/2)*128*2) + subtile_idx*32) >> 4);
                        cute::SM100_UTCCP_128dp256bit_2cta::copy(
                            cur, tmem_cols::Q + tile_idx*32 + subtile_idx*8);
                    }
                }
                ku::umma_arrive_multicast_2x1SM_noelect(smem.bar_tQ_full, 1|2);
                smem.bar_tQ_full.wait(tph); tph ^= 1;
                if (it >= 4) sum_utccp += stageharness::clk() - t1;
            }
        }
        // keep both CTAs' 2SM issues aligned across iterations (outside timed region)
        ku::barrier_cluster_arrive_relaxed();
        ku::barrier_cluster_wait_acquire();
    }

    if (producer && cta_idx == 0) {
        out[0] = sum_load  / (unsigned)(n_iters - 4);
        out[1] = sum_utccp / (unsigned)(n_iters - 4);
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
        printf("# Q-load + UTCCP stage ukernel | device=%s | smem=%zu B | tmem=512 cols | cluster=2 CTA\n",
               device_name(), smem);
        printf("# H_Q=%d D_Q=%d S_Q=%d ; TMA=SM100_TMA_2SM_LOAD_5D_NOSPLIT ; UTCCP=SM100_UTCCP_128dp256bit_2cta\n",
               H_Q, D_Q, S_Q);
    }

    // global Q buffer: [S_Q, H_Q, D_Q] bf16, contiguous
    size_t qn = (size_t)S_Q * H_Q * D_Q;
    bf16* dq; SH_CUDA_CHECK(cudaMalloc(&dq, qn * sizeof(bf16)));
    SH_CUDA_CHECK(cudaMemset(dq, 0, qn * sizeof(bf16)));
    const int stride_q_h_q = D_Q, stride_q_s_q = H_Q * D_Q;
    CUtensorMap tmap = ku::make_tensor_map(
        {64ul, (uint64_t)H_Q, 2ul, (D_Q/64ul)/2ul, (uint64_t)S_Q},
        ku::make_stride_helper<int>({stride_q_h_q, D_Q/2, 64, stride_q_s_q}, sizeof(bf16)),
        {64, H_Q/2, 2, (D_Q/64)/2, 1},
        dq,
        CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B);

    double ghz = calibrate_ghz();
    unsigned long long* d; SH_CUDA_CHECK(cudaMalloc(&d, 8 * sizeof(unsigned long long)));
    unsigned long long h[8] = {0};
    cudaMemcpy(d, h, sizeof(h), cudaMemcpyHostToDevice);
    launch_cluster(qload_utccp_stage_kernel, 1, Kernel::NUM_THREADS, smem, d, tmap, n_iters, (int)SOLO);
    cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost);
    if (js) printf("{\"stage\":\"qload_utccp\",\"tma_load\":%llu,\"utccp\":%llu}\n", h[0], h[1]);
    else {
        printf("TMA-load   : %4llu cyc   [issue -> bar_sQ_full ; one %dx%d Q tile, rotating s_q_idx]\n", h[0], H_Q, D_Q);
        printf("UTCCP      : %4llu cyc   [issue -> bar_tQ_full ; smem.Q -> tmem (4x4 tcgen05.cp) + commit]\n", h[1]);
    }
    cudaFree(d); cudaFree(dq);
    return 0;
}
