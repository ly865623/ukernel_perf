// ===========================================================================
// Stage ukernel: S1 KV-gather  of fwd_for_small_topk prefill (head128)
//
// Faithful to phase1.cuh WG1 prefill gather (lines ~411-450):
//   * 4 elected threads (warps 4..7) each issue 16x ku::tma_gather4_cta_group_2<true>(
//       &tensor_map_kv, bar_KV_full, smem.K + ..., col_idx, int4 row_idxs, cache_hint)
//     -> 64 gather4 / CTA, both CTAs target cta0's barrier (USE_CTA0_MBAR).
//   * completion: bar_KV_full.arrive_and_expect_tx(B_TOPK*D_K*2) + wait. SOLO folds this
//     into WG1 to time the gather primitive; XWARP moves expect_tx/wait to W8, matching the
//     source kernel's cross-WG consumer-visible bar_KV_full path.
//
// tensor_map_kv = exact prefill make_tensor_map({D_QK, s_kv}, {stride*2}, {64,1}, ...). The KV
// rows gathered are spread across the [s_kv, 512] buffer and rotated per tile, so each tile
// touches fresh rows (gather is the kernel's most DRAM-bound stage). A per-iteration cluster
// sync keeps the two CTAs' 2SM gathers aligned (outside the timed region).
//
// Measures (clock64 cycles, cta0):
//   KV-gather  : expect_tx + 64x2 gather4 -> bar_KV_full  [B_TOPK x D_K bf16 by index, HBM/L2]
//   W8-KV-wait : W8 wait on bar_KV_full after WG1 has issued all gather4 ops; this captures
//                the cross-WG visible TMA tail/wakeup that leaks into ISSUE_P.
//
// Platforms: B200 (sm_100a), Thor (sm_110a), other b200-like sm_10x/11x via the Makefile ARCH.
// ===========================================================================
#include <cstdio>
#include <cstdint>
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

static constexpr int B_TOPK = Kernel::B_TOPK;  // 64
static constexpr int D_K    = Kernel::D_K;     // 512
static constexpr int D_QK   = 512;
static constexpr int S_KV   = 16384;           // global KV rows (gather spread)
static constexpr int NUM_ROWS_PER_THREAD = B_TOPK / 4;  // 16
using SMP = Kernel::SharedMemoryPlan;

enum Mode { SOLO = 0, XWARP = 1 };

__global__ void __launch_bounds__(Kernel::NUM_THREADS, 1, 2)
kv_gather_stage_kernel(unsigned long long* out, const __grid_constant__ CUtensorMap tmap,
                       int n_iters, int mode) {
#ifdef KERUTILS_ENABLE_SM100A
    extern __shared__ char wksp[];
    SMP& smem = *reinterpret_cast<SMP*>(wksp);
    const int warp_idx = cutlass::canonical_warp_idx_sync();
    const int cta_idx  = block_id_in_cluster().x;

    if (warp_idx == 1 && elect_one_sync()) {
        smem.bar_KV_full[0].init(1);     // prefill init(1); completed by the gather4 tx bytes
        fence_barrier_init();
    }
    ku::barrier_cluster_arrive_relaxed();
    ku::barrier_cluster_wait_acquire();

    const bool gather_thread = (warp_idx >= 4 && warp_idx < 8 && elect_one_sync());  // 4 thr / cta
    const bool wg1_timer = (cta_idx == 0 && warp_idx == 4 && elect_one_sync());
    const bool w8_timer = (cta_idx == 0 && warp_idx == 8 && elect_one_sync());
    const bool timer = (mode == SOLO) ? wg1_timer : w8_timer;
    int64_t cache_hint = ku::create_simple_cache_policy<ku::CacheHint::EVICT_LAST>();

    unsigned long long sum = 0;
    int ph = 0;

    for (int it = 0; it < n_iters; it++) {
        if (timer) smem.bar_KV_full[0].arrive_and_expect_tx(B_TOPK*D_K*sizeof(bf16));
        ku::barrier_cluster_arrive_relaxed();   // expect_tx visible before any gather completes
        ku::barrier_cluster_wait_acquire();

        unsigned long long t0 = (mode == SOLO && timer) ? stageharness::clk() : 0;
        if (gather_thread) {
            // synthesize 16 row indices spread across s_kv, rotated per tile (valid, fresh rows)
            int cur_indices[NUM_ROWS_PER_THREAD];
            CUTE_UNROLL
            for (int r = 0; r < NUM_ROWS_PER_THREAD; r++) {
                int base = (it*B_TOPK + (warp_idx-4)*NUM_ROWS_PER_THREAD + r) * 131;
                cur_indices[r] = ((base & 0x7fffffff) % S_KV);
            }
            CUTE_UNROLL
            for (int local_row = 0; local_row < NUM_ROWS_PER_THREAD/4; local_row += 1) {
                int row = (warp_idx-4)*8 + (local_row/2)*(4*8) + (local_row%2)*4;
                int4 indices = *(int4*)(cur_indices + local_row*4);
                CUTE_UNROLL
                for (int local_col = 0; local_col < (D_K/64)/2; ++local_col) {
                    ku::tma_gather4_cta_group_2<true>(
                        &tmap,
                        smem.bar_KV_full[0],
                        smem.K[0].data() + row*64 + local_col*64*B_TOPK,
                        local_col*64 + cta_idx*(D_K/2),
                        indices,
                        cache_hint);
                }
            }
        }
        if (mode == XWARP) {
            ku::barrier_cluster_arrive_relaxed(); // all gather4 issue instructions have retired
            ku::barrier_cluster_wait_acquire();
            if (timer) t0 = stageharness::clk();
        }
        if (timer) {
            smem.bar_KV_full[0].wait(ph); ph ^= 1;
            if (it >= 4) sum += stageharness::clk() - t0;
        }
        ku::barrier_cluster_arrive_relaxed();   // keep the two CTAs' gathers aligned per iter
        ku::barrier_cluster_wait_acquire();
    }

    if (timer) out[0] = sum / (unsigned)(n_iters - 4);

    ku::barrier_cluster_arrive_relaxed();
    ku::barrier_cluster_wait_acquire();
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
        printf("# KV-gather stage ukernel | device=%s | smem=%zu B | cluster=2 CTA\n", device_name(), smem);
        printf("# B_TOPK=%d D_K=%d S_KV=%d ; 64x2 ku::tma_gather4_cta_group_2 -> smem.K ; expect_tx=%d B\n",
               B_TOPK, D_K, S_KV, (int)(B_TOPK*D_K*sizeof(bf16)));
    }

    size_t kvn = (size_t)S_KV * D_QK;
    bf16* dkv; SH_CUDA_CHECK(cudaMalloc(&dkv, kvn * sizeof(bf16)));
    SH_CUDA_CHECK(cudaMemset(dkv, 0, kvn * sizeof(bf16)));
    const int stride_kv_s_kv = D_QK;
    CUtensorMap tmap = ku::make_tensor_map(
        {(uint64_t)D_QK, (uint64_t)S_KV},
        {(uint64_t)stride_kv_s_kv * sizeof(bf16)},
        {64, 1},
        dkv,
        CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B);

    double ghz = calibrate_ghz();
    unsigned long long* d; SH_CUDA_CHECK(cudaMalloc(&d, 8 * sizeof(unsigned long long)));
    auto run = [&](Mode mode) {
        unsigned long long h[8] = {0};
        cudaMemcpy(d, h, sizeof(h), cudaMemcpyHostToDevice);
        launch_cluster(kv_gather_stage_kernel, 1, Kernel::NUM_THREADS, smem, d, tmap, n_iters, (int)mode);
        cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost);
        return h[0];
    };
    unsigned long long gather = run(SOLO);
    unsigned long long w8_kv_wait = run(XWARP);
    if (js) printf("{\"stage\":\"kv_gather\",\"gather\":%llu,\"w8_kv_wait\":%llu}\n",
                   gather, w8_kv_wait);
    else {
        printf("KV-gather  : %4llu cyc/tile   [expect_tx + 64x2 gather4 -> bar_KV_full ; %dx%d bf16 by index]\n",
               gather, B_TOPK, D_K);
        printf("W8-KV-wait: %4llu cyc         [W8 waits bar_KV_full after WG1 gather4 issue]\n",
               w8_kv_wait);
    }
    cudaFree(d); cudaFree(dkv);
    return 0;
}
