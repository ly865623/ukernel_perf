// ===========================================================================
// Stage ukernel: W9 index -> valid-mask producer of fwd_for_small_topk prefill.
//
// Faithful to phase1.cuh prefill W9 path:
//   load_indices_and_generate_mask(lane_idx, gIndices + k*B_TOPK, s_kv, ...)
//   wait bar_valid_coord_scales_empty[buf]
//   store smem.is_k_valid[buf][lane]
//   arrive bar_valid_coord_scales_full[buf]
//
// Measures producer service time only: global index load + mask generation +
// smem store + full arrive. A synthetic WG3 consumer recycles the 4-deep ring.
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
#include "sm100/prefill/sparse/fwd_for_small_topk/head128/config.h"

#include "../common/stage_harness.cuh"

using namespace cute;
using Kernel = sm100::fwd_for_small_topk::head128::KernelTemplate<SparseAttnFwdMode::Prefill, 512>;

static constexpr int B_TOPK = Kernel::B_TOPK;
static constexpr int NUM_INDEX_BUFS = Kernel::NUM_INDEX_BUFS;
static constexpr int S_KV = 16384;
using SMP = Kernel::SharedMemoryPlan;

__global__ void __launch_bounds__(Kernel::NUM_THREADS, 1, 2)
index_mask_stage_kernel(unsigned long long* out, const int* gIndices, int n_iters) {
#ifdef KERUTILS_ENABLE_SM100A
    extern __shared__ char wksp[];
    SMP& smem = *reinterpret_cast<SMP*>(wksp);
    const int warp_idx = cutlass::canonical_warp_idx_sync();
    const int warpgroup_idx = cutlass::canonical_warp_group_idx();
    const int lane_idx = threadIdx.x % 32;
    const int cta_idx = block_id_in_cluster().x;

    if (warp_idx == 3 && elect_one_sync()) {
        CUTE_UNROLL
        for (int i = 0; i < NUM_INDEX_BUFS; ++i) {
            smem.bar_valid_coord_scales_full[i].init(B_TOPK / 8);
            smem.bar_valid_coord_scales_empty[i].init(128);
        }
        fence_barrier_init();
    }
    ku::barrier_cluster_arrive_relaxed();
    ku::barrier_cluster_wait_acquire();

    unsigned long long sum = 0;
    const bool producer_lane = (warp_idx == 9 && lane_idx < B_TOPK / 8);
    const bool timer = (producer_lane && cta_idx == 0 && lane_idx == 0);

    if (producer_lane) {
        for (int k = 0; k < n_iters; ++k) {
            const int buf = k % NUM_INDEX_BUFS;
            const int phase = (k / NUM_INDEX_BUFS) & 1;
            smem.bar_valid_coord_scales_empty[buf].wait(phase ^ 1);
            unsigned long long t0 = timer ? stageharness::clk() : 0;
            char mask = sm100::load_indices_and_generate_mask(
                lane_idx,
                const_cast<int*>(gIndices) + k * B_TOPK,
                S_KV,
                k * B_TOPK,
                n_iters * B_TOPK);
            smem.is_k_valid[buf][lane_idx] = mask;
            smem.bar_valid_coord_scales_full[buf].arrive();
            if (timer && k >= 8) sum += stageharness::clk() - t0;
        }
    } else if (warpgroup_idx == 3) {
        for (int k = 0; k < n_iters; ++k) {
            const int buf = k % NUM_INDEX_BUFS;
            const int phase = (k / NUM_INDEX_BUFS) & 1;
            smem.bar_valid_coord_scales_full[buf].wait(phase);
            smem.bar_valid_coord_scales_empty[buf].arrive();
        }
    }

    ku::barrier_cluster_arrive_relaxed();
    ku::barrier_cluster_wait_acquire();
    if (timer) out[0] = sum / (unsigned)(n_iters - 8);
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
        printf("# index-mask stage ukernel | device=%s | smem=%zu B | cluster=2 CTA\n",
               device_name(), smem);
        printf("# W9 lanes 0..7: load 64 int32 indices and generate valid mask; B_TOPK=%d S_KV=%d\n",
               B_TOPK, S_KV);
    }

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

    unsigned long long* d;
    SH_CUDA_CHECK(cudaMalloc(&d, sizeof(unsigned long long)));
    unsigned long long z = 0;
    SH_CUDA_CHECK(cudaMemcpy(d, &z, sizeof(z), cudaMemcpyHostToDevice));
    launch_cluster(index_mask_stage_kernel, 1, Kernel::NUM_THREADS, smem, d, dindices, n_iters);
    unsigned long long h = 0;
    SH_CUDA_CHECK(cudaMemcpy(&h, d, sizeof(h), cudaMemcpyDeviceToHost));

    if (js) printf("{\"stage\":\"index_mask\",\"index_mask\":%llu}\n", h);
    else printf("index-mask : %4llu cyc/block   [W9 load_indices_and_generate_mask + ring arrive]\n", h);

    cudaFree(d);
    cudaFree(dindices);
    return 0;
}
