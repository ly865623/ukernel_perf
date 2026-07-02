// ===========================================================================
// Stage ukernel: fence/sync primitive costs used around tc_step.
//
// These timings are reported for diagnostics. The main model does not add them
// on top of tc_step_pure because that path already contains W8 tcgen05 syncs.
// ===========================================================================
#include <cstdio>
#include <cstdint>
#include <cuda_runtime.h>
#include <cute/tensor.hpp>
#include <cutlass/arch/arch.h>

#include "params.h"
#include "utils.h"
#include "sm100/helpers.h"
#include "sm100/prefill/sparse/fwd_for_small_topk/head128/config.h"

#include "../common/stage_harness.cuh"

using namespace cute;
using Kernel = sm100::fwd_for_small_topk::head128::KernelTemplate<SparseAttnFwdMode::Prefill, 512>;
using SMP = Kernel::SharedMemoryPlan;

__global__ void __launch_bounds__(Kernel::NUM_THREADS, 1, 2)
tc_fence_stage_kernel(unsigned long long* out, int n_iters) {
#ifdef KERUTILS_ENABLE_SM100A
    extern __shared__ char wksp[];
    SMP& smem = *reinterpret_cast<SMP*>(wksp);
    const int warp_idx = cutlass::canonical_warp_idx_sync();
    const int cta_idx = block_id_in_cluster().x;

    ku::barrier_cluster_arrive_relaxed();
    ku::barrier_cluster_wait_acquire();

    if (warp_idx == 8 && cta_idx == 0 && elect_one_sync()) {
        unsigned long long after_sum = 0, before_sum = 0, shared_fence_sum = 0;
        for (int i = 0; i < n_iters; ++i) {
            unsigned long long t0 = stageharness::clk();
            ku::tcgen05_after_thread_sync();
            after_sum += stageharness::clk() - t0;

            t0 = stageharness::clk();
            ku::tcgen05_before_thread_sync();
            before_sum += stageharness::clk() - t0;

            smem.S.data()[i & 1023] = bf16(0.0f);
            t0 = stageharness::clk();
            fence_view_async_shared();
            shared_fence_sum += stageharness::clk() - t0;
        }
        out[0] = after_sum / (unsigned)n_iters;
        out[1] = before_sum / (unsigned)n_iters;
        out[2] = shared_fence_sum / (unsigned)n_iters;
    }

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
        printf("# TC-fence primitive | device=%s | smem=%zu B | cluster=2 CTA\n",
               device_name(), smem);
    }

    double ghz = calibrate_ghz();
    (void)ghz;
    unsigned long long* d; SH_CUDA_CHECK(cudaMalloc(&d, 8 * sizeof(unsigned long long)));
    unsigned long long h[8] = {0};
    SH_CUDA_CHECK(cudaMemcpy(d, h, sizeof(h), cudaMemcpyHostToDevice));
    launch_cluster(tc_fence_stage_kernel, 1, Kernel::NUM_THREADS, smem, d, n_iters);
    SH_CUDA_CHECK(cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost));

    if (js) {
        printf("{\"stage\":\"tc_fence\",\"tcgen05_after\":%llu,"
               "\"tcgen05_before\":%llu,\"fence_view_async_shared\":%llu}\n",
               h[0], h[1], h[2]);
    } else {
        printf("tcgen05_after_thread_sync : %4llu cyc\n", h[0]);
        printf("tcgen05_before_thread_sync: %4llu cyc\n", h[1]);
        printf("fence_view_async_shared   : %4llu cyc\n", h[2]);
    }
    cudaFree(d);
    return 0;
}
