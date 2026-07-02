#pragma once
// Shared, stage-agnostic harness for the small_topk prefill stage ukernels.
// Host: 2-CTA-cluster launch, SM-clock spin calibration. Device: clock64 helper.
// Resource fidelity (full SharedMemoryPlan smem + 512-col tmem + 2-CTA cluster) is
// set up inside each stage kernel using the real KernelTemplate types; this header
// only provides the cross-stage plumbing.
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>

namespace stageharness {

__device__ __forceinline__ unsigned long long clk() {
    unsigned long long t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)); return t;
}

// --- CLI helpers: each stage prints a human table normally, and a single
// machine-readable JSON line when run with --json (consumed by measure_stages.py). ---
inline bool has_flag(int argc, char** argv, const char* f) {
    for (int i = 1; i < argc; ++i) if (!strcmp(argv[i], f)) return true;
    return false;
}
// first strictly-positive integer arg (so `--json` doesn't get parsed as n_iters).
inline int int_arg(int argc, char** argv, int def) {
    for (int i = 1; i < argc; ++i) { int v = atoi(argv[i]); if (v > 0) return v; }
    return def;
}

#define SH_CUDA_CHECK(x) do { cudaError_t e_ = (x); if (e_) { \
    printf("CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
    exit(1); } } while (0)

// Launch a kernel as `n_clusters` clusters of 2 CTAs (grid.x = 2*n_clusters), 2-CTA cluster.
template <class KFn, class... Args>
inline void launch_cluster(KFn kernel, int n_clusters, int threads, size_t smem, Args... args) {
    SH_CUDA_CHECK(cudaFuncSetAttribute((const void*)kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(2 * n_clusters, 1, 1);
    cfg.blockDim = dim3(threads, 1, 1);
    cfg.dynamicSmemBytes = smem;
    cudaLaunchAttribute attr[1] = {};
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 2;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr; cfg.numAttrs = 1;
    SH_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, args...));
    SH_CUDA_CHECK(cudaDeviceSynchronize());
}

// Spin-calibrate the SM clock so cycle->ns is correct on B200 (~1.9GHz) vs Thor (~1.26GHz).
// (cudaDeviceProp.clockRate was removed in CUDA 13.) Returns GHz (cycles per ns).
__global__ void _calib_kernel(unsigned long long* d) {
    if (threadIdx.x == 0) {
        unsigned long long a = clk();
        double x = 1.0;
        #pragma unroll 1
        for (int i = 0; i < 4000000; i++) x = x * 1.0000001 + 1.0;
        unsigned long long b = clk();
        d[0] = b - a;
        d[1] = (unsigned long long)x;  // keep the loop live
    }
}
inline double calibrate_ghz() {
    unsigned long long* d; SH_CUDA_CHECK(cudaMalloc(&d, 2 * sizeof(unsigned long long)));
    _calib_kernel<<<1, 32>>>(d); SH_CUDA_CHECK(cudaDeviceSynchronize());  // warmup
    cudaEvent_t s, e; cudaEventCreate(&s); cudaEventCreate(&e);
    cudaEventRecord(s); _calib_kernel<<<1, 32>>>(d); cudaEventRecord(e);
    SH_CUDA_CHECK(cudaDeviceSynchronize());
    float ms = 0; cudaEventElapsedTime(&ms, s, e);
    unsigned long long h[2]; cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost);
    cudaFree(d); cudaEventDestroy(s); cudaEventDestroy(e);
    return (double)h[0] / (ms * 1e6);
}

inline const char* device_name() {
    static cudaDeviceProp p; cudaGetDeviceProperties(&p, 0); return p.name;
}

}  // namespace stageharness
