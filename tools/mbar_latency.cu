// Microbench: cross-warp mbarrier arrive->wake latency (the "delta" in obs_QK/obs_PV).
// Consumer replicates the exact CUTLASS ClusterBarrier::wait PTX (suspending
// mbarrier.try_wait.parity loop, ticks=0x989680) that the kernel's transac_bar_t uses.
// Producer (other warp, same SM) arrives the barrier; we stamp clock64 right at the
// arrive (barrier-flip instant) and on the consumer's wake. delta = wake - arrive.
//
// This isolates the consumer-side wakeup latency: it is independent of WHO flips the
// phase (a thread arrive here vs the MMA's tcgen05.commit in the kernel) -- the poll
// + suspend-wake path is identical. So it is the delta carried by QK_DONE/SV_DONE.
//
// build: nvcc -O3 -std=c++17 -arch=sm_100a tools/mbar_latency.cu -o /tmp/mbar_lat
#include <cstdio>
#include <cstdint>
#include <cuda_runtime.h>

__device__ __forceinline__ unsigned long long clk() {
    unsigned long long t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)); return t;
}
__device__ __forceinline__ uint32_t s2u(void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int c) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(s2u(b)), "r"(c) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(s2u(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t phase) {
    uint32_t a = s2u(b), ticks = 0x989680;
    asm volatile(
        "{\n .reg .pred P1;\n LW:\n"
        " mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, %2;\n"
        " @P1 bra DN;\n bra LW;\n DN:\n}"
        :: "r"(a), "r"(phase), "r"(ticks) : "memory");
}

__global__ void lat(unsigned long long* out, int iters) {
    __shared__ __align__(8) uint64_t bar;
    __shared__ unsigned long long t_arrive;
    __shared__ int go, done;
    int t = threadIdx.x;
    if (t == 0) { mbar_init(&bar, 1); go = 0; done = 0; }
    __syncthreads();

    if (t == 0) {                                   // consumer (warp 0)
        unsigned long long acc = 0, mn = ~0ull;
        for (int i = 0; i < iters; i++) {
            uint32_t phase = i & 1;
            atomicExch(&go, 1);                     // signal: about to suspend
            mbar_wait(&bar, phase);                 // suspend until producer arrives
            unsigned long long d = clk() - t_arrive;
            acc += d; if (d < mn) mn = d;
            while (atomicAdd(&done, 0) != i + 1) {}
        }
        out[0] = acc / iters; out[1] = mn;
    } else if (t == 32) {                           // producer (warp 1)
        for (int i = 0; i < iters; i++) {
            while (atomicAdd(&go, 0) == 0) {}
            atomicExch(&go, 0);
            unsigned long long s = clk();           // ensure consumer is suspended first
            while (clk() - s < 3000) {}
            t_arrive = clk();                        // barrier-flip instant
            mbar_arrive(&bar);
            atomicAdd(&done, 1);
        }
    }
}

int main() {
    const int iters = 2000;
    unsigned long long *d; cudaMalloc(&d, 2 * sizeof(unsigned long long));
    lat<<<1, 64>>>(d, iters);
    cudaError_t e = cudaDeviceSynchronize();
    if (e) { printf("CUDA err: %s\n", cudaGetErrorString(e)); return 1; }
    unsigned long long h[2];
    cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost);
    int khz = 0; cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, 0);
    printf("mbarrier arrive->wake (cross-warp, same SM): avg=%llu cyc  min=%llu cyc  (%d iters)\n",
           h[0], h[1], iters);
    if (khz) printf("  ~ at %d kHz: avg %.1f ns, min %.1f ns\n",
                    khz, h[0] * 1e6 / khz, h[1] * 1e6 / khz);
    return 0;
}
