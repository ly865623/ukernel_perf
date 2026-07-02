// ===========================================================================
// Stage ukernel: W8 barrier/fence primitive overhead for small_topk tc_step.
//
// This intentionally does NOT run WG1 TMA, WG3 softmax, or UMMA. It measures
// the ready-barrier instructions that W8 executes inside issue_P/issue_O so the
// model can add that overhead to the TC issue floor without turning tc_step into
// a mini full-kernel probe.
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

static constexpr int NUM_K_BUFS = Kernel::NUM_K_BUFS;
using SMP = Kernel::SharedMemoryPlan;

enum Mode { SOLO = 0, CONTENDED = 1 };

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

__global__ void __launch_bounds__(Kernel::NUM_THREADS, 1, 2)
tc_barrier_stage_kernel(unsigned long long* out, int n_iters, int mode) {
#ifdef KERUTILS_ENABLE_SM100A
    extern __shared__ char wksp[];
    SMP& smem = *reinterpret_cast<SMP*>(wksp);
    const int warp_idx = cutlass::canonical_warp_idx_sync();
    const int cta_idx = block_id_in_cluster().x;

    if (warp_idx == 1 && elect_one_sync()) {
        smem.bar_P_empty.init(1);
        smem.bar_S_O_full.init(1);
        smem.bar_QK_done.init(1);
        smem.bar_SV_done.init(1);
        CUTE_UNROLL
        for (int i = 0; i < NUM_K_BUFS; ++i) {
            smem.bar_KV_full[i].init(1);
            smem.bar_KV_empty[i].init(1);
        }
        fence_barrier_init();
    }
    ku::barrier_cluster_arrive_relaxed();
    ku::barrier_cluster_wait_acquire();

    const bool w8 = (warp_idx == 8 && cta_idx == 0 && elect_one_sync());
    if (w8) {
        unsigned long long p_sum = 0, so_sum = 0, kv_sum = 0;
        unsigned long long qk_arr_sum = 0, sv_arr_sum = 0, kv_empty_sum = 0;
        int pp = 0, sp = 0;

        for (int k = 0; k <= n_iters; ++k) {
            if (k < n_iters) {
                const int k_buf_idx = k % NUM_K_BUFS;
                const int k_bar_phase = (k / NUM_K_BUFS) & 1;
                if (k > 0) {
                    unsigned long long t0 = stageharness::clk();
                    smem.bar_P_empty.arrive(0u);
                    smem.bar_P_empty.wait(pp);
                    pp ^= 1;
                    p_sum += stageharness::clk() - t0;
                }
                unsigned long long t0 = stageharness::clk();
                smem.bar_KV_full[k_buf_idx].arrive_and_expect_tx(0);
                smem.bar_KV_full[k_buf_idx].wait(k_bar_phase);
                kv_sum += stageharness::clk() - t0;

                t0 = stageharness::clk();
                ku::umma_arrive_multicast_2x1SM_noelect(smem.bar_QK_done, 1|2);
                qk_arr_sum += stageharness::clk() - t0;
            }
            if (k > 0) {
                const int v_buf_idx = (k - 1) % NUM_K_BUFS;
                unsigned long long t0 = stageharness::clk();
                smem.bar_S_O_full.arrive(0u);
                smem.bar_S_O_full.wait(sp);
                sp ^= 1;
                so_sum += stageharness::clk() - t0;

                t0 = stageharness::clk();
                ku::umma_arrive_multicast_2x1SM_noelect(smem.bar_SV_done, 1|2);
                sv_arr_sum += stageharness::clk() - t0;

                t0 = stageharness::clk();
                ku::umma_arrive_multicast_2x1SM_noelect(smem.bar_KV_empty[v_buf_idx], 1|2);
                kv_empty_sum += stageharness::clk() - t0;
            }
        }

        const unsigned denom = (unsigned)n_iters;
        unsigned long long p_avg = p_sum / (unsigned)(n_iters - 1);
        unsigned long long so_avg = so_sum / denom;
        unsigned long long kv_avg = kv_sum / denom;
        unsigned long long qk_arr_avg = qk_arr_sum / denom;
        unsigned long long sv_arr_avg = sv_arr_sum / denom;
        unsigned long long kv_empty_avg = kv_empty_sum / denom;
        out[0] = (p_sum + so_sum + kv_sum + qk_arr_sum + sv_arr_sum + kv_empty_sum) / denom;
        out[1] = p_avg;
        out[2] = so_avg;
        out[3] = kv_avg;
        out[4] = qk_arr_avg;
        out[5] = sv_arr_avg;
        out[6] = kv_empty_avg;
        if (mode == CONTENDED) { g_stop = 1; __threadfence(); }
    } else if (mode == CONTENDED) {
        contend_smem(smem);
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
        printf("# TC-barrier primitive | device=%s | smem=%zu B | cluster=2 CTA\n",
               device_name(), smem);
    }

    double ghz = calibrate_ghz();
    (void)ghz;
    unsigned long long* d; SH_CUDA_CHECK(cudaMalloc(&d, 8 * sizeof(unsigned long long)));
    auto run = [&](Mode mode, unsigned long long* h) {
        for (int i = 0; i < 8; ++i) h[i] = 0;
        SH_CUDA_CHECK(cudaMemcpy(d, h, 8 * sizeof(unsigned long long), cudaMemcpyHostToDevice));
        int zero = 0; SH_CUDA_CHECK(cudaMemcpyToSymbol(g_stop, &zero, sizeof(int)));
        launch_cluster(tc_barrier_stage_kernel, 1, Kernel::NUM_THREADS, smem, d, n_iters, (int)mode);
        SH_CUDA_CHECK(cudaMemcpy(h, d, 8 * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    };
    unsigned long long h[8], hc[8];
    run(SOLO, h);
    run(CONTENDED, hc);

    if (js) {
        printf("{\"stage\":\"tc_barrier\",\"w8_barrier_overhead\":%llu,"
               "\"p_empty_ready\":%llu,\"s_o_full_ready\":%llu,"
               "\"kv_expect_ready\":%llu,\"qk_done_arrive\":%llu,"
               "\"sv_done_arrive\":%llu,\"kv_empty_arrive\":%llu,"
               "\"w8_barrier_overhead_contended\":%llu,"
               "\"p_empty_ready_cont\":%llu,\"s_o_full_ready_cont\":%llu,"
               "\"kv_expect_ready_cont\":%llu,\"qk_done_arrive_cont\":%llu,"
               "\"sv_done_arrive_cont\":%llu,\"kv_empty_arrive_cont\":%llu}\n",
               h[0], h[1], h[2], h[3], h[4], h[5], h[6],
               hc[0], hc[1], hc[2], hc[3], hc[4], hc[5], hc[6]);
    } else {
        printf("w8_barrier_overhead: %4llu cyc/block\n", h[0]);
        printf("  P_empty=%llu S_O_full=%llu KV_expect=%llu QK_arr=%llu SV_arr=%llu KV_empty_arr=%llu\n",
               h[1], h[2], h[3], h[4], h[5], h[6]);
        printf("w8_barrier_overhead (contended): %4llu cyc/block\n", hc[0]);
        printf("  P_empty=%llu S_O_full=%llu KV_expect=%llu QK_arr=%llu SV_arr=%llu KV_empty_arr=%llu\n",
               hc[1], hc[2], hc[3], hc[4], hc[5], hc[6]);
    }
    cudaFree(d);
    return 0;
}
