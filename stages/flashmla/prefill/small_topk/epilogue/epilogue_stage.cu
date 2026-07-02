// ===========================================================================
// Stage ukernel: S5 epilogue (O write-back)  of fwd_for_small_topk prefill (head128)
//
// Faithful to phase1.cuh perform_o_copy_out (prefill path, lines ~230-264) on WG0:
//   * tmem_ld_32dp32bNx<B_EPI>(tmem_cols::O + k*B_EPI, o)  (k=0..(D_V/2)/B_EPI)
//   * scale by output_scale, __float22bfloat162_rn, ku::st_shared into smem.Q (the O buffer)
//   * fence + NamedBarrier(128, WG0_SYNC) ; warp0-elect: SM90_TMA_STORE_5D::copy(tensor_map_o,
//     smem.Q.data(), ...) + tma_store_arrive
//
// tensor_map_o is built host-side with the exact prefill make_tensor_map() args; the global O
// buffer holds S_Q tiles, s_q_idx rotated per iteration. tmem O and output_scale are prefilled
// (the cross-stage bar_li_full/bar_tOut_full/bar_tQ_full waits are dropped -- they belong to
// other stages, not the epilogue's own cost).
//
// Measures (clock64 cycles, cta0):
//   epi-compute : tmem_ld O + scale + bf16 + st_shared + NamedBarrier   [WG0, 128 thr]
//   TMA-store   : issue -> tma_store_wait<0>  (smem.Q -> global O)       [normally overlapped]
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

static constexpr int H_Q   = Kernel::H_Q;    // 128
static constexpr int D_V   = Kernel::D_V;    // 512
static constexpr int B_EPI = Kernel::B_EPI;  // 64
static constexpr int S_Q   = 256;
using SMP         = Kernel::SharedMemoryPlan;
using tmem_cols   = Kernel::tmem_cols;
using barrier_ids = Kernel::barrier_ids;

enum Mode { SOLO = 0 };

__global__ void __launch_bounds__(Kernel::NUM_THREADS, 1, 2)
epilogue_stage_kernel(unsigned long long* out, const __grid_constant__ CUtensorMap tmap,
                      int n_iters, int mode) {
#ifdef KERUTILS_ENABLE_SM100A
    extern __shared__ char wksp[];
    SMP& smem = *reinterpret_cast<SMP*>(wksp);
    const int warp_idx         = cutlass::canonical_warp_idx_sync();
    const int idx_in_warpgroup = threadIdx.x % 128;
    const int lane_idx         = threadIdx.x % 32;
    const int cta_idx          = block_id_in_cluster().x;

    if (warp_idx == 2) {
        cute::TMEM::Allocator2Sm().allocate(512, smem.tmem_start_addr.data());
        cute::TMEM::Allocator2Sm().release_allocation_lock();
    }
    ku::barrier_cluster_arrive_relaxed();
    ku::barrier_cluster_wait_acquire();

    const bool epi_wg   = (cutlass::canonical_warp_group_idx() == 0);   // WG0 (warps 0..3)
    const bool prof_rec = (cta_idx == 0 && idx_in_warpgroup == 0);
    const bool storer   = (warp_idx == 0 && elect_one_sync());

    if (epi_wg) {
        // sO addresses into the (reused) Q buffer -- faithful to the kernel
        bf16* sO_addrs[B_EPI/8];
        CUTE_UNROLL
        for (int i = 0; i < B_EPI/8; ++i) {
            Tensor sO = make_tensor(make_smem_ptr(smem.Q.data()),
                                    ku::make_umma_canonical_k_major_layout<H_Q/2, D_V, 128>());
            sO_addrs[i] = &sO(idx_in_warpgroup % 64, (idx_in_warpgroup/64)*(D_V/2) + i*8);
        }
        // prefill tmem O (cols 0..256) and output_scale
        float oinit[32];
        CUTE_UNROLL
        for (int i = 0; i < 32; i++) oinit[i] = 0.5f;
        CUTE_UNROLL
        for (int c = 0; c < (D_V/2); c += 32) ku::tmem_st_32dp32bNx<32>(tmem_cols::O + c, oinit);
        cutlass::arch::fence_view_async_tmem_store();
        smem.rowwise_li_buf[idx_in_warpgroup % 64] = 0.37f;   // representative output_scale
        NamedBarrier::arrive_and_wait(128, barrier_ids::WG0_SYNC);

        unsigned long long sum_compute = 0, sum_store = 0;
        for (int it = 0; it < n_iters; it++) {
            int s_q_idx = it % S_Q;
            if (storer) cute::tma_store_wait<0>();   // wait previous store frees smem.Q (kernel line 334)

            unsigned long long t0 = stageharness::clk();
            float output_scale = smem.rowwise_li_buf[idx_in_warpgroup % 64];
            float2 output_scale_f2 = {output_scale, output_scale};
            CUTE_UNROLL
            for (int k = 0; k < (D_V/2)/B_EPI; ++k) {
                float2 o[B_EPI/2];
                ku::tmem_ld_32dp32bNx<B_EPI>(tmem_cols::O + k*B_EPI, o);
                cutlass::arch::fence_view_async_tmem_load();
                CUTE_UNROLL
                for (int i = 0; i < B_EPI/8; ++i) {
                    nv_bfloat162 o_bf16[4];
                    CUTE_UNROLL
                    for (int j = 0; j < 4; ++j) {
                        o[i*4+j] = ku::float2_mul(o[i*4+j], output_scale_f2);
                        o_bf16[j] = __float22bfloat162_rn(o[i*4+j]);
                    }
                    ku::st_shared(sO_addrs[i] + k*B_EPI*(H_Q/2), *(__int128_t*)o_bf16);
                }
            }
            fence_view_async_shared();
            NamedBarrier::arrive_and_wait(128, barrier_ids::WG0_SYNC);
            if (prof_rec && it >= 4) sum_compute += stageharness::clk() - t0;

            if (storer) {
                unsigned long long t1 = stageharness::clk();
                cute::SM90_TMA_STORE_5D::copy(&tmap, smem.Q.data(),
                                              0, cta_idx*(H_Q/2), 0, s_q_idx, 0);
                cute::tma_store_arrive();
                cute::tma_store_wait<0>();
                if (it >= 4) sum_store += stageharness::clk() - t1;
            }
            NamedBarrier::arrive_and_wait(128, barrier_ids::WG0_SYNC);   // resync before next compute
        }
        if (prof_rec)  out[0] = sum_compute / (unsigned)(n_iters - 4);
        if (storer && cta_idx == 0) out[1] = sum_store / (unsigned)(n_iters - 4);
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
        printf("# epilogue stage ukernel | device=%s | smem=%zu B | tmem=512 cols | cluster=2 CTA\n",
               device_name(), smem);
        printf("# H_Q=%d D_V=%d B_EPI=%d S_Q=%d ; tmem_ld O + bf16 + st_shared ; SM90_TMA_STORE_5D\n",
               H_Q, D_V, B_EPI, S_Q);
    }

    size_t on = (size_t)S_Q * H_Q * D_V;
    bf16* dout_g; SH_CUDA_CHECK(cudaMalloc(&dout_g, on * sizeof(bf16)));
    SH_CUDA_CHECK(cudaMemset(dout_g, 0, on * sizeof(bf16)));
    CUtensorMap tmap = ku::make_tensor_map(
        {64ul, (uint64_t)H_Q, (uint64_t)(D_V/64), (uint64_t)S_Q, 1ul},
        ku::make_stride_helper<int>({D_V, 64, H_Q*D_V, H_Q*D_V}, sizeof(bf16)),
        {64, H_Q/2, D_V/64, 1, 1},
        dout_g,
        CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B);

    double ghz = calibrate_ghz();
    unsigned long long* d; SH_CUDA_CHECK(cudaMalloc(&d, 8 * sizeof(unsigned long long)));
    unsigned long long h[8] = {0};
    cudaMemcpy(d, h, sizeof(h), cudaMemcpyHostToDevice);
    launch_cluster(epilogue_stage_kernel, 1, Kernel::NUM_THREADS, smem, d, tmap, n_iters, (int)SOLO);
    cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost);
    if (js) printf("{\"stage\":\"epilogue\",\"epi_compute\":%llu,\"tma_store\":%llu}\n", h[0], h[1]);
    else {
        printf("epi-compute : %4llu cyc   [tmem_ld O + scale + bf16 + st_shared + NamedBarrier ; WG0]\n", h[0]);
        printf("TMA-store   : %4llu cyc   [issue -> tma_store_wait<0> ; smem.Q -> global O (overlapped in kernel)]\n", h[1]);
    }
    cudaFree(d); cudaFree(dout_g);
    return 0;
}
