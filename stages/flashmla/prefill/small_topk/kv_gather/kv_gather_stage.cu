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
// rows gathered by the default uniform-index mode are spread across each workload's [s_kv, 512]
// buffer. Indices are generated on the host, copied to device global memory, and loaded inside
// WG1 with the same two KU_LDG_256 instructions used by phase1.cuh. The default host distribution
// is uniform-random over the whole KV range, matching the source testcase's random top-k rows more
// closely than a cache-friendly contiguous sweep. A uniform-segment diagnostic mode is still
// available.
//
// Measures (clock64 cycles, cta0):
//   KV-gather  : expect_tx + 64x2 gather4 -> bar_KV_full  [B_TOPK x D_K bf16 by index, HBM/L2]
//   W8-KV-wait : W8 wait on bar_KV_full after WG1 has issued all gather4 ops; this captures
//                the cross-WG visible TMA tail/wakeup that leaks into ISSUE_P.
//   env_kv_wait: source-like 4-buffer KV_full/KV_empty ring. WG1 prefetches, W8 waits on
//                KV_full(k) and releases KV_empty(k-1), approximating profiler T_KVwait.
//
// Platforms: B200 (sm_100a), Thor (sm_110a), other b200-like sm_10x/11x via the Makefile ARCH.
// ===========================================================================
#include <cstdio>
#include <cstdint>
#include <vector>
#include <algorithm>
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
static constexpr int H_Q    = Kernel::H_Q;     // 128
static constexpr int D_Q    = Kernel::D_Q;     // 512
static constexpr int D_K    = Kernel::D_K;     // 512
static constexpr int D_V    = Kernel::D_V;     // 512
static constexpr int D_QK   = 512;
static constexpr int DEFAULT_S_KV = 16384;
static constexpr int DEFAULT_TOPK = 1024;
static constexpr int DEFAULT_S_KV_SWEEP[] = {1024, 4096, 8192, 16384, 32768, 65536, 131072};
// FlashMLA tests/kernelkit/non_contiguousify expands [s_kv, h_kv=1, d=512] to
// [s_kv+1, h_kv+1, d+128], so kv.stride(0) = 2 * 640 bf16.
static constexpr int DEFAULT_STRIDE_KV_S_KV = 2 * (D_QK + 128);
static constexpr int NUM_ROWS_PER_THREAD = B_TOPK / 4;  // 16
using SMP = Kernel::SharedMemoryPlan;
using tmem_cols = Kernel::tmem_cols;
using TiledMMA_P = Kernel::TiledMMA_P;
using TiledMMA_O = Kernel::TiledMMA_O;

enum Mode { SOLO = 0, XWARP = 1, ENV_RING = 2, ENV_TC = 3 };
enum IndexMode { LEGACY_ROTATE = 0, UNIFORM_SEGMENTS = 1, UNIFORM_RANDOM = 2 };

static uint32_t mix_u32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

static int uniform_segment_row_index(int rank, int it, int s_kv,
                                     int cluster_rank, int n_clusters) {
    int lo = (rank * s_kv) / B_TOPK;
    int hi = ((rank + 1) * s_kv) / B_TOPK;
    int len = hi > lo ? hi - lo : 1;
    int logical_it = it * n_clusters + cluster_rank;
    return lo + ((logical_it * 17) % len);
}

static int uniform_random_row_index(int rank, int it, int s_kv,
                                    int cluster_rank, int n_clusters) {
    uint32_t logical_it = (uint32_t)(it * n_clusters + cluster_rank);
    uint32_t x = logical_it * 0x9e3779b9u ^ (uint32_t)rank * 0x85ebca6bu ^ 0x6d2b79f5u;
    return (int)(mix_u32(x) % (uint32_t)s_kv);
}

__global__ void __launch_bounds__(Kernel::NUM_THREADS, 1, 2)
kv_gather_stage_kernel(unsigned long long* out, const __grid_constant__ CUtensorMap tmap,
                       const int* all_indices, int n_iters, int mode,
                       int index_stride_s_q, int n_index_blocks, int n_query_iters) {
#ifdef KERUTILS_ENABLE_SM100A
    extern __shared__ char wksp[];
    SMP& smem = *reinterpret_cast<SMP*>(wksp);
    const int warp_idx = cutlass::canonical_warp_idx_sync();
    const int cta_idx  = block_id_in_cluster().x;
    const int cluster_rank = (int)(blockIdx.x / 2);
    const int* cluster_indices = all_indices + ((int64_t)cluster_rank * n_query_iters * index_stride_s_q);

    const bool env_mode = (mode == ENV_RING || mode == ENV_TC);
    const bool env_tc_mode = (mode == ENV_TC);

    if (warp_idx == 1 && elect_one_sync()) {
        if (env_mode) {
            if (env_tc_mode) {
                smem.bar_QK_done.init(1);
                smem.bar_SV_done.init(1);
            }
            CUTE_UNROLL
            for (int i = 0; i < Kernel::NUM_K_BUFS; ++i) {
                smem.bar_KV_full[i].init(1);
                smem.bar_KV_empty[i].init(1);
            }
        } else {
            smem.bar_KV_full[0].init(1); // prefill init(1); completed by the gather4 tx bytes
        }
        fence_barrier_init();
    } else if (env_tc_mode && warp_idx == 2) {
        cute::TMEM::Allocator2Sm().allocate(512, smem.tmem_start_addr.data());
        cute::TMEM::Allocator2Sm().release_allocation_lock();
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

    if (env_mode) {
        if (gather_thread) {
            for (int it = 0; it < n_iters; it++) {
                const int k_buf_idx = it % Kernel::NUM_K_BUFS;
                const int k_bar_phase = (it / Kernel::NUM_K_BUFS) & 1;
                const int query_iter = it / n_index_blocks;
                const int block_iter = it - query_iter * n_index_blocks;
                const int* gIndices = cluster_indices + (int64_t)query_iter * index_stride_s_q
                                     + block_iter * B_TOPK;
                int cur_indices[NUM_ROWS_PER_THREAD];
                CUTE_UNROLL
                for (int local_row = 0; local_row < NUM_ROWS_PER_THREAD/8; local_row += 1) {
                    int row = local_row*(4*8) + (warp_idx-4)*8;
                    KU_LDG_256(
                        gIndices + row,
                        cur_indices + local_row*8,
                        ".nc",
                        "no_allocate",
                        "evict_first",
                        "256B"
                    );
                }
                smem.bar_KV_empty[k_buf_idx].wait(k_bar_phase ^ 1);
                CUTE_UNROLL
                for (int local_row = 0; local_row < NUM_ROWS_PER_THREAD/4; local_row += 1) {
                    int row = (warp_idx-4)*8 + (local_row/2)*(4*8) + (local_row%2)*4;
                    int4 indices = *(int4*)(cur_indices + local_row*4);
                    CUTE_UNROLL
                    for (int local_col = 0; local_col < (D_K/64)/2; ++local_col) {
                        ku::tma_gather4_cta_group_2<true>(
                            &tmap,
                            smem.bar_KV_full[k_buf_idx],
                            smem.K[k_buf_idx].data() + row*64 + local_col*64*B_TOPK,
                            local_col*64 + cta_idx*(D_K/2),
                            indices,
                            cache_hint);
                    }
                }
            }
        } else if (w8_timer) {
            TiledMMA tiled_mma_P = TiledMMA_P{};
            Tensor tP = partition_fragment_C(tiled_mma_P, Shape<Int<H_Q/2>, Int<B_TOPK*2>>{});
            Tensor tQ = tiled_mma_P.get_slice(_0{}).make_fragment_A(
                partition_shape_A(tiled_mma_P, Shape<Int<H_Q/2>, Int<D_Q/2>>{}));
            TiledMMA tiled_mma_O = TiledMMA_O{};
            Tensor tO = partition_fragment_C(tiled_mma_O, Shape<Int<H_Q/2>, Int<D_V>>{});
            Tensor sS = make_tensor(make_smem_ptr(smem.S.data()),
                ku::make_umma_canonical_k_major_layout<H_Q/2, B_TOPK, 0>());
            if (env_tc_mode) {
                tP.data().get() = tmem_cols::P;
                tQ.data().get() = tmem_cols::Q;
                tO.data().get() = tmem_cols::O;
            }

            for (int it = 0; it <= n_iters; it++) {
                if (it < n_iters) {
                    const int k_buf_idx = it % Kernel::NUM_K_BUFS;
                    const int k_bar_phase = (it / Kernel::NUM_K_BUFS) & 1;
                    smem.bar_KV_full[k_buf_idx].arrive_and_expect_tx(B_TOPK*D_K*sizeof(bf16));
                    unsigned long long t0 = stageharness::clk();
                    smem.bar_KV_full[k_buf_idx].wait(k_bar_phase);
                    if (it >= 4) sum += stageharness::clk() - t0;
                    if (env_tc_mode) {
                        ku::tcgen05_after_thread_sync();
                        Tensor sK = make_tensor(make_smem_ptr(smem.K[k_buf_idx].data()),
                            ku::make_umma_canonical_k_major_layout<B_TOPK, D_K/2, 128>());
                        ku::utcmma_ts(tiled_mma_P, tQ, sK, tP, true);
                        ku::umma_arrive_multicast_2x1SM_noelect(smem.bar_QK_done, 1|2);
                    }
                }
                if (it > 0) {
                    const int v_buf_idx = (it - 1) % Kernel::NUM_K_BUFS;
                    if (env_tc_mode) {
                        ku::tcgen05_after_thread_sync();
                        Tensor sV = make_tensor(make_smem_ptr(smem.K[v_buf_idx].data()),
                            ku::make_umma_canonical_mn_major_layout<D_V/2, B_TOPK, 128>());
                        ku::utcmma_ss(tiled_mma_O, sS, sV, tO, it == 1);
                        ku::umma_arrive_multicast_2x1SM_noelect(smem.bar_SV_done, 1|2);
                    }
                    ku::umma_arrive_multicast_2x1SM_noelect(smem.bar_KV_empty[v_buf_idx], 1|2);
                }
            }
            if (env_tc_mode) ku::tcgen05_before_thread_sync();
            out[cluster_rank] = sum / (unsigned)(n_iters - 4);
        }
        ku::barrier_cluster_arrive_relaxed();
        ku::barrier_cluster_wait_acquire();
        if (env_tc_mode && warp_idx == 0) cute::TMEM::Allocator2Sm().free(0, 512);
        return;
    }

    for (int it = 0; it < n_iters; it++) {
        if (timer) smem.bar_KV_full[0].arrive_and_expect_tx(B_TOPK*D_K*sizeof(bf16));
        ku::barrier_cluster_arrive_relaxed();   // expect_tx visible before any gather completes
        ku::barrier_cluster_wait_acquire();

        unsigned long long t0 = (mode == SOLO && timer) ? stageharness::clk() : 0;
        if (gather_thread) {
            const int query_iter = it / n_index_blocks;
            const int block_iter = it - query_iter * n_index_blocks;
            const int* gIndices = cluster_indices + (int64_t)query_iter * index_stride_s_q
                                 + block_iter * B_TOPK;
            int cur_indices[NUM_ROWS_PER_THREAD];
            CUTE_UNROLL
            for (int local_row = 0; local_row < NUM_ROWS_PER_THREAD/8; local_row += 1) {
                int row = local_row*(4*8) + (warp_idx-4)*8;
                KU_LDG_256(
                    gIndices + row,
                    cur_indices + local_row*8,
                    ".nc",
                    "no_allocate",
                    "evict_first",
                    "256B"
                );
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

    if (timer) out[cluster_rank] = sum / (unsigned)(n_iters - 4);

    ku::barrier_cluster_arrive_relaxed();
    ku::barrier_cluster_wait_acquire();
#else
    if (threadIdx.x == 0 && out) out[0] = 0;
#endif
}

static int parse_n_iters(int argc, char** argv, int def) {
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--iters") || !strcmp(argv[i], "--n-iters")) {
            if (i + 1 < argc) {
                int v = atoi(argv[i + 1]);
                if (v > 0) return v;
            }
        }
        if (!strcmp(argv[i], "--s-kv")) {
            for (++i; i < argc && argv[i][0] != '-'; ++i) {}
            --i;
            continue;
        }
        if (!strcmp(argv[i], "--clusters")) {
            ++i;
            continue;
        }
        if (!strcmp(argv[i], "--flush-mb")) {
            ++i;
            continue;
        }
        if (!strcmp(argv[i], "--topk")) {
            ++i;
            continue;
        }
        if (argv[i][0] == '-') continue;
        int v = atoi(argv[i]);
        if (v > 0) return v;
    }
    return def;
}

static std::vector<int> parse_s_kv_sweep(int argc, char** argv) {
    std::vector<int> vals;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--s-kv")) {
            for (++i; i < argc; ++i) {
                if (argv[i][0] == '-') { --i; break; }
                int v = atoi(argv[i]);
                if (v > 0) vals.push_back(v);
            }
        }
    }
    if (vals.empty()) {
        vals.assign(DEFAULT_S_KV_SWEEP,
                    DEFAULT_S_KV_SWEEP + sizeof(DEFAULT_S_KV_SWEEP) / sizeof(DEFAULT_S_KV_SWEEP[0]));
    }
    std::sort(vals.begin(), vals.end());
    vals.erase(std::unique(vals.begin(), vals.end()), vals.end());
    return vals;
}

static int parse_clusters(int argc, char** argv, int def) {
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--clusters") && i + 1 < argc) {
            int v = atoi(argv[i + 1]);
            if (v > 0) return v;
        }
    }
    return def;
}

static int parse_flush_mb(int argc, char** argv, int def) {
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--flush-mb") && i + 1 < argc) {
            int v = atoi(argv[i + 1]);
            if (v >= 0) return v;
        }
    }
    return def;
}

static int parse_topk(int argc, char** argv, int def) {
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--topk") && i + 1 < argc) {
            int v = atoi(argv[i + 1]);
            if (v > 0) return v;
        }
    }
    return def;
}

static const char* index_mode_name(int index_mode) {
    if (index_mode == UNIFORM_RANDOM) return "uniform_random";
    if (index_mode == UNIFORM_SEGMENTS) return "uniform_segments";
    return "legacy";
}

struct HostIndexPlan {
    std::vector<int> data;
    int topk;
    int n_index_blocks;
    int n_query_iters;
    int stride_s_q;
};

static HostIndexPlan make_host_indices(int s_kv, int topk, int n_iters,
                                       int n_clusters, int index_mode) {
    int n_index_blocks = std::max(1, (topk + B_TOPK - 1) / B_TOPK);
    int n_query_iters = (n_iters + n_index_blocks - 1) / n_index_blocks;
    // Source testcase applies non_contiguousify to [s_q, h_kv=1, topk], producing
    // [s_q+1, h_kv+1, topk+128], so stride_indices_s_q = 2 * (topk + 128).
    int stride_s_q = 2 * (topk + 128);
    std::vector<int> out((size_t)n_clusters * n_query_iters * stride_s_q, -1);
    for (int c = 0; c < n_clusters; ++c) {
        for (int q = 0; q < n_query_iters; ++q) {
            int* row = out.data() + ((size_t)c * n_query_iters + q) * stride_s_q;
            for (int rank = 0; rank < topk; ++rank) {
                int idx;
                if (index_mode == UNIFORM_RANDOM) {
                    idx = uniform_random_row_index(rank, q, s_kv, c, n_clusters);
                    // Source testcase samples without replacement. Keep the same
                    // per-block uniqueness property without doing an O(s_kv) host topk.
                    bool dup = true;
                    while (dup) {
                        dup = false;
                        for (int j = 0; j < rank; ++j) {
                            if (row[j] == idx) {
                                idx = (idx + 1) % s_kv;
                                dup = true;
                                break;
                            }
                        }
                    }
                } else if (index_mode == UNIFORM_SEGMENTS) {
                    idx = uniform_segment_row_index(rank % B_TOPK, q, s_kv, c, n_clusters);
                } else {
                    int base = ((q * n_clusters + c) * topk + rank) * 131;
                    idx = ((base & 0x7fffffff) % s_kv);
                }
                row[rank] = idx;
            }
        }
    }
    return {std::move(out), topk, n_index_blocks, n_query_iters, stride_s_q};
}

int main(int argc, char** argv) {
    using namespace stageharness;
    int n_iters = parse_n_iters(argc, argv, 2000);
    bool js = has_flag(argc, argv, "--json");
    int index_mode = UNIFORM_RANDOM;
    if (has_flag(argc, argv, "--legacy-indices")) index_mode = LEGACY_ROTATE;
    if (has_flag(argc, argv, "--uniform-segments")) index_mode = UNIFORM_SEGMENTS;
    int n_clusters = parse_clusters(argc, argv, 1);
    int flush_mb = parse_flush_mb(argc, argv, 256);
    int topk = parse_topk(argc, argv, DEFAULT_TOPK);
    int stride_kv_s_kv = has_flag(argc, argv, "--compact-kv") ? D_QK : DEFAULT_STRIDE_KV_S_KV;
    std::vector<int> s_kv_sweep = parse_s_kv_sweep(argc, argv);
    size_t total_s_kv = 0;
    for (int s_kv : s_kv_sweep) total_s_kv += (size_t)s_kv;
    size_t smem = sizeof(SMP);
    if (!js) {
        printf("# KV-gather stage ukernel | device=%s | smem=%zu B | clusters=%d x 2 CTA\n",
               device_name(), smem, n_clusters);
        printf("# B_TOPK=%d D_K=%d topk=%d stride_kv_s_kv=%d index_mode=%s index_source=host ; 64x2 ku::tma_gather4_cta_group_2 -> smem.K ; expect_tx=%d B\n",
               B_TOPK, D_K, topk, stride_kv_s_kv, index_mode_name(index_mode),
               (int)(B_TOPK*D_K*sizeof(bf16)));
    }

    size_t kvn = total_s_kv * (size_t)stride_kv_s_kv;
    bf16* dkv; SH_CUDA_CHECK(cudaMalloc(&dkv, kvn * sizeof(bf16)));
    char* dflush = nullptr;
    size_t flush_bytes = (size_t)flush_mb << 20;
    if (flush_bytes) SH_CUDA_CHECK(cudaMalloc(&dflush, flush_bytes));
    double ghz = calibrate_ghz();
    unsigned long long* d; SH_CUDA_CHECK(cudaMalloc(&d, (size_t)n_clusters * sizeof(unsigned long long)));
    auto make_tmap = [&](int s_kv, size_t base_row) {
        return ku::make_tensor_map(
            {(uint64_t)D_QK, (uint64_t)s_kv},
            {(uint64_t)stride_kv_s_kv * sizeof(bf16)},
            {64, 1},
            dkv + base_row * (size_t)stride_kv_s_kv,
            CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
            CU_TENSOR_MAP_SWIZZLE_128B,
            CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
    };
    auto run = [&](Mode mode, int s_kv, size_t base_row, const int* dindices,
                   const HostIndexPlan& index_plan) {
        std::vector<unsigned long long> h(n_clusters, 0);
        cudaMemcpy(d, h.data(), h.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice);
        if (dflush) {
            SH_CUDA_CHECK(cudaMemset(dflush, (mode == SOLO) ? 0x5a : 0xa5, flush_bytes));
            SH_CUDA_CHECK(cudaDeviceSynchronize());
        }
        CUtensorMap tmap = make_tmap(s_kv, base_row);
        launch_cluster(kv_gather_stage_kernel, n_clusters, Kernel::NUM_THREADS, smem,
                       d, tmap, dindices, n_iters, (int)mode,
                       index_plan.stride_s_q, index_plan.n_index_blocks,
                       index_plan.n_query_iters);
        cudaMemcpy(h.data(), d, h.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost);
        std::sort(h.begin(), h.end());
        return h[h.size() / 2];
    };

    struct Row {
        int s_kv;
        unsigned long long gather;
        unsigned long long wait;
        unsigned long long env_wait;
        unsigned long long env_tc_wait;
    };
    std::vector<Row> rows;
    rows.reserve(s_kv_sweep.size());
    size_t base_row = 0;
    HostIndexPlan def_index_plan;
    bool have_def_index_plan = false;
    for (int s_kv : s_kv_sweep) {
        HostIndexPlan index_plan = make_host_indices(s_kv, topk, n_iters, n_clusters, index_mode);
        int* dindices = nullptr;
        SH_CUDA_CHECK(cudaMalloc(&dindices, index_plan.data.size() * sizeof(int)));
        SH_CUDA_CHECK(cudaMemcpy(dindices, index_plan.data.data(), index_plan.data.size() * sizeof(int),
                                 cudaMemcpyHostToDevice));
        rows.push_back({s_kv,
                        run(SOLO, s_kv, base_row, dindices, index_plan),
                        run(XWARP, s_kv, base_row, dindices, index_plan),
                        run(ENV_RING, s_kv, base_row, dindices, index_plan),
                        run(ENV_TC, s_kv, base_row, dindices, index_plan)});
        if (s_kv == DEFAULT_S_KV || !have_def_index_plan) {
            def_index_plan.topk = index_plan.topk;
            def_index_plan.n_index_blocks = index_plan.n_index_blocks;
            def_index_plan.n_query_iters = index_plan.n_query_iters;
            def_index_plan.stride_s_q = index_plan.stride_s_q;
            have_def_index_plan = true;
        }
        SH_CUDA_CHECK(cudaFree(dindices));
        base_row += (size_t)s_kv;
    }
    const Row* def = &rows.back();
    for (const Row& r : rows) {
        if (r.s_kv == DEFAULT_S_KV) { def = &r; break; }
    }

    if (js) {
        printf("{\"stage\":\"kv_gather\",\"index_source\":\"host\",\"index_mode\":\"%s\",\"clusters\":%d,\"topk\":%d,\"n_index_blocks\":%d,\"stride_indices_s_q\":%d,\"stride_kv_s_kv\":%d,\"gather\":%llu,\"w8_kv_wait\":%llu,\"env_kv_wait\":%llu,\"env_tc_kv_wait\":%llu,\"s_kv_default\":%d,\"s_kv_sweep\":[",
               index_mode_name(index_mode),
               n_clusters, topk, def_index_plan.n_index_blocks, def_index_plan.stride_s_q,
               stride_kv_s_kv, def->gather, def->wait, def->env_wait, def->env_tc_wait, def->s_kv);
        for (size_t i = 0; i < rows.size(); ++i) {
            printf("%s%d", i ? "," : "", rows[i].s_kv);
        }
        printf("],\"by_s_kv\":[");
        for (size_t i = 0; i < rows.size(); ++i) {
            const Row& r = rows[i];
            printf("%s{\"s_kv\":%d,\"gather\":%llu,\"w8_kv_wait\":%llu,\"env_kv_wait\":%llu,\"env_tc_kv_wait\":%llu}",
                   i ? "," : "", r.s_kv, r.gather, r.wait, r.env_wait, r.env_tc_wait);
        }
        printf("]}\n");
    } else {
        printf("s_kv      KV-gather cyc   W8-KV-wait cyc   ENV-KV-wait cyc   ENV-TC-KV-wait cyc\n");
        printf("-------------------------------------------------------------------------------\n");
        for (const Row& r : rows) {
            printf("%7d   %13llu   %14llu   %15llu   %18llu\n",
                   r.s_kv, r.gather, r.wait, r.env_wait, r.env_tc_wait);
        }
        printf("# KV-gather: expect_tx + 64x2 gather4 -> bar_KV_full ; %dx%d bf16 by index\n",
               B_TOPK, D_K);
        printf("# W8-KV-wait: W8 waits bar_KV_full after WG1 gather4 issue\n");
        printf("# ENV-KV-wait: W8 waits KV_full in a 4-buffer KV_full/KV_empty producer-consumer ring\n");
        printf("# ENV-TC-KV-wait: same ring, with W8 issuing real QK/PV before releasing KV_empty\n");
    }
    cudaFree(d);
    if (dflush) cudaFree(dflush);
    cudaFree(dkv);
    return 0;
}
