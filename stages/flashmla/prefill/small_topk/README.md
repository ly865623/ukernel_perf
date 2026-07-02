# FlashMLA `fwd_for_small_topk` prefill — stage-isolation ukernels

Standalone micro-kernels that isolate **one pipeline stage** of the small_topk prefill
kernel ([`phase1.cuh`](../../../../3rdparty/FlashMLA/csrc/sm100/prefill/sparse/fwd_for_small_topk/head128/phase1.cuh))
and measure that stage's cost in clock64 cycles — independent of torch, the host launcher,
and the rest of the kernel.

Design spec: [`docs/superpowers/specs/2026-06-29-flashmla-small-topk-stage-ukernels-design.md`](../../../../docs/superpowers/specs/2026-06-29-flashmla-small-topk-stage-ukernels-design.md).

## Principles

- **Faithful op**: each ukernel calls the *same* helper as the original (e.g. QK = `ku::utcmma_ts(tiled_mma_P, tQ, sK, tP, true)`), using the real `KernelTemplate` types.
- **Resource fidelity**: allocates the full `SharedMemoryPlan` smem (`224560 B`), the full 512-col 2-SM tmem (layout O@0 / Q@256 / P@384), and a 2-CTA cluster — so occupancy/smem/register pressure match the original.
- **Data-independent**: MMA timing doesn't depend on operand values, so operands are left uninitialized (only the footprint + the op must be faithful).
- **Standalone**: `nvcc` + FlashMLA headers only (no torch). `config.h`/`kerutils`/`cutlass` device code is torch-free.

## Layout

```
common/stage_harness.cuh   # 2-CTA cluster launch, SM-clock spin calibration, clock64 helper
qload_utccp/               # S0 Q-load (TMA) + UTCCP (smem->tmem)   -- DONE
kv_gather/                 # S1 KV gather (tma_gather4_cta_group_2)  -- DONE
index_mask/                # W9 index load -> valid-mask producer    -- DONE
qk_mma/                    # S2 QK-MMA stage (P = Q·Kᵀ)              -- DONE
softmax/                   # S3 softmax (retrieve+reduce+exp+rescale)-- DONE
pv_mma/                    # S4 PV-MMA stage (O += S·V)              -- DONE
epilogue/                  # S5 epilogue (tmem_ld O + bf16 + TMA store) -- DONE
tc_barrier/                # W8 ready/arrive barrier primitive costs -- DONE
tc_fence/                  # tcgen05/fence primitive diagnostics     -- DONE
tc_issue/                  # W8 issue_P/issue_O + lightweight WG3 feedback primitive -- DONE
tc_step/                   # diagnostic-only integration probe       -- DONE
#   each dir: <stage>_stage.cu + Makefile (all reuse common/stage_harness.cuh)
```

The six main pipeline stages plus W9/index and W8 integration probes are isolated.
Build/run any with `make run` in its dir (`make ARCH=sm_110a run` for Thor).
Every stage compiles for sm_100a / sm_110a / sm_103a.

## Build & run (platform via `ARCH`)

| Platform | `__CUDA_ARCH__` | command |
|---|---|---|
| **B200** (default) | 1000 | `make && make run` |
| **Jetson Thor** | 1100 | `make ARCH=sm_110a run` |
| other b200-like sm_10x/11x | [1000,1200) | `make ARCH=sm_103a` … |

`CUDA_HOME` defaults to `/usr/local/cuda` (override if needed: `make CUDA_HOME=/usr/local/cuda-13.3`).
The device-side guard `KERUTILS_ENABLE_SM100A` and the tcgen05 `cta_group::2` paths resolve
automatically from `__CUDA_ARCH__` — no per-platform `#ifdef`. Consumer sm_120 is excluded by design.

To collect the model input JSON, use the repo Python environment so the FlashMLA Python extension
matches its CPython ABI:

```
.venv/bin/python tools/eval/measure_stages.py --gpu 2 --arch sm_100a --cuda-home /usr/local/cuda-13.3
```

Besides stage timings, this writes `workload_signals.rescale_patterns`: per-inner-block
`DID_RESCALE` bitmaps collected from the instrumented FlashMLA profiler. Only the bitmaps are
used by the model; full-kernel timing fields remain analysis-only. The testcase RNGs are reset to
`--rescale-seed` before each workload so the bitmap is reproducible and independent of sweep order.

```
$ make run      # B200
# QK-MMA stage ukernel | device=NVIDIA B200 | smem=224560 B (sizeof SharedMemoryPlan) | tmem=512 cols | cluster=2 CTA
latency    : min= 784 cyc  avg= 784 cyc  ...  [issue->complete on W8]
throughput :  512 cyc/mma  ...             [back-to-back, 3 accums]
```

## Measurements (QK-MMA, B200)

Two *different, both-real* quantities (`make run` prints all three modes):

| mode | cyc | meaning |
|---|---|---|
| **throughput** | **512** | TC resource cost — how fast QK results are produced back-to-back (3 rotating accumulators). Matches theory ~542. |
| **observed-latency** (isolated) | **~740** | producer (W8) issues + multicast-commits; a separate consumer warp (WG3 softmax stand-in) does the real suspending `wait()` on `bar_QK_done`, with the single-buffer P recurrence. Issue->observed. |
| **observed-latency (+env)** | **~685** | full source WG3 path: warps 12..15 in both CTAs wait `QK_done`, retrieve P from tmem, and arrive `P_empty`; exported as `obs_wg3_env` and `obs_env`. |

**Why two numbers, both real:** *throughput* (512) is the resource occupancy; *observed-latency* (740 isolated, ~685
with the full WG3 handoff) is what the consumer (softmax) waits on and what gates the pipeline recurrence. The faithful
cross-warp `wait()` path reproduces the kernel's QK completion path. The stage model uses `obs_wg3_env` when present;
older JSON without that field falls back to `obs_env`, then isolated/historical fields.

PV-MMA uses the same split: `obs_wg3_env` is the full WG3 observation of `SV_done` plus
the 256-arrival `S_O_full` handoff. It does not include the following SMlate/store-S/rescale
body, which is measured by `softmax`.

> Methodology note: an earlier self-poll probe (producer busy-polling its *own* MMA) is **not** how the kernel
> observes completion and gave artifactual numbers (it dropped under contention). The faithful measurement uses a
> separate consumer warp doing the real suspending `wait()` on the multicast barrier — matching how softmax sees QK.
> Use **throughput** for resource cost and **observed-latency(+env)** for the recurrence-relevant latency.

## Measurements (PV-MMA, B200) — and QK vs PV

PV (`O += S·V`, SS MMA, accumulator O@tmem; consumer waits `bar_SV_done`, arrives `bar_S_O_full` = env3):

| metric | QK | PV |
|---|---|---|
| throughput | 512 | **512** |
| observed-latency (isolated) | ~740 | **~748** |
| observed-latency (+env) | ~685 | **~675** |
| observed-latency (+source env) | ~700 | **~680** |

**QK ≈ PV in isolation** (equal FLOP 4.19M each → equal throughput 512; equal observed-latency ~745). So the two
MMAs cost the same on the TC. The `obs_wg3_env` measurements isolate the WG3 observation handoff; `obs_src_env`
adds finite WG1/W9 source-role background for resource fidelity. Downstream recurrence is modeled by `softmax`,
`tc_issue`, and the max-plus trace.

## Measurements — non-MMA stages (B200, cycles)

Per-tile/per-op isolated costs. Compute stages (softmax) are data-light; TMA stages measure the
issue→barrier-complete latency with realistic, rotating global buffers (so loads aren't purely L2-hot).

| stage | op | cyc | notes |
|---|---|---|---|
| **S3 softmax** | retrieve + reduce + exp (steady, no rescale) | **~1024** /tile | WG3 `retrieve_mask_and_reduce_p`+`get_s_from_p`; the common path |
|  | + `rescale_O` (forced every tile) | ~1730 /tile | so `rescale_O` ≈ **~700** cyc (8× tmem ld+mul+st round-trips) |
| **S0 Q-load** | `SM100_TMA_2SM_LOAD_5D` (128×512 bf16) | **~1020–1280** | issue→`bar_sQ_full`; per outer loop, not per tile; memory-latency jitter |
| **S0 UTCCP** | 16× `SM100_UTCCP_128dp256bit_2cta` + commit | **~1212** | smem.Q→tmem (dual-gemm grouped) |
| **S1 KV-gather** | 64×2 `tma_gather4_cta_group_2` (64×512 bf16) | **~1420** /tile | by-index gather, expect_tx 64 KB; most DRAM-bound |
|  | W8 cross-WG wait on `bar_KV_full` after WG1 issue | **~150** | `w8_kv_wait`; captures W8-visible TMA tail/wakeup for `ISSUE_P` |
| **W9 index-mask** | `load_indices_and_generate_mask` + mask ring arrive | **~570** /block | producer-side service for `bar_valid_coord_scales_full` |
| **S5 epi-compute** | tmem_ld O + scale + bf16 + st_shared | **~1289** | WG0, 128 thr |
| **S5 TMA-store** | `SM90_TMA_STORE_5D` issue→wait | **~2116** | normally overlapped (fire-and-forget in the kernel) |
| **W8 tc-issue** | local `issue_P; issue_O` cadence | **~1032** /block | `SOLO`; W8 local issue floor and QK/PV issue-window baseline |
|  | local `issue_P; issue_O` + smem background contention | **~1032** /block | diagnostic; smem-only pressure |
|  | `issue_P; issue_O` + lightweight WG3 feedback | **~1030** /block | `P_empty/S_O_full` feedback only; no KV gather/W9 |
|  | `issue_P; issue_O` + WG3 feedback + finite source-role pressure | **~1490** /block | preferred model input for W8/WG3 issue/commit fixed bubble |
| **W8 tc-step** | coupled + contended `issue_P; issue_O` cadence | **~1825** /block | diagnostic-only integration probe |

`tc_step` is intentionally diagnostic-only. The model must not consume it as a
prediction input; use `tc_issue` plus `tc_barrier` primitives instead.

> Isolation note: cross-stage barriers (`bar_QK_done`, `bar_SV_done`, `bar_li_full`, `bar_tQ_empty`, …) are the
> *other* stages' latencies — they're dropped from each stage's own measurement. Barriers a stage still **arrives**
> with no in-kernel consumer (`bar_P_empty`, `bar_S_O_full`) keep the real `init(256)` count so each tile completes
> exactly one phase and the 20-bit mbarrier count never under/overflows (a wrong count traps the kernel).

## Adding a stage

Copy `qk_mma/` → `<stage>/`, keep the harness setup (barrier init + 512-col tmem alloc + 2-CTA cluster),
and replace the timed body with that stage's faithful op:
- `pv_mma`: `ku::utcmma_ss(tiled_mma_O, sS, sV, tO, ...)`, accumulate into O.
- `softmax`: `retrieve_mask_and_reduce_p` + `get_s_from_p` + `rescale_O` on WG3.
- `kv_gather`: `ku::tma_gather4_cta_group_2` into `smem.K`.
- `qload_utccp`: TMA Q + `SM100_UTCCP_128dp256bit_2cta`.
- `epilogue`: `tmem_ld` + bf16 + `SM90_TMA_STORE_5D`.
