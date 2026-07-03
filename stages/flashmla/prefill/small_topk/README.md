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
.venv/bin/python tools/eval/measure_stages.py \
  --gpu 0 \
  --arch sm_110a \
  --cuda-home /usr/local/cuda \
  --out tools/eval/result/stages_thor_1197Mhz.json \
  --require-rescale
```

Besides stage timings, this writes `workload_signals.rescale_patterns`: per-inner-block
`DID_RESCALE` bitmaps collected from the instrumented FlashMLA profiler. Only the bitmaps are
used by the model; full-kernel timing fields remain analysis-only. The testcase RNGs are reset to
`--rescale-seed` before each workload so the bitmap is reproducible and independent of sweep order.

## Latest Thor Run (2026-07-02, 1197 MHz)

Artifacts:

- Full-kernel clock64 profile: `docs/perf_model/flashmla_small_topk_clock64_results_thor.json`
- Stage model input: `tools/eval/result/stages_thor_1197Mhz.json`
- Clean full-kernel baseline: `tools/baseline/result/thor_1197Mhz.json`
- Stage-model prediction: `tools/eval/results/thor_small_topk_model.json`

Stage ukernel measurements, `ARCH=sm_110a`, GPU0 locked at 1197 MHz:

| stage | metric | cyc |
|---|---|---:|
| QK-MMA | throughput / `obs_src_env` | 512 / 719 |
| PV-MMA | throughput / `obs_src_env` | 512 / 677 |
| softmax | steady / forced-rescale / `rescale_O` | 1275 / 2006 / 731 |
| softmax | `t_sma` / `t_smtail_base` / `t_smlate_base` | 75 / 967 / 155 |
| softmax | `t_smtail_rsc` / `t_smlate_rsc` | 1020 / 833 |
| KV-gather | default `s_kv=16384`, gather / W8 wait / ENV ring / ENV+TC wait | 2575 / 570 / 1593 / 80 |
| index-mask | index + mask ring | 840 |
| Q-load | TMA load / UTCCP | 1137 / 1207 |
| epilogue | compute / TMA store | 1346 / 2116 |
| W8 barrier | overhead, base / contended | 274 / 293 |
| W8 tc-issue | solo / env / env-cont | 1032 / 1070 / 1409 |

KV-gather now uses host-generated source-like `uniform_random` indices loaded with
the same `KU_LDG_256` path as `phase1.cuh`, 10 concurrent 2-CTA clusters on Thor,
`topk=1024` (`n_index_blocks=16`), `stride_indices_s_q=2304`, per-`s_kv`
independent KV regions with cache flush, and `stride_kv_s_kv=1280` to match
`tests/kernelkit/non_contiguousify` for `kv.shape=[s_kv, h_kv=1, d=512]`.
`env_kv_wait` adds a source-like 4-buffer `KV_full/KV_empty` ring where WG1
prefetches and W8 waits on `KV_full(k)` then releases `KV_empty(k-1)`.
`env_tc_kv_wait` is a diagnostic variant where W8 also issues real QK/PV MMAs
before releasing `KV_empty`; it is not used as the model memory step because the
extra TC issue time often gives WG1 enough slack to hide KV wait.

| `s_kv` | gather cyc | W8-visible wait cyc | ENV ring wait cyc | ENV+TC wait cyc |
|---:|---:|---:|---:|---:|
| 1024 | 2155 | 201 | 1611 | 70 |
| 4096 | 2144 | 199 | 1614 | 72 |
| 8192 | 2182 | 209 | 1610 | 72 |
| 16384 | 2575 | 570 | 1593 | 80 |
| 32768 | 3140 | 1070 | 2007 | 293 |
| 65536 | 3790 | 1599 | 3072 | 1394 |
| 131072 | 4265 | 1899 | 3849 | 2131 |

This stage refresh was collected with `--no-collect-rescale`, so the current
`tools/eval/result/stages_thor_1197Mhz.json` has no `rescale_patterns` rows and the
model uses the no-rescale fallback for this sweep.

Full-kernel baseline and prediction commands:

```
.venv/bin/python tools/baseline/bench_baseline.py \
  --gpu 0 \
  --target-mhz 1197 \
  --out tools/baseline/result/thor_1197Mhz.json

python tools/eval/small_topk_stage_model.py \
  --input docs/perf_model/flashmla_small_topk_clock64_results_thor.json \
  --stages tools/eval/result/stages_thor_1197Mhz.json \
  --platform thor \
  --output-csv tools/eval/results/thor_small_topk_model.csv \
  --output-json tools/eval/results/thor_small_topk_model.json \
  --format table
```

Current model error on this Thor run:

| comparison | MAPE | median APE |
|---|---:|---:|
| predicted `II` vs `prof_small_topk.py` observed `II` | 30.60% | 29.74% |
| predicted `kernel_us` vs clean baseline `lat_us` | 7.72% | 7.20% |

The Thor stage-driven trace now selects `kv_gather.by_s_kv` by workload for the
one-tile `II` prediction and `kv_gather.warm_by_s_kv` for the whole-kernel wave
sum. `measure_stages.py` runs `kv_gather` twice by default: cold one-tile
`ceil(topk/64)` for `prof_small_topk.py` alignment, and warm long-stream
`--kv-warm-iters 2000` for baseline latency. On the current Thor run, cold
`env_kv_wait` at `s_kv=16384` is 4491 cyc, while warm `env_kv_wait` is 1586 cyc.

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
