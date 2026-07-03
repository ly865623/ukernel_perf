# FlashMLA Small-TopK Stage Model Workflow

This directory contains the scripts that turn isolated stage ukernel measurements
into `fwd_for_small_topk` performance-model predictions.

The important separation is:

- Prediction inputs come from `tools/eval/measure_stages.py` and the stage
  ukernels under `stages/flashmla/prefill/small_topk/`.
- `docs/perf_model/flashmla_small_topk_clock64_results*.json` is only an
  evaluation workload / observed-II source. Its profiler timing fields such as
  `obs_QK`, `obs_PV`, `T_SMlate`, `T_KVwait`, `rescale_frac`, and `did_rescale`
  must not be used as prediction inputs.
- `tc_step` is diagnostic-only. The model consumes `tc_issue`, `tc_barrier`,
  `qk_mma`, `pv_mma`, `softmax`, `kv_gather`, `index_mask`, `qload_utccp`, and
  `epilogue`.

## 1. Prepare The Environment

Run from the repo root:

```bash
cd /home/liuy/code/ukernel_perf
git submodule update --init --recursive
```

Use the repo Python environment when collecting rescale bitmaps, because the
FlashMLA extension in this workspace is built for CPython 3.12:

```bash
.venv/bin/python --version
```

If you run `measure_stages.py` with system `python` and see
`No module named flash_mla.cuda`, use `.venv/bin/python`.

Lock GPU clocks before collecting stable numbers. The scripts verify this by
default:

```bash
python tools/gpu_clock.py
```

If the GPU is intentionally not locked for a quick smoke test, pass `--no-verify`
and do not treat the output as calibrated data.

The timing GPU must also be idle. `measure_stages.py` rejects a locked but busy
GPU by default, because unrelated compute processes can inflate stage timings
while still passing the clock-lock check. Use `--allow-busy` only for throwaway
diagnostics.

## 2. Collect Stage Prediction Inputs

B200 example, GPU 2, CUDA 13.3:

```bash
.venv/bin/python tools/eval/measure_stages.py \
  --gpu 2 \
  --arch sm_100a \
  --cuda-home /usr/local/cuda-13.3 \
  --out tools/eval/result/stages_b200_1200Mhz.json \
  --require-rescale
```

Thor example:

```bash
.venv/bin/python tools/eval/measure_stages.py \
  --gpu 0 \
  --arch sm_110a \
  --cuda-home /usr/local/cuda-13.3 \
  --out tools/eval/result/stages_thor_1197Mhz.json \
  --require-rescale
```

What this does:

- Builds each prediction stage unless `--no-build` is passed.
- Runs each stage with `--json`.
- Writes measured cycle counts under `stages`.
- Collects per-block `DID_RESCALE` bitmaps under
  `workload_signals.rescale_patterns`.
- Resets Python, NumPy, torch CPU, and torch CUDA RNGs to `--rescale-seed`
  before every rescale testcase, so the bitmap is independent of sweep order.

Useful variants:

```bash
# Fast rerun with existing binaries.
.venv/bin/python tools/eval/measure_stages.py \
  --gpu 2 --arch sm_100a --cuda-home /usr/local/cuda-13.3 \
  --no-build \
  --out /tmp/stages_b200_quick.json

# Skip rescale bitmap collection if FlashMLA was not built with the profiler.
python tools/eval/measure_stages.py \
  --gpu 2 --arch sm_100a --cuda-home /usr/local/cuda-13.3 \
  --no-collect-rescale \
  --out /tmp/stages_no_rescale_signal.json

# Include tc_step for diagnostics only. The model still ignores it.
.venv/bin/python tools/eval/measure_stages.py \
  --gpu 2 --arch sm_100a --cuda-home /usr/local/cuda-13.3 \
  --include-diagnostics \
  --out /tmp/stages_with_diagnostics.json
```

## 3. Sanity Check The Stage JSON

Quick structural check:

```bash
python - <<'PY'
import json
p = "tools/eval/result/stages_b200_1200Mhz.json"
d = json.load(open(p))
print(d["unit"])
print(sorted(d["stages"]))
print(d["stages"]["tc_issue"])
rp = d.get("workload_signals", {}).get("rescale_patterns", {})
print("rescale available:", rp.get("available"))
print("rescale rows:", len(rp.get("rows", [])))
print("rng seed:", rp.get("rng_seed"))
PY
```

Expected prediction stages:

```text
epilogue index_mask kv_gather pv_mma qk_mma qload_utccp softmax tc_barrier tc_fence tc_issue
```

Important fields to look for:

- `tc_issue.tc_issue_step_env_cont`
- `tc_issue.qk_issue_window_env_cont`
- `tc_issue.pv_issue_window_env_cont`
- `tc_issue.qk_done_latency_env_cont` and `tc_issue.pv_done_latency_env_cont`
- `kv_gather.gather`, `kv_gather.w8_kv_wait`, `kv_gather.env_kv_wait`,
  `kv_gather.warm_by_s_q`, and legacy `kv_gather.warm_by_s_kv`
- `qk_mma.obs_wg3_env` and `qk_mma.obs_env`
- `pv_mma.obs_wg3_env` and `pv_mma.obs_env`
- `softmax.t_sma`, `softmax.t_smtail_base`, `softmax.t_smlate_base`,
  `softmax.t_smlate_rsc`
- `workload_signals.rescale_patterns.rows[*].did_rescale`

`workload_signals.rescale_patterns` stores only workload/data-dependent rescale
bits. It must not contain full-kernel timing fields such as `obs_QK`,
`T_SMlate`, `T_KVwait`, or `II`.

`measure_stages.py` runs `kv_gather` once for the cold/tile window and then a
warm sweep. The primary run uses `--iters ceil(topk/64)` to match the one-tile
source profiler window. By default, the warm sweep derives one run per `--s-q`
as `iters = ceil(s_q / kv_clusters) * (topk // 64)` and saves it as
`warm_by_s_q`; the model uses the row's actual `s_q` to select the warm KV
gather latency for whole-kernel baseline modeling. Use `--kv-iters N` or
explicit `--kv-warm-iters ...` only for diagnostics.

## 4. Produce Model Predictions

Create the result directory:

```bash
mkdir -p tools/eval/results
```

Evaluate B200 against an observed-II workload profile:

```bash
python tools/eval/small_topk_stage_model.py \
  --input docs/perf_model/flashmla_small_topk_clock64_results.json \
  --stages tools/eval/result/stages_b200_1200Mhz.json \
  --platform b200 \
  --output-csv tools/eval/results/b200_small_topk_model.csv \
  --output-json tools/eval/results/b200_small_topk_model.json \
  --format table
```

Evaluate Thor:

```bash
python tools/eval/small_topk_stage_model.py \
  --input docs/perf_model/flashmla_small_topk_clock64_results_thor.json \
  --stages tools/eval/result/stages_thor_1197Mhz.json \
  --platform thor \
  --output-csv tools/eval/results/thor_small_topk_model.csv \
  --output-json tools/eval/results/thor_small_topk_model.json \
  --format table
```

When `--output-json` or `--output-csv` is used, the script also writes timestamped
snapshots under `<output-dir>/archive/` by default. Use `--no-archive` for throwaway
runs or `--archive-dir <dir>` to choose a different history directory.

The model also tries to attach whole-kernel baseline latency. By default it
auto-discovers `tools/baseline/result/<device>_<clock>Mhz.json` from the stage
measurement JSON, or falls back to the platform default clock. Use `--baseline
<path>` to force a baseline file, or `--no-baseline-auto` to emit prediction-only
rows. When a matching `(s_q, s_kv, topk)` row is found, JSON/CSV results include
`baseline_kernel_us`, `kernel_error_pct`, and `kernel_abs_error_pct`; the JSON
payload also includes `baseline_audit.kernel_us_mape`.

Prediction-only mode, without an observed profile:

```bash
python tools/eval/small_topk_stage_model.py \
  --stages tools/eval/result/stages_b200_1200Mhz.json \
  --platform b200 \
  --s-q 1024 2048 4096 \
  --s-kv 1024 4096 8192 16384 32768 65536 131072 \
  --topk 1024 \
  --output-csv tools/eval/results/b200_small_topk_model_manual.csv \
  --output-json tools/eval/results/b200_small_topk_model_manual.json \
  --format table
```

Scenario override for synthetic rescale stress:

```bash
python tools/eval/small_topk_stage_model.py \
  --input docs/perf_model/flashmla_small_topk_clock64_results.json \
  --stages tools/eval/result/stages_b200_1200Mhz.json \
  --platform b200 \
  --rescale-frac 1.0 \
  --format table
```

`--rescale-frac` is a scenario override. Normal prediction uses
`workload_signals.rescale_patterns` from the stage JSON when present.

## 5. Optional: Regenerate The Evaluation Profile

This is only needed when you want fresh observed `II` values for error
calculation. These results are not prediction inputs.

The FlashMLA package must be built with `FLASHMLA_PROF_SMALL_TOPK=1`:

```bash
.venv/bin/python tools/prof_small_topk.py \
  --gpu 2 \
  --out docs/perf_model/flashmla_small_topk_clock64_results.json
```

The model will use only:

- `s_q`
- `s_kv`
- `topk`
- `agg_cycles.II`

The model audits and ignores profiler-side timing fields in the output JSON.

## 6. Output Interpretation

The model JSON contains:

- `prediction_constraints`: policy audit, including the `tc_step` ban and profile
  input restrictions.
- `profile_input_audit`: which forbidden profiler timing fields were present but
  ignored.
- `stage_workload_signals.rescale_patterns_loaded`: number of rescale bitmaps read
  from `--stages`.
- `platform`: the actual stage-derived timing values used by the model.
- `results`: one row per workload.

Important result columns:

- `ii_pred_cyc`: predicted steady-state initiation interval.
- `ii_observed_cyc`: observed II from `--input`, if provided.
- `ii_error_pct`: prediction error, if observed II is available.
- `trace_ii_cyc`: event-level max-plus trace prediction.
- `screening_ii_cyc`: closed-form screening lower bound.
- `bottleneck`: dominant wait/component from the trace.
- `res_tc_cyc`, `res_mem_cyc`, `res_wg3_cyc`, `res_index_cyc`: resource terms.
- `rec1_p_tmem_cyc`, `rec3_o_rescale_cyc`, `rec4_s_buffer_cyc`,
  `rec2_kv_latency_cyc`: recurrence screening terms.

## 7. Common Failure Modes

`No module named flash_mla.cuda`

Use `.venv/bin/python`. The FlashMLA extension in this workspace is built for
CPython 3.12.

`FlashMLA profiler buffer is all-zero`

The FlashMLA Python package was not built with `FLASHMLA_PROF_SMALL_TOPK=1`.
Either rebuild it for rescale bitmap collection, or rerun stage measurement with
`--no-collect-rescale`.

Clock verification failure

Lock clocks before collecting calibrated data, or pass `--no-verify` for a smoke
test. Do not publish or compare unlocked numbers as calibrated model inputs.

Unexpected use of `tc_step`

`tc_step` may appear under `diagnostics` only when `--include-diagnostics` is
used. It is not consumed by `small_topk_stage_model.py`.
