# Repository Guidelines

## Project Shape

This repo contains standalone CUDA microbenchmarks for FlashMLA small-topk prefill
stage isolation. The active work is under:

- `stages/flashmla/prefill/small_topk/`: per-stage ukernels plus `common/stage_harness.cuh`.
- `docs/perf_model/`: measured results and performance-model notes.
- `tools/eval/`: scripts that build/run stage ukernels and feed the stage model.
- `tools/prof_small_topk.py`: clock64 timeline profiler for the instrumented FlashMLA kernel.

The FlashMLA dependency is a submodule at `3rdparty/FlashMLA`.

## Build And Run

Each stage directory has its own `Makefile` and is intended to compile with `nvcc`
only, without torch:

```bash
cd stages/flashmla/prefill/small_topk/qk_mma
make
make run
```

Platform selection is via `ARCH`:

```bash
make ARCH=sm_100a          # B200 default
make ARCH=sm_110a          # Jetson Thor
make ARCH=sm_103a          # other b200-like sm_10x/11x targets
```

`CUDA_HOME` defaults vary by script/Makefile. Use an explicit value when needed:

```bash
make CUDA_HOME=/usr/local/cuda-13.3
```

To collect all stage measurements:

```bash
python tools/eval/measure_stages.py --gpu 2 --arch sm_100a --cuda-home /usr/local/cuda-13.3
```

This writes results under `tools/eval/result/`. The script expects GPU clocks to be
locked unless `--no-verify` is passed.

## Coding Conventions

- Keep stage ukernels faithful to the original FlashMLA helpers and layouts. Prefer
  calling the same `ku::*` helpers, `KernelTemplate` types, barriers, tmem column
  assignments, and shared-memory layouts used by the real kernel.
- Preserve resource fidelity: full `SharedMemoryPlan` dynamic smem, 512 tmem columns,
  512 threads/CTA, and 2-CTA clusters.
- Keep each stage standalone: one `<stage>_stage.cu` plus a local `Makefile`, sharing
  only `../common/stage_harness.cuh` where possible.
- Normal stage output is human-readable; `--json` should emit one machine-readable
  JSON line for automation.
- Avoid adding torch dependencies to stage ukernels. Torch is used by profiler scripts
  that interact with the full FlashMLA Python package, not by the standalone stages.

## Verification Notes

- For a narrow CUDA edit, at least run `make` in the touched stage directory.
- For model/result updates, run the relevant stage with `--json` and, when practical,
  `python tools/eval/measure_stages.py`.
- `tc_step` coupled mode depends on measured QK/PV/softmax values; keep it last in
  aggregate measurement flows.
- The worktree may contain experimental measurement outputs. Do not clean or revert
  unrelated result files unless explicitly asked.
