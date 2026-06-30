# Baseline — full-kernel performance at a fixed 1200 MHz clock

Measures the **end-to-end wall-clock latency of the whole `flash_mla_sparse_fwd` kernel**
(`fwd_for_small_topk` prefill) per workload, with the GPU SM clock **pinned to 1200 MHz** so
results are reproducible and comparable across runs / code changes.

This is distinct from [`tools/prof_small_topk.py`](../prof_small_topk.py), which reads internal
`clock64` stamps to dissect the pipeline. Here we just time the real production kernel.

**Default GPU = 2**, which is kept pinned to 1200 MHz for baselines (override with `--gpu`).

## 3-step workflow

```bash
# 1) Pin the SM clock to 1200 MHz (interactive sudo, once). 1200 is a supported clock on B200.
#    GPU2 is the standing baseline GPU:
sudo nvidia-smi -lgc 1200,1200 -i 2

# 2) Build flash_mla CLEAN -- NO prof flags, the real production kernel (sm100 only to speed it up):
cd 3rdparty/FlashMLA && git submodule update --init csrc/cutlass
FLASH_MLA_DISABLE_SM90=1 NVCC_THREADS=8 ../../.venv/bin/python setup.py build_ext --inplace
cd ../..

# 3) Run the sweep (21 workloads by default, GPU2):
.venv/bin/python tools/baseline/bench_baseline.py

# 4) Unlock if/when you need GPU2 back at boost:
sudo nvidia-smi -rgc -i 2
```

The tool **verifies `clocks.gr ≈ 1200 MHz` before and after** the sweep and aborts if not locked.
Use `--no-verify` to run unlocked for a smoke test (results are then *not* a 1200 MHz baseline).

## Options

| flag | default | meaning |
|---|---|---|
| `--s_q` | `1024 2048 4096` | query lengths |
| `--s_kv` | `1024 … 131072` | KV-pool sizes (7 values) |
| `--topk` | `1024` | gathered KV per query |
| `--gpu` | `2` | GPU index (clock checked on this one; GPU2 is the pinned baseline GPU) |
| `--warmup` / `--iters` | `25` / `100` | warmup + timed iterations (median + min reported) |
| `--no-verify` | off | skip the clock check (smoke test) |
| `--out` | `result/<device>_<clock>Mhz.json` | results json (auto-named, e.g. `b200_1200Mhz.json`) |

## Metrics (per workload)

- **`lat_us`** — full-kernel latency, median over `iters` (CUDA events); **`min_us`** the fastest.
- **`cyc@1200`** — `lat_us × 1200` (cycles; frequency-independent — this is why we pin the clock).
- **`TFLOPS`** — `FLOP / latency`, `FLOP = s_q · h_q · topk · (d_qk + d_v) · 2`.
- **`eff_TB/s`** — algorithmic `(Q + gathered-KV + O)` bytes / latency; an **upper bound** (ignores
  L2 reuse of repeated KV indices, so it is *not* measured HBM bandwidth — cf. §8 NCU DRAM ~10.8%).

Output: `tools/baseline/result/<device>_<clock>Mhz.json` + a companion `.md` table (auto-named from the
device + locked clock, e.g. `result/b200_1200Mhz.{json,md}`), plus the stdout table.

> Why pin the clock: the kernel is TC/latency-bound (see
> [`docs/perf_model/flashmla_small_topk_clock64_results.md`](../../docs/perf_model/flashmla_small_topk_clock64_results.md)),
> so its latency scales with the SM clock. Boost makes wall-clock numbers drift run-to-run; pinning
> to 1200 MHz makes `lat_us` and `cyc@1200` stable and directly comparable.
