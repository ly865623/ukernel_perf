#!/usr/bin/env python3
"""
Run the small_topk stage ukernels (stages/flashmla/prefill/small_topk/*) and collect
their measured clock64 durations into one machine-readable json that feeds the analytical
model (tools/eval/small_topk_stage_model.py --stages ...).

Each stage_*.out prints one JSON line with --json; this harness builds+runs them all on
the locked-clock GPU and writes:  tools/eval/result/stages_<device>_<clock>Mhz.json

clock64 stamps are frequency-independent, but we still pin to the locked GPU (UKERNEL_GPU /
gpu_clock) so the run is recorded against the same clock as the baseline + clock64 sweep.
"""
import os
import sys
import json
import shutil
import argparse
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
STAGES = REPO / "stages" / "flashmla" / "prefill" / "small_topk"
FLASHMLA = REPO / "3rdparty" / "FlashMLA"
sys.path.insert(0, str(REPO / "tools"))
import gpu_clock  # noqa: E402

# Prediction stages are composable primitives. tc_step is deliberately excluded:
# it is an integration probe that is too close to the source kernel to be used
# as model input.
PREDICTION_STAGE_DIRS = [
    "qk_mma", "pv_mma", "softmax", "kv_gather", "index_mask", "qload_utccp", "epilogue",
    "tc_barrier", "tc_fence", "tc_issue",
]
DIAGNOSTIC_STAGE_DIRS = ["tc_step"]

DEFAULT_S_Q_SWEEP = [1024, 2048, 4096]
DEFAULT_S_KV_SWEEP = [1024, 4096, 8192, 16384, 32768, 65536, 131072]
DID_RESCALE_SLOT = 6


def default_kv_clusters(arch):
    # Source small_topk uses 2-SM clusters. For the memory/TMA gather stage,
    # multi-cluster contention is part of the real workload behavior.
    if "110" in str(arch):
        return 10   # Thor: 20 SM / 2
    if "100" in str(arch):
        return 74   # B200: 148 SM / 2
    return 1


def default_kv_iters(topk):
    # The source small-topk prefill profiler samples one query tile. For topk=1024
    # that tile has 16 inner K blocks. Using the stage kernel's long default
    # measures a warm steady stream and substantially underestimates the sampled
    # source tile's random-gather wait.
    return max(1, (int(topk) + 63) // 64)


def ceil_div(a, b):
    return (int(a) + int(b) - 1) // int(b)


def default_kv_warm_specs(s_q_values, topk, n_clusters):
    k_blocks = max(1, int(topk) // 64)
    n_clusters = max(1, int(n_clusters))
    return [
        (int(s_q), ceil_div(int(s_q), n_clusters) * k_blocks)
        for s_q in sorted({int(x) for x in s_q_values})
    ]


def kv_warm_specs_from_args(args, _kv_iters, n_clusters):
    if args.kv_warm_iters is None:
        return default_kv_warm_specs(args.s_q, args.topk, n_clusters)
    vals = [int(x) for x in args.kv_warm_iters]
    if not vals or vals == [0]:
        return []
    out = []
    for iters in vals:
        if iters <= 0:
            continue
        s_q = iters
        out.append((s_q, iters))
    return sorted(set(out))


def merge_kv_warm_stage(cold, warm_runs):
    merged = dict(cold)
    if not warm_runs:
        return merged
    warm_by_s_q = []
    for warm in warm_runs:
        rec = {
            "s_q": int(warm["s_q"]),
            "iters": int(warm.get("iters") or warm.get("n_iters")),
        }
        for key in ("gather", "w8_kv_wait", "env_kv_wait", "env_tc_kv_wait"):
            if key in warm:
                rec[key] = warm[key]
        if "by_s_kv" in warm:
            rec["by_s_kv"] = warm["by_s_kv"]
        warm_by_s_q.append(rec)
    merged["warm_by_s_q"] = warm_by_s_q
    merged["warm_iters_by_s_q"] = [
        {"s_q": rec["s_q"], "iters": rec["iters"]}
        for rec in warm_by_s_q
    ]
    # Preserve the legacy single-warm-run fields for older analysis snippets.
    if len(warm_by_s_q) == 1:
        warm = warm_by_s_q[0]
        for key in ("gather", "w8_kv_wait", "env_kv_wait", "env_tc_kv_wait"):
            if key in warm:
                merged[f"warm_{key}"] = warm[key]
        if "by_s_kv" in warm:
            merged["warm_by_s_kv"] = warm["by_s_kv"]
        merged["warm_iters"] = warm["iters"]
    return merged


def sh(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def require_quiet_gpu(gpu, max_util=5):
    util_cmd = [
        "nvidia-smi", "-i", str(gpu),
        "--query-gpu=utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    util = None
    r = sh(util_cmd)
    if r.returncode == 0 and r.stdout.strip():
        try:
            util = int(float(r.stdout.strip().splitlines()[0]))
        except ValueError:
            util = None

    proc_cmd = [
        "nvidia-smi", "-i", str(gpu),
        "--query-compute-apps=pid,process_name,used_memory",
        "--format=csv,noheader,nounits",
    ]
    r = sh(proc_cmd)
    procs = []
    if r.returncode == 0:
        procs = [line.strip() for line in r.stdout.splitlines() if line.strip()]

    if (util is not None and util > max_util) or procs:
        detail = f"util={util if util is not None else '?'}%"
        if procs:
            detail += "; compute apps: " + " | ".join(procs[:8])
        raise RuntimeError(
            f"GPU {gpu} is not quiet for stage timing ({detail}). "
            "Use an idle locked GPU, or pass --allow-busy only for non-record diagnostics."
        )


def seed_rescale_rng(seed, torch):
    import random

    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed % (2**32))
    except Exception:
        pass
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def collect_rescale_patterns(args):
    """Collect the per-inner-block did_rescale bitmap for the workload sweep.

    This intentionally records only the data-dependent DID_RESCALE slot from the
    instrumented FlashMLA profiler. Timing fields from the full kernel profiler
    remain analysis-only and are not written into the stage JSON.
    """
    try:
        sys.path.insert(0, str(FLASHMLA))
        sys.path.insert(0, str(FLASHMLA / "tests"))
        import torch  # noqa: WPS433
        import flash_mla.cuda as fmc  # noqa: WPS433
        import lib  # noqa: WPS433
    except Exception as exc:
        return {
            "available": False,
            "error": f"failed to import FlashMLA profiler dependencies: {exc}",
            "rows": [],
        }

    try:
        torch.set_default_dtype(torch.bfloat16)
        torch.set_default_device(f"cuda:{args.gpu}")
        torch.cuda.set_device(args.gpu)
    except Exception as exc:
        return {
            "available": False,
            "error": f"failed to initialize torch CUDA device {args.gpu}: {exc}",
            "rows": [],
        }

    rows = []
    try:
        seed = int(args.rescale_seed)
        seed_rescale_rng(seed, torch)
        for s_q in args.s_q:
            for s_kv in args.s_kv:
                # Reset before every testcase so the rescale bitmap is stable
                # even if sweep order or selected workload subset changes.
                seed_rescale_rng(seed, torch)
                p = lib.TestParam(
                    s_q=s_q,
                    s_kv=s_kv,
                    topk=args.topk,
                    h_q=128,
                    h_kv=1,
                    d_qk=512,
                    d_v=512,
                    seed=seed,
                    check_correctness=False,
                    num_runs=0,
                    have_attn_sink=args.have_attn_sink,
                )
                t = lib.generate_testcase(p)
                torch.cuda.synchronize()
                fmc.small_topk_prof_reset()
                _ = lib.run_flash_mla_sparse_fwd(p, t, False)
                torch.cuda.synchronize()
                buf, nblk = fmc.small_topk_prof_get()
                if int(buf.abs().sum().item()) == 0:
                    return {
                        "available": False,
                        "error": ("FlashMLA profiler buffer is all-zero. Rebuild FlashMLA with "
                                  "FLASHMLA_PROF_SMALL_TOPK=1 to collect did_rescale."),
                        "rows": rows,
                    }
                host = buf.tolist()
                n = int(nblk)
                bitmap = [int(host[k][DID_RESCALE_SLOT] != 0) for k in range(n)]
                rec = {
                    "s_q": int(s_q),
                    "s_kv": int(s_kv),
                    "topk": int(args.topk),
                    "n_blk": n,
                    "did_rescale": bitmap,
                    "rescale_frac": (sum(bitmap) / n) if n else 0.0,
                    "seed": seed,
                    "rng_seed": seed,
                    "have_attn_sink": bool(args.have_attn_sink),
                }
                rows.append(rec)
                print(f"  rescale     s_q={s_q} s_kv={s_kv} topk={args.topk} "
                      f"frac={rec['rescale_frac']:.3f} bits={bitmap}")
    except Exception as exc:
        return {
            "available": False,
            "error": f"failed while collecting did_rescale: {exc}",
            "rows": rows,
        }

    return {
        "available": True,
        "source": "FlashMLA FLASHMLA_PROF_SMALL_TOPK DID_RESCALE slot only",
        "policy": ("workload/data-dependent rescale bitmap; no full-kernel timing fields are "
                   "used as prediction inputs"),
        "rng_policy": ("Python random, NumPy if available, torch CPU RNG, and torch CUDA RNG "
                       "are reset to rescale_seed before each testcase; TestParam.seed uses "
                       "the same value."),
        "rng_seed": int(args.rescale_seed),
        "s_q": [int(x) for x in args.s_q],
        "s_kv": [int(x) for x in args.s_kv],
        "topk": int(args.topk),
        "rows": rows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=int(os.getenv("UKERNEL_GPU", "2")))
    ap.add_argument("--arch", default="sm_100a")
    ap.add_argument("--cuda-home", default=os.getenv("CUDA_HOME", "/usr/local/cuda-13.3"))
    ap.add_argument("--no-build", action="store_true", help="skip make, run existing .out")
    ap.add_argument("--no-verify", action="store_true", help="skip the clock-lock check")
    ap.add_argument("--allow-busy", action="store_true",
                    help="allow timing on a GPU with nonzero utilization or compute processes")
    ap.add_argument("--include-diagnostics", action="store_true",
                    help="also run integration probes such as tc_step; they are not model inputs")
    ap.add_argument("--s-q", type=int, nargs="+", default=DEFAULT_S_Q_SWEEP,
                    help="s_q sweep for did_rescale collection")
    ap.add_argument("--s-kv", type=int, nargs="+", default=DEFAULT_S_KV_SWEEP,
                    help="s_kv sweep for did_rescale collection")
    ap.add_argument("--topk", type=int, default=1024,
                    help="topk for did_rescale collection")
    ap.add_argument("--kv-clusters", type=int, default=None,
                    help="active 2-CTA clusters for kv_gather contention measurement")
    ap.add_argument("--kv-iters", type=int, default=None,
                    help=("inner K-block iterations for kv_gather; default ceil(topk/64), "
                          "matching one profiled source tile"))
    ap.add_argument("--kv-warm-iters", type=int, nargs="+", default=None,
                    help=("kv_gather warm-stream iteration counts; default derives one run "
                          "per --s-q as ceil(s_q/kv_clusters)*(topk//64); pass 0 to disable"))
    ap.add_argument("--rescale-seed", type=int, default=0,
                    help="FlashMLA testcase seed for did_rescale collection")
    ap.add_argument("--have-attn-sink", action=argparse.BooleanOptionalAction, default=True,
                    help="match FlashMLA testcase generation for did_rescale collection")
    ap.add_argument("--collect-rescale", action=argparse.BooleanOptionalAction, default=True,
                    help="collect per-block did_rescale bitmaps via the instrumented FlashMLA profiler")
    ap.add_argument("--require-rescale", action="store_true",
                    help="fail if did_rescale collection is unavailable")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    os.environ["UKERNEL_GPU"] = str(args.gpu)
    if not args.no_verify:
        gpu_clock.require_locked("measure_stages")
        if not args.allow_busy:
            try:
                require_quiet_gpu(args.gpu)
            except RuntimeError as exc:
                print(f"\033[31m[measure_stages] {exc}\033[0m", file=sys.stderr)
                sys.exit(4)
    prov = gpu_clock.provenance()

    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(args.gpu))

    def run_stage_dirs(stage_dirs):
        result = {}
        for d in stage_dirs:
            sd = STAGES / d
            out_bin = sd / f"{d}_stage.out"
            if not args.no_build:
                r = sh(["make", f"ARCH={args.arch}", f"CUDA_HOME={args.cuda_home}"], cwd=sd)
                if r.returncode != 0:
                    print(f"\033[31m[{d}] build failed:\033[0m\n{r.stderr[-2000:]}", file=sys.stderr)
                    sys.exit(1)
            cmd = [str(out_bin), "--json"]
            if d == "kv_gather":
                kv_clusters = args.kv_clusters or default_kv_clusters(args.arch)
                kv_iters = args.kv_iters or default_kv_iters(args.topk)
                cmd += ["--clusters", str(kv_clusters), "--topk", str(args.topk),
                        "--iters", str(kv_iters)]
            r = sh(cmd, env=env)
            line = next((l for l in r.stdout.splitlines() if l.strip().startswith("{")), None)
            if line is None:
                print(f"\033[31m[{d}] no JSON line. stdout:\033[0m\n{r.stdout}\n{r.stderr[-500:]}", file=sys.stderr)
                sys.exit(1)
            obj = json.loads(line)
            obj.pop("stage", None)
            if d == "kv_gather":
                warm_runs = []
                for warm_s_q, warm_iters in kv_warm_specs_from_args(args, kv_iters, kv_clusters):
                    if warm_iters == kv_iters:
                        continue
                    warm_cmd = [str(out_bin), "--json", "--clusters", str(kv_clusters),
                                "--topk", str(args.topk), "--iters", str(warm_iters)]
                    wr = sh(warm_cmd, env=env)
                    warm_line = next((l for l in wr.stdout.splitlines() if l.strip().startswith("{")), None)
                    if warm_line is None:
                        print(f"\033[31m[{d}] warm run no JSON line. stdout:\033[0m\n"
                              f"{wr.stdout}\n{wr.stderr[-500:]}", file=sys.stderr)
                        sys.exit(1)
                    warm_obj = json.loads(warm_line)
                    warm_obj.pop("stage", None)
                    warm_obj["s_q"] = int(warm_s_q)
                    warm_obj["iters"] = int(warm_iters)
                    warm_runs.append(warm_obj)
                obj = merge_kv_warm_stage(obj, warm_runs)
            result[d] = obj
            print(f"  {d:12s} {obj}")
        return result

    stages = run_stage_dirs(PREDICTION_STAGE_DIRS)
    diagnostics = {}
    if args.include_diagnostics:
        diagnostics = run_stage_dirs(DIAGNOSTIC_STAGE_DIRS)

    workload_signals = {}
    if args.collect_rescale:
        print("\n# collecting did_rescale bitmaps (DID_RESCALE only; no profiler timing fields)")
        rescale_patterns = collect_rescale_patterns(args)
        if not rescale_patterns.get("available"):
            msg = rescale_patterns.get("error", "unknown did_rescale collection failure")
            if args.require_rescale:
                print(f"\033[31m[rescale] {msg}\033[0m", file=sys.stderr)
                sys.exit(1)
            print(f"\033[33m[rescale] unavailable: {msg}\033[0m", file=sys.stderr)
        workload_signals["rescale_patterns"] = rescale_patterns

    dev = (prov.get("target_mhz") and "b200") or "gpu"  # cc major 10 -> b200
    if prov.get("platform_cc_major") == 11:
        dev = "thor"
    mhz = prov.get("target_mhz", 0)
    out = Path(args.out) if args.out else (REPO / "tools" / "eval" / "result" / f"stages_{dev}_{mhz}Mhz.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "unit": "clock64_cycles",
        "device": dev,
        "gpu_clock": prov,
        "note": ("Per-stage clock64 durations measured by stages/flashmla/prefill/small_topk/*_stage.out "
                 "--json. Frequency-independent (cycles). Feeds tools/eval/small_topk_stage_model.py. "
                 "tc_step is excluded from prediction inputs by design. workload_signals.rescale_patterns, "
                 "when present, stores only per-block DID_RESCALE bits and no full-kernel timing fields."),
        "stages": stages,
        "diagnostics": diagnostics,
        "workload_signals": workload_signals,
    }, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
