#!/usr/bin/env python3
"""
Full-kernel baseline for FlashMLA fwd_for_small_topk (prefill) at a FIXED 1200 MHz clock.

Unlike tools/prof_small_topk.py (which reads internal clock64 stamps), this measures the
*end-to-end wall-clock latency of the whole flash_mla_sparse_fwd kernel* per workload, with
the GPU SM clock pinned to 1200 MHz so numbers are reproducible and comparable across runs.

The tool CANNOT lock the clock itself (needs sudo). Workflow:

  1. Lock the clock (interactive sudo, once):
       sudo nvidia-smi -lgc 1200,1200 -i <gpu>
  2. Build flash_mla CLEAN (no prof flags) -- the real production kernel:
       cd 3rdparty/FlashMLA && FLASH_MLA_DISABLE_SM90=1 NVCC_THREADS=8 \
         ../../.venv/bin/python setup.py build_ext --inplace
  3. Run:
       .venv/bin/python tools/baseline/bench_baseline.py
  4. Unlock when done:
       sudo nvidia-smi -rgc -i <gpu>

The tool verifies clocks.gr == ~1200 MHz before and after the sweep and ABORTS if it is not
(pass --no-verify to measure unlocked for a smoke test -- results are then NOT a 1200 MHz baseline).

Reported per workload (median over --iters, plus min):
  lat_us        full-kernel latency (CUDA events)
  cyc@1200      latency * 1200  (cycles; frequency-independent, = lat_us * 1200)
  TFLOPS        FLOP / latency   (FLOP = s_q * h_q * topk * (d_qk + d_v) * 2)
  eff_TB/s      algorithmic (Q + gathered-KV + O) bytes / latency  (upper bound; L2 reuse not counted)
"""
import sys
import json
import argparse
import statistics
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FLASHMLA = REPO / "3rdparty" / "FlashMLA"
sys.path.insert(0, str(FLASHMLA))            # flash_mla package (built .so lives here)
sys.path.insert(0, str(FLASHMLA / "tests"))  # lib / kernelkit / ref

import torch  # noqa: E402
import flash_mla  # noqa: E402
import flash_mla.cuda as fmc  # noqa: E402
import lib  # noqa: E402  (FlashMLA/tests/lib.py)

TARGET_MHZ_DEFAULT = 1200
H_Q, D_QK, D_V = 128, 512, 512


def gpu_clock_mhz(gpu):
    """Current SM (graphics) clock of GPU `gpu`, in MHz, via nvidia-smi."""
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=clocks.gr", "--format=csv,noheader,nounits", "-i", str(gpu)]
    ).decode().strip().splitlines()
    return int(float(out[0]))


def verify_clock(gpu, when, target_mhz):
    mhz = gpu_clock_mhz(gpu)
    ok = abs(mhz - target_mhz) <= target_mhz * 0.01  # within 1%
    if not ok:
        print(f"\033[31m[{when}] GPU{gpu} clocks.gr = {mhz} MHz, expected ~{target_mhz} MHz.\033[0m")
        print(f"\033[31mLock it first:  sudo nvidia-smi -lgc {target_mhz},{target_mhz} -i {gpu}\033[0m")
    else:
        print(f"[{when}] GPU{gpu} clocks.gr = {mhz} MHz  (locked OK)")
    return ok, mhz


def flop_bytes(s_q, topk):
    flop = s_q * H_Q * topk * (D_QK + D_V) * 2
    by_q = s_q * H_Q * D_QK * 2
    by_kv = s_q * topk * D_QK * 2     # algorithmic gather (upper bound; ignores L2 reuse)
    by_o = s_q * H_Q * D_V * 2
    return flop, by_q + by_kv + by_o


def bench_one(s_q, s_kv, topk, warmup, iters, seed=0):
    p = lib.TestParam(s_q=s_q, s_kv=s_kv, topk=topk, h_q=H_Q, h_kv=1, d_qk=D_QK,
                      d_v=D_V, seed=seed, check_correctness=False, num_runs=0,
                      have_attn_sink=True)
    t = lib.generate_testcase(p)
    torch.cuda.synchronize()
    for _ in range(warmup):
        _ = lib.run_flash_mla_sparse_fwd(p, t, False)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    ms = []
    for _ in range(iters):
        start.record()
        _ = lib.run_flash_mla_sparse_fwd(p, t, False)
        end.record()
        torch.cuda.synchronize()
        ms.append(start.elapsed_time(end))
    return statistics.median(ms) * 1e3, min(ms) * 1e3  # -> microseconds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s_q", type=int, nargs="+", default=[1024, 2048, 4096])
    ap.add_argument("--s_kv", type=int, nargs="+",
                    default=[1024, 4096, 8192, 16384, 32768, 65536, 131072])
    ap.add_argument("--topk", type=int, default=1024)
    ap.add_argument("--gpu", type=int, default=2)   # GPU2 is pinned to 1200 MHz for baselines
    ap.add_argument("--warmup", type=int, default=25)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--target-mhz", type=int, default=TARGET_MHZ_DEFAULT,
                    help="expected locked SM clock and cycle conversion rate")
    ap.add_argument("--no-verify", action="store_true", help="skip the target clock check (smoke test)")
    ap.add_argument("--out", type=str, default=None,
                    help="results json (default: tools/baseline/result/<device>_<clock>Mhz.json)")
    args = ap.parse_args()

    torch.set_default_dtype(torch.bfloat16)
    torch.cuda.set_device(args.gpu)
    torch.set_default_device(f"cuda:{args.gpu}")
    dev = torch.cuda.get_device_name(args.gpu)

    # default output: tools/baseline/result/<device-slug>_<clock>Mhz.json  (e.g. b200_1200Mhz.json)
    if args.out is None:
        slug = dev.lower().replace("nvidia", "").replace("-", " ").split()
        slug = "".join(slug) if slug else "gpu"
        out_path = REPO / "tools" / "baseline" / "result" / f"{slug}_{args.target_mhz}Mhz.json"
    else:
        out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # clock verify (before) -- cheap gate, do it first
    locked = True
    if not args.no_verify:
        ok, _ = verify_clock(args.gpu, "pre", args.target_mhz)
        if not ok:
            print("\033[31mAborting (use --no-verify to override). Lock the clock and retry.\033[0m")
            sys.exit(2)
    else:
        locked, _ = verify_clock(args.gpu, "pre (not enforced)", args.target_mhz)

    # build sanity: baseline should be a CLEAN build. The prof accessor is bound unconditionally
    # (returns a zeroed buffer when not instrumented), so detect instrumentation by whether the
    # stamps actually fire: run one kernel and check the prof buffer is all-zero.
    try:
        _p = lib.TestParam(s_q=args.s_q[0], s_kv=args.s_kv[0], topk=args.topk, h_q=H_Q, h_kv=1,
                           d_qk=D_QK, d_v=D_V, seed=0, check_correctness=False, num_runs=0,
                           have_attn_sink=True)
        _t = lib.generate_testcase(_p)
        fmc.small_topk_prof_reset()
        _ = lib.run_flash_mla_sparse_fwd(_p, _t, False)
        torch.cuda.synchronize()
        _buf, _ = fmc.small_topk_prof_get()
        if int(_buf.abs().sum()) != 0:
            print("\033[33mWARNING: flash_mla is INSTRUMENTED (clock64 stamps fired). "
                  "Rebuild WITHOUT FLASHMLA_PROF_* for a clean baseline.\033[0m")
    except Exception:
        pass  # accessor missing / errored -> assume clean

    print(f"\n# Full-kernel baseline @ {args.target_mhz} MHz | device={dev} | topk={args.topk} | "
          f"warmup={args.warmup} iters={args.iters}")
    cyc_label = f"cyc@{args.target_mhz}"
    hdr = f"{'s_q':>6} {'s_kv':>7} | {'lat_us':>9} {'min_us':>9} | {cyc_label:>10} | {'TFLOPS':>8} {'eff_TB/s':>9}"
    print(hdr); print("-" * len(hdr))

    rows = []
    for s_q in args.s_q:
        for s_kv in args.s_kv:
            lat_us, min_us = bench_one(s_q, s_kv, args.topk, args.warmup, args.iters)
            flop, byts = flop_bytes(s_q, args.topk)
            tflops = flop / (lat_us * 1e-6) / 1e12
            eff_tbs = byts / (lat_us * 1e-6) / 1e12
            cyc = lat_us * args.target_mhz
            print(f"{s_q:6d} {s_kv:7d} | {lat_us:9.1f} {min_us:9.1f} | {cyc:10.0f} | {tflops:8.1f} {eff_tbs:9.2f}")
            rows.append({"s_q": s_q, "s_kv": s_kv, "topk": args.topk,
                         "lat_us": round(lat_us, 2), "min_us": round(min_us, 2),
                         "cycles_at_target_mhz": round(cyc), "target_mhz": args.target_mhz,
                         **({"cycles_at_1200mhz": round(cyc)} if args.target_mhz == 1200 else {}),
                         "tflops": round(tflops, 2),
                         "eff_tbps": round(eff_tbs, 3), "flop": flop, "bytes_algo": byts})

    # clock verify (after -- catch throttle drift)
    if not args.no_verify:
        verify_clock(args.gpu, "post", args.target_mhz)

    out = {"unit_latency": "microseconds", "fixed_clock_mhz": args.target_mhz, "clock_locked": locked,
           "device": dev, "topk": args.topk, "h_q": H_Q, "d_qk": D_QK, "d_v": D_V,
           "warmup": args.warmup, "iters": args.iters,
           "note": (f"Full flash_mla_sparse_fwd wall-clock latency at a pinned {args.target_mhz} MHz SM clock "
                    f"(CUDA events, median of iters). cycles_at_target_mhz = lat_us*{args.target_mhz}. "
                    "eff_tbps uses algorithmic Q+gatheredKV+O bytes (upper bound; ignores L2 reuse). "
                    "Build: clean (no FLASHMLA_PROF_*)."),
           "rows": rows}
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {out_path}")

    # companion markdown table
    md_path = out_path.with_suffix(".md")
    lines = [f"# FlashMLA `fwd_for_small_topk` (prefill) — full-kernel baseline @ {args.target_mhz} MHz",
             "",
             f"> {dev}, SM clock pinned {args.target_mhz} MHz (`clock_locked={str(locked).lower()}`), "
             f"topk={args.topk}, clean build (no `FLASHMLA_PROF_*`). "
             f"median of {args.iters} iters ({args.warmup} warmup), CUDA events.",
             f"> `{cyc_label} = lat_us x {args.target_mhz}`. `TFLOPS = FLOP/lat`. `eff_TB/s` = algorithmic "
             "(Q+gatheredKV+O) bytes / lat (upper bound; ignores L2 reuse, ≠ measured HBM BW).",
             "",
             f"| s_q | s_kv | lat_us | min_us | {cyc_label} | TFLOPS | eff_TB/s |",
             "|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['s_q']} | {r['s_kv']} | {r['lat_us']:.1f} | {r['min_us']:.1f} | "
                     f"{r['cycles_at_target_mhz']} | {r['tflops']:.1f} | {r['eff_tbps']:.2f} |")
    if not locked:
        lines += ["", f"> ⚠️ `clock_locked=false`: the clock was NOT pinned at {args.target_mhz} MHz for this run, "
                  f"so `lat_us`/`{cyc_label}`/`TFLOPS` do not represent the {args.target_mhz} MHz baseline."]
    md_path.write_text("\n".join(lines) + "\n")
    print(f"wrote {md_path}")


if __name__ == "__main__":
    main()
