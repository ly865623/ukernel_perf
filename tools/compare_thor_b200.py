#!/usr/bin/env python3
"""
Compare the clock64 per-stage timeline of FlashMLA's fwd_for_small_topk prefill
kernel between B200 (sm_100f) and Jetson Thor (sm_110a), to localize WHERE the
two platforms diverge stage-by-stage.

Both JSONs are produced by tools/prof_small_topk.py (same instrumentation, 7
clock64 stamps incl. KV_WAIT -> T_KV). All quantities are clock64 SM cycles -- clock-independent, so
a cycle-for-cycle comparison isolates per-SM compute throughput from clock/SM-count
effects (which are reported separately as platform constants).

Key derived quantities per workload (s_q, s_kv) at topk=1024:
  II        per-block tensor-core issue cadence (the real per-block cycle cost)
  qk_occ    W8 QK-issue -> PV-issue window  (~QK MMA occupancy when no stall)
  pv_occ    W8 PV-issue -> next-QK-issue window (PV occupancy + bar_KV_full / bar_P_empty wait)
  T_SMa     softmax retrieve-P segment (env1 producer)
  T_SMlate  softmax store-S + rescale_O segment (env3 producer)
  slack1/3  recurrence margins; if BOTH ~ II, softmax never gates -> the QK-issue
            stall is bar_KV_full (KV-gather / env2), proven by elimination.

  T_KV      W8 stall in bar_KV_full.wait = direct KV-gather (env2) stall, per platform.

Sustained TC throughput (clock-independent) = (QK+PV total MMA) / II -- NOT /qk_occ
(that window is barrier-polluted; QK & PV have EQUAL FLOP so there is no per-op MFU split).
"""
import json
import argparse
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PM = REPO / "docs" / "perf_model"

# QK and PV have EQUAL FLOP (standard attention, d_k==d_v); the QK MMA's N=B_TOPK*2=128
# tmem cols are a dual-gemm split-K layout (64 real tokens), NOT 128 tokens. obs_QK~=obs_PV.
QK_FLOP_PER_SM = 128 * 64 * 512     # 4.19M  (P = Q.K^T, 64 real tokens)
PV_FLOP_PER_SM = 128 * 512 * 64     # 4.19M  (O += S.V)  == QK
TC_FLOP_PER_SM = QK_FLOP_PER_SM + PV_FLOP_PER_SM   # total MMA per block (for sustained MFU)

# Measured clock64 frequencies (GHz). Thor: spin-loop calibration (this repo).
# B200: rated boost used in the B200 results doc. Used only for the optional
# wall-clock columns; the cycle comparison itself needs neither.
CLK = {"b200": 1.85, "thor": 1.197}   # Thor locked at 1197 MHz (gpu_clock.py); B200 boost-era


def load(path):
    d = json.load(open(path))
    rows = {(r["s_q"], r["s_kv"]): r["agg_cycles"] for r in d["rows"]}
    return rows


def fmt(x, w=7, p=0):
    return f"{x:{w}.{p}f}" if x is not None else " " * (w - 3) + "n/a"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b200", default=str(PM / "flashmla_small_topk_clock64_results.json"))
    ap.add_argument("--thor", default=str(PM / "flashmla_small_topk_clock64_results_thor.json"))
    args = ap.parse_args()

    b = load(args.b200)
    t = load(args.thor)
    keys = sorted(set(b) & set(t))

    print("# FlashMLA fwd_for_small_topk (prefill, topk=1024): B200 vs Thor, clock64 cycles.")
    print(f"# Sustained TC throughput FLOP/cyc/SM = (QK+PV {TC_FLOP_PER_SM/1e6:.2f}M) / II "
          f"(NOT /qk_occ: that window is barrier-polluted; QK & PV have equal FLOP).")
    print(f"# Clocks (GHz) for wall-clock cols: B200={CLK['b200']}, Thor={CLK['thor']}.\n")

    hdr = (f"{'s_q':>5} {'s_kv':>7} | {'II_b200':>8} {'II_thor':>8} {'IIx':>5} | "
           f"{'T_KV_b':>6} {'T_KV_t':>7} {'KVb/II':>6} {'KVt/II':>6} {'bind_thor':>11} | "
           f"{'TCfl_b':>7} {'TCfl_t':>7}")
    print(hdr)
    print("-" * len(hdr))

    for k in keys:
        bb, tt = b[k], t[k]
        II = tt["II"]
        IIx = II / bb["II"] if bb["II"] else None
        tkv = tt.get("T_KVwait")          # direct gather stall on W8 (env2)
        tkv_b = bb.get("T_KVwait")        # B200 direct gather stall (now measured; flat ~108)
        kvfrac = tkv / II if (tkv is not None and II) else None
        kvfrac_b = tkv_b / bb["II"] if (tkv_b is not None and bb["II"]) else None
        # bind (Thor) by directly-measured gather fraction of II.
        if kvfrac is None:
            bind = "n/a"
        elif kvfrac >= 0.45:
            bind = "KV-gather"
        elif kvfrac >= 0.20:
            bind = "KV(partial)"
        else:
            bind = "TC"
        # Sustained TC throughput = total per-block MMA (QK+PV) / II. On Thor at large
        # s_kv this collapses because II is gather-bound (TC idle), not a TC-throughput number.
        tcflop_b = TC_FLOP_PER_SM / bb["II"] if bb["II"] else None
        tcflop_t = TC_FLOP_PER_SM / II if II else None
        kvpct = f"{kvfrac*100:5.0f}%" if kvfrac is not None else "   n/a"
        kvpct_b = f"{kvfrac_b*100:5.0f}%" if kvfrac_b is not None else "   n/a"
        print(f"{k[0]:>5} {k[1]:>7} | {fmt(bb['II'],8)} {fmt(tt['II'],8)} "
              f"{fmt(IIx,5,2)} | {fmt(tkv_b,6)} {fmt(tkv,7)} {kvpct_b} {kvpct} {bind:>11} | "
              f"{fmt(tcflop_b,8)} {fmt(tcflop_t,8)}")

    # --- compute-stage parity summary at the smallest s_kv (KV cached) ---
    small = min(kk for kk in keys)  # smallest (s_q,s_kv)
    skv_small = min(kk[1] for kk in keys)
    cached = [kk for kk in keys if kk[1] == skv_small]
    print("\n# Compute-stage parity at s_kv=%d (KV cached -> no gather stall):" % skv_small)
    for kk in cached:
        bb, tt = b[kk], t[kk]
        print(f"  s_q={kk[0]:>4}: qk_occ {bb['qk_occ']:.0f}/{tt['qk_occ']:.0f}  "
              f"pv_occ {bb['pv_occ']:.0f}/{tt['pv_occ']:.0f}  "
              f"T_SMa {bb['T_SMa']:.0f}/{tt['T_SMa']:.0f}  "
              f"T_SMlate {bb['T_SMlate']:.0f}/{tt['T_SMlate']:.0f}  (b200/thor cyc)")


if __name__ == "__main__":
    main()
