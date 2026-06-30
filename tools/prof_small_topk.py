#!/usr/bin/env python3
"""
clock64-based per-workload ResMII vs RecMII profiler for FlashMLA's
`fwd_for_small_topk/head128` prefill kernel.

Requires flash_mla built with FLASHMLA_PROF_SMALL_TOPK=1 (see build instructions
in docs/perf_model/2026-06-25-flashmla_small_topk_clock64_instrumentation-design.md).

For each workload it:
  1. resets the device clock64 buffer,
  2. runs the prefill kernel once (the kernel records the first cluster's cta0,
     first tile, per-inner-block stamps),
  3. fetches the buffer and derives the pipeline timeline,
  4. classifies the steady-state regime: resource bound (Fig A) vs RecMII
     (Fig B, env1 P-tmem / env3 O-rescale).

Stamp slots (per inner K-block k), all on cta0's single SM (same clock64 domain):
  0 ISSUE_P   W8  : right before QK MMA (after P_empty+KV waits)
  1 ISSUE_O   W8  : right before PV MMA (after S_O_full wait)   -> PV_k issue time
  2 QK_DONE   WG3 : after bar_QK_done.wait               -> QK_k completion
  3 P_EMPTY   WG3 : at bar_P_empty.arrive                -> softmax_k freed P
  4 SV_DONE   WG3 : after bar_SV_done.wait               -> PV_{k-1} completion
  5 S_O_FULL  WG3 : at bar_S_O_full.arrive               -> softmax_k late done
  6 DID_RESCALE bit

Index pairing (derived from the kernel's dependency distances):
  T_QK[k]      = QK_DONE[k]   - ISSUE_P[k]
  T_SMa[k]     = P_EMPTY[k]   - QK_DONE[k]
  T_PV[k]      = SV_DONE[k+1] - ISSUE_O[k]     (softmax_{k+1} observes PV_k)
  T_SMlate[k]  = S_O_FULL[k]  - SV_DONE[k]
  II[k]        = ISSUE_P[k+1] - ISSUE_P[k]
"""
import os
import sys
import json
import argparse
import statistics
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FLASHMLA = REPO / "3rdparty" / "FlashMLA"
sys.path.insert(0, str(FLASHMLA))           # flash_mla package (built .so lives here)
sys.path.insert(0, str(FLASHMLA / "tests"))  # lib / kernelkit / ref

import torch  # noqa: E402
import flash_mla  # noqa: E402
import flash_mla.cuda as fmc  # noqa: E402
import lib  # noqa: E402  (FlashMLA/tests/lib.py)
import gpu_clock  # noqa: E402  (hard clock-lock constraint)

# Slot indices (keep in sync with prof_host.h)
(ISSUE_P, ISSUE_O, QK_DONE, P_EMPTY, SV_DONE, S_O_FULL, DID_RESCALE, KV_WAIT,
 P_ENTER, QK_ISSUED, O_ENTER, PV_ISSUED,
 QK_WAIT_ENTER, SV_WAIT_ENTER,   # 8-13: FLASHMLA_PROF_DEEP
 QK_SELF, PV_SELF) = range(16)   # 14-15: FLASHMLA_PROF_MMA_LAT (W8-observed MMA completion, suspending wait)

# --- B200 tensor-core theory, for sustained TC MFU ---
# Kernel config: H_Q=128, B_TOPK=64, D_K=512, D_V=512; cluster = 2 CTA = 2 SM.
#   QK (P=Q.K^T): MAC/cluster = H_Q*B_TOPK*D_K = 128*64*512 = 4.19M  (64 real tokens;
#       the QK MMA's N=B_TOPK*2=128 tmem cols are a dual-gemm split-K layout reduced to 64)
#   PV (O+=S.V):  MAC/cluster = H_Q*D_V*B_TOPK = 128*512*64 = 4.19M
#   QK and PV have EQUAL FLOP (standard attention, d_k==d_v). Confirmed by obs_QK~=obs_PV.
#   FLOP per SM per block = MAC/cluster (the *2 FLOP and /2 SMs cancel).
QK_FLOP_PER_SM = 128 * 64 * 512     # 4.19M
PV_FLOP_PER_SM = 128 * 512 * 64     # 4.19M  (== QK)
# B200 dense BF16 ~2.25 PFLOPS @ 148 SM, rated boost ~1.965 GHz. FLOP/cycle/SM is a
# clock-independent hardware constant, so cycle-MFU does not depend on the runtime clock.
B200_BF16_FLOP_PER_CYC_PER_SM = 2.25e15 / (148 * 1.965e9)   # ~7737
QK_THEO_CYC = QK_FLOP_PER_SM / B200_BF16_FLOP_PER_CYC_PER_SM  # ~542
PV_THEO_CYC = PV_FLOP_PER_SM / B200_BF16_FLOP_PER_CYC_PER_SM  # ~542
# Sustained TC MFU uses total MMA per block / II (qk_occ/pv_occ split is barrier-polluted).
TC_THEO_CYC = QK_THEO_CYC + PV_THEO_CYC                       # ~1084 (QK+PV per block)


def sm_clock_hz():
    """Best-effort SM clock for cycles->ns. Ratio-based judgment doesn't need it."""
    try:
        props = torch.cuda.get_device_properties(0)
        khz = getattr(props, "clock_rate", None)  # kHz in some torch builds
        if khz:
            return khz * 1e3
    except Exception:
        pass
    return 1.83e9  # B200 nominal boost ~1.83 GHz (informational only)


def median(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def _sub(a, b):
    return (a - b) if (a is not None and b is not None) else None


def analyze(buf, nblk, trim=2):
    """buf: int64 tensor [PROF_MAX_ITERS, PROF_NUM_SLOTS=16]. Returns per-block series + aggregates.

    Trustworthy signals (same warp, same SM clock):
      II[k]      = ISSUE_P[k+1] - ISSUE_P[k]              (W8 QK->QK cadence; the II)
      qk_occ[k]  = ISSUE_O[k-1] - ISSUE_P[k]             (W8 QK-issue -> PV-issue: TC QK occupancy + any S_O_full wait)
      pv_occ[k]  = ISSUE_P[k+1] - ISSUE_O[k-1]           (W8 PV-issue -> next QK-issue: TC PV occupancy + P_empty/KV wait)
      T_SMa[k]   = P_EMPTY[k]  - QK_DONE[k]              (softmax retrieve-P, same warp)
      T_SMlate[k]= S_O_FULL[k] - SV_DONE[k]              (softmax store-S + rescale, same warp)
    Recurrence-gating margins (>=0; ~0 means W8 is gated by that softmax edge):
      slack1[k]  = ISSUE_P[k+1] - P_EMPTY[k]             (env1 P-tmem: QK_{k+1} vs softmax_k freeing P)
      slack3[k]  = ISSUE_O[k]   - S_O_FULL[k]            (env3 O-rescale: PV_k vs softmax_k S_O_full)
    Cross-warp 'observed' QK/PV done times are kept for reference only (they include the
    softmax warp's arrival latency, so they are NOT serial TC busy times).
    """
    b = buf.tolist()
    n = int(nblk)

    def col(slot, k):
        if 0 <= k < n:
            v = b[k][slot]
            return v if v != 0 else None
        return None

    II, qk_occ, pv_occ, T_SMa, T_SMlate, slack1, slack3, rescale = ([] for _ in range(8))
    obs_QK, obs_PV, T_KV = [], [], []
    env1_wait, QK_issue, env3_wait, PV_issue = [], [], [], []   # deep slots
    qk_wait, sv_wait = [], []   # softmax block-time on each MMA-completion barrier (validation)
    L_qk, L_pv = [], []         # W8-observed MMA-completion latency (FLASHMLA_PROF_MMA_LAT, suspending wait)
    for k in range(n):
        II.append(_sub(col(ISSUE_P, k + 1), col(ISSUE_P, k)))
        qk_occ.append(_sub(col(ISSUE_O, k - 1), col(ISSUE_P, k)))
        pv_occ.append(_sub(col(ISSUE_P, k + 1), col(ISSUE_O, k - 1)))
        T_SMa.append(_sub(col(P_EMPTY, k), col(QK_DONE, k)))
        T_SMlate.append(_sub(col(S_O_FULL, k), col(SV_DONE, k)))
        slack1.append(_sub(col(ISSUE_P, k + 1), col(P_EMPTY, k)))
        slack3.append(_sub(col(ISSUE_O, k), col(S_O_FULL, k)))
        obs_QK.append(_sub(col(QK_DONE, k), col(ISSUE_P, k)))
        obs_PV.append(_sub(col(SV_DONE, k + 1), col(ISSUE_O, k)))
        # T_KVwait[k] = ISSUE_P[k] - KV_WAIT[k]: W8's stall in bar_KV_full.wait (env2) -- the gather
        # latency NOT hidden by the 4-deep prefetch, leaked into the TC timeline. NOT the raw gather
        # exec time and NOT the steady-state gather period (= II). For bandwidth use 64KB/II, not /T_KV.
        T_KV.append(_sub(col(ISSUE_P, k), col(KV_WAIT, k)))
        rescale.append(b[k][DID_RESCALE] if k < n else 0)
        # --- deep slots (FLASHMLA_PROF_DEEP); None unless built with it ---
        env1_wait.append(_sub(col(KV_WAIT, k), col(P_ENTER, k)))       # bar_P_empty.wait
        QK_issue.append(_sub(col(QK_ISSUED, k), col(ISSUE_P, k)))      # QK MMA issue back-pressure (TC accept)
        env3_wait.append(_sub(col(ISSUE_O, k), col(O_ENTER, k)))       # bar_S_O_full.wait
        PV_issue.append(_sub(col(PV_ISSUED, k), col(ISSUE_O, k)))      # PV MMA issue back-pressure (TC accept)
        # validation: how long softmax was blocked on each MMA-completion barrier.
        qk_wait.append(_sub(col(QK_DONE, k), col(QK_WAIT_ENTER, k)))   # >0 => QK_DONE is completion-limited
        sv_wait.append(_sub(col(SV_DONE, k), col(SV_WAIT_ENTER, k)))   # >0 => SV_DONE is completion-limited
        # FLASHMLA_PROF_MMA_LAT: MMA-completion latency observed ON the issuing warp W8 via a
        # suspending wait on the same done-barrier (incl. W8's suspend->wakeup). Same-warp, so
        # obs_QK - L_qk ~= the cross-warp observation delta (vs softmax's WG3 wait).
        L_qk.append(_sub(col(QK_SELF, k), col(ISSUE_P, k)))
        L_pv.append(_sub(col(PV_SELF, k), col(ISSUE_O, k)))

    lo, hi = trim, max(trim + 1, n - trim)
    sl = slice(lo, hi)
    # Split T_SMlate by the data-dependent rescale bit so the model gets the two
    # platform-dependent cost factors directly:
    #   T_SMlate_norsc  = base               (no rescale_O)
    #   T_SMlate_rsc    = base + dT_rescale  (rescale_O ran)
    # The per-block rescale[] bitmap itself is data-determined and platform-invariant
    # (see docs/perf_model/flashmla_small_topk_thor_vs_b200.md): collect once, reuse.
    sm_norsc = [T_SMlate[k] for k in range(lo, hi) if not rescale[k] and T_SMlate[k] is not None]
    sm_rsc = [T_SMlate[k] for k in range(lo, hi) if rescale[k] and T_SMlate[k] is not None]
    agg = {
        "n_blk": n,
        "II": median(II[sl]),
        "qk_occ": median(qk_occ[sl]),
        "pv_occ": median(pv_occ[sl]),
        "T_SMa": median(T_SMa[sl]),
        "T_SMlate": median(T_SMlate[sl]),
        "T_SMlate_norsc": median(sm_norsc),
        "T_SMlate_rsc": median(sm_rsc),
        "T_KVwait": median(T_KV[sl]),
        "slack1": median(slack1[sl]),
        "slack3": median(slack3[sl]),
        "obs_QK": median(obs_QK[sl]),
        "obs_PV": median(obs_PV[sl]),
        "rescale_frac": sum(rescale[lo:hi]) / max(1, hi - lo),
        # Portable artifact: per-inner-block rescale bitmap (data-dependent, platform-invariant).
        "did_rescale": [int(x) for x in rescale[:n]],
        # Deep decomposition of II (FLASHMLA_PROF_DEEP). None unless built with it.
        "env1_wait": median(env1_wait[sl]),
        "QK_issue": median(QK_issue[sl]),
        "env3_wait": median(env3_wait[sl]),
        "PV_issue": median(PV_issue[sl]),
        # Validation: softmax block-time on the MMA-completion barriers (>0 => completion-limited).
        "qk_wait": median(qk_wait[sl]),
        "sv_wait": median(sv_wait[sl]),
        # W8-observed MMA-completion latency via suspending wait (FLASHMLA_PROF_MMA_LAT).
        "L_qk": median(L_qk[sl]),
        "L_pv": median(L_pv[sl]),
    }
    # residual = II - (all measured sub-segments). Captures umma_arrive/commit, rs.update,
    # loop tail, tensor-descriptor setup, tcgen05 fences -- i.e. fixed per-block overhead.
    _parts = [agg["env1_wait"], agg["T_KVwait"], agg["QK_issue"], agg["env3_wait"], agg["PV_issue"]]
    agg["residual"] = (agg["II"] - sum(_parts)) if (agg["II"] is not None and all(p is not None for p in _parts)) else None
    series = dict(II=II, qk_occ=qk_occ, pv_occ=pv_occ, T_SMa=T_SMa,
                  T_SMlate=T_SMlate, T_KVwait=T_KV, slack1=slack1, slack3=slack3,
                  rescale=rescale)
    return agg, series


def classify(agg, gate_thresh=0.08):
    """Resource (TC, Fig A) vs RecMII (Fig B). Based on whether W8's next-MMA issue is
    gated by a softmax recurrence edge (slack ~ 0) or has comfortable margin (TC/KV bound)."""
    II, s1, s3 = agg["II"], agg["slack1"], agg["slack3"]
    if None in (II, s1, s3) or II == 0:
        return {"verdict": "no-data", "g1": None, "g3": None, "binding": None}
    g1, g3 = s1 / II, s3 / II   # fractional margin on each recurrence edge
    binding = "env1(P-tmem)" if g1 < g3 else "env3(O-rescale)"
    if min(g1, g3) >= gate_thresh:
        verdict = "RESOURCE (Fig A: TC/KV-bound)"
        binding = "TC/KV (no softmax-edge gating)"
    elif binding == "env1(P-tmem)":
        verdict = "RecMII env1 (P-tmem single-buffer)"
    else:
        verdict = "RecMII env3 (O-rescale chain)"
    return {"verdict": verdict, "g1": g1, "g3": g3, "binding": binding}


def run_one(s_q, s_kv, topk, have_attn_sink=True, seed=0):
    p = lib.TestParam(s_q=s_q, s_kv=s_kv, topk=topk, h_q=128, h_kv=1, d_qk=512,
                      d_v=512, seed=seed, check_correctness=False, num_runs=0,
                      have_attn_sink=have_attn_sink)
    t = lib.generate_testcase(p)
    torch.cuda.synchronize()
    fmc.small_topk_prof_reset()
    _ = lib.run_flash_mla_sparse_fwd(p, t, False)
    torch.cuda.synchronize()
    buf, nblk = fmc.small_topk_prof_get()
    return buf, nblk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s_q", type=int, nargs="+", default=[1024, 2048, 4096])
    ap.add_argument("--s_kv", type=int, nargs="+",
                    default=[1024, 4096, 8192, 16384, 32768, 65536, 131072])
    ap.add_argument("--topk", type=int, default=1024)
    ap.add_argument("--out", type=str, default=str(REPO / "docs" / "perf_model" /
                                                   "flashmla_small_topk_clock64_results.json"))
    args = ap.parse_args()

    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device("cuda:0")
    torch.cuda.set_device(0)

    gpu_clock.require_locked("prof_small_topk sweep")  # hard constraint: clock must be locked

    # sanity: confirm the build is instrumented
    fmc.small_topk_prof_reset()
    _b, _n = run_one(args.s_q[0], args.s_kv[0], args.topk)
    if int(_b.abs().sum()) == 0:
        print("\033[31mERROR: prof buffer is all-zero. Was flash_mla built with "
              "FLASHMLA_PROF_SMALL_TOPK=1? Aborting.\033[0m")
        sys.exit(2)

    rows = []
    print("# All values in clock64 SM cycles (no ns conversion). qk_occ/pv_occ = W8 ISSUE "
          "windows (NOT MMA time -- qk_occ absorbs the bar_S_O_full wait); QK & PV have "
          "EQUAL FLOP (obs_QK~=obs_PV). slk1/slk3 = recurrence margin (~0 => that edge gates).")
    print(f"# Sustained TC MFU = (QK+PV theo {TC_THEO_CYC:.0f} cyc) / II vs B200 peak "
          f"({B200_BF16_FLOP_PER_CYC_PER_SM:.0f} FLOP/cyc/SM).\n")
    hdr = (f"{'s_q':>6} {'s_kv':>7} {'topk':>5} {'Nb':>3} | "
           f"{'II':>6} {'qk_occ':>6} {'pv_occ':>6} {'T_KV':>6} {'T_SMa':>6} {'T_SMl':>6} "
           f"{'slk1':>6} {'slk3':>6} | {'TCmfu':>6} {'rsc%':>4} | verdict")
    print(hdr)
    print("-" * len(hdr))
    for s_q in args.s_q:
        for s_kv in args.s_kv:
            buf, nblk = run_one(s_q, s_kv, args.topk)
            agg, series = analyze(buf, nblk)
            cls = classify(agg)

            # Sustained TC utilization: total per-block MMA work / II. The per-op
            # qk_occ/pv_occ split is barrier-polluted, so don't derive per-op MFU from it.
            tc_mfu = TC_THEO_CYC / agg["II"] if agg["II"] else None
            rec = {"s_q": s_q, "s_kv": s_kv, "topk": args.topk,
                   "agg_cycles": agg, "class": cls, "tc_mfu": tc_mfu}
            rows.append(rec)

            def f(x):
                return f"{x:6.0f}" if x is not None else "   n/a"

            def m(x):
                return f"{x*100:5.1f}%" if x is not None else "   n/a"
            print(f"{s_q:6d} {s_kv:7d} {args.topk:5d} {agg['n_blk']:3d} | "
                  f"{f(agg['II'])} {f(agg['qk_occ'])} {f(agg['pv_occ'])} "
                  f"{f(agg['T_KVwait'])} {f(agg['T_SMa'])} {f(agg['T_SMlate'])} "
                  f"{f(agg['slack1'])} {f(agg['slack3'])} | {m(tc_mfu)} "
                  f"{agg['rescale_frac']*100:4.0f} | {cls['verdict']}")

    # --- deep decomposition of II (only if built with FLASHMLA_PROF_DEEP) ---
    if rows and rows[0]["agg_cycles"].get("QK_issue") is not None:
        print("\n# II decomposition (FLASHMLA_PROF_DEEP). cyc + % of II. "
              "QKiss/PViss = MMA-issue back-pressure on W8 (TC accept rate); the rest = waits/overhead.")
        dh = (f"{'s_q':>6} {'s_kv':>7} | {'II':>6} | {'env1':>9} {'T_KV':>9} {'QKiss':>10} "
              f"{'env3':>9} {'PViss':>10} {'resid':>9} | {'TC_iss%':>7}")
        print(dh); print("-" * len(dh))
        for rec in rows:
            a = rec["agg_cycles"]; II = a["II"]
            def fp(x):
                return f"{x:5.0f}({x/II*100:3.0f}%)" if (x is not None and II) else "      n/a"
            tc_iss = ((a["QK_issue"] + a["PV_issue"]) / II) if II else None
            tc_iss_s = f"{tc_iss*100:6.1f}%" if tc_iss is not None else "    n/a"
            print(f"{rec['s_q']:6d} {rec['s_kv']:7d} | {II:6.0f} | "
                  f"{fp(a['env1_wait'])} {fp(a['T_KVwait'])} {fp(a['QK_issue'])} "
                  f"{fp(a['env3_wait'])} {fp(a['PV_issue'])} {fp(a['residual'])} | {tc_iss_s}")

        # validation of the cross-warp completion stamps obs_QK/obs_PV
        if rows[0]["agg_cycles"].get("qk_wait") is not None:
            print("\n# obs_QK/obs_PV validation: softmax block-time on each MMA-completion barrier.")
            print("#   qk_wait = QK_DONE - QK_WAIT_ENTER ; sv_wait = SV_DONE - SV_WAIT_ENTER (cyc).")
            print("#   wait >> 0  => stamp is MMA-COMPLETION-limited (softmax was already blocked)")
            print("#               => obs = true MMA latency + small mbarrier wakeup (clean).")
            print("#   wait ~ 0   => softmax ARRIVED LATE => obs reflects softmax arrival (biased).")
            has_self = rows[0]["agg_cycles"].get("L_qk") is not None
            extra = f" {'L_qk*':>7} {'L_pv*':>7} |" if has_self else ""
            vh = (f"{'s_q':>6} {'s_kv':>7} | {'qk_wait':>8} {'obs_QK':>7} | "
                  f"{'sv_wait':>8} {'obs_PV':>7} |{extra} verdict")
            print(vh); print("-" * len(vh))
            if has_self:
                print("#   L_qk*/L_pv* = MMA completion observed ON W8 via suspending wait (FLASHMLA_PROF_MMA_LAT);")
                print("#               same-warp, so obs_QK - L_qk ~= the cross-warp observation delta.")
            for rec in rows:
                a = rec["agg_cycles"]
                qw, sw = a.get("qk_wait"), a.get("sv_wait")
                ok = (qw is not None and sw is not None and qw > 50 and sw > 50)
                v = "completion-limited (obs valid)" if ok else "check (arrival-limited?)"
                def g(x):
                    return f"{x:7.0f}" if x is not None else "    n/a"
                ex = f" {g(a.get('L_qk'))} {g(a.get('L_pv'))} |" if has_self else ""
                print(f"{rec['s_q']:6d} {rec['s_kv']:7d} | {g(qw)} {g(a['obs_QK'])} | "
                      f"{g(sw)} {g(a['obs_PV'])} |{ex} {v}")

    Path(args.out).write_text(json.dumps(
        {"unit": "clock64_cycles",
         "b200_bf16_flop_per_cyc_per_sm": B200_BF16_FLOP_PER_CYC_PER_SM,
         "qk_theo_cyc": QK_THEO_CYC, "pv_theo_cyc": PV_THEO_CYC, "tc_theo_cyc": TC_THEO_CYC,
         "gpu_clock": gpu_clock.provenance(),   # clock-lock provenance for downstream verify
         "topk": args.topk, "rows": rows}, indent=2))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
