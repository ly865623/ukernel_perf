#!/usr/bin/env python3
"""
Measure the PURE QK vs PV MMA execution time (same-warp issue->retire latency) for
FlashMLA's fwd_for_small_topk prefill kernel, to settle whether the two MMAs do
equal tensor-core work (independent of pipeline / barrier phasing).

Requires flash_mla built with BOTH FLASHMLA_PROF_SMALL_TOPK=1 AND FLASHMLA_PROF_MMA_LAT=1:

  cd 3rdparty/FlashMLA
  CPATH=... CUDA_HOME=/usr/local/cuda-13.2 \
    FLASHMLA_PROF_SMALL_TOPK=1 FLASHMLA_PROF_MMA_LAT=1 FLASHMLA_SM100_CODE=110a \
    FLASH_MLA_DISABLE_SM90=1 ../../.venv/bin/python setup.py build_ext --inplace

In that build W8 issues each MMA, then waits (via a W8-private tcgen05.commit barrier)
for THAT MMA to retire and records clock64(after retire) - clock64(at issue). This
SERIALIZES the sampled cluster's tensor core, so II / qk_occ / T_KV from this build are
meaningless -- it isolates pure QK vs PV MMA latency only. Rebuild without
FLASHMLA_PROF_MMA_LAT for the normal pipelined measurements.

Why obs_QK/obs_PV (from prof_small_topk) are NOT this: those are cross-warp (W8 issues,
WG3 softmax observes "done"), so they fold in the softmax warp's barrier-arrival skew.
This probe is same-warp, so it is the true MMA execution latency.
"""
import os
import sys
import statistics
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FLASHMLA = REPO / "3rdparty" / "FlashMLA"
sys.path.insert(0, str(FLASHMLA))
sys.path.insert(0, str(FLASHMLA / "tests"))

import torch  # noqa: E402
import flash_mla  # noqa: E402
import flash_mla.cuda as fmc  # noqa: E402
import lib  # noqa: E402
import gpu_clock  # noqa: E402  (hard clock-lock constraint)

# Slot indices (keep in sync with prof_host.h). 8/9 are DURATIONS, written only when
# the kernel was built with FLASHMLA_PROF_MMA_LAT.
T_QK_PURE, T_PV_PURE = 8, 9


def run_one(s_q, s_kv, topk, trim=2):
    p = lib.TestParam(s_q=s_q, s_kv=s_kv, topk=topk, h_q=128, h_kv=1, d_qk=512, d_v=512,
                      seed=0, check_correctness=False, num_runs=0, have_attn_sink=True)
    t = lib.generate_testcase(p)
    torch.cuda.synchronize()
    fmc.small_topk_prof_reset()
    _ = lib.run_flash_mla_sparse_fwd(p, t, False)
    torch.cuda.synchronize()
    buf, nblk = fmc.small_topk_prof_get()
    b = buf.tolist()
    n = int(nblk)
    lo, hi = trim, max(trim + 1, n - trim)
    qk = [b[k][T_QK_PURE] for k in range(lo, hi) if b[k][T_QK_PURE] > 0]
    pv = [b[k][T_PV_PURE] for k in range(lo, hi) if b[k][T_PV_PURE] > 0]
    return (statistics.median(qk) if qk else None,
            statistics.median(pv) if pv else None)


def main():
    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device("cuda:0")
    torch.cuda.set_device(0)

    gpu_clock.require_locked("prof_mma_latency")  # hard constraint: clock must be locked

    buf, _ = fmc.small_topk_prof_get()
    if buf.shape[1] <= T_PV_PURE:
        print("\033[31mERROR: prof buffer has no MMA-latency slots. Build with "
              "FLASHMLA_PROF_MMA_LAT=1.\033[0m")
        sys.exit(2)

    print("# Pure MMA issue->retire latency (same warp, clock64 cyc). QK and PV equal => "
          "equal FLOP. (This build SERIALIZES the TC; II/qk_occ/T_KV are meaningless here.)")
    print(f"{'s_q':>6} {'s_kv':>7} | {'T_QK_pure':>9} {'T_PV_pure':>9} | {'QK/PV':>6}")
    print("-" * 44)
    sane = True
    for s_q in [1024, 2048, 4096]:
        for s_kv in [1024, 8192, 32768]:
            mq, mp = run_one(s_q, s_kv, 1024)
            r = mq / mp if (mq and mp) else None
            print(f"{s_q:6d} {s_kv:7d} | "
                  f"{mq:9.0f} {mp:9.0f} | {r:6.2f}" if r else
                  f"{s_q:6d} {s_kv:7d} |   n/a       n/a  |   n/a")
            if mq is None or mq < 50:   # ~0 would mean the retire barrier fired early
                sane = False
    if not sane:
        print("\n\033[33mWARN: a pure-latency reading was ~0 -- the private retire barrier "
              "may have fired before the MMA completed.\033[0m")


if __name__ == "__main__":
    main()
