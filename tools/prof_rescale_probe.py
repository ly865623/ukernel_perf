#!/usr/bin/env python3
"""
Probe the data-dependent rescale_O path of fwd_for_small_topk (prefill) and watch
whether triggering it erodes the env3 (O-rescale) recurrence margin enough to flip
the kernel from resource-bound (Fig A) to RecMII env3 (Fig B).

rescale_O fires when, for some row, a block's row-max exceeds the running max by
>6.0 in the scaled domain (cur_pi_max = rowmax(P) * sm_scale_div_log2, with
sm_scale_div_log2 = sm_scale*log2(e) = 0.721 here). The standard random testcase has
uniform K magnitude => the running max barely moves => rescale never triggers.

Here we build K whose per-token magnitude RAMPS with token index, and use ascending
indices (block k = tokens [64k, 64k+64)). So each later block introduces a larger
P-max than the running max -> should_scale_o becomes true -> rescale_O runs every
block. Sweeping the ramp strength takes rsc% from 0 -> ~100% and lets us read slk3.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FLASHMLA = REPO / "3rdparty" / "FlashMLA"
sys.path.insert(0, str(FLASHMLA))
sys.path.insert(0, str(FLASHMLA / "tests"))

import torch  # noqa: E402
import flash_mla  # noqa: E402
import flash_mla.cuda as fmc  # noqa: E402
from prof_small_topk import analyze  # noqa: E402
import gpu_clock  # noqa: E402  (hard clock-lock constraint)

B_TOPK = 64


def build_ramped(s_q, topk, ramp, d_qk=512, h_q=128, seed=0):
    """K magnitude ramps per block; ascending indices so block k uses tokens [64k,64k+64)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    s_kv = topk
    q = (torch.randn(s_q, h_q, d_qk, dtype=torch.bfloat16, device="cuda", generator=g) / 10).clamp_(-1, 1)
    base = (torch.randn(s_kv, 1, d_qk, dtype=torch.bfloat16, device="cuda", generator=g) / 10).clamp_(-1, 1)
    # per-token scale = 1 + ramp * block_index(t)
    blk = (torch.arange(s_kv, device="cuda") // B_TOPK).to(torch.float32)
    scale = (1.0 + ramp * blk).to(torch.bfloat16).view(s_kv, 1, 1)
    kv = (base * scale).to(torch.bfloat16)
    idx = torch.arange(topk, dtype=torch.int32, device="cuda").view(1, 1, topk).expand(s_q, 1, topk).contiguous()
    return q, kv, idx


def run(s_q, topk, ramp, seed=0):
    q, kv, idx = build_ramped(s_q, topk, ramp, seed=seed)
    torch.cuda.synchronize()
    fmc.small_topk_prof_reset()
    out, maxl, lse = flash_mla.flash_mla_sparse_fwd(q, kv, idx, sm_scale=0.5)
    torch.cuda.synchronize()
    buf, nblk = fmc.small_topk_prof_get()
    finite = bool(torch.isfinite(out.float()).all())
    return buf, nblk, finite


def main():
    torch.cuda.set_device(0)
    gpu_clock.require_locked("prof_rescale_probe")  # hard constraint: clock must be locked
    s_q, topk = 2048, 1024

    print(f"# rescale_O probe (ramped-K). s_q={s_q} topk={topk}. All values in clock64 cycles.")
    print("# env3 verdict uses bubble vs the ramp=0 TC floor (rescale-free II).")
    print("# (slk3 alone under-detects env3: rescale shifts ISSUE_O and S_O_full together,")
    print("#  stretching the whole loop, so the local margin stays ~constant.)\n")
    hdr = (f"{'ramp':>5} | {'II':>6} {'qk_occ':>6} {'pv_occ':>6} {'T_SMl':>6} "
           f"{'slk3':>6} {'rsc%':>4} {'fin':>4} | {'bubble':>7} | verdict")
    print(hdr); print("-" * len(hdr))
    II_base = None
    for ramp in [0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]:
        buf, nblk, finite = run(s_q, topk, ramp)
        agg, _ = analyze(buf, nblk)

        def f(x):
            return f"{x:6.0f}" if x is not None else "   n/a"
        II = agg["II"]
        if II_base is None:
            II_base = II
        bubble = (II - II_base) / II if II else 0.0
        # vs the rescale-free TC floor: >12% bubble with rescale active => env3-bound
        if bubble > 0.12 and agg["rescale_frac"] > 0.2:
            verdict = "RecMII env3 (O-rescale) -- Fig B"
        elif bubble > 0.12:
            verdict = "bubble (non-rescale: env1/KV?)"
        else:
            verdict = "RESOURCE (Fig A: TC-bound)"
        print(f"{ramp:5.0f} | {f(II)} {f(agg['qk_occ'])} {f(agg['pv_occ'])} "
              f"{f(agg['T_SMlate'])} {f(agg['slack3'])} {agg['rescale_frac']*100:4.0f} "
              f"{str(finite):>4} | {bubble*100:6.1f}% | {verdict}")


if __name__ == "__main__":
    main()
