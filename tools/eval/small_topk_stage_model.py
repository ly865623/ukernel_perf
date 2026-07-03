#!/usr/bin/env python3
"""
Evaluate the FlashMLA fwd_for_small_topk stage performance model.

The model follows docs/perf_model/flashmla_small_topk_stage_model.md:

    Screening lower bound:
      II = max(ResMII, RecMII)
      ResMII = max(T_TC_step, T_mem_step, T_WG3_step, T_index_mask)
      RecMII = max(
        T_QK_path + T_SMa,
        T_PV_path + T_SMlate,
        T_PV_path + T_SMb,
        (T_G_latency + T_QK_path + T_PV_path) / NUM_K_BUFS,
      )

    Trace model:
      max-plus recurrence over W8, WG3, WG1, W9 events. This is the default
      prediction because it captures QK/SMa/rescale/PV mutual backpressure.

It can consume the JSON files emitted by tools/prof_small_topk.py, or evaluate
manual workloads from platform presets plus command-line overrides.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


REPO = Path(__file__).resolve().parents[2]
DEFAULT_PM = REPO / "docs" / "perf_model"

# Kernel constants for fwd_for_small_topk/head128 prefill.
H_Q = 128
B_TOPK = 64
D_Q = 512
D_K = 512
D_V = 512
BF16_BYTES = 2
F32_BYTES = 4
INT32_BYTES = 4
NUM_K_BUFS = 4

# Per-cluster byte accounting.
KV_BYTES_PER_BLOCK = B_TOPK * D_K * BF16_BYTES              # 64 KiB
INDEX_BYTES_PER_BLOCK = 2 * B_TOPK * INT32_BYTES           # both CTAs load indices
Q_BYTES_PER_TILE = H_Q * D_Q * BF16_BYTES                  # 128 KiB
O_BYTES_PER_TILE = H_Q * D_V * BF16_BYTES                  # 128 KiB
LSE_AUX_BYTES_PER_TILE = H_Q * 2 * F32_BYTES               # lse + max_logits

DEFAULT_S_Q_SWEEP = [1024, 2048, 4096]
DEFAULT_S_KV_SWEEP = [1024, 4096, 8192, 16384, 65536, 131072]


@dataclass(frozen=True)
class Platform:
    name: str
    sm_count: int
    clock_ghz: float
    bw_eff_gbps: float
    tc_issue_cyc: float
    qk_issue_cyc: float
    pv_issue_cyc: float
    tc_step_cyc: float
    qk_path_cyc: float
    pv_path_cyc: float
    t_sma_cyc: float
    t_sm_tail_cyc: float
    t_sm_tail_rsc_cyc: float
    t_sm_late_base_cyc: float
    t_sm_late_rsc_cyc: float
    t_smb_cyc: float
    t_g_latency_cyc: float = 0.0
    t_kv_wait_cyc: float = 0.0
    t_index_mask_cyc: float = 0.0
    t_p_empty_ready_cyc: float = 0.0
    t_s_o_full_ready_cyc: float = 0.0
    t_kv_expect_ready_cyc: float = 0.0
    t_kv_empty_arrive_cyc: float = 0.0

    @property
    def max_active_clusters(self) -> int:
        # This kernel uses 2-SM clusters.
        return max(1, self.sm_count // 2)


PLATFORM_PRESETS: dict[str, Platform] = {
    # B200 TC-bound baseline from docs/perf_model/flashmla_small_topk_clock64_results.md.
    # bw_eff_gbps is an effective aggregate bandwidth knob, not the marketing peak.
    "b200": Platform(
        name="b200",
        sm_count=148,
        clock_ghz=1.200,   # LOCKED clock per gpu_clock.py policy (B200 -> 1200 MHz).
                           # cycle-domain presets below are clock-independent (compute cycles).
        bw_eff_gbps=8000.0,
        tc_issue_cyc=1032.0,    # isolated W8 issue_P;issue_O local primitive
        qk_issue_cyc=564.0,
        pv_issue_cyc=468.0,
        tc_step_cyc=1951.0,    # II median, GPU2 @ locked 1200 MHz (clock64_results.md)
        qk_path_cyc=1411.0,    # obs_QK
        pv_path_cyc=1506.0,    # obs_PV
        t_sma_cyc=136.0,
        t_sm_tail_cyc=1000.0,
        t_sm_tail_rsc_cyc=1000.0,
        t_sm_late_base_cyc=196.0,
        t_sm_late_rsc_cyc=870.0,   # from §5.5 rescale ramp (not re-collected this run)
        t_smb_cyc=196.0,
    ),
    # Thor aggregate effective bandwidth is the measured random-gather value at
    # roughly 10 active clusters, not LPDDR5X peak.
    "thor": Platform(
        name="thor",
        sm_count=20,
        clock_ghz=1.197,   # LOCKED clock per gpu_clock.py policy (Thor -> 1197 MHz).
        bw_eff_gbps=106.0,
        tc_issue_cyc=1032.0,
        qk_issue_cyc=564.0,
        pv_issue_cyc=468.0,
        tc_step_cyc=1755.0,
        qk_path_cyc=825.0,
        pv_path_cyc=825.0,
        t_sma_cyc=165.0,
        t_sm_tail_cyc=1000.0,
        t_sm_tail_rsc_cyc=1000.0,
        t_sm_late_base_cyc=190.0,
        t_sm_late_rsc_cyc=920.0,
        t_smb_cyc=190.0,
    ),
    # Same pipeline behavior as B200 by default. Override sm_count, clock, or
    # bandwidth for GB200/B300-like or internal B200-like targets.
    "b200-like": Platform(
        name="b200-like",
        sm_count=148,
        clock_ghz=1.200,   # locked-clock baseline; override --clock-ghz for other targets
        bw_eff_gbps=8000.0,
        tc_issue_cyc=1032.0,
        qk_issue_cyc=564.0,
        pv_issue_cyc=468.0,
        tc_step_cyc=1810.0,
        qk_path_cyc=1224.0,
        pv_path_cyc=1340.0,
        t_sma_cyc=160.0,
        t_sm_tail_cyc=1000.0,
        t_sm_tail_rsc_cyc=1000.0,
        t_sm_late_base_cyc=190.0,
        t_sm_late_rsc_cyc=870.0,
        t_smb_cyc=190.0,
    ),
}


@dataclass
class StageInputs:
    s_q: int
    s_kv: int
    topk: int
    n_blk: int
    active_clusters: int
    observed_ii_cyc: float | None
    t_tc_issue_cyc: float
    t_qk_issue_cyc: float
    t_pv_issue_cyc: float
    t_tc_step_cyc: float
    t_mem_step_cyc: float
    t_kernel_mem_step_cyc: float
    t_index_mask_cyc: float
    t_qk_path_cyc: float
    t_pv_path_cyc: float
    t_sma_cyc: float
    t_sm_tail_cyc: float
    t_sm_tail_base_cyc: float
    t_sm_tail_rsc_cyc: float
    t_sm_late_base_cyc: float
    t_sm_late_rsc_cyc: float
    t_sm_late_cyc: float
    t_smb_cyc: float
    t_g_latency_cyc: float
    t_kv_wait_cyc: float
    t_p_empty_ready_cyc: float
    t_s_o_full_ready_cyc: float
    t_kv_expect_ready_cyc: float
    t_kv_empty_arrive_cyc: float
    fill_cyc: float
    drain_cyc: float
    mem_source: str
    kernel_mem_source: str
    kernel_kv_s_q_used: int | None
    kernel_kv_iters_used: int | None
    tile_io_mode: str
    did_rescale: list[int]


@dataclass
class ModelResult:
    platform: str
    s_q: int
    s_kv: int
    topk: int
    n_blk: int
    active_clusters: int
    waves: list[int]
    res_tc_cyc: float
    res_mem_cyc: float
    kernel_mem_cyc: float
    res_wg3_cyc: float
    res_index_cyc: float
    rec1_p_tmem_cyc: float
    rec3_o_rescale_cyc: float
    rec4_s_buffer_cyc: float
    rec2_kv_latency_cyc: float
    res_mii_cyc: float
    rec_mii_cyc: float
    screening_ii_cyc: float
    trace_ii_cyc: float
    trace_w8_wait_pempty_cyc: float
    trace_w8_wait_kv_cyc: float
    trace_w8_wait_sofull_cyc: float
    trace_wg3_wait_qk_cyc: float
    trace_wg3_wait_sv_cyc: float
    ii_pred_cyc: float
    ii_observed_cyc: float | None
    ii_error_pct: float | None
    bottleneck: str
    regime: str
    tile_cyc: float
    tile_us: float
    kernel_cyc: float
    kernel_us: float
    baseline_kernel_us: float | None
    kernel_error_pct: float | None
    kernel_abs_error_pct: float | None
    mem_source: str
    kernel_mem_source: str
    kernel_kv_s_q_used: int | None
    kernel_kv_iters_used: int | None
    tile_io_mode: str


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def finite_or_none(x: Any) -> float | None:
    if x is None:
        return None
    try:
        y = float(x)
    except (TypeError, ValueError):
        return None
    return y if math.isfinite(y) else None


def cycles_from_bytes(nbytes: float, platform: Platform, active_clusters: int,
                      bw_eff_gbps: float | None = None) -> float:
    bw = platform.bw_eff_gbps if bw_eff_gbps is None else bw_eff_gbps
    if nbytes <= 0:
        return 0.0
    if bw <= 0:
        return math.inf
    # bw_eff_gbps is aggregate GB/s. clock_ghz is cycles/ns.
    # cycles = active_clusters * bytes / (GB/s * 1e9) * (GHz * 1e9)
    return active_clusters * nbytes * platform.clock_ghz / bw


def effective_tile_io_mode(mode: str, n_blk: int, auto_threshold: int) -> str:
    if mode != "auto":
        return mode
    return "per-block" if n_blk <= auto_threshold else "fill-drain"


def memory_bytes_for_mode(mode: str, n_blk: int, auto_threshold: int) -> tuple[float, float, float, str]:
    eff = effective_tile_io_mode(mode, n_blk, auto_threshold)
    per_block = KV_BYTES_PER_BLOCK + INDEX_BYTES_PER_BLOCK
    fill = 0.0
    drain = 0.0
    if eff == "per-block":
        per_block += (Q_BYTES_PER_TILE + O_BYTES_PER_TILE + LSE_AUX_BYTES_PER_TILE) / max(1, n_blk)
    elif eff == "fill-drain":
        fill += Q_BYTES_PER_TILE
        drain += O_BYTES_PER_TILE + LSE_AUX_BYTES_PER_TILE
    elif eff == "ignore":
        pass
    else:
        raise ValueError(f"unknown tile I/O mode: {mode}")
    return per_block, fill, drain, eff


def wave_active_counts(s_q: int, platform: Platform, active_override: int | None) -> list[int]:
    max_active = active_override or platform.max_active_clusters
    max_active = max(1, min(max_active, s_q))
    counts: list[int] = []
    remaining = s_q
    while remaining > 0:
        cur = min(max_active, remaining)
        counts.append(cur)
        remaining -= cur
    return counts


def platform_from_args(args: argparse.Namespace, input_path: Path | None) -> Platform:
    name = args.platform
    if name == "auto":
        text = str(input_path or "").lower()
        name = "thor" if "thor" in text else "b200"
    base = PLATFORM_PRESETS[name]
    values = asdict(base)
    values["name"] = name
    for arg_name, field_name in [
        ("sm_count", "sm_count"),
        ("clock_ghz", "clock_ghz"),
        ("bw_eff_gbps", "bw_eff_gbps"),
        ("tc_issue_cyc", "tc_issue_cyc"),
        ("qk_issue_cyc", "qk_issue_cyc"),
        ("pv_issue_cyc", "pv_issue_cyc"),
        ("tc_step_cyc", "tc_step_cyc"),
        ("qk_path_cyc", "qk_path_cyc"),
        ("pv_path_cyc", "pv_path_cyc"),
        ("t_sma_cyc", "t_sma_cyc"),
        ("t_sm_tail_cyc", "t_sm_tail_cyc"),
        ("t_sm_tail_rsc_cyc", "t_sm_tail_rsc_cyc"),
        ("t_sm_late_base_cyc", "t_sm_late_base_cyc"),
        ("t_sm_late_rsc_cyc", "t_sm_late_rsc_cyc"),
        ("t_smb_cyc", "t_smb_cyc"),
        ("t_g_latency_cyc", "t_g_latency_cyc"),
        ("kv_wait_cyc", "t_kv_wait_cyc"),
        ("index_mask_cyc", "t_index_mask_cyc"),
        ("p_empty_ready_cyc", "t_p_empty_ready_cyc"),
        ("s_o_full_ready_cyc", "t_s_o_full_ready_cyc"),
        ("kv_expect_ready_cyc", "t_kv_expect_ready_cyc"),
        ("kv_empty_arrive_cyc", "t_kv_empty_arrive_cyc"),
    ]:
        val = getattr(args, arg_name)
        if val is not None:
            values[field_name] = val
    return Platform(**values)


def platform_from_stages(stages_path: Path, base: Platform,
                         args: argparse.Namespace) -> tuple[Platform, dict[str, Any]]:
    """Build a Platform whose stage-timing fields come from the measured stage ukernels
    (measure_stages.py json). sm_count/clock/bw stay from the `base` preset (hardware constants).
    Mapping = docs/perf_model/flashmla_small_topk_stage_model.md §5/§6:
      T_TC_step  <- tc_issue + tc_barrier primitives (never tc_step)
      T_QK/PV_path <- qk/pv_mma source-faithful WG3 observed completion path
      T_SMa / T_SMlate(base|rsc) <- softmax barrier sub-segments
      T_G_latency <- kv_gather ; fill/drain <- qload_utccp / epilogue (set in main).
    """
    sj = json.loads(Path(stages_path).read_text())
    if sj.get("valid_for_prediction") is False:
        reason = sj.get("invalid_reason", "stage JSON marked invalid")
        raise ValueError(f"{stages_path} is not valid for prediction: {reason}")
    st = sj["stages"]
    v = asdict(base)
    v["name"] = f"{base.name}_stages"

    # Strong modeling constraint: tc_step is an integration probe too close to
    # the source kernel, so it is never read here even if present in old JSON.
    tc_issue_stage = st.get("tc_issue", {})
    tc_barrier = st.get("tc_barrier", {})
    qk_thru = float(st["qk_mma"]["throughput"])
    pv_thru = float(st["pv_mma"]["throughput"])

    def barrier_value(name: str) -> float:
        return float(tc_barrier.get(f"{name}_cont") or tc_barrier.get(name) or 0.0)

    qk_arrive = barrier_value("qk_done_arrive")
    sv_arrive = barrier_value("sv_done_arrive")
    mode = getattr(args, "tc_issue_mode", "auto")
    if mode in ("auto", "env-cont"):
        suffix_order = ("env_cont", "env", "cont", "")
    elif mode == "contended":
        suffix_order = ("cont", "", "env", "env_cont")
    elif mode == "solo":
        suffix_order = ("", "cont", "env", "env_cont")
    else:
        # env prefers the source-ordered W8+WG3 feedback path without the
        # finite source-role background used by auto/env-cont.
        suffix_order = ("env", "", "cont", "env_cont")

    def issue_key(base_name: str, suffix: str) -> str:
        return f"{base_name}_{suffix}" if suffix else base_name

    def issue_value(base_name: str, fallback: float) -> tuple[float, str]:
        for suffix in suffix_order:
            key = issue_key(base_name, suffix)
            val = tc_issue_stage.get(key)
            if val is not None:
                return float(val), key
        return float(fallback), "fallback"

    qk_issue, qk_issue_key = issue_value("qk_issue_window", qk_thru + qk_arrive)
    pv_issue, pv_issue_key = issue_value("pv_issue_window", pv_thru + sv_arrive)
    tc_issue, tc_issue_key = issue_value("tc_issue_step", qk_issue + pv_issue)
    use_env_issue = "_env" in tc_issue_key
    v["tc_issue_cyc"] = tc_issue
    v["qk_issue_cyc"] = qk_issue
    v["pv_issue_cyc"] = pv_issue

    # Add ready-side W8 barrier primitives that are not part of tc_issue_stage.
    # qk_done_arrive/sv_done_arrive are already included in the issue windows.
    v["t_p_empty_ready_cyc"] = barrier_value("p_empty_ready")
    v["t_s_o_full_ready_cyc"] = barrier_value("s_o_full_ready")
    v["t_kv_expect_ready_cyc"] = barrier_value("kv_expect_ready")
    v["t_kv_empty_arrive_cyc"] = barrier_value("kv_empty_arrive")
    ready_overhead = (
        v["t_p_empty_ready_cyc"]
        + v["t_s_o_full_ready_cyc"]
        + v["t_kv_expect_ready_cyc"]
        + v["t_kv_empty_arrive_cyc"]
    )
    v["tc_step_cyc"] = tc_issue if use_env_issue else tc_issue + ready_overhead
    def mma_completion_path(mma_stage: dict[str, Any]) -> float:
        for key in ("obs_src_env", "obs_wg3_env", "obs_env", "obs_iso", "obs_cont"):
            if mma_stage.get(key) is not None:
                return float(mma_stage[key])
        raise KeyError("qk_mma/pv_mma stage JSON lacks obs_src_env/obs_wg3_env/obs_env/obs_iso/obs_cont")

    v["qk_path_cyc"] = mma_completion_path(st["qk_mma"])
    v["pv_path_cyc"] = mma_completion_path(st["pv_mma"])
    v["t_sma_cyc"] = float(st["softmax"]["t_sma"])
    v["t_sm_late_base_cyc"] = float(st["softmax"]["t_smlate_base"])
    v["t_sm_late_rsc_cyc"] = float(st["softmax"]["t_smlate_rsc"])
    v["t_sm_tail_cyc"] = float(
        st["softmax"].get("t_smtail_base")
        or max(0.0, float(st["softmax"]["steady"]) - v["t_sma_cyc"] - v["t_sm_late_base_cyc"])
    )
    v["t_sm_tail_rsc_cyc"] = float(st["softmax"].get("t_smtail_rsc") or v["t_sm_tail_cyc"])
    v["t_smb_cyc"] = float(st["softmax"]["t_smlate_base"])
    v["t_g_latency_cyc"] = float(st["kv_gather"]["gather"])
    v["t_kv_wait_cyc"] = float(st["kv_gather"].get("w8_kv_wait") or 0.0)
    if "index_mask" in st:
        v["t_index_mask_cyc"] = float(st["index_mask"]["index_mask"])
    return Platform(**v), st


def load_profile(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    data = json.loads(path.read_text())
    rows = data.get("rows", [])
    if not isinstance(rows, list):
        raise ValueError(f"{path} does not contain a list at key 'rows'")
    # Clock-lock provenance check: this model is pure host-side (no kernel run, so no
    # require_locked here) -- but the data it consumes must have been collected with the
    # GPU clock locked (gpu_clock.py policy). Surface that from the profiler stamp.
    gc = data.get("gpu_clock")
    if gc is None:
        print(f"\033[33m[clock] WARN: {path.name} has no gpu_clock provenance -- "
              f"likely collected before the clock-lock policy (boost clock); "
              f"wall-clock derived numbers may not be reproducible.\033[0m", file=sys.stderr)
    elif not gc.get("locked"):
        print(f"\033[31m[clock] WARN: {path.name} was collected UNLOCKED "
              f"(target {gc.get('target_mhz')} MHz, current {gc.get('current_mhz')} MHz) -- "
              f"not valid for the record; re-collect with the clock locked.\033[0m", file=sys.stderr)
    return data, rows


def audit_profile_prediction_inputs(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Report profile-side stage/profiler fields that are intentionally ignored.

    The input profile is an evaluation workload, not a prediction input source.
    Keeping this audit in the output makes accidental future leakage easier to spot.
    """
    forbidden = [
        "T_KVwait", "obs_QK", "obs_PV", "T_SMa", "T_SMlate", "T_SMlate_norsc",
        "T_SMlate_rsc", "rescale_frac", "did_rescale",
    ]
    present = sorted({
        key
        for row in rows
        for key in (row.get("agg_cycles") or {}).keys()
        if key in forbidden
    })
    return {
        "policy": "ignored_for_prediction",
        "allowed_profile_fields": ["s_q", "s_kv", "topk", "agg_cycles.II"],
        "ignored_profile_prediction_like_fields_present": present,
    }


def pick(default: float, override: float | None) -> float:
    if override is not None:
        return float(override)
    return float(default)


def load_stage_rescale_patterns(stages_path: Path | None) -> dict[tuple[int, int, int], list[int]]:
    if stages_path is None:
        return {}
    data = json.loads(Path(stages_path).read_text())
    signals = data.get("workload_signals") or {}
    patterns = signals.get("rescale_patterns") or data.get("rescale_patterns") or {}
    if not patterns.get("available", True):
        return {}
    rows = patterns.get("rows") or []
    out: dict[tuple[int, int, int], list[int]] = {}
    for rec in rows:
        if "did_rescale" not in rec:
            continue
        key = (int(rec["s_q"]), int(rec["s_kv"]), int(rec["topk"]))
        out[key] = [1 if int(x) else 0 for x in rec["did_rescale"]]
    return out


def load_stage_kv_gather_by_s_kv(stages_path: Path | None) -> dict[int, dict[str, Any]]:
    if stages_path is None:
        return {}
    data = json.loads(Path(stages_path).read_text())
    kv = ((data.get("stages") or {}).get("kv_gather") or {})
    rows = kv.get("by_s_kv") or []
    out: dict[int, dict[str, Any]] = {}
    for rec in rows:
        if rec.get("s_kv") is None or rec.get("gather") is None:
            continue
        s_kv = int(rec["s_kv"])
        out[s_kv] = {
            "gather": float(rec["gather"]),
            "w8_kv_wait": float(rec.get("w8_kv_wait") or 0.0),
            "env_kv_wait": float(rec.get("env_kv_wait") or 0.0),
            "env_tc_kv_wait": float(rec.get("env_tc_kv_wait") or 0.0),
        }
    warm_rows = kv.get("warm_by_s_kv") or []
    for rec in warm_rows:
        if rec.get("s_kv") is None:
            continue
        s_kv = int(rec["s_kv"])
        dst = out.setdefault(s_kv, {})
        for key in ("gather", "w8_kv_wait", "env_kv_wait", "env_tc_kv_wait"):
            if rec.get(key) is not None:
                dst[f"warm_{key}"] = float(rec[key])
        if kv.get("warm_iters") is not None:
            dst["warm_iters"] = int(kv["warm_iters"])
    for warm in kv.get("warm_by_s_q") or []:
        if warm.get("s_q") is None:
            continue
        warm_s_q = int(warm["s_q"])
        warm_iters = int(warm.get("iters") or warm.get("n_iters") or 0)
        for rec in warm.get("by_s_kv") or []:
            if rec.get("s_kv") is None:
                continue
            s_kv = int(rec["s_kv"])
            dst = out.setdefault(s_kv, {})
            by_s_q = dst.setdefault("warm_by_s_q", {})
            by_s_q[warm_s_q] = {
                "s_q": warm_s_q,
                "iters": warm_iters,
                "gather": float(rec.get("gather") or 0.0),
                "w8_kv_wait": float(rec.get("w8_kv_wait") or 0.0),
                "env_kv_wait": float(rec.get("env_kv_wait") or 0.0),
                "env_tc_kv_wait": float(rec.get("env_tc_kv_wait") or 0.0),
            }
    return out


def resolve_baseline_path(args: argparse.Namespace) -> Path | None:
    if args.baseline is not None:
        return args.baseline
    if args.no_baseline_auto:
        return None
    if args.stages is not None and args.stages.exists():
        try:
            data = json.loads(args.stages.read_text())
        except Exception:
            data = {}
        device = data.get("device")
        mhz = (data.get("gpu_clock") or {}).get("target_mhz")
        if device and mhz:
            candidate = REPO / "tools" / "baseline" / "result" / f"{device}_{mhz}Mhz.json"
            if candidate.exists():
                return candidate
    platform_name = args.platform
    if platform_name == "auto" and args.input:
        platform_name = "thor" if "thor" in str(args.input).lower() else "b200"
    default_mhz = 1197 if platform_name == "thor" else 1200
    candidate = REPO / "tools" / "baseline" / "result" / f"{platform_name}_{default_mhz}Mhz.json"
    return candidate if candidate.exists() else None


def load_baseline_kernel_us(path: Path | None) -> dict[tuple[int, int, int], float]:
    if path is None:
        return {}
    data = json.loads(path.read_text())
    rows = data.get("rows", data if isinstance(data, list) else [])
    if not isinstance(rows, list):
        raise ValueError(f"{path} does not contain baseline rows")
    out: dict[tuple[int, int, int], float] = {}
    for rec in rows:
        if not isinstance(rec, dict):
            continue
        lat = finite_or_none(
            rec.get("kernel_us")
            if rec.get("kernel_us") is not None
            else rec.get("lat_us")
            if rec.get("lat_us") is not None
            else rec.get("median_us")
        )
        if lat is None:
            continue
        try:
            key = (int(rec["s_q"]), int(rec["s_kv"]), int(rec.get("topk", 1024)))
        except (KeyError, TypeError, ValueError):
            continue
        out[key] = lat
    return out


def attach_baseline(results: list[ModelResult],
                    baseline: dict[tuple[int, int, int], float]) -> None:
    for result in results:
        base_us = baseline.get((result.s_q, result.s_kv, result.topk))
        result.baseline_kernel_us = base_us
        if base_us and base_us > 0:
            err = (result.kernel_us - base_us) / base_us * 100.0
            result.kernel_error_pct = err
            result.kernel_abs_error_pct = abs(err)
        else:
            result.kernel_error_pct = None
            result.kernel_abs_error_pct = None


def select_stage_kv_gather(args: argparse.Namespace, s_kv: int) -> tuple[dict[str, Any] | None, str]:
    table = getattr(args, "stage_kv_gather_by_s_kv", {})
    if not table:
        return None, "none"
    s_kv = int(s_kv)
    if s_kv in table:
        return table[s_kv], f"stage:kv_gather_by_s_kv[{s_kv}]"
    nearest = min(table, key=lambda x: abs(int(x) - s_kv))
    return table[nearest], f"stage:kv_gather_by_s_kv_nearest[{nearest}]"


def select_stage_kv_warm(stage_kv: dict[str, Any] | None,
                         s_q: int) -> tuple[dict[str, Any] | None, str]:
    if not stage_kv:
        return None, "none"
    by_s_q = stage_kv.get("warm_by_s_q") or {}
    if by_s_q:
        if int(s_q) in by_s_q:
            return by_s_q[int(s_q)], f"stage:kv_gather_warm_s_q[{int(s_q)}]"
        nearest = min(by_s_q, key=lambda x: abs(int(x) - int(s_q)))
        return by_s_q[nearest], f"stage:kv_gather_warm_s_q_nearest[{nearest}]"
    if stage_kv.get("warm_env_kv_wait") is not None or stage_kv.get("warm_gather") is not None:
        return {
            "s_q": None,
            "iters": stage_kv.get("warm_iters"),
            "gather": stage_kv.get("warm_gather"),
            "w8_kv_wait": stage_kv.get("warm_w8_kv_wait"),
            "env_kv_wait": stage_kv.get("warm_env_kv_wait"),
            "env_tc_kv_wait": stage_kv.get("warm_env_tc_kv_wait"),
        }, "stage:kv_gather_warm_legacy"
    return None, "none"


def stage_rescale_bitmap(args: argparse.Namespace, s_q: int, s_kv: int, topk: int) -> list[int] | None:
    patterns = getattr(args, "stage_rescale_patterns", {})
    return patterns.get((int(s_q), int(s_kv), int(topk)))


def rescale_bitmap(n_blk: int, frac_override: float | None,
                   stage_bitmap: list[int] | None = None) -> list[int]:
    # Full-kernel profile did_rescale/rescale_frac is analysis-only and must not
    # feed prediction. Priority:
    #   1. explicit CLI scenario override (--rescale-frac)
    #   2. workload_signals.rescale_patterns from --stages (DID_RESCALE bits only)
    #   3. no-rescale fallback
    if frac_override is not None:
        frac = max(0.0, min(1.0, float(frac_override)))
        # Evenly distribute rescale blocks so phase-sensitive trace runs are not
        # biased by clustering all rescale events at the beginning.
        return [1 if int((i + 1) * frac) > int(i * frac) else 0 for i in range(n_blk)]
    if stage_bitmap is not None:
        bits = [1 if int(x) else 0 for x in stage_bitmap[:n_blk]]
        if len(bits) < n_blk:
            bits.extend([0] * (n_blk - len(bits)))
        return bits
    return [0] * n_blk


def row_topk(root: dict[str, Any], row: dict[str, Any], args: argparse.Namespace) -> int:
    if row.get("topk") is not None:
        return int(row["topk"])
    if root.get("topk") is not None:
        return int(root["topk"])
    return int(args.topk)


def mem_step_for_active(stage: StageInputs, platform: Platform, active_clusters: int,
                        args: argparse.Namespace, *, kernel: bool = False) -> tuple[float, str]:
    per_block_bytes, _, _, _ = memory_bytes_for_mode(
        args.tile_io_mode, stage.n_blk, args.tile_io_auto_nblk
    )
    bw_step = cycles_from_bytes(per_block_bytes, platform, active_clusters)
    if kernel:
        source = args.kernel_mem_source
        if source == "same":
            return stage.t_mem_step_cyc, f"same:{stage.mem_source}"
        if source == "bandwidth":
            return bw_step, "kernel:bandwidth"
        if source == "stage-kv-warm":
            return stage.t_kernel_mem_step_cyc, stage.kernel_mem_source
        if source == "stage-kv":
            return stage.t_mem_step_cyc, "kernel:stage:kv_gather_cold"
        if getattr(args, "stage_kv_gather_by_s_kv", {}):
            return stage.t_kernel_mem_step_cyc, stage.kernel_mem_source
        return bw_step, "kernel:auto:bandwidth"

    if args.mem_source == "bandwidth":
        return bw_step, "bandwidth"

    if args.mem_source == "stage-kv":
        return stage.t_mem_step_cyc, "stage:kv_gather"

    if getattr(args, "stage_kv_gather_by_s_kv", {}):
        return stage.t_mem_step_cyc, "auto:stage:kv_gather"

    # auto without per-s_kv stage data falls back to the prediction-only
    # bandwidth delivery period. Full-kernel T_KVwait is never read from profile
    # JSON.
    return bw_step, "auto:bandwidth"


def build_stage_inputs(root: dict[str, Any], row: dict[str, Any], platform: Platform,
                       args: argparse.Namespace, tc_step_calibrated: float) -> StageInputs:
    agg = row.get("agg_cycles", {})
    topk = row_topk(root, row, args)
    n_blk = ceil_div(topk, B_TOPK)
    s_q = int(row["s_q"])
    s_kv = int(row["s_kv"])
    active = args.active_clusters or min(s_q, platform.max_active_clusters)

    observed_ii = finite_or_none(agg.get("II"))
    t_tc_step = float(args.tc_step_cyc) if args.tc_step_cyc is not None else tc_step_calibrated
    t_tc_issue = pick(platform.tc_issue_cyc, args.tc_issue_cyc)
    t_qk_issue = pick(platform.qk_issue_cyc, args.qk_issue_cyc)
    t_pv_issue = pick(platform.pv_issue_cyc, args.pv_issue_cyc)

    t_sma = pick(platform.t_sma_cyc, args.t_sma_cyc)
    tail_base = pick(platform.t_sm_tail_cyc, args.t_sm_tail_cyc)
    tail_rsc = pick(platform.t_sm_tail_rsc_cyc, args.t_sm_tail_rsc_cyc)
    base = pick(platform.t_sm_late_base_cyc, args.t_sm_late_base_cyc)
    rsc = pick(platform.t_sm_late_rsc_cyc, args.t_sm_late_rsc_cyc)
    stage_bitmap = stage_rescale_bitmap(args, s_q, s_kv, topk)
    did_rescale = rescale_bitmap(n_blk, args.rescale_frac, stage_bitmap)
    rescale_frac = sum(did_rescale) / len(did_rescale) if did_rescale else 0.0
    t_sm_tail = tail_base + rescale_frac * (tail_rsc - tail_base)
    t_sm_late = base + rescale_frac * (rsc - base)

    t_qk_path = pick(platform.qk_path_cyc, args.qk_path_cyc)
    t_pv_path = pick(platform.pv_path_cyc, args.pv_path_cyc)
    t_smb = pick(platform.t_smb_cyc, args.t_smb_cyc)
    stage_kv, _stage_kv_source = select_stage_kv_gather(args, s_kv)
    stage_kv_warm, stage_kv_warm_source = select_stage_kv_warm(stage_kv, s_q)
    stage_gather = stage_kv["gather"] if stage_kv else platform.t_g_latency_cyc
    stage_kv_wait = stage_kv["w8_kv_wait"] if stage_kv else platform.t_kv_wait_cyc
    stage_env_wait = (stage_kv.get("env_kv_wait") if stage_kv else None) or 0.0
    stage_warm_gather = (
        (stage_kv_warm.get("gather") if stage_kv_warm else None)
        or (stage_kv.get("warm_gather") if stage_kv else None)
        or stage_gather
    )
    stage_warm_env_wait = (
        (stage_kv_warm.get("env_kv_wait") if stage_kv_warm else None)
        or (stage_kv.get("warm_env_kv_wait") if stage_kv else None)
        or 0.0
    )
    kernel_kv_s_q_used = (
        int(stage_kv_warm["s_q"])
        if stage_kv_warm and stage_kv_warm.get("s_q") is not None
        else None
    )
    kernel_kv_iters_used = (
        int(stage_kv_warm["iters"])
        if stage_kv_warm and stage_kv_warm.get("iters") is not None
        else (int(stage_kv["warm_iters"]) if stage_kv and stage_kv.get("warm_iters") is not None else None)
    )
    t_g_latency = pick(stage_gather, args.t_g_latency_cyc)
    t_kv_wait = pick(stage_kv_wait, args.kv_wait_cyc)
    t_index_mask = pick(platform.t_index_mask_cyc, args.index_mask_cyc)
    t_p_empty_ready = pick(platform.t_p_empty_ready_cyc, args.p_empty_ready_cyc)
    t_s_o_full_ready = pick(platform.t_s_o_full_ready_cyc, args.s_o_full_ready_cyc)
    t_kv_expect_ready = pick(platform.t_kv_expect_ready_cyc, args.kv_expect_ready_cyc)
    t_kv_empty_arrive = pick(platform.t_kv_empty_arrive_cyc, args.kv_empty_arrive_cyc)

    per_block_bytes, fill_bytes, drain_bytes, eff_tile_io_mode = memory_bytes_for_mode(
        args.tile_io_mode, n_blk, args.tile_io_auto_nblk
    )
    mem_bw = cycles_from_bytes(per_block_bytes, platform, active)
    t_mem_step = stage_env_wait if stage_env_wait > 0 else (t_g_latency if stage_kv else mem_bw)
    if stage_warm_env_wait > 0:
        t_kernel_mem_step = stage_warm_env_wait
        kernel_mem_source = f"kernel:auto:{stage_kv_warm_source}"
    elif stage_kv:
        t_kernel_mem_step = t_mem_step
        kernel_mem_source = "kernel:auto:stage:kv_gather_cold"
    else:
        t_kernel_mem_step = mem_bw
        kernel_mem_source = "kernel:auto:bandwidth"
    if args.kernel_mem_source == "bandwidth":
        t_kernel_mem_step = mem_bw
        kernel_mem_source = "kernel:bandwidth"
    elif args.kernel_mem_source == "stage-kv":
        t_kernel_mem_step = t_mem_step
        kernel_mem_source = "kernel:stage:kv_gather_cold"
    elif args.kernel_mem_source == "stage-kv-warm":
        t_kernel_mem_step = stage_warm_env_wait if stage_warm_env_wait > 0 else (
            float(stage_warm_gather) if stage_kv else mem_bw
        )
        kernel_mem_source = f"kernel:{stage_kv_warm_source}"
    elif args.kernel_mem_source == "same":
        t_kernel_mem_step = t_mem_step
        kernel_mem_source = f"same:{args.mem_source}"

    fill_cyc = float(args.fill_cyc or 0.0) + cycles_from_bytes(fill_bytes, platform, active)
    drain_cyc = float(args.drain_cyc or 0.0) + cycles_from_bytes(drain_bytes, platform, active)

    return StageInputs(
        s_q=s_q,
        s_kv=s_kv,
        topk=topk,
        n_blk=n_blk,
        active_clusters=active,
        observed_ii_cyc=observed_ii,
        t_tc_issue_cyc=t_tc_issue,
        t_qk_issue_cyc=t_qk_issue,
        t_pv_issue_cyc=t_pv_issue,
        t_tc_step_cyc=t_tc_step,
        t_mem_step_cyc=t_mem_step,
        t_kernel_mem_step_cyc=t_kernel_mem_step,
        t_index_mask_cyc=t_index_mask,
        t_qk_path_cyc=t_qk_path,
        t_pv_path_cyc=t_pv_path,
        t_sma_cyc=t_sma,
        t_sm_tail_cyc=t_sm_tail,
        t_sm_tail_base_cyc=tail_base,
        t_sm_tail_rsc_cyc=tail_rsc,
        t_sm_late_base_cyc=base,
        t_sm_late_rsc_cyc=rsc,
        t_sm_late_cyc=t_sm_late,
        t_smb_cyc=t_smb,
        t_g_latency_cyc=t_g_latency,
        t_kv_wait_cyc=t_kv_wait,
        t_p_empty_ready_cyc=t_p_empty_ready,
        t_s_o_full_ready_cyc=t_s_o_full_ready,
        t_kv_expect_ready_cyc=t_kv_expect_ready,
        t_kv_empty_arrive_cyc=t_kv_empty_arrive,
        fill_cyc=fill_cyc,
        drain_cyc=drain_cyc,
        mem_source=args.mem_source,
        kernel_mem_source=kernel_mem_source,
        kernel_kv_s_q_used=kernel_kv_s_q_used,
        kernel_kv_iters_used=kernel_kv_iters_used,
        tile_io_mode=eff_tile_io_mode,
        did_rescale=did_rescale,
    )


def median_trim(xs: list[float], trim: int = 2) -> float:
    if not xs:
        return 0.0
    if len(xs) > 2 * trim + 1:
        xs = xs[trim:-trim]
    return statistics.median(xs)


def avg(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def trace_simulate(stage: StageInputs, platform: Platform, args: argparse.Namespace,
                   active_clusters: int, *, kernel: bool = False) -> dict[str, Any]:
    """Event-level max-plus model for one tile at a given active-cluster count.

    The recurrence mirrors phase1.cuh:
      W8 loop k: issue_P(k), then issue_O(k-1)
      WG3 loop k: SMa(k), SMtail(k), SMlate(k), then next block
      WG1/W9: 4-deep producer rings.
    """
    n = max(1, stage.n_blk)
    mem_step, mem_source = mem_step_for_active(stage, platform, active_clusters, args, kernel=kernel)
    qk_issue_cost = stage.t_qk_issue_cyc
    pv_issue_cost = stage.t_pv_issue_cyc

    kv_full = [0.0] * n
    kv_empty = [0.0] * n
    mk_full = [0.0] * n
    mask_empty = [0.0] * n
    qk_issue = [0.0] * n
    qk_done = [0.0] * n
    pv_issue = [0.0] * n
    sv_done = [0.0] * n
    p_empty = [0.0] * n
    s_o_full = [0.0] * n

    mem_ready = 0.0
    w9_ready = 0.0
    w8_ready = 0.0
    wg3_ready = 0.0

    wait_pempty: list[float] = []
    wait_kv: list[float] = []
    wait_sofull: list[float] = []
    wg3_wait_qk: list[float] = []
    wg3_wait_sv: list[float] = []

    for k in range(n):
        # WG1: 4-deep KV ring producer.
        kv_slot_ready = kv_empty[k - NUM_K_BUFS] if k >= NUM_K_BUFS else 0.0
        g_start = max(mem_ready, kv_slot_ready)
        kv_full[k] = g_start + mem_step
        mem_ready = kv_full[k]

        # W9: 4-deep valid-mask producer.
        mask_slot_ready = mask_empty[k - NUM_K_BUFS] if k >= NUM_K_BUFS else 0.0
        mk_start = max(w9_ready, mask_slot_ready)
        mk_full[k] = mk_start + stage.t_index_mask_cyc
        w9_ready = mk_full[k]

        # W8 issue_P(k): waits P-tmem and KV in program order.
        p_ready = p_empty[k - 1] if k > 0 else 0.0
        after_p_wait = max(w8_ready, p_ready)
        wait_pempty.append(max(0.0, p_ready - w8_ready))
        after_p_ready = after_p_wait + (stage.t_p_empty_ready_cyc if k > 0 else 0.0)
        kv_wait = max(0.0, kv_full[k] - after_p_ready)
        if kv_wait > 0.0 and stage.t_kv_wait_cyc > 0.0:
            kv_wait = max(kv_wait, stage.t_kv_wait_cyc)
        wait_kv.append(kv_wait)
        qk_issue[k] = after_p_ready + kv_wait + stage.t_kv_expect_ready_cyc
        qk_done[k] = qk_issue[k] + stage.t_qk_path_cyc
        w8_ready = qk_issue[k] + qk_issue_cost

        # WG3 SMa(k) can run before W8's PV(k-1); only SMlate waits SV_done(k-1).
        sma_ready = max(wg3_ready, mk_full[k])
        wg3_wait_qk.append(max(0.0, qk_done[k] - sma_ready))
        sma_start = max(sma_ready, qk_done[k])
        p_empty[k] = sma_start + stage.t_sma_cyc
        sm_tail = stage.t_sm_tail_rsc_cyc if stage.did_rescale[k] else stage.t_sm_tail_base_cyc
        sm_mid_done = p_empty[k] + sm_tail

        # W8 issue_O(k-1): same W8 loop iteration, after QK_k.
        if k > 0:
            so_ready = s_o_full[k - 1]
            wait_sofull.append(max(0.0, so_ready - w8_ready))
            pv_issue[k - 1] = max(w8_ready, so_ready) + stage.t_s_o_full_ready_cyc
            sv_done[k - 1] = pv_issue[k - 1] + stage.t_pv_path_cyc
            kv_empty[k - 1] = sv_done[k - 1]
            w8_ready = pv_issue[k - 1] + pv_issue_cost + stage.t_kv_empty_arrive_cyc

        # WG3 SMlate(k): waits previous PV completion, then writes S/rescales O.
        prev_sv_done = sv_done[k - 1] if k > 0 else 0.0
        wg3_wait_sv.append(max(0.0, prev_sv_done - sm_mid_done))
        sm_late_start = max(sm_mid_done, prev_sv_done)
        sm_late = stage.t_sm_late_rsc_cyc if stage.did_rescale[k] else stage.t_sm_late_base_cyc
        s_o_full[k] = sm_late_start + sm_late
        mask_empty[k] = s_o_full[k]
        wg3_ready = s_o_full[k]

    # Drain final PV_{n-1}; code loop has one extra iteration with issue_O only.
    final_so_ready = s_o_full[n - 1]
    wait_sofull.append(max(0.0, final_so_ready - w8_ready))
    pv_issue[n - 1] = max(w8_ready, final_so_ready) + stage.t_s_o_full_ready_cyc
    sv_done[n - 1] = pv_issue[n - 1] + stage.t_pv_path_cyc
    kv_empty[n - 1] = sv_done[n - 1]
    w8_ready = pv_issue[n - 1] + pv_issue_cost + stage.t_kv_empty_arrive_cyc

    ii_series = [qk_issue[i + 1] - qk_issue[i] for i in range(n - 1)]
    ii = median_trim(ii_series)
    inner_cyc = max(sv_done[n - 1], wg3_ready, w8_ready)
    tile_cyc = stage.fill_cyc + inner_cyc + stage.drain_cyc

    wait_components = {
        "wait_P_empty": avg(wait_pempty),
        "wait_KV_full": avg(wait_kv),
        "wait_S_O_full": avg(wait_sofull),
        "WG3_wait_QK_done": avg(wg3_wait_qk),
        "WG3_wait_SV_done": avg(wg3_wait_sv),
    }
    bottleneck = max(wait_components.items(), key=lambda kv: kv[1])[0]
    if wait_components[bottleneck] <= 1e-6:
        bottleneck = "trace_program_order"

    return {
        "ii": ii,
        "tile_cyc": tile_cyc,
        "mem_source": mem_source,
        "bottleneck": bottleneck,
        "wait_pempty": wait_components["wait_P_empty"],
        "wait_kv": wait_components["wait_KV_full"],
        "wait_sofull": wait_components["wait_S_O_full"],
        "wg3_wait_qk": wait_components["WG3_wait_QK_done"],
        "wg3_wait_sv": wait_components["WG3_wait_SV_done"],
    }


def evaluate_stage(stage: StageInputs, platform: Platform, args: argparse.Namespace,
                   active_clusters: int | None = None, *, kernel: bool = False) -> tuple[ModelResult, float]:
    active = active_clusters or stage.active_clusters
    mem_step, mem_source = mem_step_for_active(stage, platform, active, args, kernel=kernel)
    kernel_mem_step, kernel_mem_source = mem_step_for_active(stage, platform, active, args, kernel=True)

    rec1 = stage.t_qk_path_cyc + stage.t_sma_cyc
    rec3 = stage.t_pv_path_cyc + stage.t_sm_late_cyc
    rec4 = stage.t_pv_path_cyc + stage.t_smb_cyc
    rec2 = (stage.t_g_latency_cyc + stage.t_qk_path_cyc + stage.t_pv_path_cyc) / NUM_K_BUFS
    wg3_step = stage.t_sma_cyc + stage.t_sm_tail_cyc + stage.t_sm_late_cyc

    res_components = {
        "TC_step": stage.t_tc_step_cyc,
        "mem_step": mem_step,
        "WG3_step": wg3_step,
        "index_mask": stage.t_index_mask_cyc,
    }
    rec_components = {
        "rec1_P_tmem": rec1,
        "rec3_O_rescale": rec3,
        "rec4_S_buffer": rec4,
        "rec2_KV_latency": rec2,
    }
    res_name, res_mii = max(res_components.items(), key=lambda kv: kv[1])
    rec_name, rec_mii = max(rec_components.items(), key=lambda kv: kv[1])
    if res_mii >= rec_mii:
        bottleneck = res_name
        if res_name == "TC_step":
            regime = "FigA_TC_resource"
        elif res_name == "mem_step":
            regime = "FigC_memory_bandwidth"
        else:
            regime = "producer_index_mask"
    else:
        bottleneck = rec_name
        regime = "FigB_recurrence"
    screening_ii = max(res_mii, rec_mii)
    trace = trace_simulate(stage, platform, args, active, kernel=kernel)
    ii = trace["ii"]
    tile_cyc = trace["tile_cyc"]
    pred_bottleneck = trace["bottleneck"]
    pred_regime = "trace_max_plus"

    # Placeholder result for this active count; caller overwrites kernel fields
    # with the wave sum for the original s_q.
    obs = stage.observed_ii_cyc
    err = ((ii - obs) / obs * 100.0) if obs else None
    result = ModelResult(
        platform=platform.name,
        s_q=stage.s_q,
        s_kv=stage.s_kv,
        topk=stage.topk,
        n_blk=stage.n_blk,
        active_clusters=active,
        waves=[],
        res_tc_cyc=stage.t_tc_step_cyc,
        res_mem_cyc=mem_step,
        kernel_mem_cyc=kernel_mem_step,
        res_wg3_cyc=wg3_step,
        res_index_cyc=stage.t_index_mask_cyc,
        rec1_p_tmem_cyc=rec1,
        rec3_o_rescale_cyc=rec3,
        rec4_s_buffer_cyc=rec4,
        rec2_kv_latency_cyc=rec2,
        res_mii_cyc=res_mii,
        rec_mii_cyc=rec_mii,
        screening_ii_cyc=screening_ii,
        trace_ii_cyc=trace["ii"],
        trace_w8_wait_pempty_cyc=trace["wait_pempty"],
        trace_w8_wait_kv_cyc=trace["wait_kv"],
        trace_w8_wait_sofull_cyc=trace["wait_sofull"],
        trace_wg3_wait_qk_cyc=trace["wg3_wait_qk"],
        trace_wg3_wait_sv_cyc=trace["wg3_wait_sv"],
        ii_pred_cyc=ii,
        ii_observed_cyc=obs,
        ii_error_pct=err,
        bottleneck=pred_bottleneck,
        regime=pred_regime,
        tile_cyc=tile_cyc,
        tile_us=tile_cyc / (platform.clock_ghz * 1000.0),
        kernel_cyc=tile_cyc,
        kernel_us=tile_cyc / (platform.clock_ghz * 1000.0),
        baseline_kernel_us=None,
        kernel_error_pct=None,
        kernel_abs_error_pct=None,
        mem_source=trace["mem_source"],
        kernel_mem_source=kernel_mem_source,
        kernel_kv_s_q_used=stage.kernel_kv_s_q_used,
        kernel_kv_iters_used=stage.kernel_kv_iters_used,
        tile_io_mode=stage.tile_io_mode,
    )
    return result, tile_cyc


def evaluate(stage: StageInputs, platform: Platform, args: argparse.Namespace) -> ModelResult:
    full_result, _ = evaluate_stage(stage, platform, args, stage.active_clusters)
    waves = wave_active_counts(stage.s_q, platform, args.active_clusters)
    kernel_cyc = 0.0
    for active in waves:
        wave_result, tile_cyc = evaluate_stage(stage, platform, args, active, kernel=True)
        kernel_cyc += tile_cyc
        # Keep the steady-state/full-wave result for reported components.
        if active == stage.active_clusters:
            full_result.kernel_mem_cyc = wave_result.kernel_mem_cyc
            full_result.kernel_mem_source = wave_result.kernel_mem_source
    full_result.waves = waves
    full_result.kernel_cyc = kernel_cyc
    full_result.kernel_us = kernel_cyc / (platform.clock_ghz * 1000.0)
    return full_result


def manual_rows(args: argparse.Namespace) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    root = {"topk": args.topk, "rows": []}
    rows = []
    for s_q in args.s_q:
        for s_kv in args.s_kv:
            rows.append({"s_q": int(s_q), "s_kv": int(s_kv), "topk": int(args.topk), "agg_cycles": {}})
    return root, rows


def fmt_num(x: float | None, width: int = 8, prec: int = 0) -> str:
    if x is None:
        return " " * (width - 3) + "n/a"
    return f"{x:{width}.{prec}f}"


def print_table(results: list[ModelResult]) -> None:
    hdr = (
        f"{'plat':>9} {'s_q':>6} {'s_kv':>7} {'topk':>5} {'Nb':>3} {'C':>3} | "
        f"{'II_pred':>8} {'trace':>8} {'screen':>8} {'II_obs':>8} {'err%':>7} | "
        f"{'TC':>7} {'MEM':>8} {'WG3':>7} {'IDX':>6} | "
        f"{'rec1':>7} {'rec3':>7} {'rec4':>7} {'rec2':>7} | "
        f"{'wP':>6} {'wKV':>6} {'wSO':>6} | "
        f"{'bottleneck':>17} {'regime':>16} | "
        f"{'tile_us':>8} {'kernel_us':>10} {'base_us':>9} {'kerr%':>7}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        print(
            f"{r.platform:>9} {r.s_q:6d} {r.s_kv:7d} {r.topk:5d} {r.n_blk:3d} {r.active_clusters:3d} | "
            f"{fmt_num(r.ii_pred_cyc)} {fmt_num(r.trace_ii_cyc)} {fmt_num(r.screening_ii_cyc)} "
            f"{fmt_num(r.ii_observed_cyc)} {fmt_num(r.ii_error_pct,7,1)} | "
            f"{fmt_num(r.res_tc_cyc,7)} {fmt_num(r.res_mem_cyc,8)} {fmt_num(r.res_wg3_cyc,7)} "
            f"{fmt_num(r.res_index_cyc,6)} | "
            f"{fmt_num(r.rec1_p_tmem_cyc,7)} {fmt_num(r.rec3_o_rescale_cyc,7)} "
            f"{fmt_num(r.rec4_s_buffer_cyc,7)} {fmt_num(r.rec2_kv_latency_cyc,7)} | "
            f"{fmt_num(r.trace_w8_wait_pempty_cyc,6)} {fmt_num(r.trace_w8_wait_kv_cyc,6)} "
            f"{fmt_num(r.trace_w8_wait_sofull_cyc,6)} | "
            f"{r.bottleneck:>17} {r.regime:>16} | "
            f"{fmt_num(r.tile_us,8,2)} {fmt_num(r.kernel_us,10,2)} "
            f"{fmt_num(r.baseline_kernel_us,9,2)} {fmt_num(r.kernel_error_pct,7,1)}"
        )


CSV_COLUMNS = [
    "platform",
    "s_q",
    "s_kv",
    "topk",
    "n_blk",
    "active_clusters",
    "wave_count",
    "waves",
    "ii_pred_cyc",
    "trace_ii_cyc",
    "screening_ii_cyc",
    "ii_observed_cyc",
    "ii_error_pct",
    "res_tc_cyc",
    "res_mem_cyc",
    "kernel_mem_cyc",
    "res_wg3_cyc",
    "res_index_cyc",
    "rec1_p_tmem_cyc",
    "rec3_o_rescale_cyc",
    "rec4_s_buffer_cyc",
    "rec2_kv_latency_cyc",
    "res_mii_cyc",
    "rec_mii_cyc",
    "trace_w8_wait_pempty_cyc",
    "trace_w8_wait_kv_cyc",
    "trace_w8_wait_sofull_cyc",
    "trace_wg3_wait_qk_cyc",
    "trace_wg3_wait_sv_cyc",
    "bottleneck",
    "regime",
    "tile_cyc",
    "tile_us",
    "kernel_cyc",
    "kernel_us",
    "baseline_kernel_us",
    "kernel_error_pct",
    "kernel_abs_error_pct",
    "mem_source",
    "kernel_mem_source",
    "kernel_kv_s_q_used",
    "kernel_kv_iters_used",
    "tile_io_mode",
]


def csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, list):
        return ";".join(str(x) for x in value)
    return value


def result_to_csv_row(result: ModelResult) -> dict[str, Any]:
    row = asdict(result)
    row["wave_count"] = len(result.waves)
    return {column: csv_value(row.get(column)) for column in CSV_COLUMNS}


def write_csv(results: list[ModelResult], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(result_to_csv_row(r) for r in results)


def archive_outputs(args: argparse.Namespace, payload: dict[str, Any],
                    results: list[ModelResult]) -> list[Path]:
    """Save timestamped copies so the latest output files can be overwritten safely."""
    if args.no_archive:
        return []
    if not args.output_json and not args.output_csv and args.archive_dir is None:
        return []

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.output_json:
        base_dir = args.output_json.parent
        stem = args.output_json.stem
    elif args.output_csv:
        base_dir = args.output_csv.parent
        stem = args.output_csv.stem
    else:
        base_dir = REPO / "tools" / "eval" / "results"
        stem = f"{payload['platform']['name']}_small_topk_model"
    archive_dir = args.archive_dir or (base_dir / "archive")
    archive_dir.mkdir(parents=True, exist_ok=True)

    archive_payload = dict(payload)
    archive_payload["archive"] = {
        "created_at": ts,
        "argv": sys.argv,
        "source_output_json": str(args.output_json) if args.output_json else None,
        "source_output_csv": str(args.output_csv) if args.output_csv else None,
    }

    saved: list[Path] = []
    json_path = archive_dir / f"{stem}_{ts}.json"
    json_path.write_text(json.dumps(archive_payload, indent=2))
    saved.append(json_path)

    if args.output_csv:
        csv_path = archive_dir / f"{stem}_{ts}.csv"
        write_csv(results, csv_path)
        saved.append(csv_path)
    return saved


def print_csv(results: list[ModelResult]) -> None:
    writer = csv.DictWriter(sys.stdout, fieldnames=CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(result_to_csv_row(r) for r in results)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Evaluate the FlashMLA small_topk stage performance model."
    )
    ap.add_argument("--input", type=Path, help="prof_small_topk.py JSON to evaluate")
    ap.add_argument("--stages", type=Path,
                    help="measure_stages.py JSON: drive ALL stage durations from the measured "
                         "stage ukernels (stages/flashmla/prefill/small_topk) instead of presets")
    ap.add_argument("--baseline", type=Path,
                    help=("baseline JSON from tools/baseline/bench_baseline.py; if omitted, "
                          "auto-discover tools/baseline/result/<device>_<clock>Mhz.json"))
    ap.add_argument("--no-baseline-auto", action="store_true",
                    help="do not auto-discover a baseline JSON")
    ap.add_argument("--tc-issue-mode", choices=["auto", "env", "env-cont", "contended", "solo"],
                    default="auto",
                    help="which tc_issue measurement to use; auto uses finite source-role env-cont")
    ap.add_argument("--platform", default="auto",
                    choices=["auto", "b200", "thor", "b200-like"],
                    help="hardware preset; auto infers thor from filename, otherwise b200")
    ap.add_argument("--output-json", type=Path, help="write full model results as JSON")
    ap.add_argument("--output-csv", type=Path, help="write model prediction rows as CSV")
    ap.add_argument("--archive-dir", type=Path,
                    help="directory for timestamped result snapshots; defaults to <output-dir>/archive")
    ap.add_argument("--no-archive", action="store_true",
                    help="do not write timestamped snapshots of --output-json/--output-csv")
    ap.add_argument("--format", choices=["table", "json", "csv"], default="table")
    ap.add_argument("--prediction-model", choices=["trace"], default="trace",
                    help="prediction is always the event-level max-plus trace; screening is diagnostic only")

    # Manual workload mode when --input is absent.
    ap.add_argument("--s-q", type=int, nargs="+", default=DEFAULT_S_Q_SWEEP,
                    help=f"manual mode s_q values (default: {DEFAULT_S_Q_SWEEP})")
    ap.add_argument("--s-kv", type=int, nargs="+", default=DEFAULT_S_KV_SWEEP,
                    help=f"manual mode s_kv values (default: {DEFAULT_S_KV_SWEEP})")
    ap.add_argument("--topk", type=int, default=1024)

    # Platform overrides, useful for b200-like targets.
    ap.add_argument("--sm-count", type=int)
    ap.add_argument("--clock-ghz", type=float)
    ap.add_argument("--bw-eff-gbps", type=float,
                    help="effective aggregate bandwidth in GB/s")
    ap.add_argument("--active-clusters", type=int,
                    help="override concurrent clusters for steady-state and wave model")

    # Stage overrides.
    ap.add_argument("--tc-step-cyc", type=float)
    ap.add_argument("--tc-issue-cyc", type=float,
                    help="isolated W8 issue_P;issue_O local service time used by trace")
    ap.add_argument("--qk-issue-cyc", type=float,
                    help="W8 local window from ISSUE_P(k) to ISSUE_O(k-1), used by trace")
    ap.add_argument("--pv-issue-cyc", type=float,
                    help="W8 local window from ISSUE_O(k-1) to ISSUE_P(k+1), used by trace")
    ap.add_argument("--qk-path-cyc", type=float)
    ap.add_argument("--pv-path-cyc", type=float)
    ap.add_argument("--t-sma-cyc", type=float)
    ap.add_argument("--t-sm-tail-cyc", type=float,
                    help="WG3 work between P_empty and SMlate_start: retrieve tail + rowmax + exp/li")
    ap.add_argument("--t-sm-tail-rsc-cyc", type=float,
                    help="SMtail when rescale path is forced; defaults to --t-sm-tail-cyc/platform base")
    ap.add_argument("--t-sm-late-base-cyc", type=float)
    ap.add_argument("--t-sm-late-rsc-cyc", type=float)
    ap.add_argument("--t-smb-cyc", type=float)
    ap.add_argument("--t-g-latency-cyc", type=float)
    ap.add_argument("--kv-wait-cyc", type=float,
                    help="W8-visible residual wait on bar_KV_full, measured by kv_gather.w8_kv_wait")
    ap.add_argument("--index-mask-cyc", type=float)
    ap.add_argument("--p-empty-ready-cyc", type=float,
                    help="ready P_empty wait primitive before issue_P; measured by tc_barrier")
    ap.add_argument("--s-o-full-ready-cyc", type=float,
                    help="ready S_O_full wait primitive before issue_O; measured by tc_barrier")
    ap.add_argument("--kv-expect-ready-cyc", type=float,
                    help="KV_full arrive_expect + ready wait primitive before issue_P")
    ap.add_argument("--kv-empty-arrive-cyc", type=float,
                    help="KV_empty multicast arrive primitive after issue_O")
    ap.add_argument("--rescale-frac", type=float,
                    help="override T_SMlate as base + frac * (rsc - base)")
    ap.add_argument("--fill-cyc", type=float, default=0.0)
    ap.add_argument("--drain-cyc", type=float, default=0.0)

    ap.add_argument("--mem-source", choices=["auto", "bandwidth", "stage-kv"], default="auto",
                    help=("auto uses per-s_kv stage KV-gather data when available, otherwise "
                          "fair-share bandwidth for T_mem_step; bandwidth forces the older formula"))
    ap.add_argument("--kernel-mem-source",
                    choices=["auto", "same", "bandwidth", "stage-kv", "stage-kv-warm"],
                    default="auto",
                    help=("memory period for whole-kernel wave summation; auto uses warm_by_s_q "
                          "or legacy warm_by_s_kv when present, while II/tile trace keeps --mem-source"))
    ap.add_argument("--tile-io-mode", choices=["auto", "per-block", "fill-drain", "ignore"],
                    default="auto",
                    help="how to account Q/O/LSE tile I/O")
    ap.add_argument("--tile-io-auto-nblk", type=int, default=4,
                    help="auto mode puts tile I/O into per-block bytes when n_blk <= this")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    root: dict[str, Any]
    rows: list[dict[str, Any]]
    if args.input:
        root, rows = load_profile(args.input)
        if not args.stages:
            raise SystemExit("--input is an evaluation workload only; prediction requires --stages so no "
                             "stage timing is read from the profile JSON")
    else:
        root, rows = manual_rows(args)

    if args.stages:
        base = platform_from_args(args, args.input)
        try:
            platform, _st = platform_from_stages(args.stages, base, args)
        except ValueError as exc:
            raise SystemExit(str(exc)) from None
        args.stage_rescale_patterns = load_stage_rescale_patterns(args.stages)
        args.stage_kv_gather_by_s_kv = load_stage_kv_gather_by_s_kv(args.stages)
        # Prologue (qload+UTCCP) and epilogue (O write-back) run on WG0 and OVERLAP with WG2's
        # n_blk-block inner loop (both are << n_blk*II), so in the persistent kernel they are
        # hidden in steady state -> fill/drain ~ 0. (The isolated qload_utccp/epilogue stages are
        # measured for the record; they just don't gate II.) Tile I/O bytes not double-counted.
        if args.tile_io_mode == "auto":
            args.tile_io_mode = "ignore"
    else:
        platform = platform_from_args(args, args.input)
        args.stage_rescale_patterns = {}
        args.stage_kv_gather_by_s_kv = {}
    tc_step = platform.tc_step_cyc
    if args.tc_step_cyc is not None:
        tc_step = args.tc_step_cyc

    results: list[ModelResult] = []
    for row in rows:
        stage = build_stage_inputs(root, row, platform, args, tc_step)
        results.append(evaluate(stage, platform, args))

    baseline_path = resolve_baseline_path(args)
    baseline_kernel_us = load_baseline_kernel_us(baseline_path)
    attach_baseline(results, baseline_kernel_us)
    kernel_abs_errors = [r.kernel_abs_error_pct for r in results if r.kernel_abs_error_pct is not None]
    baseline_summary = {
        "path": str(baseline_path) if baseline_path else None,
        "rows_loaded": len(baseline_kernel_us),
        "rows_matched": len(kernel_abs_errors),
        "kernel_us_mape": (sum(kernel_abs_errors) / len(kernel_abs_errors)) if kernel_abs_errors else None,
        "kernel_us_median_ape": statistics.median(kernel_abs_errors) if kernel_abs_errors else None,
    }

    payload = {
        "model": "flashmla_small_topk_stage_model",
        "prediction_model": args.prediction_model,
        "prediction_constraints": {
            "forbidden_stage_inputs": ["tc_step"],
            "tc_step_policy": "ignored if present; use tc_issue + tc_barrier primitives instead",
            "profile_policy": (
                "--input contributes only workload dimensions and ii_observed_cyc; all stage timings, "
                "rescale behavior, and memory timing come from --stages or explicit CLI overrides"
            ),
            "rescale_policy": (
                "--rescale-frac overrides; otherwise use --stages workload_signals.rescale_patterns "
                "DID_RESCALE bitmaps when present; never read profile did_rescale/rescale_frac"
            ),
            "prediction_engine": "event_level_max_plus_trace",
            "kv_memory_policy": (
                "II/tile trace uses the cold one-tile KV stage input; kernel_us wave summation "
                "uses s_q-selected warm KV stage input when warm_by_s_q is present"
            ),
        },
        "profile_input_audit": audit_profile_prediction_inputs(rows) if args.input else None,
        "baseline_audit": baseline_summary,
        "stage_workload_signals": {
            "rescale_patterns_loaded": len(getattr(args, "stage_rescale_patterns", {})),
            "kv_gather_s_kv_rows_loaded": len(getattr(args, "stage_kv_gather_by_s_kv", {})),
            "kv_gather_warm_s_kv_rows_loaded": sum(
                1 for rec in getattr(args, "stage_kv_gather_by_s_kv", {}).values()
                if rec.get("warm_env_kv_wait") is not None
            ),
            "kv_gather_warm_s_q_rows_loaded": sum(
                len(rec.get("warm_by_s_q") or {})
                for rec in getattr(args, "stage_kv_gather_by_s_kv", {}).values()
            ),
        },
        "platform": asdict(platform),
        "tc_step_cyc_used": tc_step,
        "constants": {
            "B_TOPK": B_TOPK,
            "D_K": D_K,
            "D_V": D_V,
            "KV_BYTES_PER_BLOCK": KV_BYTES_PER_BLOCK,
            "INDEX_BYTES_PER_BLOCK": INDEX_BYTES_PER_BLOCK,
            "Q_BYTES_PER_TILE": Q_BYTES_PER_TILE,
            "O_BYTES_PER_TILE": O_BYTES_PER_TILE,
            "LSE_AUX_BYTES_PER_TILE": LSE_AUX_BYTES_PER_TILE,
        },
        "results": [asdict(r) for r in results],
    }

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2))
    if args.output_csv:
        write_csv(results, args.output_csv)
    archived = archive_outputs(args, payload, results)

    if args.format == "json":
        print(json.dumps(payload, indent=2))
    elif args.format == "csv":
        print_csv(results)
    else:
        print_table(results)
        if args.output_json:
            print(f"\nwrote {args.output_json}")
        if args.output_csv:
            print(f"\nwrote {args.output_csv}")
        for path in archived:
            print(f"\narchived {path}")


if __name__ == "__main__":
    main()
