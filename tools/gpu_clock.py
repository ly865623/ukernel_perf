#!/usr/bin/env python3
"""
GPU clock-lock policy + enforcement for ukernel_perf benchmarks.

HARD CONSTRAINT (project policy): every run that times the kernel -- stage probes
(prof_small_topk / prof_rescale_probe / prof_mma_latency) AND any full-kernel
benchmark -- must run with the GPU core clock LOCKED to the platform's mandated
frequency, so cycle counts and wall-clock are reproducible and cross-run comparable:

    B200  (compute_cap 10.x, datacenter Blackwell)  -> 1200 MHz
    Thor  (compute_cap 11.x, Jetson sm_110a)        -> 1197 MHz

Benchmark entrypoints call require_locked() at startup; it ABORTS if the clock is
not locked at the mandated frequency (escape hatch: UKERNEL_ALLOW_UNLOCKED=1, which
prints a loud warning and is NOT valid for real measurements).

Locking needs root:
    sudo python tools/gpu_clock.py lock      # lock to the platform freq
    sudo python tools/gpu_clock.py unlock     # restore default governor / reset
    python tools/gpu_clock.py status          # read-only: show current + lock state

Mechanism:
    B200: nvidia-smi -lgc <f>,<f>   (reset: nvidia-smi -rgc)
    Thor: devfreq /sys/class/devfreq/gpu-gpc-0  (governor=performance, min=max=<f>;
          reset: governor=nvhost_podgov, min/max back to HW range)
"""
import os
import sys
import glob
import subprocess

# compute-cap major -> mandated core clock (MHz). Single source of truth.
TARGET_MHZ = {10: 1200, 11: 1197}
TOL_MHZ = 12          # discrete clock steps / rounding slack

THOR_DEVFREQ = "/sys/class/devfreq/gpu-gpc-0"   # Thor GPU GPC (compute) clock
# Thor default range to restore on unlock (read from HW the first time we touch it).
THOR_DEFAULT_GOV = "nvhost_podgov"


def _run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


def _smi(query):
    # Target a specific GPU when UKERNEL_GPU is set (multi-GPU boxes where only one is
    # locked); otherwise query the first GPU (single-GPU default). Thor uses devfreq, not this.
    cmd = ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"]
    g = os.environ.get("UKERNEL_GPU")
    if g not in (None, ""):
        cmd += ["-i", str(g)]
    r = _run(cmd)
    return r.stdout.strip().splitlines()[0].strip() if r.returncode == 0 and r.stdout.strip() else None


def compute_cap_major():
    cc = _smi("compute_cap")          # e.g. "11.0" / "10.0"
    if cc is None:
        raise RuntimeError("nvidia-smi compute_cap query failed; cannot determine GPU.")
    return int(float(cc))


def is_thor():
    return compute_cap_major() == 11


def target_mhz():
    m = compute_cap_major()
    if m not in TARGET_MHZ:
        raise RuntimeError(f"No clock-lock policy for compute_cap major {m}; "
                           f"known: {sorted(TARGET_MHZ)} (10=B200->1200, 11=Thor->1197).")
    return TARGET_MHZ[m]


def _read_int(path):
    try:
        with open(path) as f:
            return int(f.read().strip())
    except Exception:
        return None


def current_mhz():
    """Current GPU core clock in MHz (read-only, no root)."""
    if is_thor():
        hz = _read_int(f"{THOR_DEVFREQ}/cur_freq")
        return hz // 1_000_000 if hz else None
    v = _smi("clocks.current.sm") or _smi("clocks.current.graphics")
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def lock_state():
    """(locked: bool, detail: str) -- read-only strong check that the clock is PINNED."""
    tgt = target_mhz()
    if is_thor():
        gov = (open(f"{THOR_DEVFREQ}/governor").read().strip()
               if os.path.exists(f"{THOR_DEVFREQ}/governor") else "?")
        mn = _read_int(f"{THOR_DEVFREQ}/min_freq")
        mx = _read_int(f"{THOR_DEVFREQ}/max_freq")
        pinned = (mn == mx == tgt * 1_000_000)
        return pinned, f"governor={gov} min={mn} max={mx} (want min=max={tgt*1_000_000})"
    # B200: -lgc pins clocks.current.sm to the locked value even at idle.
    cur = current_mhz()
    pinned = cur is not None and abs(cur - tgt) <= TOL_MHZ
    return pinned, f"clocks.current.sm={cur}"


def provenance():
    """Lock provenance to stamp into a profiler json (records the clock state the data
    was collected at, so downstream consumers/models can verify/use it)."""
    try:
        pinned, detail = lock_state()
        return {"platform_cc_major": compute_cap_major(), "target_mhz": target_mhz(),
                "current_mhz": current_mhz(), "locked": bool(pinned), "detail": detail}
    except Exception as e:                      # never let provenance break a run
        return {"error": str(e)}


# ---- enforcement (the hard constraint) ----
def require_locked(context=""):
    tgt = target_mhz()
    pinned, detail = lock_state()
    cur = current_mhz()
    ok = pinned and cur is not None and abs(cur - tgt) <= TOL_MHZ
    if ok:
        return
    plat = "Thor" if is_thor() else ("B200" if compute_cap_major() == 10 else "GPU")
    msg = (f"\033[31m[gpu_clock] CLOCK NOT LOCKED for {plat}: need {tgt} MHz, "
           f"current={cur} MHz; {detail}.{(' '+context) if context else ''}\n"
           f"  Lock it first:  sudo python tools/gpu_clock.py lock\033[0m")
    if os.getenv("UKERNEL_ALLOW_UNLOCKED", "").lower() in ("1", "true", "yes"):
        print(msg.replace("\033[31m", "\033[33m"), file=sys.stderr)
        print("\033[33m[gpu_clock] UKERNEL_ALLOW_UNLOCKED set -- proceeding UNLOCKED "
              "(results NOT valid for the record).\033[0m", file=sys.stderr)
        return
    print(msg, file=sys.stderr)
    sys.exit(3)


# ---- locking (needs root) ----
import json as _json
# Where lock() saves the PRE-lock Thor devfreq state so unlock() restores it faithfully
# (the default max_freq is nvpmodel-mode-dependent, e.g. 1386 MHz @ 120W, NOT the freq
# table's top of 1575 MHz -- so we must restore the saved value, not the table extreme).
_THOR_STATE = "/var/tmp/ukernel_gpu_clock_state.json"


def _require_root():
    if os.geteuid() != 0:
        sys.exit("[gpu_clock] lock/unlock need root: rerun with sudo.")


def _write(path, val):
    with open(path, "w") as f:
        f.write(str(val))


def lock():
    _require_root()
    tgt = target_mhz()
    if is_thor():
        hz = tgt * 1_000_000
        # Save the pre-lock state once (don't clobber it if we're already locked / re-locking).
        if not os.path.exists(_THOR_STATE):
            prior = {"governor": open(f"{THOR_DEVFREQ}/governor").read().strip(),
                     "min_freq": _read_int(f"{THOR_DEVFREQ}/min_freq"),
                     "max_freq": _read_int(f"{THOR_DEVFREQ}/max_freq")}
            with open(_THOR_STATE, "w") as f:
                _json.dump(prior, f)
            print(f"[gpu_clock] saved pre-lock state -> {_THOR_STATE}: {prior}")
        # set max first if lowering (avoid min>max transient), then min, governor=performance.
        _write(f"{THOR_DEVFREQ}/max_freq", hz)
        _write(f"{THOR_DEVFREQ}/min_freq", hz)
        _write(f"{THOR_DEVFREQ}/governor", "performance")
    else:
        r = _run(["nvidia-smi", "-lgc", f"{tgt},{tgt}"])
        if r.returncode != 0:
            sys.exit(f"[gpu_clock] nvidia-smi -lgc failed: {r.stderr.strip()}")
    pinned, detail = lock_state()
    print(f"[gpu_clock] locked -> target {tgt} MHz, current {current_mhz()} MHz "
          f"({'OK' if pinned else 'NOT pinned!'}); {detail}")


def unlock():
    _require_root()
    if is_thor():
        if os.path.exists(_THOR_STATE):
            with open(_THOR_STATE) as f:
                s = _json.load(f)
            # widen max first (so min can rise/fall freely), then min, then governor.
            _write(f"{THOR_DEVFREQ}/max_freq", s["max_freq"])
            _write(f"{THOR_DEVFREQ}/min_freq", s["min_freq"])
            _write(f"{THOR_DEVFREQ}/governor", s["governor"])
            os.remove(_THOR_STATE)
            print(f"[gpu_clock] unlocked: restored saved state {s}")
        else:
            # No saved state (locked in a prior process that lost the file). Restore the
            # dynamic governor + lowest min; leave max as-is and warn (original cap unknown).
            fr = f"{THOR_DEVFREQ}/available_frequencies"
            lo = min(int(x) for x in open(fr).read().split()) if os.path.exists(fr) else None
            _write(f"{THOR_DEVFREQ}/governor", THOR_DEFAULT_GOV)
            if lo:
                _write(f"{THOR_DEVFREQ}/min_freq", lo)
            print(f"[gpu_clock] unlocked: governor={THOR_DEFAULT_GOV}, min={lo}; "
                  f"\033[33mno saved state -- max_freq left at {_read_int(f'{THOR_DEVFREQ}/max_freq')} "
                  f"(re-apply your nvpmodel mode to restore the default cap).\033[0m")
    else:
        _run(["nvidia-smi", "-rgc"])
        print("[gpu_clock] unlocked: nvidia-smi -rgc")


def status():
    plat = {10: "B200", 11: "Thor"}.get(compute_cap_major(), "?")
    tgt = target_mhz()
    pinned, detail = lock_state()
    print(f"platform={plat} (cc major {compute_cap_major()})  target={tgt} MHz  "
          f"current={current_mhz()} MHz  locked={pinned}")
    print(f"  {detail}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    {"lock": lock, "unlock": unlock, "status": status,
     "check": lambda: require_locked()}.get(cmd, status)()
