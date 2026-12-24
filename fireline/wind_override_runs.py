"""Wind-shift override runs (Part 2).

Scenario: final-export ``windy_shift`` setup (144 steps, 6 core units,
ignition [[8, 54]], dispatch 12, CORE layers, core hourly wind) with one
engine-level override: from step t=72 the wind FROM direction is rotated by
+90 degrees. Speed is unchanged.

Writes only to ``fireline/outputs/wind_override/``:
    {strategy}_{seed}.npz   same keys/shapes as results/*.npz + extras
    summary.csv

Strategies:
    none, nearest, risk (current export version), priority (same priority
    without replanning), priority_replanning (+priority with replanning,
    the Part 1 winner).

Usage:
    python fireline/wind_override_runs.py --seeds 5
    python fireline/wind_override_runs.py --seeds 30
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import multiprocessing as mp
import platform as py_platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
FIRELINE_DIR = REPO_ROOT / "fireline"
for _p in (str(FIRELINE_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agents.fireline_strategies import PriorityFirelineStrategy  # noqa: E402
from export_contract import export_run  # noqa: E402
from sim.config import apply_scenario, load_config  # noqa: E402
from sim.engine import simulate  # noqa: E402
from sim.state import make_state  # noqa: E402
from sim.strategy import NearestBurningStrategy, NoOpStrategy  # noqa: E402

OUT_DIR = FIRELINE_DIR / "outputs" / "wind_override"
SCENARIO_ID = "windy_shift_override"
WIND_SHIFT_STEP = 72
WIND_SHIFT_DEG = 90.0
LEADERBOARD_SEEDS = [7, 13, 21, 42, 99]
ALL_SEEDS = LEADERBOARD_SEEDS + list(range(100, 125))

STRATEGIES = (
    "none",
    "nearest",
    "risk",
    "priority",
    "priority_replanning",
)


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def build_cfg(replanning: bool) -> dict:
    base = load_config(FIRELINE_DIR / "config.yaml")
    cfg = apply_scenario(base, "windy_shift")
    cfg["_scenario_name"] = SCENARIO_ID
    cfg["wind_override"] = {"shift_step": WIND_SHIFT_STEP, "shift_deg": WIND_SHIFT_DEG}
    return cfg


def make_strategy(name: str, cfg: dict, replanning: bool):
    if name == "none":
        return NoOpStrategy()
    if name == "nearest":
        return NearestBurningStrategy()
    # risk: current export version (priority, no firebreaks, no replanning).
    # priority: agents variant "+priority" (same toggles).
    # priority_replanning: Part 1 winner (+priority+replanning).
    return PriorityFirelineStrategy(
        cfg,
        use_firebreaks=False,
        use_replanning=replanning,
        allow_duplicate_targets=False,
        scoring="priority",
    )


def _run_one(task):
    strategy, seed = task
    replanning = strategy == "priority_replanning"
    cfg = build_cfg(replanning)
    state = make_state(cfg, seed=seed)
    strat = make_strategy(strategy, cfg, replanning)
    result = simulate(state, strat, seed=seed, cfg=cfg)
    events = [tuple(ev) for ev in result.get("replan_events", [])]
    details = list(getattr(strat, "replan_event_details", []) or [])
    exported_at = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    extra = {
        "wind_shift_step": np.asarray(WIND_SHIFT_STEP, dtype=np.int64),
        "wind_shift_deg": np.asarray(WIND_SHIFT_DEG, dtype=np.float64),
        "git_commit": np.asarray(_git_commit()),
        "python_version": np.asarray(py_platform.python_version()),
        "numpy_version": np.asarray(np.__version__),
        "exported_at": np.asarray(exported_at),
    }
    tmp = Path(tempfile.mkdtemp(prefix="wind_override_export_"))
    try:
        src = export_run(
            result, cfg, strategy, seed, tmp,
            extra_arrays=extra, replan_events=events,
            filename=f"{strategy}_{seed}.npz",
        )
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        dest = OUT_DIR / f"{strategy}_{seed}.npz"
        shutil.move(str(src), dest)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    with np.load(dest, allow_pickle=True) as z:
        fs = z["fire_state"]
        before = int((fs[WIND_SHIFT_STEP] == 2).sum())
        final = int((fs[-1] == 2).sum())
        burned = int(z["metrics"].item()["burned_cells"])
        contained = int(z["metrics"].item()["containment_step"]) >= 0
    return {
        "strategy": strategy,
        "seed": int(seed),
        "burned": burned,
        "burned_before_72": before,
        "burned_after_72": final - before,
        "contained": int(contained),
        "replan_events": len(events),
        "runtime_seconds": float(result.get("runtime_seconds", 0.0)),
        "replan_details": details,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5, choices=[5, 30])
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    seeds = LEADERBOARD_SEEDS if args.seeds == 5 else ALL_SEEDS
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Fresh folder for this seed set (do not mix old files).
    for old in OUT_DIR.glob("*.npz"):
        old.unlink()

    tasks = [(s, seed) for s in STRATEGIES for seed in seeds]
    t0 = time.perf_counter()
    if args.workers > 1:
        with mp.Pool(processes=min(args.workers, len(tasks))) as pool:
            rows = pool.map(_run_one, tasks)
    else:
        rows = [_run_one(t) for t in tasks]
    elapsed = time.perf_counter() - t0

    # summary.csv
    summary = []
    for s in STRATEGIES:
        sub = [r for r in rows if r["strategy"] == s]
        burned = np.array([r["burned"] for r in sub], dtype=float)
        summary.append({
            "strategy": s,
            "seeds": len(sub),
            "burned_mean": float(burned.mean()),
            "burned_std": float(burned.std(ddof=1)) if len(sub) > 1 else 0.0,
            "burned_gained_before_72": float(np.mean([r["burned_before_72"] for r in sub])),
            "burned_gained_after_72": float(np.mean([r["burned_after_72"] for r in sub])),
            "not_contained_rate": float(1.0 - np.mean([r["contained"] for r in sub])),
            "replan_events_mean": float(np.mean([r["replan_events"] for r in sub])),
        })
    with open(OUT_DIR / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    with open(OUT_DIR / "runs_meta.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "scenario_id": SCENARIO_ID,
                "wind_shift_step": WIND_SHIFT_STEP,
                "wind_shift_deg": WIND_SHIFT_DEG,
                "seeds": seeds,
                "strategies": list(STRATEGIES),
                "git_commit": _git_commit(),
                "python_version": py_platform.python_version(),
                "numpy_version": np.__version__,
                "summary": summary,
                "replan_details": {
                    f"{r['strategy']}_{r['seed']}": r["replan_details"]
                    for r in rows if r["replan_events"]
                },
            },
            f, indent=2,
        )
    rt = np.array([r["runtime_seconds"] for r in rows], dtype=float)
    print(f"runs={len(rows)} wall={elapsed:.1f}s runtime_seconds max={rt.max():.2f} mean={rt.mean():.2f}")
    for s in summary:
        print(json.dumps(s))


if __name__ == "__main__":
    main()
