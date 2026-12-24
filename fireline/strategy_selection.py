"""Train/test strategy selection for FIRELINE (windy_shift, final-export setup).

Runs the variants from ``agents/run_fireline_experiments.py`` on the training
seeds (1000..1029), applies the fixed rule in
``fireline/outputs/strategy_selection.md``, then runs the winner and the
references on the held-out seeds (5 leaderboard seeds + 30 sensitivity seeds).

Does not import ``agents.run_fireline_experiments`` because that module
imports matplotlib at module level, which is not installed in the platform
venv. Strategy construction and toggles are copied verbatim from it.
"""
from __future__ import annotations

import copy
import csv
import multiprocessing as mp
import platform as py_platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
FIRELINE_DIR = REPO_ROOT / "fireline"
for _p in (str(FIRELINE_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agents.fireline_strategies import (  # noqa: E402
    BaselineFirelineStrategy,
    PriorityFirelineStrategy,
)
from sim.config import apply_scenario, load_config  # noqa: E402
from sim.engine import simulate  # noqa: E402
from sim.state import make_state  # noqa: E402
from sim.strategy import NearestBurningStrategy, NoOpStrategy  # noqa: E402

OUT_DIR = FIRELINE_DIR / "outputs"

TRAIN_SEEDS = list(range(1000, 1030))
LEADERBOARD_SEEDS = [7, 13, 21, 42, 99]
SENSITIVITY_SEEDS = [7, 13, 21, 42, 99] + list(range(100, 125))
HELDOUT_SEEDS = list(range(100, 125))  # placeholder, replaced below
# Held-out = union, in a stable order: leaderboard seeds then 100..124.
HELDOUT_SEEDS = LEADERBOARD_SEEDS + list(range(100, 125))

# Verbatim from agents/run_fireline_experiments.py.
CANDIDATE_VARIANTS = (
    "baseline",
    "+priority",
    "+priority_concentrated",
    "+priority_fuelslope",
    "+firebreaks",
    "+priority+replanning",
    "+all",
)
REFERENCE_VARIANTS = ("nearest", "noop")
ALL_VARIANTS = CANDIDATE_VARIANTS + REFERENCE_VARIANTS

PRIORITY_TOGGLES = {
    "+priority": (False, False, False),
    "+priority_concentrated": (False, False, True),
    "+firebreaks": (True, False, False),
    "+priority+replanning": (False, True, False),
    "+all": (True, True, False),
    "+priority_fuelslope": (False, False, False),
}
SCORING_VARIANTS = {"+priority_fuelslope": "fuelslope"}


def build_cfg() -> dict:
    base = load_config(FIRELINE_DIR / "config.yaml")
    return apply_scenario(base, "windy_shift")


def make_strategy(variant: str, cfg: dict, risk_map=None):
    """Verbatim from agents/run_fireline_experiments.py (subset used here)."""
    if variant == "baseline":
        return BaselineFirelineStrategy(cfg)
    if variant in PRIORITY_TOGGLES:
        use_firebreaks, use_replanning, allow_duplicate_targets = (
            PRIORITY_TOGGLES[variant]
        )
        return PriorityFirelineStrategy(
            cfg,
            use_firebreaks=use_firebreaks,
            use_replanning=use_replanning,
            risk_map=risk_map,
            allow_duplicate_targets=allow_duplicate_targets,
            scoring=SCORING_VARIANTS.get(variant, "priority"),
        )
    if variant == "nearest":
        return NearestBurningStrategy()
    if variant == "noop":
        return NoOpStrategy()
    raise KeyError(variant)


def _run_one(task):
    variant, seed, phase = task
    cfg = build_cfg()
    # Same per-variant cfg toggles as run_fireline_experiments.
    run_cfg = copy.deepcopy(cfg)
    toggles = PRIORITY_TOGGLES.get(variant)
    if toggles is not None:
        run_cfg.setdefault("agents", {})["use_firebreaks"] = toggles[0]
        run_cfg["agents"]["use_replanning"] = toggles[1]
        run_cfg["agents"]["allow_duplicate_targets"] = toggles[2]
        run_cfg["agents"]["scoring"] = SCORING_VARIANTS.get(variant, "priority")
    state = make_state(run_cfg, seed=seed)
    strategy = make_strategy(variant, run_cfg)
    t0 = time.perf_counter()
    res = simulate(state, strategy, seed=seed, cfg=run_cfg)
    wall = time.perf_counter() - t0
    events = res.get("unit_events") or []
    firebreak_orders = sum(
        1 for ev in events if str(ev.get("kind", "")).lower() == "firebreak"
    )
    contained = res.get("containment_step") is not None
    return {
        "phase": phase,
        "variant": variant,
        "seed": int(seed),
        "burned_cells": int(res["burned_area_cells"]),
        "contained": int(contained),
        "containment_step": -1 if res.get("containment_step") is None
        else int(res["containment_step"]),
        "distance": float(res.get("distance_travelled_total", 0.0)),
        "units_used": int(res.get("resources_used_total", 0)),
        "firebreak_orders": int(firebreak_orders),
        "runtime_seconds": float(res.get("runtime_seconds", wall)),
        "wall_seconds": float(wall),
    }


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def run_tasks(tasks, n_workers=8):
    if n_workers > 1 and len(tasks) > 1:
        with mp.Pool(processes=min(n_workers, len(tasks))) as pool:
            return pool.map(_run_one, tasks)
    return [_run_one(t) for t in tasks]


def summarize(rows, variants):
    out = []
    for v in variants:
        sub = [r for r in rows if r["variant"] == v]
        burned = np.array([r["burned_cells"] for r in sub], dtype=float)
        not_cont = 1.0 - np.array([r["contained"] for r in sub], dtype=float)
        dist = np.array([r["distance"] for r in sub], dtype=float)
        units = np.array([r["units_used"] for r in sub], dtype=float)
        fb = np.array([r["firebreak_orders"] for r in sub], dtype=float)
        rt = np.array([r["runtime_seconds"] for r in sub], dtype=float)
        out.append({
            "variant": v,
            "n": len(sub),
            "mean_burned": float(burned.mean()) if len(sub) else float("nan"),
            "std_burned": float(burned.std(ddof=1)) if len(sub) > 1 else 0.0,
            "not_contained_rate": float(not_cont.mean()) if len(sub) else float("nan"),
            "mean_distance": float(dist.mean()) if len(sub) else float("nan"),
            "mean_units_used": float(units.mean()) if len(sub) else float("nan"),
            "mean_firebreak_orders": float(fb.mean()) if len(sub) else float("nan"),
            "seconds_per_run": float(rt.mean()) if len(sub) else float("nan"),
        })
    return out


def _within_1pct(a, b):
    hi = max(abs(a), abs(b))
    if hi == 0:
        return True
    return abs(a - b) <= 0.01 * hi


def apply_rule(train_summary):
    cands = [r for r in train_summary if r["variant"] in CANDIDATE_VARIANTS]
    best_burn = min(r["mean_burned"] for r in cands)
    pool = [r for r in cands if _within_1pct(r["mean_burned"], best_burn)]
    best_nc = min(r["not_contained_rate"] for r in pool)
    pool = [r for r in pool if _within_1pct(r["not_contained_rate"], best_nc)]
    pool.sort(key=lambda r: (r["mean_units_used"], r["mean_distance"]))
    return pool[0]["variant"], [r["variant"] for r in pool]


def write_csv(path, rows, fieldnames):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Training runs.
    tasks = [(v, s, "train") for v in ALL_VARIANTS for s in TRAIN_SEEDS]
    t0 = time.perf_counter()
    train_rows = run_tasks(tasks)
    print(f"train runs: {len(train_rows)} in {time.perf_counter()-t0:.1f}s", flush=True)
    train_summary = summarize(train_rows, ALL_VARIANTS)
    winner, tied = apply_rule(train_summary)
    print("winner:", winner, "tied pool:", tied, flush=True)

    # 2. Held-out runs: winner, +priority (current exported risk), nearest, noop.
    eval_variants = []
    for v in (winner, "+priority", "nearest", "noop"):
        if v not in eval_variants:
            eval_variants.append(v)
    tasks = [(v, s, "heldout") for v in eval_variants for s in HELDOUT_SEEDS]
    t0 = time.perf_counter()
    held_rows = run_tasks(tasks)
    print(f"heldout runs: {len(held_rows)} in {time.perf_counter()-t0:.1f}s", flush=True)
    held_summary = summarize(held_rows, eval_variants)

    all_rows = train_rows + held_rows
    write_csv(
        OUT_DIR / "strategy_selection_runs.csv",
        all_rows,
        [
            "phase", "variant", "seed", "burned_cells", "contained",
            "containment_step", "distance", "units_used",
            "firebreak_orders", "runtime_seconds", "wall_seconds",
        ],
    )
    write_csv(
        OUT_DIR / "strategy_selection_train_summary.csv",
        train_summary,
        list(train_summary[0].keys()),
    )
    write_csv(
        OUT_DIR / "strategy_selection_heldout_summary.csv",
        held_summary,
        list(held_summary[0].keys()),
    )

    # Per-seed counts: winner burned less than nearest on held-out seeds.
    win_b = {r["seed"]: r["burned_cells"] for r in held_rows if r["variant"] == winner}
    near_b = {r["seed"]: r["burned_cells"] for r in held_rows if r["variant"] == "nearest"}
    risk_b = {r["seed"]: r["burned_cells"] for r in held_rows if r["variant"] == "+priority"}
    seeds = sorted(win_b)
    win_lt_near = sum(1 for s in seeds if win_b[s] < near_b[s])
    win_lt_risk = sum(1 for s in seeds if win_b[s] < risk_b[s])
    win_eq_near = sum(1 for s in seeds if win_b[s] == near_b[s])

    meta = {
        "date": time.strftime("%Y-%m-%d"),
        "commit": _git_commit(),
        "python": py_platform.python_version(),
        "numpy": np.__version__,
        "winner": winner,
        "tied": tied,
        "win_lt_near": win_lt_near,
        "win_eq_near": win_eq_near,
        "win_lt_risk": win_lt_risk,
        "n_heldout": len(seeds),
        "seed_list": seeds,
    }
    import json
    (OUT_DIR / "strategy_selection_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
