"""Evaluation harness: compare strategies on identical states and seeds.

Usage:
    python evaluate.py --n 30
    python evaluate.py --scenario windy_shift --n 30
    python evaluate.py --all-scenarios --n 30
Saves results.csv/results.json (or results_<scenario>.csv/json) next to
this script.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from sim.config import apply_scenario, load_config
from sim.engine import simulate
from sim.state import make_state
from sim.strategy import NearestBurningStrategy, NoOpStrategy

METRICS = (
    "burned_area_cells",
    "burned_fraction_grid",
    "burned_fraction_burnable",
    "containment_step",
    "resources_used_total",
    "distance_travelled_total",
)


def run_experiment(strategies: dict, seeds: list[int], cfg: dict,
                   state_factory) -> dict:
    """Run every strategy on the identical states and seed list.

    Args:
        strategies: dict name -> strategy factory (callable returning a
            fresh strategy; a class such as NoOpStrategy works).
        seeds: list of seeds. For each seed, ``state_factory(seed)`` is
            called once and the same state and seed are used for every
            strategy.
        cfg: Config dict.
        state_factory: callable(seed) -> state dict.

    Returns:
        dict with "seeds" and "strategies": per strategy, "per_seed" rows
        and "summary" (mean/std metrics, pct_not_contained).
    """
    seed_list = [int(s) for s in seeds]
    max_steps = int(cfg["max_steps"])
    results: dict = {"seeds": seed_list, "strategies": {}}

    for name, factory in strategies.items():
        per_seed = []
        for s in seed_list:
            state = state_factory(s)
            strategy = factory() if callable(factory) else factory
            res = simulate(state, strategy, seed=s, cfg=cfg)
            raw_c = res["containment_step"]
            veg = np.asarray(state["vegetation"])
            n_grid = int(veg.size)
            n_burnable = int((veg != 0).sum())
            burned = int(res["burned_area_cells"])
            per_seed.append(
                {
                    "seed": s,
                    "burned_area_cells": burned,
                    "burned_fraction_grid": (
                        burned / float(n_grid) if n_grid else 0.0
                    ),
                    "burned_fraction_burnable": (
                        burned / float(n_burnable) if n_burnable else 0.0
                    ),
                    "containment_step": int(raw_c) if raw_c is not None else None,
                    "containment_step_effective": (
                        int(raw_c) if raw_c is not None else max_steps
                    ),
                    "contained": raw_c is not None,
                    "resources_used_total": int(res["resources_used_total"]),
                    "distance_travelled_total": float(res["distance_travelled_total"]),
                }
            )

        summary: dict = {}
        for metric in METRICS:
            key = "containment_step_effective" if metric == "containment_step" else metric
            vals = np.asarray([row[key] for row in per_seed], dtype=np.float64)
            summary[metric] = {
                "mean": float(vals.mean()) if vals.size else 0.0,
                "std": float(vals.std(ddof=0)) if vals.size else 0.0,
            }
        not_contained = sum(1 for row in per_seed if not row["contained"])
        summary["pct_not_contained"] = (
            100.0 * not_contained / float(len(per_seed)) if per_seed else 0.0
        )
        summary["n"] = len(per_seed)
        results["strategies"][name] = {"per_seed": per_seed, "summary": summary}

    return results


def _print_table(results: dict) -> None:
    header = (
        f"{'strategy':<18} {'burned_area':>18} {'frac_burnable':>18} "
        f"{'frac_grid':>18} {'containment':>18} "
        f"{'% not cont.':>11} {'cells_treated':>18} {'distance_m':>18}"
    )
    print(header)
    print("-" * len(header))
    for name, data in results["strategies"].items():
        s = data["summary"]
        def cell(m: str) -> str:
            return f"{s[m]['mean']:.3f} +/- {s[m]['std']:.3f}"
        print(
            f"{name:<18} {cell('burned_area_cells'):>18} "
            f"{cell('burned_fraction_burnable'):>18} "
            f"{cell('burned_fraction_grid'):>18} "
            f"{cell('containment_step'):>18} "
            f"{s['pct_not_contained']:>10.1f}% "
            f"{cell('resources_used_total'):>18} "
            f"{cell('distance_travelled_total'):>18}"
        )


def _save(results: dict, out_dir: Path, stem: str = "results") -> None:
    csv_path = out_dir / f"{stem}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "strategy", "seed", "burned_area_cells",
                "burned_fraction_grid", "burned_fraction_burnable",
                "containment_step", "contained", "resources_used_total",
                "distance_travelled_total",
            ]
        )
        for name, data in results["strategies"].items():
            for row in data["per_seed"]:
                writer.writerow(
                    [
                        name,
                        row["seed"],
                        row["burned_area_cells"],
                        row["burned_fraction_grid"],
                        row["burned_fraction_burnable"],
                        row["containment_step"],
                        row["contained"],
                        row["resources_used_total"],
                        row["distance_travelled_total"],
                    ]
                )
    json_path = out_dir / f"{stem}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"saved {csv_path}")
    print(f"saved {json_path}")


def _run_one(cfg: dict, seeds: list[int], scenario: str | None = None) -> dict:
    """Run both strategies on ``cfg`` (with optional scenario applied)."""
    run_cfg = apply_scenario(cfg, scenario)
    strategies = {"NoOp": NoOpStrategy, "NearestBurning": NearestBurningStrategy}
    results = run_experiment(
        strategies, seeds, run_cfg, lambda s: make_state(run_cfg, seed=s)
    )
    if scenario is not None:
        results["scenario"] = scenario
    return results


def main() -> None:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Compare FIRELINE strategies.")
    parser.add_argument("--n", type=int, default=30, help="number of seeds")
    parser.add_argument("--config", default=str(root / "config.yaml"))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--scenario", default=None, help="scenario name from config")
    group.add_argument(
        "--all-scenarios", action="store_true", help="run every scenario in config"
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    seeds = list(range(args.n))

    if args.all_scenarios:
        names = list((cfg.get("scenarios") or {}).keys())
        for name in names:
            print(f"=== scenario: {name} ===")
            results = _run_one(cfg, seeds, name)
            _print_table(results)
            _save(results, root, stem=f"results_{name}")
    else:
        scenario = args.scenario
        if scenario is not None:
            if scenario not in (cfg.get("scenarios") or {}):
                parser.error(f"unknown scenario {scenario!r}")
            print(f"=== scenario: {scenario} ===")
        results = _run_one(cfg, seeds, scenario)
        _print_table(results)
        stem = "results" if scenario is None else f"results_{scenario}"
        _save(results, root, stem=stem)


if __name__ == "__main__":
    main()
