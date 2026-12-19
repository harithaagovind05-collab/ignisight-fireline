"""Run strategy ablation experiments over many seeds (Role 3).

Usage:
    python -m agents.run_experiments [--seeds N]

Outputs in config agents.results_dir:
    experiments.csv  - tidy table, one row per variant x seed
    summary.csv      - mean and confidence interval per variant and metric
    ablation.png     - one bar per variant, error bars = confidence interval
"""
from __future__ import annotations

import argparse

import pandas as pd

from agents import stubs
from agents.config import load_config, resolve_path
from agents.layers import load_layers
from agents.metrics import EXPERIMENT_METRICS, plot_ablation, summarize
from agents.strategies import make_strategy

# Cumulative variants: each stage adds one optimised feature.
VARIANTS = (
    ("baseline", {"priority": False, "firebreaks": False, "replanning": False}),
    ("+priority", {"priority": True, "firebreaks": False, "replanning": False}),
    ("+firebreaks", {"priority": True, "firebreaks": True, "replanning": False}),
    ("+replanning", {"priority": True, "firebreaks": True, "replanning": True}),
)


def get_simulator(config: dict):
    """One-line swap between the stub simulator and the real simulator."""
    if config["agents"]["use_stub"]:
        return stubs
    raise NotImplementedError(
        "Real simulator is not connected yet. Plug it in here, or set agents.use_stub: true."
    )


def run_experiments(config: dict | None = None, seeds=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run every variant on the same seeds and return (results, summary)."""
    config = config or load_config()
    agents_cfg = config["agents"]
    use_stub = bool(agents_cfg["use_stub"])
    simulator = get_simulator(config)

    if seeds is None:
        start = int(agents_cfg["seed_start"])
        seeds = list(range(start, start + int(agents_cfg["seed_count"])))
    else:
        seeds = list(seeds)

    real_layers = None if use_stub else load_layers(config=config)
    rows = []
    for seed in seeds:
        layers = (
            simulator.make_stub_layers(config, seed) if use_stub else real_layers
        )
        for name, flags in VARIANTS:
            strategy = make_strategy(config, **flags)
            metrics = simulator.run_episode(strategy, layers, config, seed)
            rows.append({"variant": name, "seed": int(seed), **metrics})

    results = pd.DataFrame(rows)
    summary = summarize(
        results,
        EXPERIMENT_METRICS,
        confidence=float(agents_cfg["confidence_level"]),
    )
    return results, summary


def save_outputs(results: pd.DataFrame, summary: pd.DataFrame, config: dict):
    """Write experiments.csv, summary.csv and ablation.png."""
    out_dir = resolve_path(config["agents"]["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_dir / "experiments.csv", index=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    plot_ablation(summary, out_dir / "ablation.png", EXPERIMENT_METRICS)
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Run wildfire agent ablation experiments")
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    parser.add_argument("--seeds", type=int, default=None, help="Override seed_count")
    args = parser.parse_args()

    config = load_config(args.config)
    seeds = None
    if args.seeds is not None:
        start = int(config["agents"]["seed_start"])
        seeds = list(range(start, start + args.seeds))

    results, summary = run_experiments(config=config, seeds=seeds)
    out_dir = save_outputs(results, summary, config)
    print(summary.to_string(index=False))
    print(f"\nSaved results to {out_dir}")


if __name__ == "__main__":
    main()
