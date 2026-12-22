"""Experiment metrics: tidy summary with confidence intervals and ablation plot (Role 3).

Per-run metrics:
    burned_area         - cells burned at least once
    containment_time    - step when the fire was out (max_steps if not contained)
    resources_used      - suppress actions + firebreak actions
    distance_travelled  - total cells travelled by all units
"""
from __future__ import annotations

import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats

EXPERIMENT_METRICS = [
    "burned_area",
    "containment_time",
    "resources_used",
    "distance_travelled",
]


def summarize(results: pd.DataFrame, metrics=None, confidence: float = 0.95) -> pd.DataFrame:
    """Mean and confidence interval per variant and metric."""
    metrics = list(metrics or EXPERIMENT_METRICS)
    rows = []
    for variant in results["variant"].drop_duplicates():
        group = results[results["variant"] == variant]
        for metric in metrics:
            values = group[metric].astype(float).to_numpy()
            n = len(values)
            mean = float(values.mean())
            if n > 1:
                sd = float(values.std(ddof=1))
                half = float(
                    stats.t.ppf(0.5 + confidence / 2.0, n - 1) * sd / math.sqrt(n)
                )
            else:
                half = 0.0
            rows.append(
                {
                    "variant": variant,
                    "metric": metric,
                    "n": n,
                    "mean": mean,
                    "ci95_low": mean - half,
                    "ci95_high": mean + half,
                }
            )
    return pd.DataFrame(rows)


def plot_ablation(summary: pd.DataFrame, output_path, metrics=None,
                  title: str = "Ablation: baseline vs optimised") -> None:
    """One bar per variant per metric, with error bars = confidence interval."""
    metrics = list(metrics or EXPERIMENT_METRICS)
    n_metrics = len(metrics)
    n_cols = 2
    n_rows = math.ceil(n_metrics / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 4 * n_rows), squeeze=False)

    variants = list(summary["variant"].drop_duplicates())
    for ax, metric in zip(axes.flat, metrics):
        sub = summary[summary["metric"] == metric].set_index("variant").loc[variants]
        means = sub["mean"].to_numpy()
        lower = means - sub["ci95_low"].to_numpy()
        upper = sub["ci95_high"].to_numpy() - means
        ax.bar(variants, means, yerr=[lower, upper], capsize=4, color="#c0504d")
        ax.set_title(metric)
        ax.set_ylabel("mean")
        ax.tick_params(axis="x", rotation=15)
        ax.grid(axis="y", alpha=0.3, linestyle="--")

    for ax in list(axes.flat)[n_metrics:]:
        ax.set_visible(False)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
