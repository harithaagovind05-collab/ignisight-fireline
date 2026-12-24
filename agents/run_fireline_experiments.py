"""Run strategy ablation experiments on the real FIRELINE simulator (Role 3).

Usage:
    python -m agents.run_fireline_experiments --seeds 5

Variants (same seeds for every variant):
    baseline, +priority, +priority_concentrated, +firebreaks,
    +priority+replanning, +all, +priority_norisk, +priority_shuffled_risk,
    sim_fixture, noop

Scenarios:
    data/processed/public/scenarios/*.npz  (calm_baseline, wind_shift, windy_dry)
    fireline/config.yaml presets           (calm, windy_shift, dry_multi_ignition)

Outputs in config agents.results_dir:
    fireline_runs.csv, fireline_summary.csv, fireline_paired.csv,
    fireline_pairwise.csv, fireline_sensitivity_runs.csv,
    fireline_sensitivity_summary.csv, ablation_fireline.png
"""
from __future__ import annotations

import argparse
import copy
import math
import multiprocessing
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from agents.config import load_config, resolve_path
from agents.fireline_strategies import (
    BaselineFirelineStrategy,
    PriorityFirelineStrategy,
)
from agents.real_resources import (
    apply_real_resources,
    config_source_from_agents,
    use_real_resources,
)
from fireline.sim.config import apply_scenario, load_config as load_sim_config
from fireline.sim.engine import simulate
from fireline.sim.state import make_state
from fireline.sim.strategy import NearestBurningStrategy, NoOpStrategy
from fireline.sim.weather import weather_at

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIRELINE_CONFIG_PATH = PROJECT_ROOT / "fireline" / "config.yaml"

NPZ_SCENARIOS = ("calm_baseline", "wind_shift", "windy_dry")
FIRELINE_PRESETS = ("calm", "windy_shift", "dry_multi_ignition")
SCENARIOS = NPZ_SCENARIOS + FIRELINE_PRESETS

VARIANTS = (
    "baseline",
    "+priority",
    "+priority_concentrated",
    "+priority_fuelslope",
    "+firebreaks",
    "+priority+replanning",
    "+all",
    "+priority_norisk",
    "+priority_shuffled_risk",
    "sim_fixture",
    "noop",
)

# (use_firebreaks, use_replanning, allow_duplicate_targets) per variant.
PRIORITY_TOGGLES = {
    "+priority": (False, False, False),
    "+priority_concentrated": (False, False, True),
    "+firebreaks": (True, False, False),
    "+priority+replanning": (False, True, False),
    "+all": (True, True, False),
    "+priority_norisk": (False, False, False),
    "+priority_shuffled_risk": (False, False, False),
    "+priority_fuelslope": (False, False, False),
}

# Strategy scoring mode per variant (default "priority").
SCORING_VARIANTS = {"+priority_fuelslope": "fuelslope"}

# Fixed seed for the shuffled-risk variant.
SHUFFLED_RISK_SEED = 0

# (reference, target) pairs for the key paired comparisons.
KEY_PAIRS = (
    ("+priority_norisk", "+priority"),
    ("+priority_shuffled_risk", "+priority"),
    ("+priority", "+firebreaks"),
    ("+priority", "+priority_concentrated"),
    ("+priority", "+priority_fuelslope"),
)

SENSITIVITY_SCENARIOS = ("dry_multi_ignition", "windy_dry")
SENSITIVITY_UNIT_COUNTS = (4, 8, 12)
SENSITIVITY_VARIANTS = ("baseline", "+priority")
EXTRA_UNIT_STARTS = (
    (10, 32),
    (32, 10),
    (32, 54),
    (54, 32),
    (10, 10),
    (10, 54),
    (54, 10),
    (54, 54),
)

METRICS = (
    "burned_area_cells",
    "containment_step",
    "resources_used_total",
    "distance_travelled_total",
    "forced_changes",
    "voluntary_switches",
)


def _scenario_dir(config: dict) -> Path:
    path = (config.get("public_data") or {}).get(
        "scenarios_dir", "data/processed/public/scenarios"
    )
    return resolve_path(path)


def build_npz_scenario_cfg(
    base_cfg: dict, scenario: str, root_agents: dict, scenarios_dir: Path | None = None
) -> dict:
    """Build a FIRELINE config for one .npz scenario.

    Wind speed and direction series go into ``cfg["weather"]["wind_shifts"]``
    (one shift per 10-minute step). Moisture is a constant scalar set from
    the scenario mean through ``cfg["_moisture_override"]``.
    """
    if scenarios_dir is None:
        scenarios_dir = resolve_path("data/processed/public/scenarios")
    path = Path(scenarios_dir) / f"{scenario}.npz"
    with np.load(path, allow_pickle=False) as z:
        speed = np.asarray(z["wind_speed"], dtype=float)
        direction = np.asarray(z["wind_direction"], dtype=float)
        moisture_mean = (
            float(np.mean(z["moisture"]))
            if "moisture" in z
            else float(base_cfg.get("moisture_base", 0.35))
        )
    if speed.shape != direction.shape or speed.ndim != 1:
        raise ValueError(
            f"Scenario {scenario!r} wind series must be 1-D with equal length, "
            f"got {speed.shape} and {direction.shape}"
        )

    cfg = copy.deepcopy(base_cfg)
    weather = cfg.setdefault("weather", {})
    weather["wind_speed_base"] = float(speed[0])
    weather["wind_dir_base_deg"] = float(direction[0])
    weather["wind_shifts"] = [
        {
            "t_step": int(t),
            "new_dir_deg": float(direction[t]),
            "new_speed": float(speed[t]),
        }
        for t in range(len(speed))
    ]
    weather["moisture_daily_amplitude"] = 0.0
    weather["gust_std"] = 0.0
    cfg["_wind_override"] = True
    cfg["_moisture_override"] = moisture_mean
    cfg["moisture_base"] = moisture_mean
    cfg["agents"] = copy.deepcopy(root_agents)
    # With use_real_resources true: all 6 real units replace scenario units
    # (scenario num_units is ignored). cfg is a fresh deepcopy.
    return apply_real_resources(cfg, root_agents)


def build_scenario_cfg(
    base_cfg: dict,
    scenario: str,
    root_agents: dict,
    scenarios_dir: Path | None = None,
) -> dict:
    """Return a fresh scenario config for an npz scenario or fireline preset."""
    if scenario in NPZ_SCENARIOS:
        return build_npz_scenario_cfg(base_cfg, scenario, root_agents, scenarios_dir)
    if scenario in FIRELINE_PRESETS:
        cfg = apply_scenario(base_cfg, scenario)
        cfg["agents"] = copy.deepcopy(root_agents)
        # With use_real_resources true: all 6 real units replace the
        # scenario's num_units subset (2 or 4). cfg is a fresh deepcopy.
        return apply_real_resources(cfg, root_agents)
    raise KeyError(
        f"Unknown scenario {scenario!r}; choose from {list(SCENARIOS)}"
    )


def build_scenario_cfg_with_n_units(
    base_cfg: dict,
    scenario: str,
    root_agents: dict,
    n: int,
    scenarios_dir: Path | None = None,
) -> dict:
    """Return a fresh scenario config with only the first ``n`` real units.

    This first calls ``apply_real_resources`` as ``build_scenario_cfg`` does,
    then truncates ``cfg["units"]`` to the first ``n`` loaded real units
    (file order, same positions/speed/capacity/cooldown). It does not invent
    synthetic units or scale real specs.

    ``root_agents.use_real_resources`` must be true; otherwise the real unit
    source is not loaded.
    """
    if not use_real_resources(root_agents):
        raise ValueError(
            "build_scenario_cfg_with_n_units requires "
            "agents.use_real_resources: true"
        )
    if scenario in NPZ_SCENARIOS:
        cfg = build_npz_scenario_cfg(base_cfg, scenario, root_agents, scenarios_dir)
    elif scenario in FIRELINE_PRESETS:
        cfg = apply_scenario(base_cfg, scenario)
        cfg["agents"] = copy.deepcopy(root_agents)
        cfg = apply_real_resources(cfg, root_agents)
    else:
        raise KeyError(
            f"Unknown scenario {scenario!r}; choose from {list(SCENARIOS)}"
        )
    from agents.real_resources import apply_real_resources_with_n_units

    return apply_real_resources_with_n_units(cfg, root_agents, n)


def make_strategy(variant: str, cfg: dict, risk_map=None):
    """Create a fresh strategy for one run."""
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
    if variant == "sim_fixture":
        return NearestBurningStrategy()
    if variant == "noop":
        return NoOpStrategy()
    raise KeyError(f"Unknown variant {variant!r}")


def variant_risk_map(variant: str, original_risk_map):
    """Strategy-owned risk map for a variant, or None to use the real map.

    State risk_map is never changed, so fire spread is the same for all
    variants.
    """
    if variant == "+priority_norisk":
        shape = np.asarray(original_risk_map).shape
        return np.ones(shape, dtype=np.float32)
    if variant == "+priority_shuffled_risk":
        original = np.asarray(original_risk_map, dtype=np.float32).copy()
        flat = original.ravel()
        perm = np.random.default_rng(SHUFFLED_RISK_SEED).permutation(flat.size)
        return flat[perm].reshape(original.shape)
    return None


def _run_one(task) -> dict:
    """Run one (scenario, seed, variant) task. Top-level for multiprocessing."""
    (
        scenario,
        scenario_source,
        seed,
        variant,
        run_cfg,
        stopped_small_threshold,
    ) = task
    state = make_state(run_cfg, seed=seed)
    # Variant maps go to the strategy only; state risk_map stays original.
    risk_map = variant_risk_map(variant, state["risk_map"])
    strategy = make_strategy(variant, run_cfg, risk_map=risk_map)
    res = simulate(state, strategy, seed=seed, cfg=run_cfg)
    raw_c = res["containment_step"]
    burned_area = int(res["burned_area_cells"])
    forced_changes = int(sum(getattr(strategy, "forced_changes", {}).values()))
    voluntary_switches = int(
        sum(getattr(strategy, "voluntary_switches", {}).values())
    )
    return {
        "scenario": scenario,
        "scenario_source": scenario_source,
        "config_source": config_source_from_agents(run_cfg.get("agents")),
        "variant": variant,
        "seed": seed,
        "burned_area_cells": burned_area,
        "containment_step": None if raw_c is None else int(raw_c),
        "contained": raw_c is not None,
        "stopped_small": burned_area < stopped_small_threshold,
        "resources_used_total": int(res["resources_used_total"]),
        "distance_travelled_total": float(res["distance_travelled_total"]),
        "forced_changes": forced_changes,
        "voluntary_switches": voluntary_switches,
        "runtime_seconds": float(res.get("runtime_seconds", 0.0)),
    }


def run_fireline_experiments(
    seeds=None,
    scenarios=None,
    variants=None,
    base_cfg: dict | None = None,
    root_config: dict | None = None,
    scenarios_dir: Path | None = None,
    n_workers: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run all variants on identical scenario/seed combinations.

    Uses ``n_workers`` processes when greater than 1 (default from config
    ``agents.n_workers``). Same seeds give the same rows as a serial run.
    Returns ``(runs, summary)`` DataFrames.
    """
    root_config = root_config or load_config()
    root_agents = root_config.get("agents") or {}
    base_cfg = base_cfg or load_sim_config(FIRELINE_CONFIG_PATH)
    if scenarios_dir is None:
        scenarios_dir = _scenario_dir(root_config)
    # Monotonic sweep guard: once set to a non-empty tuple, keep it for the rest of
    # the process so the real_resources non-sweep path does not accidentally become the
    # sweep path after a prior sweep call. Tests that need the non-sweep real_resources
    # path set this to None before calling run_fireline_experiments and restore it after.
    sweep_mode = use_real_resources(root_agents) and (RUN_REAL_COUNTS is not None)
    if sweep_mode:
        if scenarios is None:
            scenario_names = [
                "calm", "calm_baseline", "dry_multi_ignition",
                "wind_shift", "windy_dry", "windy_shift",
            ]
        else:
            scenario_names = [s for s in scenarios if s in SCENARIOS]
            if len(scenario_names) < len(scenarios):
                missing = set(scenarios) - set(SCENARIOS)
                raise KeyError(
                    f"Unknown scenario(s) in sweep: {sorted(missing)}; "
                    f"choose from {list(SCENARIOS)}"
                )
        variant_names = ["baseline"]
        seed_start = int(root_agents.get("seed_start", 0))
        seed_count = int(root_agents.get("seed_count", 30))
        seeds = list(range(seed_start, seed_start + seed_count))
    elif use_real_resources(root_agents):
        scenario_names = list(SCENARIOS if scenarios is None else scenarios)
        unknown = [s for s in scenario_names if s not in SCENARIOS]
        if unknown:
            raise KeyError(
                f"Unknown scenarios {unknown}; choose from {list(SCENARIOS)}"
            )
        variant_names = list(VARIANTS if variants is None else variants)
        unknown = [v for v in variant_names if v not in VARIANTS]
        if unknown:
            raise KeyError(
                f"Unknown variants {unknown}; choose from {list(VARIANTS)}"
            )
        if seeds is None:
            start = int(root_agents.get("seed_start", 0))
            seeds = list(range(start, start + int(root_agents.get("seed_count", 30))))
        else:
            seeds = [int(s) for s in seeds]
    else:
        scenario_names = list(SCENARIOS if scenarios is None else scenarios)
        unknown = [s for s in scenario_names if s not in SCENARIOS]
        if unknown:
            raise KeyError(
                f"Unknown scenarios {unknown}; choose from {list(SCENARIOS)}"
            )
        variant_names = list(VARIANTS if variants is None else variants)
        unknown = [v for v in variant_names if v not in VARIANTS]
        if unknown:
            raise KeyError(
                f"Unknown variants {unknown}; choose from {list(VARIANTS)}"
            )
        if seeds is None:
            start = int(root_agents.get("seed_start", 0))
            seeds = list(range(start, start + int(root_agents.get("seed_count", 30))))
        else:
            seeds = [int(s) for s in seeds]
    grid_size = int(base_cfg.get("grid_size", 64))
    stopped_small_frac = float(root_agents.get("stopped_small_frac", 0.05))
    stopped_small_threshold = stopped_small_frac * grid_size * grid_size
    if n_workers is None:
        n_workers = int(root_agents.get("n_workers", 1) or 1)
    n_workers = max(1, int(n_workers))

    # When this runner is called for a resource-count sweep it builds one
    # scenario config per (scenario, unit_count). Outside the sweep it builds
    # the full 6-unit real-resources config per scenario (the existing path).
    if sweep_mode:
        scenario_cfgs = {}
        for name in scenario_names:
            for n in RUN_REAL_COUNTS:
                scenario_cfgs[(name, n)] = build_scenario_cfg_with_n_units(
                    base_cfg, name, root_agents, n, scenarios_dir=scenarios_dir
                )
    else:
        scenario_cfgs = {
            name: build_scenario_cfg(
                base_cfg, name, root_agents, scenarios_dir=scenarios_dir
            )
            for name in scenario_names
        }

    tasks = []
    task_n = []
    if sweep_mode:
        for (scenario, n), scenario_cfg in scenario_cfgs.items():
            for seed in seeds:
                for variant in variant_names:
                    run_cfg = copy.deepcopy(scenario_cfg)
                    toggles = PRIORITY_TOGGLES.get(variant)
                    if toggles is not None:
                        run_cfg.setdefault("agents", {})["use_firebreaks"] = toggles[0]
                        run_cfg["agents"]["use_replanning"] = toggles[1]
                        run_cfg["agents"]["allow_duplicate_targets"] = toggles[2]
                        run_cfg["agents"]["scoring"] = SCORING_VARIANTS.get(
                            variant, "priority"
                        )
                    tasks.append(
                        (
                            scenario,
                            "npz" if scenario in NPZ_SCENARIOS else "fireline_preset",
                            seed,
                            variant,
                            run_cfg,
                            stopped_small_threshold,
                        )
                    )
                    task_n.append(int(n))
    else:
        for scenario in scenario_names:
            scenario_cfg = scenario_cfgs[scenario]
            for seed in seeds:
                for variant in variant_names:
                    run_cfg = copy.deepcopy(scenario_cfg)
                    toggles = PRIORITY_TOGGLES.get(variant)
                    if toggles is not None:
                        run_cfg.setdefault("agents", {})["use_firebreaks"] = toggles[0]
                        run_cfg["agents"]["use_replanning"] = toggles[1]
                        run_cfg["agents"]["allow_duplicate_targets"] = toggles[2]
                        run_cfg["agents"]["scoring"] = SCORING_VARIANTS.get(
                            variant, "priority"
                        )
                    tasks.append(
                        (
                            scenario,
                            "npz" if scenario in NPZ_SCENARIOS else "fireline_preset",
                            seed,
                            variant,
                            run_cfg,
                            stopped_small_threshold,
                        )
                    )

    if n_workers > 1 and len(tasks) > 1:
        workers = min(n_workers, len(tasks))
        with multiprocessing.Pool(processes=workers) as pool:
            rows = pool.map(_run_one, tasks)
    else:
        rows = [_run_one(task) for task in tasks]

    # When the sweep path is active, record the real unit count per row.
    if sweep_mode:
        enriched = []
        for row, n in zip(rows, task_n):
            row = dict(row)
            row["n_units"] = n
            row["ended_naturally_or_contained"] = (
                100.0 if row["contained"] else 0.0
            )
            enriched.append(row)
        runs = pd.DataFrame(enriched)
        return runs, summarize_fireline(
            runs,
            confidence=float(root_agents.get("confidence_level", 0.95)),
            grid_size=grid_size,
            stopped_small_frac=stopped_small_frac,
        )

    runs = pd.DataFrame(rows)

    confidence = float(root_agents.get("confidence_level", 0.95))
    summary = summarize_fireline(
        runs,
        confidence=confidence,
        grid_size=grid_size,
        stopped_small_frac=stopped_small_frac,
    )
    return runs, summary


# Default unit counts for the resource-count sweep.
RUN_REAL_COUNTS=(1,2,3,4,5,6)

# Monotonic sweep guard: once set to a non-empty tuple, keep it for the rest of
# the process so the real_resources non-sweep path does not accidentally become the
# sweep path after a prior sweep call. Tests that need the non-sweep real_resources
# path set this to None before calling run_fireline_experiments and restore it after.


def _source_group_keys(runs: pd.DataFrame, base: tuple[str, ...]) -> list[str]:
    """Add config_source to group keys when present so sources never mix."""
    keys = list(base)
    if "config_source" in runs.columns and "config_source" not in keys:
        keys.append("config_source")
    return keys


def summarize_fireline(
    runs: pd.DataFrame,
    confidence: float = 0.95,
    grid_size: int = 64,
    stopped_small_frac: float = 0.05,
    group_cols: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Mean, median, 95% CI and stop rates per group and metric."""
    rows = []
    threshold = stopped_small_frac * grid_size * grid_size
    if group_cols is None:
        group_cols = ["scenario", "variant"]
    # Never merge sim_defaults and real_resources into one group.
    group_cols = _source_group_keys(runs, tuple(group_cols))
    for key, group in runs.groupby(group_cols, sort=False):
        key_values = key if isinstance(key, tuple) else (key,)
        bases = dict(zip(group_cols, key_values))
        n_runs = len(group)
        ended_pct = (
            100.0 * float(group["contained"].astype(bool).mean()) if n_runs else 0.0
        )
        if "stopped_small" in group:
            small_pct = (
                100.0 * float(group["stopped_small"].astype(bool).mean())
                if n_runs
                else 0.0
            )
        else:
            burned = pd.to_numeric(group["burned_area_cells"], errors="coerce")
            small_pct = (
                100.0 * float((burned < threshold).mean()) if n_runs else 0.0
            )
        for metric in METRICS:
            vals = pd.to_numeric(group[metric], errors="coerce").dropna()
            values = vals.to_numpy(dtype=float)
            n = len(values)
            if n == 0:
                mean = median = ci_low = ci_high = float("nan")
            else:
                mean = float(values.mean())
                median = float(np.median(values))
                if n > 1:
                    sd = float(values.std(ddof=1))
                    half = float(
                        stats.t.ppf(0.5 + confidence / 2.0, n - 1)
                        * sd
                        / math.sqrt(n)
                    )
                else:
                    half = 0.0
                ci_low = mean - half
                ci_high = mean + half
            row = dict(bases)
            row.update(
                {
                    "metric": metric,
                    "n": int(n),
                    "n_runs": int(n_runs),
                    "mean": mean,
                    "median": median,
                    "ci95_low": ci_low,
                    "ci95_high": ci_high,
                    "ended_naturally_or_contained": ended_pct,
                    "stopped_small_pct": small_pct,
                }
            )
            rows.append(row)
    return pd.DataFrame(rows)


def paired_vs_baseline(
    runs: pd.DataFrame, confidence: float = 0.95
) -> pd.DataFrame:
    """Paired mean difference (variant - baseline) and 95% CI per scenario.

    Pairs use the same scenario and seed for variant and baseline.
    """
    rows = []
    group_keys = _source_group_keys(runs, ("scenario",))
    for key, group in runs.groupby(group_keys, sort=False):
        key_values = key if isinstance(key, tuple) else (key,)
        bases = dict(zip(group_keys, key_values))
        base = group[group["variant"] == "baseline"].set_index("seed")
        for variant in VARIANTS:
            if variant == "baseline":
                continue
            sub = group[group["variant"] == variant].set_index("seed")
            for metric in METRICS:
                base_vals = pd.to_numeric(base[metric], errors="coerce")
                sub_vals = pd.to_numeric(sub[metric], errors="coerce")
                joined = pd.concat(
                    [sub_vals.rename("variant"), base_vals.rename("baseline")],
                    axis=1,
                    join="inner",
                ).dropna()
                diffs = (
                    joined["variant"].to_numpy(dtype=float)
                    - joined["baseline"].to_numpy(dtype=float)
                )
                n = len(diffs)
                if n == 0:
                    mean_diff = ci_low = ci_high = float("nan")
                else:
                    mean_diff = float(diffs.mean())
                    if n > 1:
                        sd = float(diffs.std(ddof=1))
                        half = float(
                            stats.t.ppf(0.5 + confidence / 2.0, n - 1)
                            * sd
                            / math.sqrt(n)
                        )
                    else:
                        half = 0.0
                    ci_low = mean_diff - half
                    ci_high = mean_diff + half
                row = dict(bases)
                row.update(
                    {
                        "variant": variant,
                        "metric": metric,
                        "n": int(n),
                        "mean_diff_vs_baseline": mean_diff,
                        "ci95_low": ci_low,
                        "ci95_high": ci_high,
                    }
                )
                rows.append(row)
    return pd.DataFrame(rows)


def paired_vs_variant(
    runs: pd.DataFrame, reference: str, target: str, confidence: float = 0.95
) -> pd.DataFrame:
    """Paired mean difference (target - reference) and 95% CI per scenario."""
    rows = []
    group_keys = _source_group_keys(runs, ("scenario",))
    for key, group in runs.groupby(group_keys, sort=False):
        key_values = key if isinstance(key, tuple) else (key,)
        bases = dict(zip(group_keys, key_values))
        ref = group[group["variant"] == reference].set_index("seed")
        tgt = group[group["variant"] == target].set_index("seed")
        for metric in METRICS:
            ref_vals = pd.to_numeric(ref[metric], errors="coerce")
            tgt_vals = pd.to_numeric(tgt[metric], errors="coerce")
            joined = pd.concat(
                [tgt_vals.rename("target"), ref_vals.rename("reference")],
                axis=1,
                join="inner",
            ).dropna()
            diffs = (
                joined["target"].to_numpy(dtype=float)
                - joined["reference"].to_numpy(dtype=float)
            )
            n = len(diffs)
            if n == 0:
                mean_diff = ci_low = ci_high = float("nan")
            else:
                mean_diff = float(diffs.mean())
                if n > 1:
                    sd = float(diffs.std(ddof=1))
                    half = float(
                        stats.t.ppf(0.5 + confidence / 2.0, n - 1)
                        * sd
                        / math.sqrt(n)
                    )
                else:
                    half = 0.0
                ci_low = mean_diff - half
                ci_high = mean_diff + half
            row = dict(bases)
            row.update(
                {
                    "variant": target,
                    "reference": reference,
                    "metric": metric,
                    "n": int(n),
                    "mean_diff": mean_diff,
                    "ci95_low": ci_low,
                    "ci95_high": ci_high,
                }
            )
            rows.append(row)
    return pd.DataFrame(rows)


def key_pairwise_comparisons(
    runs: pd.DataFrame, confidence: float = 0.95
) -> pd.DataFrame:
    """Requested paired comparisons with 95% CI per scenario and metric."""
    frames = []
    for reference, target in KEY_PAIRS:
        sub = paired_vs_variant(
            runs, reference=reference, target=target, confidence=confidence
        )
        sub.insert(1, "comparison", f"{target} vs {reference}")
        frames.append(sub)
    if not frames:
        return pd.DataFrame(
            columns=[
                "scenario",
                "comparison",
                "variant",
                "reference",
                "metric",
                "n",
                "mean_diff",
                "ci95_low",
                "ci95_high",
            ]
        )
    return pd.concat(frames, ignore_index=True)


def baseline_fixture_mismatches(runs: pd.DataFrame) -> pd.DataFrame:
    """Seeds where baseline and sim_fixture burned area differ (sanity row)."""
    keys = _source_group_keys(runs, ("scenario", "seed"))
    base = runs[runs["variant"] == "baseline"].set_index(keys)[
        "burned_area_cells"
    ]
    fix = runs[runs["variant"] == "sim_fixture"].set_index(keys)[
        "burned_area_cells"
    ]
    both = pd.concat(
        [base.rename("baseline"), fix.rename("sim_fixture")], axis=1, join="inner"
    )
    diff = both[both["baseline"] != both["sim_fixture"]].reset_index()
    return diff


def plot_ablation_fireline(summary: pd.DataFrame, output_path) -> None:
    """Burned area per variant, one panel per scenario (and config_source).

    sim_defaults and real_resources panels are always separate.
    """
    has_source = "config_source" in summary.columns
    if has_source:
        panels = list(
            dict.fromkeys(
                zip(summary["scenario"], summary["config_source"])
            )
        )
        single_source = summary["config_source"].nunique() <= 1
    else:
        panels = [(s, None) for s in dict.fromkeys(summary["scenario"])]
        single_source = True
    n_scenarios = len(panels)
    ncols = 2 if n_scenarios > 1 else 1
    nrows = max(1, math.ceil(n_scenarios / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(6 * ncols, 3.6 * nrows), squeeze=False
    )
    for ax, (scenario, source) in zip(axes.flat, panels):
        mask = (summary["scenario"] == scenario) & (
            summary["metric"] == "burned_area_cells"
        )
        if source is not None:
            mask &= summary["config_source"] == source
        sub = summary[mask].set_index("variant")
        sub = sub.reindex(list(VARIANTS))
        means = np.nan_to_num(sub["mean"].to_numpy(dtype=float))
        low = np.nan_to_num(sub["ci95_low"].to_numpy(dtype=float))
        high = np.nan_to_num(sub["ci95_high"].to_numpy(dtype=float))
        lower = np.maximum(means - low, 0.0)
        upper = np.maximum(high - means, 0.0)
        ax.bar(
            list(VARIANTS),
            means,
            yerr=[lower, upper],
            capsize=3,
            color="#c0504d",
        )
        ax.set_title(scenario if single_source else f"{scenario} ({source})")
        ax.set_ylabel("burned area (cells)")
        ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="y", alpha=0.3, linestyle="--")
    for ax in list(axes.flat)[n_scenarios:]:
        ax.set_visible(False)
    fig.suptitle("FIRELINE ablation: burned area (mean and 95% CI)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)


def save_fireline_outputs(
    runs: pd.DataFrame, summary: pd.DataFrame, config: dict
) -> Path:
    """Write runs, summary, paired comparison and plot outputs."""
    out_dir = resolve_path((config.get("agents") or {}).get("results_dir", "agents/results"))
    out_dir.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out_dir / "fireline_runs.csv", index=False)
    summary.to_csv(out_dir / "fireline_summary.csv", index=False)
    confidence = float(
        (config.get("agents") or {}).get("confidence_level", 0.95)
    )
    paired_vs_baseline(runs, confidence=confidence).to_csv(
        out_dir / "fireline_paired.csv", index=False
    )
    key_pairwise_comparisons(runs, confidence=confidence).to_csv(
        out_dir / "fireline_pairwise.csv", index=False
    )
    plot_ablation_fireline(summary, out_dir / "ablation_fireline.png")
    return out_dir


def run_all_fireline(
    seeds=None,
    save: bool = True,
    scenarios=None,
    base_cfg: dict | None = None,
    root_config: dict | None = None,
) -> pd.DataFrame:
    """Dashboard entry point: run experiments and return the runs DataFrame."""
    root_config = root_config or load_config()
    runs, summary = run_fireline_experiments(
        seeds=seeds,
        scenarios=scenarios,
        base_cfg=base_cfg,
        root_config=root_config,
    )
    if save:
        save_fireline_outputs(runs, summary, root_config)
    return runs


def _cfg_with_unit_count(scenario_cfg: dict, unit_count: int) -> dict:
    """Deepcopy a scenario config and set its units list to unit_count.

    Used by ``run_unit_sensitivity`` for sim_defaults-based unit-count sweeps.
    It reuses the scenario's own unit templates (cycling with synthetic starts)
    and does not touch real resources.
    """
    cfg = copy.deepcopy(scenario_cfg)
    templates = copy.deepcopy(cfg.get("units") or [])
    if not templates:
        raise ValueError("scenario config has no units to copy")
    units = []
    for i in range(int(unit_count)):
        spec = copy.deepcopy(templates[i % len(templates)])
        spec["id"] = f"u{i + 1}"
        if i >= len(templates):
            start = EXTRA_UNIT_STARTS[
                (i - len(templates)) % len(EXTRA_UNIT_STARTS)
            ]
            spec["start"] = [start[0], start[1]]
        units.append(spec)
    cfg["units"] = units
    return cfg


def run_resource_sweep(
    seeds=None,
    scenarios=None,
    n_units: list[int] | tuple[int, ...] | None = None,
    base_cfg: dict | None = None,
    root_config: dict | None = None,
    scenarios_dir: Path | None = None,
    n_workers: int | None = None,
) -> pd.DataFrame:
    """Run a resource-count sweep on real_resources baseline for all scenarios.

    For each ``n`` in ``n_units`` (default 1..6), each scenario in ``scenarios``
    (default all 6), and each seed in ``seeds`` (default 30 from config), run
    ``BaselineFirelineStrategy`` and write one row to
    ``agents/results/resource_sweep.csv``.

    The CSV has columns ``n_units, scenario, seed, burned_area_cells,
    ended_naturally_or_contained``. ``ended_naturally_or_contained`` is 100 when
    the fire was contained and 0 otherwise.
    """
    root_config = root_config or load_config()
    root_agents = root_config.get("agents") or {}
    if not use_real_resources(root_agents):
        raise ValueError(
            "run_resource_sweep requires agents.use_real_resources: true"
        )
    base_cfg = base_cfg or load_sim_config(FIRELINE_CONFIG_PATH)
    if scenarios_dir is None:
        scenarios_dir = _scenario_dir(root_config)
    scenario_names = list(
        SCENARIOS if scenarios is None else scenarios
    )
    unknown = [s for s in scenario_names if s not in SCENARIOS]
    if unknown:
        raise KeyError(
            f"Unknown scenarios {unknown}; choose from {list(SCENARIOS)}"
        )
    unit_counts = (1, 2, 3, 4, 5, 6) if n_units is None else tuple(int(n) for n in n_units)
    if not unit_counts:
        raise ValueError("n_units must be non-empty")
    if seeds is None:
        start = int(root_agents.get("seed_start", 0))
        seeds = list(range(start, start + int(root_agents.get("seed_count", 30))))
    else:
        seeds = [int(s) for s in seeds]

    tasks = []
    for scenario in scenario_names:
        scenario_cfg = build_scenario_cfg_with_n_units(
            base_cfg, scenario, root_agents, unit_counts[0], scenarios_dir=scenarios_dir
        )
        # Rebuild per n so each n gets its own truncated unit list.
        cfgs_by_n = {
            n: build_scenario_cfg_with_n_units(
                base_cfg, scenario, root_agents, n, scenarios_dir=scenarios_dir
            )
            for n in unit_counts
        }
        for n in unit_counts:
            cfg = cfgs_by_n[n]
            for seed in seeds:
                run_cfg = copy.deepcopy(cfg)
                state = make_state(run_cfg, seed=seed)
                strategy = BaselineFirelineStrategy(run_cfg)
                res = simulate(state, strategy, seed=seed, cfg=run_cfg)
                contained = res["containment_step"] is not None
                tasks.append(
                    {
                        "n_units": int(n),
                        "scenario": scenario,
                        "seed": seed,
                        "burned_area_cells": int(res["burned_area_cells"]),
                        "ended_naturally_or_contained": 100 if contained else 0,
                    }
                )

    runs = pd.DataFrame(tasks)
    if n_workers is not None and n_workers > 1:
        raise NotImplementedError(
            "run_resource_sweep does not yet support n_workers > 1"
        )

    out_dir = resolve_path(
        (root_config.get("agents") or {}).get("results_dir", "agents/results")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "resource_sweep.csv"
    runs.to_csv(csv_path, index=False)
    return runs


def _run_unit_task(task) -> dict:
    """Run one sensitivity task and add unit_count. Top-level for multiprocessing."""
    base_task, unit_count = task
    row = _run_one(base_task)
    row["unit_count"] = int(unit_count)
    return row


def run_unit_sensitivity(
    seeds=None,
    scenarios=None,
    unit_counts=SENSITIVITY_UNIT_COUNTS,
    variants=SENSITIVITY_VARIANTS,
    base_cfg: dict | None = None,
    root_config: dict | None = None,
    scenarios_dir: Path | None = None,
    n_workers: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Unit-count sensitivity run for baseline and +priority.

    Each run gets a fresh deepcopy of the scenario config. Shared configs are
    never changed.
    """
    root_config = root_config or load_config()
    root_agents = root_config.get("agents") or {}
    base_cfg = base_cfg or load_sim_config(FIRELINE_CONFIG_PATH)
    if use_real_resources(root_agents):
        raise ValueError(
            "unit-count sensitivity is not supported when "
            "agents.use_real_resources is true: real data fixes all 6 units"
        )
    if scenarios_dir is None:
        scenarios_dir = _scenario_dir(root_config)
    scenario_names = list(
        SENSITIVITY_SCENARIOS if scenarios is None else scenarios
    )
    unknown = [s for s in scenario_names if s not in SCENARIOS]
    if unknown:
        raise KeyError(f"Unknown scenarios {unknown}; choose from {list(SCENARIOS)}")
    if seeds is None:
        start = int(root_agents.get("seed_start", 0))
        seeds = list(range(start, start + int(root_agents.get("seed_count", 30))))
    else:
        seeds = [int(s) for s in seeds]
    grid_size = int(base_cfg.get("grid_size", 64))
    stopped_small_frac = float(root_agents.get("stopped_small_frac", 0.05))
    stopped_small_threshold = stopped_small_frac * grid_size * grid_size
    if n_workers is None:
        n_workers = int(root_agents.get("n_workers", 1) or 1)
    n_workers = max(1, int(n_workers))

    tasks = []
    for scenario in scenario_names:
        scenario_cfg = build_scenario_cfg(
            base_cfg, scenario, root_agents, scenarios_dir=scenarios_dir
        )
        for unit_count in unit_counts:
            unit_cfg = _cfg_with_unit_count(scenario_cfg, unit_count)
            for seed in seeds:
                for variant in variants:
                    run_cfg = copy.deepcopy(unit_cfg)
                    toggles = PRIORITY_TOGGLES.get(variant)
                    if toggles is not None:
                        run_cfg.setdefault("agents", {})["use_firebreaks"] = (
                            toggles[0]
                        )
                        run_cfg["agents"]["use_replanning"] = toggles[1]
                        run_cfg["agents"]["allow_duplicate_targets"] = toggles[2]
                        run_cfg["agents"]["scoring"] = SCORING_VARIANTS.get(
                            variant, "priority"
                        )
                    base_task = (
                        scenario,
                        "npz" if scenario in NPZ_SCENARIOS else "fireline_preset",
                        seed,
                        variant,
                        run_cfg,
                        stopped_small_threshold,
                    )
                    tasks.append((base_task, int(unit_count)))

    if n_workers > 1 and len(tasks) > 1:
        workers = min(n_workers, len(tasks))
        with multiprocessing.Pool(processes=workers) as pool:
            rows = pool.map(_run_unit_task, tasks)
    else:
        rows = [_run_unit_task(task) for task in tasks]

    runs = pd.DataFrame(rows)
    summary = summarize_fireline(
        runs,
        confidence=float(root_agents.get("confidence_level", 0.95)),
        grid_size=grid_size,
        stopped_small_frac=stopped_small_frac,
        group_cols=("scenario", "unit_count", "variant"),
    )
    return runs, summary


def save_sensitivity_outputs(
    runs: pd.DataFrame, summary: pd.DataFrame, config: dict
) -> Path:
    out_dir = resolve_path(
        (config.get("agents") or {}).get("results_dir", "agents/results")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out_dir / "fireline_sensitivity_runs.csv", index=False)
    summary.to_csv(
        out_dir / "fireline_sensitivity_summary.csv", index=False
    )
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run FIRELINE agent ablation experiments"
    )
    parser.add_argument(
        "--seeds", type=int, default=None, help="Number of seeds (default: config)"
    )
    parser.add_argument(
        "--scenarios", nargs="*", default=None, help="Optional subset of scenarios"
    )
    parser.add_argument(
        "--sensitivity",
        action="store_true",
        help="Also run the unit-count sensitivity on dry_multi_ignition and windy_dry",
    )
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="Run the resource-count sweep (real_resources, baseline, all scenarios, 30 seeds) and write agents/results/resource_sweep.csv",
    )
    args = parser.parse_args()

    root_config = load_config()
    root_agents = root_config.get("agents") or {}
    seeds = None
    if args.seeds is not None:
        start = int(root_agents.get("seed_start", 0))
        seeds = list(range(start, start + int(args.seeds)))

    if args.sweep:
        started = time.perf_counter()
        sweep_runs = run_resource_sweep(
            seeds=seeds,
            root_config=root_config,
        )
        elapsed = time.perf_counter() - started
        print("\nResource-count sweep (baseline, real_resources):")
        print(
            sweep_runs.to_string(
                index=False,
                columns=["n_units", "scenario", "seed", "burned_area_cells", "ended_naturally_or_contained"],
            )
        )
        print(f"Sweep runs: {len(sweep_runs)}")
        print(f"Sweep runtime: {elapsed:.2f} s")
        print(f"Saved results to {resolve_path((root_config.get('agents') or {}).get('results_dir', 'agents/results')) / 'resource_sweep.csv'}")
        return

    started = time.perf_counter()
    runs, summary = run_fireline_experiments(
        seeds=seeds,
        scenarios=args.scenarios,
        root_config=root_config,
    )
    out_dir = save_fireline_outputs(runs, summary, root_config)
    elapsed = time.perf_counter() - started

    burned = summary[summary["metric"] == "burned_area_cells"]
    print(burned.to_string(index=False))
    confidence = float(root_agents.get("confidence_level", 0.95))
    paired = paired_vs_baseline(runs, confidence=confidence)
    print("\nPaired difference vs baseline (burned_area_cells):")
    print(
        paired[paired["metric"] == "burned_area_cells"].to_string(index=False)
    )
    key_pairs = key_pairwise_comparisons(runs, confidence=confidence)
    print("\nKey paired comparisons (burned_area_cells):")
    print(
        key_pairs[key_pairs["metric"] == "burned_area_cells"].to_string(
            index=False
        )
    )
    mismatches = baseline_fixture_mismatches(runs)
    if mismatches.empty:
        print("\nbaseline == sim_fixture burned area for every scenario/seed.")
    else:
        print("\nWARNING: baseline != sim_fixture burned area on these rows:")
        print(mismatches.to_string(index=False))
    print(f"\nSeeds: {list(runs['seed'].unique())}")
    print(f"Runs: {len(runs)}")
    print(f"Total runtime: {elapsed:.2f} s")
    print(f"Saved results to {out_dir}")

    if args.sensitivity:
        s_started = time.perf_counter()
        sens_runs, sens_summary = run_unit_sensitivity(
            seeds=seeds, root_config=root_config
        )
        save_sensitivity_outputs(sens_runs, sens_summary, root_config)
        s_elapsed = time.perf_counter() - s_started
        sens_burned = sens_summary[
            sens_summary["metric"] == "burned_area_cells"
        ]
        print("\nSensitivity burned_area_cells:")
        print(sens_burned.to_string(index=False))
        print(f"Sensitivity runs: {len(sens_runs)}")
        print(f"Sensitivity runtime: {s_elapsed:.2f} s")


if __name__ == "__main__":
    main()
