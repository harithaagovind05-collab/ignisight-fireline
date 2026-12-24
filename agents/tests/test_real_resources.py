import copy

import pandas as pd

from agents import run_fireline_experiments as m2
from agents.config import load_config, resolve_path
from agents.real_resources import (
    apply_real_resources,
    config_source_from_agents,
    core_start_to_engine_start,
    load_real_units,
)
from agents.run_fireline_experiments import (
    METRICS,
    baseline_fixture_mismatches,
    build_scenario_cfg,
    key_pairwise_comparisons,
    paired_vs_baseline,
    plot_ablation_fireline,
    run_fireline_experiments,
    summarize_fireline,
)
from fireline.sim.config import load_config as load_sim_config


def _units_by_id():
    return {u["id"]: u for u in load_real_units()}


def test_real_resources_row_flip_on_six_known_positions():
    units = _units_by_id()
    expected_starts = {
        "U1": [63, 0],
        "U2": [63, 63],
        "U3": [0, 0],
        "U4": [0, 63],
        "U5": [63, 32],
        "U6": [31, 0],
    }
    assert set(units) == set(expected_starts)
    for uid, start in expected_starts.items():
        assert units[uid]["start"] == start
    # Core start parsing keeps col and flips row only.
    assert core_start_to_engine_start("C2048") == [31, 0]
    assert core_start_to_engine_start("C0063") == [63, 63]


def test_real_resources_cooldown_matches_ceiling_table():
    units = _units_by_id()
    expected = {"U1": 3, "U2": 4, "U3": 5, "U4": 3, "U5": 5, "U6": 4}
    for uid, steps in expected.items():
        assert units[uid]["cooldown_steps"] == steps


def test_real_resources_speed_matches_floor_and_capacity():
    units = _units_by_id()
    # 90, 80, 70, 100, 60, 85 m/min -> floor(cells/step): 9, 8, 7, 10, 6, 8
    expected_speed = {
        "U1": 9.0,
        "U2": 8.0,
        "U3": 7.0,
        "U4": 10.0,
        "U5": 6.0,
        "U6": 8.0,
    }
    expected_capacity = {
        "U1": 8,
        "U2": 10,
        "U3": 12,
        "U4": 6,
        "U5": 14,
        "U6": 9,
    }
    for uid in expected_speed:
        assert units[uid]["speed_cells_per_step"] == expected_speed[uid]
        assert units[uid]["capacity_cells"] == expected_capacity[uid]


def test_shared_cfg_and_root_agents_never_mutated():
    root = load_config()
    base = load_sim_config(resolve_path("fireline/config.yaml"))
    base_before = copy.deepcopy(base)
    root_agents = root["agents"]
    root_agents["use_real_resources"] = True
    root_flag_before = copy.deepcopy(root["agents"])

    # Default mode: scenario units (calm uses 2).
    default_cfg = build_scenario_cfg(
        base, "calm", {**root_agents, "use_real_resources": False}
    )
    assert len(default_cfg["units"]) == 2

    # Flag on: all 6 real units, ignoring scenario num_units.
    real_cfg = build_scenario_cfg(base, "calm", root_agents)
    assert len(real_cfg["units"]) == 6
    assert [u["id"] for u in real_cfg["units"]] == [
        "U1", "U2", "U3", "U4", "U5", "U6",
    ]
    assert "num_units" not in real_cfg
    assert base == base_before
    assert root_agents == root_flag_before
    assert "units" not in root_agents

    # apply_real_resources returns a copy and changes neither input.
    plain = copy.deepcopy(base)
    plain_before = copy.deepcopy(plain)
    applied = apply_real_resources(plain, root_agents)
    assert plain == plain_before
    assert len(applied["units"]) == 6

    # Full runner run leaves shared base cfg unchanged.
    # Use the real_resources non-sweep path (all 6 units, no per-n sweep).
    saved_counts = m2.RUN_REAL_COUNTS
    try:
        m2.RUN_REAL_COUNTS = None
        runs, summary = run_fireline_experiments(
            seeds=[0],
            scenarios=["calm"],
            variants=["baseline", "+priority"],
            base_cfg=base,
            root_config=root,
            n_workers=1,
        )
        assert base == base_before
        assert root_agents == root_flag_before
        assert set(runs["config_source"]) == {"real_resources"}
        assert len(runs) == 2
        assert set(summary["config_source"]) == {"real_resources"}
    finally:
        m2.RUN_REAL_COUNTS = saved_counts
    assert base == base_before
    assert root_agents == root_flag_before
    assert set(runs["config_source"]) == {"real_resources"}
    assert len(runs) == 2
    assert set(summary["config_source"]) == {"real_resources"}
    assert config_source_from_agents({}) == "sim_defaults"
    assert config_source_from_agents({"use_real_resources": True}) == "real_resources"


def _mixed_runs():
    rows = []
    for source, baseline_area, priority_area in (
        ("sim_defaults", 100, 90),
        ("real_resources", 50, 30),
    ):
        for seed in (0, 1):
            for variant, area in (
                ("baseline", baseline_area),
                ("+priority", priority_area),
                ("+priority_norisk", priority_area + 1),
                ("+priority_shuffled_risk", priority_area + 2),
                ("+priority_concentrated", priority_area + 3),
                ("+priority_fuelslope", priority_area + 4),
                ("+firebreaks", priority_area + 5),
                ("+priority+replanning", priority_area + 6),
                ("+all", priority_area + 7),
                ("sim_fixture", baseline_area),
                ("noop", baseline_area + 20),
            ):
                row = {
                    "scenario": "calm",
                    "config_source": source,
                    "variant": variant,
                    "seed": seed,
                    "burned_area_cells": area,
                    "contained": abs(area - 30) % 2 == 0,
                    "stopped_small": area < 20,
                }
                for metric in METRICS:
                    row[metric] = area
                rows.append(row)
    return pd.DataFrame(rows)


def test_sources_never_merge_in_summary_paired_table_or_plot(tmp_path):
    runs = _mixed_runs()
    summary = summarize_fireline(runs)
    burned = summary[summary["metric"] == "burned_area_cells"]
    assert set(burned["config_source"]) == {"sim_defaults", "real_resources"}
    calm_priority = burned[
        (burned["scenario"] == "calm") & (burned["variant"] == "+priority")
    ].set_index("config_source")
    assert calm_priority.loc["sim_defaults", "mean"] == 90
    assert calm_priority.loc["real_resources", "mean"] == 30
    assert calm_priority.loc["sim_defaults", "n_runs"] == 2
    assert calm_priority.loc["real_resources", "n_runs"] == 2
    assert len(burned) == 2 * 11

    paired = paired_vs_baseline(runs)
    p = paired[
        (paired["metric"] == "burned_area_cells")
        & (paired["variant"] == "+priority")
    ].set_index("config_source")
    assert p.loc["sim_defaults", "n"] == 2
    assert p.loc["real_resources", "n"] == 2
    assert p.loc["sim_defaults", "mean_diff_vs_baseline"] == -10
    assert p.loc["real_resources", "mean_diff_vs_baseline"] == -20
    assert set(paired["config_source"]) == {"sim_defaults", "real_resources"}

    key_pairs = key_pairwise_comparisons(runs)
    kp = key_pairs[
        (key_pairs["metric"] == "burned_area_cells")
        & (key_pairs["comparison"] == "+priority vs +priority_norisk")
    ].set_index("config_source")
    assert kp.loc["sim_defaults", "n"] == 2
    assert kp.loc["real_resources", "n"] == 2
    assert kp.loc["sim_defaults", "mean_diff"] == -1
    assert kp.loc["real_resources", "mean_diff"] == -1

    mismatches = baseline_fixture_mismatches(runs)
    assert mismatches.empty

    out = tmp_path / "ablation.png"
    plot_ablation_fireline(summary, out)
    assert out.exists()
