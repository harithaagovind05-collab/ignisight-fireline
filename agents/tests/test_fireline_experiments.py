import copy

import numpy as np
import pandas as pd

from agents.config import load_config, resolve_path
from agents.run_fireline_experiments import (
    VARIANTS,
    baseline_fixture_mismatches,
    build_npz_scenario_cfg,
    build_scenario_cfg,
    key_pairwise_comparisons,
    make_strategy,
    paired_vs_baseline,
    run_all_fireline,
    run_fireline_experiments,
    run_unit_sensitivity,
    variant_risk_map,
)
from fireline.sim.config import load_config as load_sim_config
from fireline.sim.engine import simulate
from fireline.sim.state import make_state
from fireline.sim.strategy import NoOpStrategy
from fireline.sim.weather import weather_at


def _root_and_base():
    root = load_config()
    base = load_sim_config(resolve_path("fireline/config.yaml"))
    return root, base


def test_npz_scenario_cfg_wind_series_format_and_tiny_run():
    root, base = _root_and_base()
    agents = root["agents"]
    scenarios_dir = resolve_path("data/processed/public/scenarios")
    cfg = build_npz_scenario_cfg(base, "calm_baseline", agents, scenarios_dir)
    with np.load(scenarios_dir / "calm_baseline.npz", allow_pickle=False) as z:
        speed = np.asarray(z["wind_speed"], dtype=float)
        direction = np.asarray(z["wind_direction"], dtype=float)
        moisture_mean = float(np.mean(z["moisture"]))

    shifts = cfg["weather"]["wind_shifts"]
    assert len(shifts) == len(speed) == 144
    assert shifts[0]["t_step"] == 0
    assert shifts[0]["new_speed"] == speed[0]
    assert shifts[0]["new_dir_deg"] == direction[0]
    assert shifts[-1]["t_step"] == 143
    assert cfg["_moisture_override"] == moisture_mean
    assert cfg["weather"]["moisture_daily_amplitude"] == 0.0

    ws0, wd0, ms0 = weather_at(0, cfg)
    assert ws0 == speed[0]
    assert wd0 == direction[0]
    assert ms0 == 1.0
    ws5, wd5, _ = weather_at(5, cfg)
    assert ws5 == speed[5]
    assert wd5 == direction[5]

    state = make_state(cfg, seed=0)
    assert np.allclose(state["moisture"], moisture_mean)
    res = simulate(state, NoOpStrategy(), seed=0, cfg=cfg, max_steps=2)
    assert 1 <= len(res["burning_cells_per_step"]) <= 2


def test_noop_burns_more_than_baseline():
    root, base = _root_and_base()
    agents = root["agents"]
    cfg = build_scenario_cfg(base, "calm", agents)
    cfg["max_steps"] = 30

    noop_cfg = copy.deepcopy(cfg)
    noop_state = make_state(noop_cfg, seed=0)
    noop_res = simulate(
        noop_state, make_strategy("noop", noop_cfg), seed=0, cfg=noop_cfg, max_steps=30
    )

    base_cfg = copy.deepcopy(cfg)
    base_state = make_state(base_cfg, seed=0)
    base_res = simulate(
        base_state,
        make_strategy("baseline", base_cfg),
        seed=0,
        cfg=base_cfg,
        max_steps=30,
    )

    assert noop_res["burned_area_cells"] > base_res["burned_area_cells"]


def test_run_fireline_experiments_and_run_all_fireline_return_dataframe():
    runs, summary = run_fireline_experiments(seeds=[0], scenarios=["calm"])
    assert isinstance(runs, pd.DataFrame)
    assert isinstance(summary, pd.DataFrame)
    assert len(runs) == 11
    assert set(runs["variant"]) == {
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
    }
    assert {
        "scenario",
        "seed",
        "burned_area_cells",
        "containment_step",
        "stopped_small",
        "forced_changes",
        "voluntary_switches",
    } <= set(runs.columns)
    assert "target_changes" not in runs.columns
    assert {"median", "stopped_small_pct", "ended_naturally_or_contained"} <= set(
        summary.columns
    )
    assert summary["ended_naturally_or_contained"].notna().all()
    assert summary["stopped_small_pct"].notna().all()
    burned = summary[summary["metric"] == "burned_area_cells"]
    assert burned["median"].notna().all()

    paired = paired_vs_baseline(runs)
    assert {
        "scenario",
        "variant",
        "metric",
        "n",
        "mean_diff_vs_baseline",
        "ci95_low",
        "ci95_high",
    } <= set(paired.columns)
    assert "baseline" not in set(paired["variant"])
    assert len(paired) == 1 * (11 - 1) * 6
    burned_paired = paired[paired["metric"] == "burned_area_cells"]
    assert burned_paired["n"].eq(1).all()
    assert baseline_fixture_mismatches(runs).empty

    key_pairs = key_pairwise_comparisons(runs)
    assert {
        "scenario",
        "comparison",
        "metric",
        "n",
        "mean_diff",
        "ci95_low",
        "ci95_high",
    } <= set(key_pairs.columns)
    assert set(key_pairs["comparison"]) == {
        "+priority vs +priority_norisk",
        "+priority vs +priority_shuffled_risk",
        "+firebreaks vs +priority",
        "+priority_concentrated vs +priority",
        "+priority_fuelslope vs +priority",
    }
    assert len(key_pairs) == 5 * 6

    df = run_all_fireline(seeds=[0], scenarios=["calm"], save=False)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 11


def test_variant_risk_map_is_strategy_owned_and_does_not_edit_state():
    from fireline.sim.state import make_state

    root, base = _root_and_base()
    cfg = build_scenario_cfg(base, "calm", root["agents"])
    original = make_state(copy.deepcopy(cfg), seed=0)["risk_map"].copy()

    ones = variant_risk_map("+priority_norisk", original)
    assert ones.shape == original.shape and np.all(ones == 1.0)
    assert variant_risk_map("+priority", original) is None

    shuffled = variant_risk_map("+priority_shuffled_risk", original)
    assert shuffled.shape == original.shape
    assert not np.array_equal(shuffled, original)
    assert np.array_equal(np.sort(shuffled.ravel()), np.sort(original.ravel()))
    again = variant_risk_map("+priority_shuffled_risk", original)
    assert np.array_equal(again, shuffled)
    assert np.array_equal(original, make_state(copy.deepcopy(cfg), seed=0)["risk_map"])

    for variant in VARIANTS:
        state = make_state(copy.deepcopy(cfg), seed=0)
        before = state["risk_map"].copy()
        risk_map = variant_risk_map(variant, state["risk_map"])
        strategy = make_strategy(variant, copy.deepcopy(cfg), risk_map=risk_map)
        simulate(state, strategy, seed=0, cfg=copy.deepcopy(cfg), max_steps=1)
        assert np.array_equal(state["risk_map"], before)

    conc = make_strategy("+priority_concentrated", copy.deepcopy(cfg))
    assert conc.allow_duplicate_targets is True
    assert make_strategy("+priority", copy.deepcopy(cfg)).allow_duplicate_targets is False
    assert make_strategy("+priority_fuelslope", copy.deepcopy(cfg)).scoring == (
        "fuelslope"
    )
    assert make_strategy("+priority", copy.deepcopy(cfg)).scoring == "priority"


def test_noop_fire_history_equal_across_variants():
    from fireline.sim.state import make_state
    from fireline.sim.strategy import NoOpStrategy

    root, base = _root_and_base()
    cfg = build_scenario_cfg(base, "calm", root["agents"])
    histories = []
    for variant in VARIANTS:
        state = make_state(copy.deepcopy(cfg), seed=0)
        risk_map = variant_risk_map(variant, state["risk_map"])
        strategy = make_strategy(variant, copy.deepcopy(cfg), risk_map=risk_map)
        # Use noop orders, but keep the variant state path.
        res = simulate(
            state, NoOpStrategy(), seed=0, cfg=copy.deepcopy(cfg), max_steps=10
        )
        histories.append(res["fire_history"])
    for history in histories[1:]:
        np.testing.assert_array_equal(history, histories[0])


def test_run_unit_sensitivity_returns_rows_and_keeps_shared_cfg():
    root, base = _root_and_base()
    before = copy.deepcopy(base)
    runs, summary = run_unit_sensitivity(
        seeds=[0],
        scenarios=["windy_dry"],
        unit_counts=(4, 8),
        variants=("baseline", "+priority"),
        base_cfg=base,
        root_config=root,
        n_workers=1,
    )
    assert base == before
    assert len(runs) == 1 * 1 * 2 * 2
    assert set(runs["unit_count"]) == {4, 8}
    assert set(runs["variant"]) == {"baseline", "+priority"}
    assert {"unit_count", "stopped_small"} <= set(runs.columns)
    burned = summary[summary["metric"] == "burned_area_cells"]
    assert {"scenario", "unit_count", "variant", "mean", "median",
            "stopped_small_pct"} <= set(burned.columns)
    assert len(burned) == 2 * 2
    # The base config must not be mutated by run_unit_sensitivity.
    assert len(base["units"]) == len(before["units"])


def test_multiprocessing_matches_serial_for_same_seeds():
    root, _ = _root_and_base()
    serial_root = copy.deepcopy(root)
    serial_root["agents"]["n_workers"] = 1
    parallel_root = copy.deepcopy(root)
    parallel_root["agents"]["n_workers"] = 2

    serial_runs, serial_summary = run_fireline_experiments(
        seeds=[0, 1],
        scenarios=["calm"],
        root_config=serial_root,
        n_workers=1,
    )
    parallel_runs, parallel_summary = run_fireline_experiments(
        seeds=[0, 1],
        scenarios=["calm"],
        root_config=parallel_root,
        n_workers=2,
    )

    drop = ["runtime_seconds"]
    pd.testing.assert_frame_equal(
        serial_runs.drop(columns=drop).reset_index(drop=True),
        parallel_runs.drop(columns=drop).reset_index(drop=True),
    )
    pd.testing.assert_frame_equal(
        serial_summary.reset_index(drop=True),
        parallel_summary.reset_index(drop=True),
    )
