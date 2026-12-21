import copy

import numpy as np
import pandas as pd

from agents.config import load_config, resolve_path
from agents.run_fireline_experiments import (
    build_npz_scenario_cfg,
    baseline_fixture_mismatches,
    build_scenario_cfg,
    make_strategy,
    paired_vs_baseline,
    run_all_fireline,
    run_fireline_experiments,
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
    assert len(runs) == 7
    assert set(runs["variant"]) == {
        "baseline",
        "+priority",
        "+firebreaks",
        "+priority+replanning",
        "+all",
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
    assert len(paired) == 1 * (7 - 1) * 6
    burned_paired = paired[paired["metric"] == "burned_area_cells"]
    assert burned_paired["n"].eq(1).all()
    assert baseline_fixture_mismatches(runs).empty

    df = run_all_fireline(seeds=[0], scenarios=["calm"], save=False)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 7
