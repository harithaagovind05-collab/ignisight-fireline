"""Tests for the contract exporter (platform/docs/contract.md sections 5-7)."""

from __future__ import annotations

import copy
import hashlib
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from export_contract import (  # noqa: E402
    STRATEGY_ORDER,
    export_burn_prob,
    export_leaderboard,
    export_run,
    export_sensitivity,
    export_wind_schedule,
    normalize_strategy_name,
    sensitivity_seeds,
)
from sim.config import apply_scenario, load_config  # noqa: E402
from sim.engine import simulate  # noqa: E402
from sim.state import make_controlled_state, make_state  # noqa: E402
from sim.strategy import NearestBurningStrategy, NoOpStrategy  # noqa: E402


def test_fire_history_matches_before_change_hash():
    """Regression: fire_history digest from main before the engine additions."""
    cfg = _cfg(steps=20, ignition=[[32, 32]])
    cfg["weather"]["wind_speed_base"] = 0.0
    cfg["weather"]["wind_dir_base_deg"] = 90.0
    state = make_controlled_state(cfg, fuel=1, moisture=0.35)
    state["fire_state"][32, 32] = 1
    state["burn_timer"][32, 32] = 1000
    result = simulate(state, NearestBurningStrategy(), seed=7, cfg=cfg)
    assert result["fire_history"].shape == (11, 64, 64)
    digest = hashlib.sha256(result["fire_history"].tobytes()).hexdigest()
    assert digest == "85fc3ac844655a423ad12ed52f463a8975636d824b02d2ec989dec718df2c29a"


class FixedOrdersStrategy:
    """One unit at (32, 10) that moves 3 straight cells per step and suppresses."""

    def act(self, state, t):
        return {"orders": [
            {"unit_id": "u1", "target": (32, 14), "action": "suppress"},
        ]}


def _load_default_cfg():
    from sim import coredata

    if not coredata.resolve_core_reference_file("resources.csv").exists():
        pytest.skip(coredata.MISSING_CORE_DATA_MSG)
    return load_config(ROOT / "config.yaml")


def _cfg(steps=20, units=None, ignition=None):
    cfg = _load_default_cfg()
    cfg = copy.deepcopy(cfg)
    cfg["max_steps"] = int(steps)
    cfg["repo_data"]["enabled"] = False  # synthetic, fast, no repo files
    cfg["spread"]["model"] = "legacy"  # legacy formula is the regression target
    cfg.setdefault("units_options", {})["dispatch_after_step"] = 0  # old regression: dispatch at step 0
    cfg["units"] = [  # old 4-unit baseline for the history hash regression
        {"id": "u1", "speed_cells_per_step": 3.0, "capacity_cells": 1, "cooldown_steps": 6, "start": [0, 0]},
        {"id": "u2", "speed_cells_per_step": 3.0, "capacity_cells": 1, "cooldown_steps": 6, "start": [0, 63]},
        {"id": "u3", "speed_cells_per_step": 3.0, "capacity_cells": 1, "cooldown_steps": 6, "start": [63, 0]},
        {"id": "u4", "speed_cells_per_step": 3.0, "capacity_cells": 1, "cooldown_steps": 6, "start": [63, 63]},
    ]
    cfg["weather"]["wind_speed_base"] = 0.0
    cfg["weather"]["wind_dir_base_deg"] = 90.0
    cfg["weather"]["wind_shifts"] = []
    cfg["weather"]["moisture_daily_amplitude"] = 0.0
    cfg["weather"]["gust_std"] = 0.0
    cfg["ignition"] = [[32, 32]] if ignition is None else ignition
    if units is not None:
        cfg["units"] = units
    return cfg


def _unit(uid, start, speed=3.0, capacity=2, cooldown=2):
    return {
        "id": uid,
        "speed_cells_per_step": speed,
        "capacity_cells": capacity,
        "cooldown_steps": cooldown,
        "start": start,
    }


def _load(path):
    with np.load(path, allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


def test_engine_new_keys_and_unchanged_history():
    """New result keys exist and fire_history is the same as the old logic."""
    cfg = _cfg(steps=12)
    state = make_controlled_state(cfg, fuel=1, moisture=0.35)
    state["fire_state"][32, 32] = 1
    state["burn_timer"][32, 32] = 50
    r1 = simulate(state, NoOpStrategy(), seed=123, cfg=cfg)
    r2 = simulate(state, NoOpStrategy(), seed=123, cfg=cfg)
    assert np.array_equal(r1["fire_history"], r2["fire_history"])
    assert r1["fire_history"].dtype == np.int8
    for key in ("initial_fire_state", "initial_unit_positions", "unit_events",
                "weather_used", "ignition_cells", "scenario"):
        assert key in r1
    assert r1["initial_fire_state"].shape == (64, 64)
    assert r1["initial_fire_state"].dtype == np.int8
    assert int((r1["initial_fire_state"] == 1).sum()) == 1
    assert r1["initial_unit_positions"].shape == (len(cfg["units"]), 2)
    assert len(r1["weather_used"]) == 12
    assert set(r1["weather_used"][0]) >= {
        "wind_speed", "wind_dir_from_deg", "moisture_scale"}
    assert r1["weather_used"][0]["wind_dir_from_deg"] == pytest.approx(90.0)
    # NoOp: every unit is idle in every step.
    assert len(r1["unit_events"]) == 12 * len(cfg["units"])
    assert {e["kind"] for e in r1["unit_events"]} == {"idle"}


def test_export_run_shapes_dtypes_frames_and_ids(tmp_path):
    cfg = _cfg(steps=10, units=[_unit("u1", [32, 10])])
    state = make_controlled_state(cfg, fuel=1, moisture=0.35)
    state["fire_state"][32, 32] = 1
    state["burn_timer"][32, 32] = 1000
    result = simulate(state, FixedOrdersStrategy(), seed=3, cfg=cfg)
    path = export_run(result, cfg, "NoOp", 3, tmp_path)  # name maps to none
    assert path == tmp_path / "results" / "none_3.npz"
    data = _load(path)
    assert set(data) >= {"fire_state", "unit_positions", "unit_actions",
                         "replan_events", "metrics"}
    # Run metadata keys are written for every exported run.
    assert set(data) >= {"wind_schedule", "data_sources", "scenario_id",
                         "n_steps", "ignited_cells", "ignited_cell_ids"}
    assert data["wind_schedule"].shape == (10, 2)
    assert data["wind_schedule"].dtype == np.float32
    assert str(data["scenario_id"].item()) == ""
    assert int(data["n_steps"].item()) == 10
    assert data["ignited_cells"].shape == (1, 2)
    assert data["ignited_cells"].tolist() == [[32, 32]]
    assert data["ignited_cell_ids"].tolist() == ["C2016"]
    ds = data["data_sources"].item()
    assert ds["layers"] == "core" and ds["weather"] == "core" and ds["units"] == "core"
    assert ds["spread_model"].startswith("legacy")
    assert len(ds["config_hash"]) == 64
    fs = data["fire_state"]
    up = data["unit_positions"]
    assert fs.shape == (11, 64, 64)
    assert fs.dtype == np.int8
    assert np.array_equal(fs[0], result["initial_fire_state"])
    assert np.array_equal(fs[1], result["fire_history"][0])
    assert up.shape == (11, 1, 2)
    assert up.dtype == np.int16
    assert np.array_equal(up[0], result["initial_unit_positions"].astype(np.int16))
    # No early stop here: frames 1..10 are exactly fire_history[0..9].
    assert np.array_equal(fs[1:], result["fire_history"])
    actions = list(data["unit_actions"])
    assert data["unit_actions"].dtype == object
    assert data["replan_events"].dtype == object and len(data["replan_events"]) == 0
    assert data["metrics"].dtype == object and data["metrics"].shape == ()
    mt = data["metrics"].item()
    assert set(mt) == {"burned_cells", "containment_step", "units_used", "distance"}
    for a in actions:
        assert set(a) == {"unit_id", "step", "action", "target",
                          "risk_score", "wind_alignment", "distance"}
        assert isinstance(a["unit_id"], int) and a["unit_id"] == 0
        assert a["action"] in {"move", "suppress", "firebreak"}
        assert a["step"] < 10
    # unit ids of no-actions run are empty and metrics zero for none.
    res_none = simulate(state, NoOpStrategy(), seed=3, cfg=cfg)
    p_none = export_run(res_none, cfg, "none", 3, tmp_path)
    d_none = _load(p_none)
    assert len(d_none["unit_actions"]) == 0
    assert d_none["metrics"].item()["units_used"] == 0
    assert d_none["metrics"].item()["distance"] == 0.0


def test_move_distance_metres_and_containment_conversion(tmp_path):
    cfg = _cfg(steps=20, units=[_unit("u1", [32, 10], speed=3.0,
                                      capacity=1, cooldown=1)])
    state = make_controlled_state(cfg, fuel=1, moisture=0.35)
    state["fire_state"][32, 32] = 1
    state["burn_timer"][32, 32] = 1000
    result = simulate(state, FixedOrdersStrategy(), seed=1, cfg=cfg)
    path = export_run(result, cfg, "nearest", 1, tmp_path)
    data = _load(path)
    up = data["unit_positions"].astype(int)
    actions = list(data["unit_actions"])
    moves = [a for a in actions if a["action"] == "move"]
    assert moves, "unit should move"
    for a in moves:
        t, k = a["step"], a["unit_id"]
        before, after = up[t, k], up[t + 1, k]
        dr = abs(before[0] - after[0])
        dc = abs(before[1] - after[1])
        cells = min(dr, dc) * math.sqrt(2.0) + abs(dr - dc)
        assert a["distance"] == pytest.approx(cells * 100.0)
        assert max(dr, dc) <= 3
    mt = data["metrics"].item()
    assert mt["distance"] == pytest.approx(sum(a["distance"] for a in actions))
    assert mt["units_used"] == len({a["unit_id"] for a in actions})
    fs = data["fire_state"]
    # Containment conversion: fireline containment is None (burning stays), so -1.
    if result["containment_step"] is None:
        assert mt["containment_step"] == -1
    cs = mt["containment_step"]
    if cs != -1:
        assert int((fs[cs] == 1).sum()) == 0
        if cs > 1:
            assert int((fs[1:cs] == 1).sum(axis=(1, 2)).min()) > 0


def test_early_stop_pads_and_containment_step_is_positive(tmp_path):
    cfg = _cfg(steps=30, units=[], ignition=[[32, 32]])
    cfg["spread"]["base_prob"] = 0.0  # no spread: the fire burns out at once
    state = make_controlled_state(cfg, fuel=1, moisture=0.35)
    state["fire_state"][32, 32] = 1
    state["burn_timer"][32, 32] = 1
    result = simulate(state, NoOpStrategy(), seed=0, cfg=cfg)
    # Fire burns out before 30 steps: early stop.
    assert result["containment_step"] is not None
    path = export_run(result, cfg, "none", 0, tmp_path)
    data = _load(path)
    fs = data["fire_state"]
    assert fs.shape == (31, 64, 64)
    mt = data["metrics"].item()
    assert mt["containment_step"] == result["containment_step"] + 1
    assert mt["containment_step"] >= 1
    assert int((fs[mt["containment_step"]] == 1).sum()) == 0
    # Padding: all frames after the stop are equal to the stop frame.
    for t in range(mt["containment_step"] + 1, 31):
        assert np.array_equal(fs[t], fs[mt["containment_step"]])
    assert data["unit_positions"].shape == (31, 0, 2)


def test_wind_schedule_conversion_and_determinism(tmp_path):
    cfg = _cfg(steps=24)
    state = make_controlled_state(cfg, fuel=1, moisture=0.35)
    result = simulate(state, NoOpStrategy(), seed=4, cfg=cfg)
    p1 = export_wind_schedule(result, tmp_path / "a")
    p2 = export_wind_schedule(result, tmp_path / "b")
    w1, w2 = np.load(p1), np.load(p2)
    assert w1.shape == (144, 2) and w1.dtype == np.float32
    assert np.array_equal(w1, w2)
    assert w1[0, 0] == pytest.approx(result["weather_used"][0]["wind_speed"] * 3.6, abs=1e-4)
    assert w1[0, 1] == pytest.approx(
        (result["weather_used"][0]["wind_dir_from_deg"] + 180.0) % 360.0, abs=1e-4)
    # Padding repeats the last row after the short run.
    assert np.allclose(w1[24:], w1[23])


def test_export_burn_prob_shape_monotone_and_deterministic(tmp_path):
    cfg = _cfg(steps=24, units=[], ignition=[[32, 32]])
    cfg["rng_default_seed"] = 10
    state = make_controlled_state(cfg, fuel=1, moisture=0.35)
    p1 = export_burn_prob("nearest", state, cfg, n_runs=4, out_dir=tmp_path / "a",
                          strategy_obj=NoOpStrategy)
    p2 = export_burn_prob("nearest", state, cfg, n_runs=4, out_dir=tmp_path / "b",
                          strategy_obj=NoOpStrategy)
    d1, d2 = _load(p1), _load(p2)
    assert np.array_equal(d1["snapshot_steps"], np.arange(0, 25, 6))
    assert np.array_equal(d1["snapshot_steps"], d2["snapshot_steps"])
    bp = d1["burn_prob"]
    assert bp.shape == (5, 64, 64) and bp.dtype == np.float32
    assert np.array_equal(bp, d2["burn_prob"])
    assert float(bp.min()) >= 0.0 and float(bp.max()) <= 1.0
    assert float(bp[0].max()) == 0.0
    assert float(np.diff(bp.astype(np.float64), axis=0).min()) >= 0.0


def test_leaderboard_columns_means_and_std(tmp_path):
    cfg = _cfg(steps=6, units=[])
    seeds = [0, 1]
    runs = {"NoOp": [], "NearestBurning": []}
    for s in seeds:
        state = make_controlled_state(cfg, fuel=1, moisture=0.35)
        state["fire_state"][32, 32] = 1
        state["burn_timer"][32, 32] = 1000
        runs["NoOp"].append(simulate(state, NoOpStrategy(), seed=s, cfg=cfg))
        runs["NearestBurning"].append(
            simulate(state, NearestBurningStrategy(), seed=s, cfg=cfg))
        export_run(runs["NoOp"][-1], cfg, "none", s, tmp_path)
        export_run(runs["NearestBurning"][-1], cfg, "nearest", s, tmp_path)
    path = export_leaderboard(runs, seeds, tmp_path, cfg)
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert lines[0] == ("strategy,n_seeds,burned_cells_mean,burned_cells_std,"
                        "containment_step_mean,containment_step_std,"
                        "units_used_mean,units_used_std,distance_mean,distance_std")
    assert [ln.split(",")[0] for ln in lines[1:]] == ["none", "nearest"]
    assert normalize_strategy_name(NoOpStrategy) == "none"
    assert normalize_strategy_name(NearestBurningStrategy) == "nearest"
    assert normalize_strategy_name("risk") == "risk"


def test_export_145_frames_default_config(tmp_path):
    """Default config run exports 145 frames and int unit ids over a full run."""
    cfg = _load_default_cfg()
    state = make_state(cfg, seed=0)
    result = simulate(state, NearestBurningStrategy(), seed=0, cfg=cfg)
    path = export_run(result, cfg, "NearestBurning", 0, tmp_path)
    assert path.name == "nearest_0.npz"
    data = _load(path)
    assert data["fire_state"].shape == (145, 64, 64)
    assert data["unit_positions"].shape == (145, len(cfg["units"]), 2)
    actions = list(data["unit_actions"])
    assert actions, "NearestBurning should give move/suppress actions"
    assert all(type(a["unit_id"]) is int for a in actions)
    assert {a["unit_id"] for a in actions} <= set(range(len(cfg["units"])))
    assert all(a["distance"] == 0.0 or a["distance"] >= 100.0 - 1e-6
               for a in actions)


def test_export_run_metadata_for_cal01(tmp_path):
    """Official scenario run records scenario id, n_steps, ignition id C2015."""
    base = _load_default_cfg()
    cfg = apply_scenario(base, "CAL01")
    state = make_state(cfg, seed=7)
    result = simulate(state, NoOpStrategy(), seed=7, cfg=cfg, max_steps=2)
    path = export_run(result, cfg, "none", 7, tmp_path)
    data = _load(path)
    assert str(data["scenario_id"].item()) == "CAL01"
    assert int(data["n_steps"].item()) == 72
    assert data["ignited_cells"].tolist() == [[32, 31]]
    assert data["ignited_cell_ids"].tolist() == ["C2015"]
    assert data["wind_schedule"].shape == (72, 2)
    ds = data["data_sources"].item()
    assert ds["layers"] == "core" and ds["weather"] == "core"
    assert ds["spread_model"].startswith("fitted")
    assert len(ds["config_hash"]) == 64


def test_sensitivity_uses_engine_matches_runs_and_varies(tmp_path):
    """Sensitivity metric is contract burned_cells from the FIRELINE engine."""
    import csv as _csv

    base = _load_default_cfg()
    plat = {
        "runs": {"seeds": [7, 13]},
        "sensitivity": {"n_units": [1, 6], "seeds": 2, "confidence": 0.95},
        "paths": {"scenario": "wind_shift_72"},
    }
    out = tmp_path / "base"
    export_sensitivity(plat, out, strategies=["none"], fireline_cfg=base)
    with open(out / "results" / "sensitivity_runs.csv", newline="", encoding="utf-8") as f:
        raw = {(r["strategy"], int(r["n_units"]), int(r["seed"])): int(r["burned_cells"])
               for r in _csv.DictReader(f)}
    with open(out / "results" / "sensitivity.csv", newline="", encoding="utf-8") as f:
        rows = {int(r["n_units"]): r for r in _csv.DictReader(f)}
    # none: unit count does not change the fire, mean equals raw mean.
    assert raw[("none", 1, 7)] == raw[("none", 6, 7)]
    assert raw[("none", 1, 13)] == raw[("none", 6, 13)]
    mean6 = (raw[("none", 6, 7)] + raw[("none", 6, 13)]) / 2.0
    assert float(rows[6]["mean_burned"]) == pytest.approx(mean6)
    assert float(rows[6]["ci_low"]) <= mean6 <= float(rows[6]["ci_high"])
    # Baseline row matches the same-seed run file exported by export_run.
    cfg = apply_scenario(base, "wind_shift_72")
    state = make_state(cfg, seed=7)
    result = simulate(state, NoOpStrategy(), seed=7, cfg=cfg)
    p = export_run(result, cfg, "none", 7, tmp_path / "runs")
    mt = _load(p)["metrics"].item()
    assert raw[("none", 6, 7)] == mt["burned_cells"]
    # Wind and moisture parameters reach the engine (none is not constant).
    wet = copy.deepcopy(base)
    wet["scenarios"]["wind_shift_72"]["moisture"] = 0.95
    out_wet = tmp_path / "wet"
    export_sensitivity(plat, out_wet, strategies=["none"], fireline_cfg=wet)
    with open(out_wet / "results" / "sensitivity_runs.csv", newline="", encoding="utf-8") as f:
        raw_wet = {(int(r["n_units"]), int(r["seed"])): int(r["burned_cells"])
                   for r in _csv.DictReader(f)}
    calm = copy.deepcopy(base)
    calm["scenarios"]["wind_shift_72"].update(
        {"wind_speed_base": 0.0, "wind_shifts": [], "wind_shifts_enabled": False})
    out_calm = tmp_path / "calm"
    export_sensitivity(plat, out_calm, strategies=["none"], fireline_cfg=calm)
    with open(out_calm / "results" / "sensitivity_runs.csv", newline="", encoding="utf-8") as f:
        raw_calm = {(int(r["n_units"]), int(r["seed"])): int(r["burned_cells"])
                    for r in _csv.DictReader(f)}
    assert raw_wet[(6, 7)] != raw[("none", 6, 7)]
    assert raw_calm[(6, 7)] != raw[("none", 6, 7)]


def test_sensitivity_extra_seeds_match_runs_and_seed_count(tmp_path):
    pytest.importorskip("scipy")
    """Requested seeds per setting; config seeds match exported run files."""
    import csv as _csv
    import yaml

    base = load_config(ROOT / "config.yaml")
    with open(ROOT.parent / "platform" / "config.yaml", encoding="utf-8") as f:
        plat = yaml.safe_load(f)
    cfg_seeds = [int(s) for s in plat["runs"]["seeds"]]
    assert cfg_seeds == [7, 13, 21, 42, 99]
    assert sensitivity_seeds(plat, 20) == cfg_seeds + list(range(100, 115))
    assert sensitivity_seeds(plat) == cfg_seeds

    plat = copy.deepcopy(plat)
    plat["sensitivity"]["n_units"] = [1, 6]
    out = tmp_path / "sens"
    export_sensitivity(plat, out, strategies=list(STRATEGY_ORDER),
                       fireline_cfg=base, n_seeds=6)
    with open(out / "results" / "sensitivity_runs.csv", newline="", encoding="utf-8") as f:
        raw = {(r["strategy"], int(r["n_units"]), int(r["seed"])): int(r["burned_cells"])
               for r in _csv.DictReader(f)}
    expected_seeds = sorted(cfg_seeds + [100])
    for strategy in STRATEGY_ORDER:
        for nu in (1, 6):
            got = sorted(seed for (s, n, seed) in raw if s == strategy and n == nu)
            assert got == expected_seeds
        for seed in cfg_seeds:
            path = ROOT.parent / "platform" / "results" / f"{strategy}_{seed}.npz"
            with np.load(path, allow_pickle=True) as z:
                burned = int(z["metrics"].item()["burned_cells"])
            assert raw[(strategy, 6, seed)] == burned


def test_scenario_npz_source_and_aliases():
    cfg = _load_default_cfg()
    cfg["weather"]["source"] = "scenario_npz"
    for platform_name, fireline_name in (
        ("calm_baseline", "calm"),
        ("wind_shift", "windy_shift"),
        ("windy_dry", "dry_multi_ignition"),
    ):
        run_a = apply_scenario(cfg, platform_name)
        run_b = apply_scenario(cfg, fireline_name)
        # Scenario overrides set their own weather source; select scenario_npz
        # after apply_scenario to exercise the opt-in platform weather path.
        run_a["weather"]["source"] = "scenario_npz"
        run_b["weather"]["source"] = "scenario_npz"
        assert run_a["ignition"] == run_b["ignition"]
        st = make_state(run_a, seed=0)
        r1 = simulate(st, NoOpStrategy(), seed=0, cfg=run_a, max_steps=4)
        r2 = simulate(st, NoOpStrategy(), seed=0, cfg=run_b, max_steps=4)
        assert r1["weather_history"] == r2["weather_history"]
        assert np.array_equal(r1["fire_history"], r2["fire_history"])
        assert r1["scenario"] == fireline_name
        # Risk map comes from outputs/<platform_name>/risk_map.npy.
        rmap = np.load(ROOT.parent / "data" / "processed" / "public" /
                       "outputs" / platform_name / "risk_map.npy")
        assert np.array_equal(st["risk_map"], rmap.astype(np.float32))


def test_export_run_records_provenance(tmp_path):
    cfg = _cfg(steps=10, units=[_unit("u1", [32, 10])])
    state = make_controlled_state(cfg, fuel=1, moisture=0.35)
    state["fire_state"][32, 32] = 1
    state["burn_timer"][32, 32] = 1000
    result = simulate(state, FixedOrdersStrategy(), seed=3, cfg=cfg)
    path = export_run(result, cfg, "NoOp", 3, tmp_path)
    ds = _load(path)["data_sources"].item()
    assert isinstance(ds["git_commit"], str) and len(ds["git_commit"]) == 40
    assert all(c in "0123456789abcdef" for c in ds["git_commit"])
    assert ds["python_version"]
    assert ds["numpy_version"] == np.__version__
    assert isinstance(ds["git_dirty"], bool)
    assert ds["exported_at"]
