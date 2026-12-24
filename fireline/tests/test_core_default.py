"""Fast consistency tests for the CORE default data source."""

from __future__ import annotations

import copy
import csv
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from export_contract import export_run, export_wind_schedule  # noqa: E402
from sim.config import apply_scenario, load_config  # noqa: E402
from sim.engine import simulate  # noqa: E402
from sim.realdata import (  # noqa: E402
    data_source_report,
    load_repo_layers,
    series_weather_at,
    weather_series_path,
)
from sim.state import make_controlled_state, make_state  # noqa: E402
from sim.strategy import NearestBurningStrategy, NoOpStrategy  # noqa: E402
from sim.weather import weather_at  # noqa: E402

from sim import coredata  # noqa: E402

CORE = REPO / "data" / "processed" / "core"
DASH_PROC = REPO / "platform" / "data" / "processed"
PUBLIC = REPO / "data" / "processed" / "public"
RESOURCES = coredata.resolve_core_reference_file("resources.csv")
TERRAIN = coredata.resolve_core_reference_file("terrain.csv")

pytestmark = pytest.mark.skipif(
    not RESOURCES.exists(), reason=coredata.MISSING_CORE_DATA_MSG
)


@pytest.fixture(scope="module")
def run_cfg():
    if not RESOURCES.exists():
        pytest.skip(coredata.MISSING_CORE_DATA_MSG)
    base = load_config(ROOT / "config.yaml")
    assert base["repo_data"]["source"] == "core"
    return apply_scenario(base, "wind_shift")


def test_core_layers_match_dashboard_after_flip(run_cfg):
    state = make_state(run_cfg, seed=0)
    pairs = (
        ("elevation", "elevation"),
        ("slope", "slope"),
        ("fuel_density", "vegetation"),
        ("moisture", "moisture"),
    )
    for engine_key, dash_name in pairs:
        dash = np.load(DASH_PROC / f"{dash_name}.npy").astype(np.float32)
        assert np.array_equal(state[engine_key], dash), engine_key

    # Direct documented conversion from the CORE files (row 0 = south ->
    # engine/dashboard row 0 = north).
    assert np.array_equal(
        state["elevation"],
        np.flipud(np.load(CORE / "elevation.npy")).astype(np.float32),
    )
    assert np.array_equal(
        state["slope"],
        np.flipud(np.load(CORE / "slope.npy")).astype(np.float32),
    )
    assert np.array_equal(
        state["fuel_density"],
        np.flipud(np.load(CORE / "fuel_density.npy")).astype(np.float32),
    )
    assert np.array_equal(
        state["moisture"],
        np.flipud(np.load(CORE / "fuel_moisture.npy")).astype(np.float32),
    )

    # Fuel class comes from the CORE land-cover code; rock is unburnable (0).
    lc = np.rint(np.flipud(np.load(CORE / "land_cover_code.npy"))).astype(np.int32)
    expected = np.array([2, 1, 0, 4], dtype=np.int32)[lc]
    burnable = np.flipud(np.load(CORE / "burnable.npy")) > 0.5
    expected[~burnable] = 0
    assert np.array_equal(state["vegetation"], expected)

    report = data_source_report(run_cfg)
    assert "[FIRELINE] data source: core" in report
    assert "wind_hourly.npz" in report
    assert "resources.csv" in report


def test_core_wind_matches_dashboard_contract(run_cfg, tmp_path):
    n_steps = int(run_cfg["max_steps"])
    step_min = float(run_cfg["time_step_minutes"])
    with np.load(CORE / "wind_hourly.npz", allow_pickle=False) as z:
        hours = z["hours"].astype(np.float64)
        u_h = z["wind_u"].astype(np.float64).mean(axis=(1, 2))
        v_h = z["wind_v"].astype(np.float64).mean(axis=(1, 2))

    t_hours = np.arange(n_steps, dtype=np.float64) * step_min / 60.0
    u = np.interp(t_hours, hours, u_h, left=float(u_h[0]), right=float(u_h[-1]))
    v = np.interp(t_hours, hours, v_h, left=float(v_h[0]), right=float(v_h[-1]))
    speed = np.hypot(u, v)
    direction_from = np.degrees(np.arctan2(-u, -v)) % 360.0

    weather_used = []
    for t in range(n_steps):
        ws, wd, _ms = weather_at(t, run_cfg)
        assert ws == pytest.approx(float(speed[t]), abs=1e-9)
        assert wd == pytest.approx(float(direction_from[t]), abs=1e-9)
        weather_used.append({"wind_speed": ws, "wind_dir_from_deg": wd})

    # Export conversion to the dashboard contract: km/h, direction TOWARD.
    path = export_wind_schedule({"weather_used": weather_used}, tmp_path,
                                n_steps=n_steps)
    arr = np.load(path)
    assert np.allclose(arr[:, 0], speed * 3.6, atol=1e-5)
    assert np.allclose(arr[:, 1], (direction_from + 180.0) % 360.0, atol=1e-5)


def test_dashboard_scenarios_use_core_hourly_wind_and_run_schedule(tmp_path):
    """Each dashboard scenario uses the dashboard wind and run wind_schedule."""
    base = load_config(ROOT / "config.yaml")
    with np.load(CORE / "wind_hourly.npz", allow_pickle=False) as z:
        hours = z["hours"].astype(np.float64)
        u_h = z["wind_u"].astype(np.float64).mean(axis=(1, 2))
        v_h = z["wind_v"].astype(np.float64).mean(axis=(1, 2))

    for name in ("windy_shift", "wind_shift", "wind_shift_72", "calm",
                 "dry_multi_ignition", "hard_windy_dry"):
        cfg = apply_scenario(base, name)
        assert cfg["weather"]["source"] == "core_hourly", name
        n_steps = int(cfg["max_steps"])
        step_min = float(cfg["time_step_minutes"])
        t_hours = np.arange(n_steps, dtype=np.float64) * step_min / 60.0
        u = np.interp(t_hours, hours, u_h, left=float(u_h[0]), right=float(u_h[-1]))
        v = np.interp(t_hours, hours, v_h, left=float(v_h[0]), right=float(v_h[-1]))
        speed = np.hypot(u, v)
        direction_from = np.degrees(np.arctan2(-u, -v)) % 360.0
        direction_from = np.where(speed > 1e-12, direction_from, 0.0)
        for t in range(n_steps):
            ws, wd, ms = weather_at(t, cfg)
            assert ws == pytest.approx(float(speed[t]), abs=1e-9), (name, t)
            assert wd == pytest.approx(float(direction_from[t]), abs=1e-9), (name, t)
            assert ms == pytest.approx(1.0), (name, t)
        # Run-file wind_schedule is built from that series: km/h, TOWARD.
        state = make_state(cfg, seed=7)
        result = simulate(state, NoOpStrategy(), seed=7, cfg=cfg, max_steps=1)
        path = export_run(result, cfg, "none", 7, tmp_path / name)
        sched = np.load(path, allow_pickle=True)["wind_schedule"]
        assert sched.shape == (n_steps, 2)
        assert np.allclose(sched[:, 0], speed * 3.6, atol=1e-4), name
        assert np.allclose(sched[:, 1], (direction_from + 180.0) % 360.0,
                           atol=1e-4), name


def test_core_units_match_resources_csv(run_cfg):
    size = int(run_cfg["grid_size"])
    cell_m = float(run_cfg["cell_size_m"])
    step_min = float(run_cfg["time_step_minutes"])
    with open(RESOURCES, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    units = run_cfg["units"]
    assert len(units) == len(rows) == 6
    for row, unit in zip(rows, units):
        idx = int(str(row["start_cell"]).strip().upper()[1:])
        r, c = divmod(idx, size)
        assert unit["id"] == row["unit_id"]
        assert unit["speed_cells_per_step"] == pytest.approx(
            float(row["speed_m_per_min"]) * step_min / cell_m
        )
        assert unit["capacity_cells"] == int(row["capacity_cells"])
        assert unit["cooldown_steps"] == int(
            math.ceil(float(row["cooldown_min"]) / step_min)
        )
        assert unit["start"] == [size - 1 - r, c]

    state = make_state(run_cfg, seed=0)
    assert len(state["units"]) == 6
    for unit, state_unit in zip(units, state["units"]):
        assert list(state_unit["pos"]) == unit["start"]
        assert state_unit["speed"] == pytest.approx(unit["speed_cells_per_step"])
        assert state_unit["capacity"] == unit["capacity_cells"]
        assert state_unit["cooldown"] == unit["cooldown_steps"]


def test_orientation_c2015_maps_to_engine_32_31():
    """Audit chain: terrain.csv C2015 -> core (31,31) -> engine (32,31)."""
    if not TERRAIN.exists() or not RESOURCES.exists():
        pytest.skip(coredata.MISSING_CORE_DATA_MSG)
    with open(TERRAIN,
              newline="", encoding="utf-8") as f:
        rows = {r["cell_id"]: r for r in csv.DictReader(f)}
    row = rows["C2015"]
    core_r, core_c = divmod(2015, 64)
    assert (core_r, core_c) == (31, 31)
    assert float(row["x_m"]) == core_c * 100.0
    assert float(row["y_m"]) == core_r * 100.0
    eng_r, eng_c = 63 - core_r, core_c
    assert (eng_r, eng_c) == (32, 31)

    base = load_config(ROOT / "config.yaml")
    cfg = apply_scenario(base, "CAL01")
    state = make_state(cfg, seed=0)
    assert state["elevation"][32, 31] == pytest.approx(float(row["elevation"]), abs=1e-2)
    assert state["fuel_density"][32, 31] == pytest.approx(float(row["fuel_density"]), abs=1e-4)
    assert state["moisture"][32, 31] == pytest.approx(float(row["fuel_moisture"]), abs=1e-4)
    assert int(state["vegetation"][32, 31]) == 2  # forest -> shola
    # The neighbouring cell (32,32) is a different terrain cell.
    other = rows["C2016"]
    assert state["elevation"][32, 32] == pytest.approx(float(other["elevation"]), abs=1e-2)
    assert abs(float(other["elevation"]) - float(row["elevation"])) > 0.1


def test_unit_start_cells_flip_from_resources_csv():
    """Unit starts in unit_positions[0] equal flipped resources.csv cells."""
    base = load_config(ROOT / "config.yaml")
    cfg = apply_scenario(base, "CAL01")
    with open(RESOURCES, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    state = make_state(cfg, seed=0)
    result = simulate(state, NoOpStrategy(), seed=0, cfg=cfg, max_steps=1)
    for k, row in enumerate(rows):
        idx = int(str(row["start_cell"]).strip().upper()[1:])
        r, c = divmod(idx, 64)
        assert list(state["units"][k]["pos"]) == [63 - r, c]
        assert list(result["initial_unit_positions"][k]) == [63 - r, c]
        assert list(result["unit_positions"][0, k]) == [63 - r, c]


def test_official_scenarios_and_hard_windy_dry():
    from sim import coredata

    base = load_config(ROOT / "config.yaml")
    for name in ("CAL01", "BLIND01", "BLIND02"):
        cfg = apply_scenario(base, name)
        assert cfg["ignition"] == [[32, 31]], name
        assert int(cfg["max_steps"]) == 72, name
        assert cfg["weather"]["source"] == "core_packets", name
        assert cfg["weather"]["scenario_id"] == name
        # Weather is the cleaned weather_packets series, filtered by
        # available_step <= t (check at the last step).
        speed, direction, _rep = coredata.load_weather_packets(
            scenario=name, n_steps=73, max_available_step=71)
        ws, wd, _ms = weather_at(71, cfg)
        assert ws == pytest.approx(float(speed[71])), name
        assert wd == pytest.approx(float(direction[71])), name

    cfg = apply_scenario(base, "hard_windy_dry")
    assert len(cfg["ignition"]) == 2
    assert cfg["weather"]["window"] == "dry"
    assert int(cfg["max_steps"]) == 144


def test_units_active_count_and_id_list(tmp_path):
    import yaml

    raw = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    raw["repo_data"]["root"] = str(REPO)
    raw["units"]["resources_file"] = str(RESOURCES)
    path = tmp_path / "config.yaml"
    raw["units"]["active"] = 3
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    cfg = load_config(path)
    assert [u["id"] for u in cfg["units"]] == ["U1", "U2", "U3"]
    raw["units"]["active"] = ["U6", "U2"]
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    cfg = load_config(path)
    assert [u["id"] for u in cfg["units"]] == ["U2", "U6"]


def test_legacy_public_fallback_still_works():
    base = load_config(ROOT / "config.yaml")
    legacy = copy.deepcopy(base)
    legacy["repo_data"]["source"] = "legacy_public"
    legacy["spread"]["model"] = "legacy"
    legacy["max_steps"] = 6

    layers = load_repo_layers(legacy)
    assert layers is not None
    assert np.array_equal(
        layers["elevation"],
        np.load(PUBLIC / "elevation.npy").astype(np.float32),
    )
    assert np.array_equal(
        layers["moisture"],
        np.load(PUBLIC / "moisture.npy").astype(np.float32),
    )

    path = weather_series_path(legacy)
    assert path is not None
    ws, wd, ms = weather_at(0, legacy)
    ws2, wd2, ms2 = series_weather_at(0, path)
    assert ws == pytest.approx(ws2)
    assert wd == pytest.approx(wd2)
    assert ms == pytest.approx(ms2)

    state = make_state(legacy, seed=0)
    result = simulate(state, NoOpStrategy(), seed=0, cfg=legacy)
    assert result["fire_history"].shape[0] <= 6


# --- Recommended defaults: dispatch_after_step=12, wind_shift n_steps=72 ---

def test_recommended_defaults_in_config():
    base = load_config(ROOT / "config.yaml")
    assert base["units_options"]["dispatch_after_step"] == 12
    # Contract scenario runs the full 144 steps; the 72-step option is separate.
    cfg = apply_scenario(base, "wind_shift")
    assert int(cfg["max_steps"]) == 144
    cfg72 = apply_scenario(base, "wind_shift_72")
    assert int(cfg72["max_steps"]) == 72
    assert cfg72["ignition"] == cfg["ignition"]


def test_scenario_n_steps_override():
    base = load_config(ROOT / "config.yaml")
    out = copy.deepcopy(base)
    out["scenarios"]["windy_shift"]["n_steps"] = 144
    assert int(apply_scenario(out, "wind_shift")["max_steps"]) == 144
    out["scenarios"]["windy_shift"]["n_steps"] = 100
    with pytest.raises(ValueError):
        apply_scenario(out, "wind_shift")


def test_dispatch_delays_first_order_and_keeps_units_home():
    base = load_config(ROOT / "config.yaml")
    cfg = copy.deepcopy(base)
    cfg["max_steps"] = 30
    cfg["repo_data"]["enabled"] = False
    cfg["spread"]["model"] = "legacy"
    cfg["units"] = [{"id": "u1", "speed_cells_per_step": 3.0,
                     "capacity_cells": 1, "cooldown_steps": 6,
                     "start": [32, 10]}]
    cfg["units_options"]["dispatch_after_step"] = 12
    cfg["ignition"] = []
    state = make_controlled_state(cfg, fuel=1, moisture=0.35)
    state["fire_state"][0, 0] = 1  # far burning cell keeps the run alive
    state["burn_timer"][0, 0] = 1000
    calls = []

    class SpyStrategy:
        def act(self, state, t):
            calls.append(t)
            return {"orders": [{"unit_id": "u1", "target": (32, 20),
                               "action": "hold"}]}

    res = simulate(state, SpyStrategy(), seed=0, cfg=cfg)
    assert calls, "strategy was never called"
    assert min(calls) == 12
    assert all(t >= 12 for t in calls)
    pos = res["unit_positions"][:, 0]
    for i in range(12):
        assert pos[i, 0] == 32 and pos[i, 1] == 10, f"unit moved at step {i}"
    assert not (pos[12:, 0] == 32).all() or not (pos[12:, 1] == 10).all()


def test_nearest_nonzero_and_deterministic_under_defaults():
    base = load_config(ROOT / "config.yaml")
    cfg = apply_scenario(base, "wind_shift")
    seeds = [0, 1, 2]
    nearest, noop = [], []
    for seed in seeds:
        state = make_state(cfg, seed=seed)
        r1 = simulate(state, NearestBurningStrategy(), seed=seed, cfg=cfg)
        r2 = simulate(state, NearestBurningStrategy(), seed=seed, cfg=cfg)
        assert np.array_equal(r1["fire_history"], r2["fire_history"])
        assert np.array_equal(r1["unit_positions"], r2["unit_positions"])
        assert r1["burned_area_cells"] == r2["burned_area_cells"]
        assert r1["actions_log"] == r2["actions_log"]
        nearest.append(r1["burned_area_cells"])
        noop.append(
            simulate(state, NoOpStrategy(), seed=seed, cfg=cfg)["burned_area_cells"]
        )
    assert sum(nearest) / len(seeds) > 0, f"NearestBurning burned nothing: {nearest}"
    assert sum(nearest) < sum(noop), f"nearest {nearest} vs noop {noop}"


def test_wind_reference_core_hourly_and_run_schedule(tmp_path):
    """Reference check: core wind_hourly hours 0, 12, 23 and run wind_schedule."""
    base = load_config(ROOT / "config.yaml")
    cfg = apply_scenario(base, "windy_shift")
    refs = {0: (6.5, 71.0), 12: (6.7, 94.0), 23: (5.5, 117.0)}

    with np.load(CORE / "wind_hourly.npz", allow_pickle=False) as z:
        hours = z["hours"].astype(int)
        u = z["wind_u"].astype(np.float64).mean(axis=(1, 2))
        v = z["wind_v"].astype(np.float64).mean(axis=(1, 2))

    for hour, (ref_speed, ref_dir) in refs.items():
        i = int(np.where(hours == hour)[0][0])
        speed = float(np.hypot(u[i], v[i]))
        direction = float(np.degrees(np.arctan2(-u[i], -v[i])) % 360.0)
        assert abs(speed - ref_speed) <= 0.3, (hour, speed, ref_speed)
        assert abs((direction - ref_dir + 180.0) % 360.0 - 180.0) <= 3.0, (
            hour, direction, ref_dir)

    for hour, t in ((0, 0), (12, 72), (23, 138)):
        ws, wd, ms = weather_at(t, cfg)
        assert ws == pytest.approx(np.hypot(u[hour], v[hour]), abs=1e-6)
        assert wd == pytest.approx(
            float(np.degrees(np.arctan2(-u[hour], -v[hour])) % 360.0), abs=1e-6)
        assert ms == pytest.approx(1.0)

    # Run-file wind_schedule (km/h, TOWARD) converts back to the same values.
    state = make_state(cfg, seed=7)
    result = simulate(state, NoOpStrategy(), seed=7, cfg=cfg, max_steps=1)
    path = export_run(result, cfg, "none", 7, tmp_path)
    sched = np.load(path, allow_pickle=True)["wind_schedule"]
    for hour, t in ((0, 0), (12, 72), (23, 138)):
        speed_back = float(sched[t, 0]) / 3.6
        from_back = float((sched[t, 1] - 180.0) % 360.0)
        ws, wd, _ms = weather_at(t, cfg)
        assert abs(speed_back - ws) <= 0.3
        assert abs((from_back - wd + 180.0) % 360.0 - 180.0) <= 3.0
