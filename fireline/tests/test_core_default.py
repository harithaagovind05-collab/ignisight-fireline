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

from export_contract import export_wind_schedule  # noqa: E402
from sim.config import apply_scenario, load_config  # noqa: E402
from sim.engine import simulate  # noqa: E402
from sim.realdata import (  # noqa: E402
    data_source_report,
    load_repo_layers,
    series_weather_at,
    weather_series_path,
)
from sim.state import make_state  # noqa: E402
from sim.strategy import NoOpStrategy  # noqa: E402
from sim.weather import weather_at  # noqa: E402

CORE = REPO / "data" / "processed" / "core"
DASH_PROC = REPO / "platform" / "data" / "processed"
PUBLIC = REPO / "data" / "processed" / "public"
RESOURCES = REPO / "data" / "core" / "core_reference" / "resources.csv"


@pytest.fixture(scope="module")
def run_cfg():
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
