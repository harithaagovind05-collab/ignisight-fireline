"""Tests for the CORE loader, fitted spread model, resources and weather rules."""

from __future__ import annotations

import copy
import csv
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from calibrate_core import fit_on_transitions  # noqa: E402
from sim import coredata  # noqa: E402
from sim.config import load_config  # noqa: E402
from sim.engine import fitted_burn_steps_at, simulate  # noqa: E402
from sim.montecarlo import burn_probability  # noqa: E402
from sim.spread import step_fire  # noqa: E402
from sim.state import BURNING, BURNT, make_controlled_state  # noqa: E402
from sim.strategy import NoOpStrategy  # noqa: E402

CORE = coredata.resolve_core_dir()
HAS_CORE = (CORE / "core_reference" / "terrain.csv").exists()
SKIP_REASON = coredata.MISSING_CORE_DATA_MSG


def _raw_terrain_rows():
    with open(CORE / "core_reference" / "terrain.csv", "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


@pytest.mark.skipif(not HAS_CORE, reason=SKIP_REASON)
def test_terrain_duplicates_dropped_4096_cells():
    rows = _raw_terrain_rows()
    assert len(rows) == 4186
    layers, report = coredata.load_terrain()
    assert report["terrain_exact_duplicates"] == 90
    assert report["terrain_rows_clean"] == 4096
    assert report["mapping_mismatches"] == 0
    assert layers["elevation"].shape == (64, 64)
    assert report["burnable_cells"] == 3890
    assert report["burnable_mismatch_vs_truth"] == 0


@pytest.mark.skipif(not HAS_CORE, reason=SKIP_REASON)
def test_terrain_feet_converted_to_metres():
    rows = _raw_terrain_rows()
    ft_row = next(r for r in rows if r["elevation_unit"].strip().lower() == "ft")
    r, c = coredata.cell_id_to_row_col(ft_row["cell_id"])
    expected = float(ft_row["elevation"]) * 0.3048
    layers, report = coredata.load_terrain()
    assert report["elevation_ft_cells_converted"] == 180
    assert report["elevation_units_after"] == ["m"]
    assert layers["elevation"][r, c] == pytest.approx(expected, abs=1e-3)


@pytest.mark.skipif(not HAS_CORE, reason=SKIP_REASON)
def test_minus999_fuel_is_missing_and_imputed_by_land_cover_median():
    rows = _raw_terrain_rows()
    # Drop exact duplicates in the same way as the loader, keep order.
    seen = set()
    unique = []
    for row in rows:
        key = tuple(sorted(row.items()))
        if key in seen:
            continue
        seen.add(key)
        unique.append(row)
    sentinel = next(r for r in unique if float(r["fuel_density"]) == -999.0)
    land_cover = sentinel["land_cover"].strip().lower()
    same = [
        float(r["fuel_density"]) for r in unique
        if r["land_cover"].strip().lower() == land_cover and float(r["fuel_density"]) != -999.0
    ]
    expected = float(np.median(same))
    r, c = coredata.cell_id_to_row_col(sentinel["cell_id"])
    layers, report = coredata.load_terrain()
    assert report["fuel_density_minus999_rows"] == 70
    assert report["imputed_fuel_density"] == 70
    assert report["imputed_moisture"] == 130
    assert np.isfinite(layers["fuel_density"]).all()
    assert np.isfinite(layers["moisture"]).all()
    assert layers["fuel_density"][r, c] == pytest.approx(expected, abs=1e-4)


def test_weather_packets_mixed_units_invalid_directions_and_availability(tmp_path):
    p = tmp_path / "weather_packets.csv"
    p.write_text(
        "scenario_id,packet_id,station_id,event_step,available_step,x_m,y_m,"
        "wind_speed,speed_unit,wind_from_deg,temp_c,humidity_pct\n"
        # Two km/h rows at event 0 (available at 0), one duplicate packet_id.
        "CAL01,P1,S1,0,0,0,0,36,km/h,90,20,50\n"
        "CAL01,P1,S1,0,0,0,0,36,km/h,90,20,50\n"
        "CAL01,P2,S1,0,0,0,0,36,km/h,90,20,50\n"
        # Event 3 packets are only available at step 5.
        "CAL01,P3,S2,3,5,0,0,10,m/s,200,20,50\n"
        # Invalid direction (-999) -> excluded from the median.
        "CAL01,P4,S2,3,5,0,0,12,m/s,-999,20,50\n"
        "CAL01,P5,S2,3,5,0,0,999,m/s,400,20,50\n"
        "CAL01,P6,S2,3,5,0,0,999,m/s,100,20,50\n",
        encoding="utf-8",
    )
    speed, direction, rep = coredata.load_weather_packets(core_dir=tmp_path, n_steps=8)
    assert rep["duplicate_packet_ids_dropped"] == 1
    assert rep["speed_kmh_converted"] == 2
    assert rep["speed_above_30ms_dropped"] == 2
    assert rep["direction_out_of_range"] == 2  # -999 and 400
    assert rep["direction_below_0"] == 1
    assert rep["direction_above_360"] == 1
    # 36 km/h -> 10 m/s from event step 0 for steps 0..4.
    assert np.allclose(speed[:5], 10.0)
    assert np.allclose(direction[:5], 90.0)
    # Event 3 is excluded until available_step 5; then median(10, 12) = 11.
    # Valid directions at event 3 are 200 and 100 (the -999 and 400 are
    # dropped), so the circular median is 150. P5/P6 speeds are dropped (>30).
    assert np.allclose(speed[5:], 11.0)
    assert np.allclose(direction[5:], 150.0)


def test_weather_max_available_step_excludes_late_packets(tmp_path):
    p = tmp_path / "weather_packets.csv"
    p.write_text(
        "scenario_id,packet_id,station_id,event_step,available_step,x_m,y_m,"
        "wind_speed,speed_unit,wind_from_deg,temp_c,humidity_pct\n"
        "CAL01,P1,S1,0,0,0,0,10,m/s,90,20,50\n"
        "CAL01,P2,S1,0,0,0,0,10,m/s,90,20,50\n"
        "CAL01,P3,S2,3,5,0,0,20,m/s,200,20,50\n"
        "CAL01,P4,S2,3,5,0,0,20,m/s,200,20,50\n",
        encoding="utf-8",
    )
    speed, direction, rep = coredata.load_weather_packets(
        core_dir=tmp_path, n_steps=8, max_available_step=4
    )
    assert rep["packets_dropped_by_availability"] == 2
    # The event-3 packets arrive at step 5, so they are invisible at cutoff 4.
    assert np.allclose(speed, 10.0)
    assert np.allclose(direction, 90.0)


def test_wrap_invalid_direction_behaviour_synthetic(tmp_path):
    p = tmp_path / "weather_packets.csv"
    p.write_text(
        "scenario_id,packet_id,station_id,event_step,available_step,x_m,y_m,"
        "wind_speed,speed_unit,wind_from_deg,temp_c,humidity_pct\n"
        "CAL01,P1,S1,0,0,0,0,10,m/s,10,20,50\n"
        "CAL01,P2,S1,0,0,0,0,10,m/s,20,20,50\n"
        "CAL01,P3,S1,0,0,0,0,10,m/s,-10,20,50\n"
        "CAL01,P4,S1,0,0,0,0,10,m/s,400,20,50\n",
        encoding="utf-8",
    )
    _speed, direction, rep = coredata.load_weather_packets(core_dir=tmp_path, n_steps=2)
    # -10 and 400 are invalid (dropped); circular median of 10 and 20 is 15.
    assert rep["direction_out_of_range"] == 2
    assert direction[0] == pytest.approx(15.0, abs=1e-6)
    # If wrapped instead, -10 -> 350 and 400 -> 40 change the median.
    assert rep["wrap_invalid_count"] == 2
    assert rep["wrap_steps_direction_changed_gt_1deg"] >= 1


@pytest.mark.skipif(not HAS_CORE, reason=SKIP_REASON)
def test_resources_csv_converted(tmp_path):
    units = coredata.units_from_resources(
        CORE / "core_reference" / "resources.csv", orientation="engine"
    )
    assert len(units) == 6
    by_id = {u["id"]: u for u in units}
    # U1: 90 m/min -> 9 cells/step; cooldown 30 min -> 3 steps; C0000 -> (63, 0)
    assert by_id["U1"]["speed_cells_per_step"] == pytest.approx(9.0)
    assert by_id["U1"]["capacity_cells"] == 8
    assert by_id["U1"]["cooldown_steps"] == 3
    assert by_id["U1"]["start"] == [63, 0]
    # U3: 70 -> 7 cells/step; 45 min -> ceil(4.5) = 5 steps; C4032 -> (0, 0)
    assert by_id["U3"]["speed_cells_per_step"] == pytest.approx(7.0)
    assert by_id["U3"]["capacity_cells"] == 12
    assert by_id["U3"]["cooldown_steps"] == 5
    assert by_id["U3"]["start"] == [0, 0]
    # U4: 100 -> 10 cells/step; 25 min -> ceil(2.5) = 3 steps; C4095 -> (0, 63)
    assert by_id["U4"]["speed_cells_per_step"] == pytest.approx(10.0)
    assert by_id["U4"]["capacity_cells"] == 6
    assert by_id["U4"]["cooldown_steps"] == 3
    assert by_id["U4"]["start"] == [0, 63]

    cfg_file = tmp_path / "units_config.yaml"
    res_path = (CORE / "core_reference" / "resources.csv").resolve().as_posix()
    cfg_file.write_text(
        "units:\n  source: resources_csv\n  resources_file: \"" + res_path + "\"\n",
        encoding="utf-8",
    )
    cfg = load_config(cfg_file)
    assert cfg["units_options"]["source"] == "resources_csv"
    assert len(cfg["units"]) == 6


@pytest.mark.skipif(not HAS_CORE, reason=SKIP_REASON)
def test_fitted_logistic_coefficient_signs():
    fit = fit_on_transitions()
    coefs = fit["coefficients"]
    assert coefs["fuel_density"] > 0
    assert coefs["slope_deg"] > 0          # uphill raises ignition
    assert coefs["wind_toward_target_ms"] > 0
    assert coefs["moisture"] < 0
    assert coefs["distance_m"] < 0
    assert all(fit["signs_ok"].values())
    assert fit["holdout"]["roc_auc"] > 0.7
    # Saved config coefficients also have the right signs.
    cfg = load_config(ROOT / "config.yaml")
    saved = cfg["spread"]["fitted"]
    assert saved["fuel_density"] > 0 and saved["slope_deg"] > 0
    assert saved["wind_toward_target_ms"] > 0 and saved["moisture"] < 0


def _fitted_cfg():
    cfg = copy.deepcopy(load_config(ROOT / "config.yaml"))
    cfg["spread"]["model"] = "fitted"
    cfg["weather"]["wind_speed_base"] = 0.0
    cfg["weather"]["wind_dir_base_deg"] = 90.0
    cfg["weather"]["wind_shifts"] = []
    cfg["weather"]["gust_std"] = 0.0
    cfg["max_steps"] = 3
    return cfg


def _fitted_state(cfg):
    state = make_controlled_state(cfg, fuel=1, moisture=0.3)
    state["fuel_density"] = np.full((64, 64), 0.5, dtype=np.float32)
    state["fire_state"][32, 32] = BURNING
    state["burn_timer"][32, 32] = 4
    return state


@pytest.mark.skipif(not HAS_CORE, reason=SKIP_REASON)
def test_fitted_backend_deterministic_for_fixed_seed():
    cfg = _fitted_cfg()
    state = _fitted_state(cfg)
    before = {k: v.copy() for k, v in state.items() if isinstance(v, np.ndarray)}
    out1 = step_fire(state, cfg, np.random.default_rng(5), 0)
    out2 = step_fire(state, cfg, np.random.default_rng(5), 0)
    assert out1.shape == (64, 64) and out1.dtype == np.int8
    assert np.array_equal(out1, out2)
    for key, arr in before.items():
        assert np.array_equal(state[key], arr), f"state[{key!r}] changed"

    # Legacy model is still selectable.
    cfg_old = copy.deepcopy(cfg)
    cfg_old["spread"]["model"] = "legacy"
    out3 = step_fire(state, cfg_old, np.random.default_rng(5), 0)
    assert out3.shape == (64, 64)

    # Two full runs with the same seed are identical.
    r1 = simulate(state, NoOpStrategy(), seed=7, cfg=cfg)
    r2 = simulate(state, NoOpStrategy(), seed=7, cfg=cfg)
    assert np.array_equal(r1["fire_history"], r2["fire_history"])


@pytest.mark.skipif(not HAS_CORE, reason=SKIP_REASON)
def test_fitted_time_varying_burn_duration_and_wind_scale():
    cfg = _fitted_cfg()
    cfg["spread"]["fitted"]["burn_steps"] = 4
    cfg["spread"]["fitted"]["burn_steps_slope"] = 0.015
    cfg["spread"]["fitted"]["wind_speed_scale"] = 0.9
    assert fitted_burn_steps_at(cfg, 0) == 4
    assert fitted_burn_steps_at(cfg, 30) == 4
    assert fitted_burn_steps_at(cfg, 40) == 5
    assert fitted_burn_steps_at(cfg, 66) == 5
    state = _fitted_state(cfg)
    out1 = step_fire(state, cfg, np.random.default_rng(3), 40)
    out2 = step_fire(state, cfg, np.random.default_rng(3), 40)
    assert np.array_equal(out1, out2)


@pytest.mark.skipif(not HAS_CORE, reason=SKIP_REASON)
def test_forecast_checkpoint_arrays_csv_and_blind_guard(tmp_path):
    from forecast_checkpoint import forecast  # noqa: E402

    res = forecast("CAL01", 18, start_state=None, n_runs=2, seed=0, output_dir=tmp_path)
    for key in ("p_burning_now", "p_affected_now", "p_new_3", "p_new_6"):
        arr = res[key]
        assert arr.shape == (64, 64)
        assert float(arr.min()) >= 0.0 and float(arr.max()) <= 1.0
    assert res["start_state_source"] == "CAL01 truth state"
    # CAL01 truth at cutoff 18: burning 94, affected 170.
    assert res["p_burning_now"].sum() == pytest.approx(94.0)
    assert res["p_affected_now"].sum() == pytest.approx(170.0)
    csv_path = Path(res["csv_path"])
    assert csv_path.exists()
    lines = csv_path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "cell_id,p_burning_now,p_affected_now,p_new_3,p_new_6"
    assert len(lines) == 4097
    assert lines[1].startswith("C0000,")
    res2 = forecast("CAL01", 18, start_state=None, n_runs=2, seed=0,
                    output_dir=tmp_path)
    assert np.array_equal(res["p_new_3"], res2["p_new_3"])
    assert np.array_equal(res["p_new_6"], res2["p_new_6"])
    # BLIND scenarios cannot load truth: the caller must provide the state.
    with pytest.raises(ValueError):
        forecast("BLIND01", 18, start_state=None, n_runs=1, output_dir=tmp_path)


@pytest.mark.skipif(not HAS_CORE, reason=SKIP_REASON)
def test_midfire_burn_probability_is_seeded():
    cfg = _fitted_cfg()
    cfg["spread"]["fitted"]["burn_steps"] = 4
    mid = _fitted_state(cfg)
    mid["fire_state"][:] = 0
    mid["burn_timer"][:] = 0
    mid["fire_state"][32, 32] = BURNING
    mid["fire_state"][32, 30] = BURNT
    mid["burn_timer"][32, 32] = 4
    mid["weather"] = {
        "t": 10, "wind_speed": 0.0, "wind_dir_deg": 90.0, "moisture_scale": 1.0,
    }
    p1 = burn_probability(mid, cfg, n_runs=3, horizon_steps=3, seed=1)
    p2 = burn_probability(mid, cfg, n_runs=3, horizon_steps=3, seed=1)
    assert p1.shape == (64, 64)
    assert np.array_equal(p1, p2)
    assert float(p1.min()) >= 0.0 and float(p1.max()) <= 1.0
    assert p1[32, 32] > 0.0
