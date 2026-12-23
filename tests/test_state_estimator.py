from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.blackout.clean_packets import clean_thermal_packets
from src.blackout.state_estimator import (
    build_cutoff_frame,
    estimate_at_checkpoint,
    future_packet_no_influence,
    leakage_test,
)

ROOT = Path(__file__).resolve().parents[1]
_HAS_RAW = (ROOT / "data/raw/weather_packets.csv").exists() and (ROOT / "data/raw/thermal_packets.csv").exists()
pytestmark = pytest.mark.skipif(
    not _HAS_RAW,
    reason="Organisers' data not found in data/raw/ (weather_packets.csv, thermal_packets.csv). See README section 'Getting the data'.",
)


def test_cutoff_frame_shape():
    frame = build_cutoff_frame(scenario_id="CAL01", cutoff=18, n_runs=2, seed=1)
    assert len(frame) == 4096
    assert "sim_p_burning" in frame.columns
    assert "ev_latest_burn" in frame.columns


def test_estimate_non_burnable_zero():
    weather = pd.read_csv("data/raw/weather_packets.csv")
    thermal = clean_thermal_packets(pd.read_csv("data/raw/thermal_packets.csv"))
    out = estimate_at_checkpoint(
        scenario_id="CAL01", cutoff=18, weather_df=weather, thermal_df=thermal, n_runs=2, seed=1
    )
    layers = None
    import numpy as np
    from src.core.fire_sim import load_core_layers

    layers = load_core_layers()
    burnable = np.asarray(layers["burnable"]).ravel().astype(bool)
    nb = ~burnable
    assert np.all(out.loc[nb, "p_burning_now"].to_numpy() == 0.0)
    assert np.all(out.loc[nb, "p_affected_now"].to_numpy() == 0.0)


def test_affected_ge_burning():
    weather = pd.read_csv("data/raw/weather_packets.csv")
    thermal = clean_thermal_packets(pd.read_csv("data/raw/thermal_packets.csv"))
    out = estimate_at_checkpoint(
        scenario_id="CAL01", cutoff=18, weather_df=weather, thermal_df=thermal, n_runs=2, seed=1
    )
    assert np.all(out["p_affected_now"].to_numpy() >= out["p_burning_now"].to_numpy() - 1e-12)


def test_leakage_available_step():
    weather = pd.read_csv("data/raw/weather_packets.csv")
    thermal = pd.read_csv("data/raw/thermal_packets.csv")
    res = leakage_test(
        scenario_id="CAL01", cutoff=18, weather_df=weather, thermal_df=thermal, n_runs=2, seed=1
    )
    assert res["pass"] is True
    assert res["max_diff"] <= 1e-9


def test_future_packet_no_influence():
    weather = pd.read_csv("data/raw/weather_packets.csv")
    thermal = pd.read_csv("data/raw/thermal_packets.csv")
    res = future_packet_no_influence(
        scenario_id="CAL01", cutoff=18, weather_df=weather, thermal_df=thermal, n_runs=2, seed=1
    )
    assert res["pass"] is True
    assert res["max_diff"] <= 1e-9
