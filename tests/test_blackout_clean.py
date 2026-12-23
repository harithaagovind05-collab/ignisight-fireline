from pathlib import Path

import pandas as pd
import pytest

from src.blackout.clean_packets import (
    clean_thermal_packets,
    clean_weather_packets,
    get_available,
    thermal_missing_counts,
)

ROOT = Path(__file__).resolve().parents[1]
_HAS_RAW = (ROOT / "data/raw/thermal_packets.csv").exists() and (ROOT / "data/raw/weather_packets.csv").exists()
pytestmark = pytest.mark.skipif(
    not _HAS_RAW,
    reason="Organisers' data not found in data/raw/ (thermal_packets.csv, weather_packets.csv). See README section 'Getting the data'.",
)


def test_thermal_duplicates_dropped():
    raw = pd.read_csv("data/raw/thermal_packets.csv")
    cleaned = clean_thermal_packets(raw)
    assert len(cleaned) < len(raw)
    assert cleaned["thermal_value"].between(0, 1).all()


def test_thermal_missing_dropped_and_counted():
    raw = pd.read_csv("data/raw/thermal_packets.csv")
    counts = thermal_missing_counts(raw)
    assert sum(counts.values()) == 3972
    cleaned = clean_thermal_packets(raw)
    # no missing values remain
    assert not cleaned["thermal_value"].isna().any()


def test_thermal_out_of_range_flag():
    raw = pd.read_csv("data/raw/thermal_packets.csv")
    cleaned = clean_thermal_packets(raw)
    assert "out_of_range" in cleaned.columns
    assert int(cleaned["out_of_range"].sum()) == 1040


def test_thermal_latency():
    raw = pd.read_csv("data/raw/thermal_packets.csv")
    cleaned = clean_thermal_packets(raw)
    assert (cleaned["latency"] == cleaned["available_step"] - cleaned["event_step"]).all()


def test_weather_conversion_and_nan():
    raw = pd.read_csv("data/raw/weather_packets.csv")
    cleaned = clean_weather_packets(raw)
    assert cleaned["wind_speed"].max() <= 30
    assert cleaned["wind_from_deg"].dropna().between(0, 360).all()
    assert cleaned["humidity_pct"].dropna().between(0, 100).all()
    assert not (cleaned["temp_c"] == -999).any()


def test_get_available_leakage_a():
    # packet measured before cutoff but arriving after it is excluded
    df = pd.DataFrame(
        {
            "source_id": ["A", "A"],
            "cell_id": ["C0001", "C0002"],
            "event_step": [5, 5],
            "available_step": [10, 40],
            "thermal_value": [0.5, 0.6],
        }
    )
    out = get_available(df, 30)
    assert len(out) == 1
    assert int(out.iloc[0]["available_step"]) == 10


def test_get_available_leakage_b():
    raw = pd.read_csv("data/raw/thermal_packets.csv")
    cleaned = clean_thermal_packets(raw)
    cal = cleaned[cleaned["scenario_id"] == "CAL01"]
    for cutoff in [18, 30, 42, 54, 66]:
        out = get_available(cal, cutoff)
        assert (out["available_step"] <= cutoff).all()


def test_usable_counts_cal01():
    raw = pd.read_csv("data/raw/thermal_packets.csv")
    cleaned = clean_thermal_packets(raw)
    cal = cleaned[cleaned["scenario_id"] == "CAL01"]
    expected_raw = {18: 5069, 30: 8036, 42: 10916, 54: 14142, 66: 17533}
    for cutoff, raw_count in expected_raw.items():
        cleaned_count = len(get_available(cal, cutoff))
        assert cleaned_count <= raw_count
        assert cleaned_count > 0


def test_cell_id_unchanged():
    raw = pd.read_csv("data/raw/thermal_packets.csv")
    cleaned = clean_thermal_packets(raw)
    # cell ids remain C + 4 digits
    assert cleaned["cell_id"].str.match(r"^C\d{4}$").all()
