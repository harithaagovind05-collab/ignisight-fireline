"""Cleaning helpers for thermal and weather sensor packets."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd


def _missing_thermal_mask(df: pd.DataFrame) -> pd.Series:
    return df["thermal_value"].isna() | (df["thermal_value"] == -999)


def clean_thermal_packets(df: pd.DataFrame) -> pd.DataFrame:
    """Clean thermal packets. Never modify the input or raw files."""
    out = df.drop_duplicates().copy()

    missing_mask = _missing_thermal_mask(out)

    def _normalise(row):
        if missing_mask.loc[row.name]:
            return np.nan
        value = row["thermal_value"]
        if row["thermal_unit"] == "pct":
            return float(value) / 100.0
        return float(value)

    out["thermal_value"] = out.apply(_normalise, axis=1)
    out["out_of_range"] = out["thermal_value"].notna() & (
        (out["thermal_value"] < 0) | (out["thermal_value"] > 1)
    )
    out.loc[out["out_of_range"], "thermal_value"] = out.loc[
        out["out_of_range"], "thermal_value"
    ].clip(0.0, 1.0)

    # Drop missing values (NaN or -999), after counting them per source.
    out = out[out["thermal_value"].notna()].copy()
    out["latency"] = out["available_step"] - out["event_step"]

    keep = [
        "scenario_id",
        "packet_id",
        "source_id",
        "cell_id",
        "event_step",
        "available_step",
        "thermal_value",
        "thermal_unit",
        "quality_hint",
        "out_of_range",
        "latency",
    ]
    keep = [c for c in keep if c in out.columns]
    out = out[keep].reset_index(drop=True)

    # Store per-source missing counts from the deduplicated input.
    try:
        dedup = df.drop_duplicates().copy()
        miss = dedup[_missing_thermal_mask(dedup)].groupby("source_id").size()
        out.attrs["missing_counts"] = miss.to_dict()
        out.attrs["n_duplicates_dropped"] = int(len(df) - len(dedup))
        out.attrs["n_out_of_range"] = int(out["out_of_range"].sum()) if "out_of_range" in out else 0
    except Exception:
        pass
    return out


# Alias names that callers may expect.
clean_thermal = clean_thermal_packets


def clean_weather_packets(df: pd.DataFrame) -> pd.DataFrame:
    """Clean weather packets. Never modify the input or raw files."""
    out = df.drop_duplicates().copy()

    km = out["speed_unit"].astype(str).str.strip().str.lower().eq("km/h")
    out.loc[km, "wind_speed"] = out.loc[km, "wind_speed"].astype(float) / 3.6
    out.loc[km, "speed_unit"] = "m/s"

    invalid_dir = (out["wind_from_deg"] < 0) | (out["wind_from_deg"] > 360)
    invalid_hum = (out["humidity_pct"] < 0) | (out["humidity_pct"] > 100)
    invalid_temp = out["temp_c"] == -999
    invalid_speed = out["wind_speed"] > 30

    out.loc[invalid_dir, "wind_from_deg"] = np.nan
    out.loc[invalid_hum, "humidity_pct"] = np.nan
    out.loc[invalid_temp, "temp_c"] = np.nan
    out.loc[invalid_speed, "wind_speed"] = np.nan

    out["latency"] = out["available_step"] - out["event_step"]

    try:
        out.attrs["invalid_counts"] = {
            "wind_dir": int(invalid_dir.sum()),
            "humidity": int(invalid_hum.sum()),
            "temp": int(invalid_temp.sum()),
            "speed": int(invalid_speed.sum()),
        }
        out.attrs["n_duplicates_dropped"] = int(len(df) - len(df.drop_duplicates()))
    except Exception:
        pass
    return out.reset_index(drop=True)


clean_weather = clean_weather_packets


def get_available(df: pd.DataFrame, cutoff_step: int) -> pd.DataFrame:
    """Return rows that are available at or before cutoff_step.

    This filters on available_step only. It never filters on event_step.
    """
    return df[df["available_step"] <= cutoff_step].copy()


def thermal_missing_counts(raw_df: pd.DataFrame) -> Dict[str, int]:
    dedup = raw_df.drop_duplicates().copy()
    mask = dedup["thermal_value"].isna() | (dedup["thermal_value"] == -999)
    return dedup[mask].groupby("source_id").size().to_dict()


def weather_invalid_counts(raw_df: pd.DataFrame) -> Dict[str, int]:
    dedup = raw_df.drop_duplicates().copy()
    km = dedup["speed_unit"].astype(str).str.strip().str.lower().eq("km/h")
    speed = dedup["wind_speed"].astype(float)
    speed_ms = speed.where(~km, speed / 3.6)
    return {
        "wind_dir": int(((dedup["wind_from_deg"] < 0) | (dedup["wind_from_deg"] > 360)).sum()),
        "humidity": int(((dedup["humidity_pct"] < 0) | (dedup["humidity_pct"] > 100)).sum()),
        "temp": int((dedup["temp_c"] == -999).sum()),
        "speed": int((speed_ms > 30).sum()),
    }
