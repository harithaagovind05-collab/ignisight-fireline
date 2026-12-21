"""Clean and load the provided CORE datasets.

The CORE datasets live under ``data/raw/core_reference/`` and use a grid
where row 0 is the SOUTH edge (``+row`` points north) and ``+col`` points
east. The engine uses row 0 = north, so :func:`to_engine_orientation`
flips rows once at the boundary.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd


DataFrameLike = Union[pd.DataFrame, str, Path]


def _as_dataframe(data: DataFrameLike) -> pd.DataFrame:
    """Return a copy of ``data``; read a CSV when given a path."""
    if isinstance(data, (str, Path)):
        return pd.read_csv(data)
    return data.copy()


def _assert_full_terrain(df: pd.DataFrame) -> None:
    if "cell_id" in df.columns and (len(df) >= 4000 or df["cell_id"].nunique() >= 4000):
        assert df["cell_id"].nunique() == 4096, (
            f"Expected 4096 unique cells, got {df['cell_id'].nunique()}"
        )


def _assert_full_weather(df: pd.DataFrame) -> None:
    if "station_id" in df.columns and "hour" in df.columns and len(df) >= 1500:
        stations = df["station_id"].nunique()
        hours = df["hour"].nunique()
        assert stations * hours == 64 * 24, (
            f"Expected 64 stations x 24 hours, got {stations} x {hours}"
        )


def clean_terrain(terrain: DataFrameLike) -> pd.DataFrame:
    """Clean the CORE terrain table."""
    df = _as_dataframe(terrain)

    df = df.drop_duplicates().reset_index(drop=True)

    _assert_full_terrain(df)

    if "elevation" in df.columns and "elevation_unit" in df.columns:
        ft_mask = df["elevation_unit"].astype(str).str.strip().str.lower().eq("ft")
        df.loc[ft_mask, "elevation"] = (
            df.loc[ft_mask, "elevation"].astype(float) * 0.3048
        )

    if "fuel_density" in df.columns:
        df["fuel_density"] = df["fuel_density"].replace(-999, np.nan)
        df["fuel_density"] = df["fuel_density"].replace(-999.0, np.nan)

    for col in ("fuel_density", "fuel_moisture"):
        if col in df.columns and "land_cover" in df.columns:
            medians = df.groupby("land_cover")[col].transform("median")
            df[col] = df[col].fillna(medians)
        if col in df.columns and df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    if "land_cover" in df.columns:
        df["burnable"] = (
            df["land_cover"].astype(str).str.strip().str.lower() != "rock"
        )

    if "fuel_density" in df.columns:
        df["fuel_density"] = pd.to_numeric(df["fuel_density"], errors="coerce")
    if "fuel_moisture" in df.columns:
        df["fuel_moisture"] = pd.to_numeric(df["fuel_moisture"], errors="coerce")

    return df.reset_index(drop=True)


def clean_weather(weather: DataFrameLike) -> pd.DataFrame:
    """Clean the CORE weather table."""
    df = _as_dataframe(weather)

    df = df.drop_duplicates().reset_index(drop=True)

    _assert_full_weather(df)

    if "wind_speed" in df.columns:
        df["wind_speed"] = pd.to_numeric(df["wind_speed"], errors="coerce")

    if "wind_speed" in df.columns and "speed_unit" in df.columns:
        km_mask = df["speed_unit"].astype(str).str.strip().str.lower().eq("km/h")
        df.loc[km_mask, "wind_speed"] = (
            df.loc[km_mask, "wind_speed"].astype(float) / 3.6
        )
        df.loc[km_mask, "speed_unit"] = "m/s"

    if "wind_speed" in df.columns and "station_id" in df.columns:
        global_mean = df["wind_speed"].mean()
        if pd.isna(global_mean):
            global_mean = 0.0

        if "hour" in df.columns:
            df = df.sort_values(["station_id", "hour"]).reset_index(drop=True)
        df["wind_speed"] = df.groupby("station_id")["wind_speed"].transform(
            lambda s: s.interpolate(method="linear", limit_direction="both")
        )
        station_means = df.groupby("station_id")["wind_speed"].transform("mean")
        df["wind_speed"] = df["wind_speed"].fillna(station_means)
        if df["wind_speed"].isna().any():
            df["wind_speed"] = df["wind_speed"].fillna(global_mean)

    return df.reset_index(drop=True)


def clean_transitions(transitions: DataFrameLike) -> pd.DataFrame:
    """Clean the CORE historical-transitions table."""
    df = _as_dataframe(transitions)

    df = df.drop_duplicates().reset_index(drop=True)

    if "moisture" in df.columns:
        df["moisture"] = pd.to_numeric(df["moisture"], errors="coerce")
        median_val = df["moisture"].median()
        imputed = df["moisture"].fillna(median_val)
        df["moisture_imputed"] = imputed
        df["moisture_median_imputed"] = imputed
        df["moisture_filled"] = imputed

    return df.reset_index(drop=True)


def load_resources(resources: DataFrameLike) -> pd.DataFrame:
    """Load/clean the CORE resources table."""
    df = _as_dataframe(resources)

    if "speed_m_per_min" in df.columns:
        df["speed_m_per_min"] = pd.to_numeric(df["speed_m_per_min"], errors="coerce")
        df["speed_cells_per_step"] = df["speed_m_per_min"].astype(float) * 10.0 / 100.0

    if "cooldown_min" in df.columns:
        df["cooldown_min"] = pd.to_numeric(df["cooldown_min"], errors="coerce")
        df["cooldown_steps"] = np.ceil(df["cooldown_min"].astype(float) / 10.0).astype(int)

    if "start_cell" in df.columns:
        def _parse(cell):
            text = str(cell).strip()
            if text[:1].upper() == "C":
                text = text[1:]
            idx = int(text)
            return idx // 64, idx % 64

        parsed = df["start_cell"].map(_parse)
        df["start_row"] = parsed.map(lambda rc: rc[0])
        df["start_col"] = parsed.map(lambda rc: rc[1])
        df["row"] = df["start_row"]
        df["col"] = df["start_col"]

    return df.reset_index(drop=True)


def cell_id_to_index(cell_id) -> int:
    text = str(cell_id).strip()
    if text[:1].upper() == "C":
        text = text[1:]
    return int(text)


def cell_id_to_row_col(cell_id):
    idx = cell_id_to_index(cell_id)
    return idx // 64, idx % 64


def to_engine_orientation(arr) -> np.ndarray:
    """Flip rows: dataset (row 0 = south) -> engine (row 0 = north)."""
    return np.flipud(np.asarray(arr)).copy()


def inverse_distance_interpolate(stations_df: pd.DataFrame,
                                 value_col: str,
                                 grid_size: int = 64,
                                 power: float = 2.0) -> np.ndarray:
    """Inverse-distance interpolation of an 8x8 station grid to grid_size x grid_size."""
    xs = stations_df["x_m"].to_numpy(dtype=float)
    ys = stations_df["y_m"].to_numpy(dtype=float)
    vals = pd.to_numeric(stations_df[value_col], errors="coerce").to_numpy(dtype=float)

    cols = np.arange(grid_size)
    rows = np.arange(grid_size)
    col_m = cols * 100.0 + 50.0
    row_m = rows * 100.0 + 50.0
    yy, xx = np.meshgrid(row_m, col_m, indexing="ij")

    out = np.zeros((grid_size, grid_size), dtype=float)
    for r in range(grid_size):
        for c in range(grid_size):
            dx = xs - xx[r, c]
            dy = ys - yy[r, c]
            d2 = dx * dx + dy * dy
            zero = d2 == 0
            if zero.any():
                out[r, c] = vals[zero][0]
                continue
            w = 1.0 / (d2 ** (power / 2.0))
            out[r, c] = float(np.sum(w * vals) / np.sum(w))
    return out.astype(np.float32)
