"""Build 64x64 CORE-data layers.

Reads ``data/raw/core_reference/{terrain,weather}.csv``, cleans them with
``src.core.load_core``, and writes float32 layers to ``data/processed/core/``.

Spatial layers are saved in DATASET orientation (row 0 = south edge,
+row = north, +col = east). Use :func:`src.core.load_core.to_engine_orientation`
(np.flipud) once to get engine orientation (row 0 = north).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from src.core.load_core import (
    clean_terrain,
    clean_weather,
    cell_id_to_index,
    inverse_distance_interpolate,
    to_engine_orientation,
)
from src.ml.gridding import compute_slope_grid

GRID_SIZE = 64
CELL_SIZE_M = 100.0


def _terrain_grid(terrain: pd.DataFrame, column: str) -> np.ndarray:
    idx = terrain["cell_id"].map(cell_id_to_index).to_numpy(dtype=int)
    rows = idx // GRID_SIZE
    cols = idx % GRID_SIZE
    out = np.empty((GRID_SIZE, GRID_SIZE), dtype=np.float64)
    out[rows, cols] = terrain[column].to_numpy(dtype=float)
    return out.astype(np.float32)


def build_core_layers(config_path=None, source_dir=None, output_dir=None) -> Dict[str, Any]:
    """Build and save the CORE 64x64 layers. Returns a metadata dict."""
    if source_dir is None:
        if config_path is not None and Path(config_path).is_dir():
            source_dir = config_path
        else:
            source_dir = "data/raw/core_reference"
    if output_dir is None:
        output_dir = "data/processed/core"

    source = Path(source_dir)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    terrain_raw = pd.read_csv(source / "terrain.csv")
    weather_raw = pd.read_csv(source / "weather.csv")

    terrain = clean_terrain(terrain_raw)
    weather = clean_weather(weather_raw)

    # Land-cover codes.
    classes = sorted(terrain["land_cover"].astype(str).unique().tolist())
    code_map = {name: i for i, name in enumerate(classes)}
    terrain = terrain.copy()
    terrain["land_cover_code"] = terrain["land_cover"].astype(str).map(code_map).astype(int)

    elevation = _terrain_grid(terrain, "elevation")
    slope = compute_slope_grid(elevation, cell_size_m=CELL_SIZE_M)
    fuel_density = _terrain_grid(terrain, "fuel_density")
    fuel_moisture = _terrain_grid(terrain, "fuel_moisture")
    burnable = _terrain_grid(terrain, "burnable").astype(np.float32)
    land_cover_code = _terrain_grid(terrain, "land_cover_code")

    # Hourly wind field via inverse-distance interpolation of 8x8 stations.
    weather = weather.copy()
    # Meteorological FROM direction -> u/v components per station.
    from src.ml.gridding import wind_from_meteorological

    # Precompute station u/v for each hour.
    hours = sorted(weather["hour"].unique().tolist())
    wind_u_hours = np.zeros((len(hours), GRID_SIZE, GRID_SIZE), dtype=np.float32)
    wind_v_hours = np.zeros((len(hours), GRID_SIZE, GRID_SIZE), dtype=np.float32)

    for i, hour in enumerate(hours):
        sub = weather[weather["hour"] == hour].copy()
        u, v = wind_from_meteorological(sub["wind_speed"].to_numpy(dtype=float),
                                        sub["wind_from_deg"].to_numpy(dtype=float))
        sub = sub.copy()
        sub["wind_u"] = u
        sub["wind_v"] = v
        wind_u_hours[i] = inverse_distance_interpolate(sub, "wind_u", GRID_SIZE)
        wind_v_hours[i] = inverse_distance_interpolate(sub, "wind_v", GRID_SIZE)

    wind_speed_hours = np.hypot(wind_u_hours, wind_v_hours).astype(np.float32)
    wind_dir_hours = (np.degrees(np.arctan2(-wind_u_hours, -wind_v_hours)) % 360.0).astype(np.float32)

    # Static mean wind layers (time mean over hours).
    wind_u_mean = wind_u_hours.mean(axis=0).astype(np.float32)
    wind_v_mean = wind_v_hours.mean(axis=0).astype(np.float32)

    # Save layers.
    layers = {
        "elevation": elevation,
        "slope": slope,
        "fuel_density": fuel_density,
        "fuel_moisture": fuel_moisture,
        "burnable": burnable,
        "land_cover_code": land_cover_code,
        "wind_u": wind_u_mean,
        "wind_v": wind_v_mean,
    }
    paths = {}
    for name, layer in layers.items():
        path = output / f"{name}.npy"
        np.save(path, np.asarray(layer, dtype=np.float32))
        paths[name] = str(path)

    np.savez(
        output / "wind_hourly.npz",
        hours=np.asarray(hours, dtype=int),
        wind_u=wind_u_hours,
        wind_v=wind_v_hours,
        wind_speed=wind_speed_hours,
        wind_direction=wind_dir_hours,
    )
    paths["wind_hourly"] = str(output / "wind_hourly.npz")

    meta = {
        "source_folder": str(source),
        "output_folder": str(output),
        "grid_size": GRID_SIZE,
        "cell_size_m": CELL_SIZE_M,
        "orientation": (
            "DATASET orientation: row 0 = south edge, +row = north, +col = east. "
            "Engine orientation (row 0 = north) is obtained by applying "
            "to_engine_orientation (np.flipud) to each array."
        ),
        "dataset_orientation": "row 0 = south edge",
        "engine_orientation": "row 0 = north",
        "conversion_to_engine": "np.flipud (to_engine_orientation)",
        "land_cover_codes": code_map,
        "hours": [int(h) for h in hours],
        "layer_files": paths,
    }
    meta_path = output / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    paths["meta"] = str(meta_path)

    return {"paths": paths, "meta": meta}


# Re-export for convenience.
__all__ = ["build_core_layers", "to_engine_orientation"]
