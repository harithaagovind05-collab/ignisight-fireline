"""Layer loading, validation and spread-threat helper for agents (Role 3).

Grid convention: 64x64, row = y, col = x. Cell = (row, col).
Expected layer files (paths come from config.yaml, agents.layers):
    risk_map    - risk probability in [0, 1]      (models/risk_map.npy)
    elevation   - elevation (any finite unit)     (data/processed/elevation.npy)
    slope       - slope in degrees                (data/processed/slope.npy)
    vegetation  - vegetation density in [0, 1]    (data/processed/vegetation_density.npy)
    moisture    - moisture in [0, 1]              (data/processed/moisture.npy)
"""
from __future__ import annotations

import warnings

import numpy as np

from agents.config import load_config, resolve_path

REQUIRED_LAYERS = ("risk_map", "elevation", "slope", "vegetation", "moisture")


def validate_layers(layers: dict, grid_size: int) -> dict:
    """Check every required layer and return a clean float copy.

    Fails loudly with a clear message if a layer is missing, has the wrong
    shape, has NaN/inf values, or (for risk_map) is outside [0, 1].
    """
    expected = (int(grid_size), int(grid_size))
    missing = [name for name in REQUIRED_LAYERS if name not in layers]
    if missing:
        raise ValueError(f"Missing layers: {missing}. Required: {list(REQUIRED_LAYERS)}")

    clean = {}
    for name in REQUIRED_LAYERS:
        arr = np.asarray(layers[name])
        if arr.shape != expected:
            raise ValueError(f"Layer '{name}' has shape {arr.shape}, expected {expected}")
        if not np.issubdtype(arr.dtype, np.number):
            raise ValueError(f"Layer '{name}' must be numeric, got dtype {arr.dtype}")
        arr = arr.astype(float)
        if not np.isfinite(arr).all():
            bad = int((~np.isfinite(arr)).sum())
            raise ValueError(f"Layer '{name}' has {bad} non-finite values (NaN or inf)")
        if name == "risk_map":
            low, high = float(arr.min()), float(arr.max())
            if low < 0.0 or high > 1.0:
                raise ValueError(
                    f"Layer 'risk_map' values must be in [0, 1], got [{low:.4f}, {high:.4f}]"
                )
        clean[name] = arr
    return clean


def load_layers(config: dict | None = None, config_path=None) -> dict:
    """Load risk_map + cleaned layers from the paths in config and validate them."""
    config = config or load_config(config_path)
    agents_cfg = config["agents"]
    grid_size = int(agents_cfg["grid_size"])
    paths = agents_cfg["layers"]

    layers = {}
    for name in REQUIRED_LAYERS:
        if name not in paths:
            raise KeyError(f"config agents.layers has no path for layer '{name}'")
        path = resolve_path(paths[name])
        if not path.exists():
            raise FileNotFoundError(
                f"Layer '{name}' not found at {path}. "
                f"Run the data/ML pipeline first, or set agents.use_stub: true to use stubs."
            )
        layers[name] = np.load(path, allow_pickle=False)

    return validate_layers(layers, grid_size)


def load_spread_prior(config: dict | None = None, config_path=None) -> np.ndarray:
    """Load the (8, grid, grid) spread prior from config and validate its shape."""
    config = config or load_config(config_path)
    agents_cfg = config["agents"]
    grid_size = int(agents_cfg["grid_size"])
    paths = agents_cfg["layers"]
    if "spread_prior" not in paths:
        raise KeyError("config agents.layers has no path for layer 'spread_prior'")
    path = resolve_path(paths["spread_prior"])
    if not path.exists():
        raise FileNotFoundError(
            f"Layer 'spread_prior' not found at {path}. "
            f"Run the data/ML pipeline first, or set agents.use_stub: true to use stubs."
        )
    arr = np.asarray(np.load(path, allow_pickle=False))
    expected = (8, grid_size, grid_size)
    if arr.shape != expected:
        raise ValueError(f"Layer 'spread_prior' has shape {arr.shape}, expected {expected}")
    if not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"Layer 'spread_prior' must be numeric, got dtype {arr.dtype}")
    arr = arr.astype(float)
    if not np.isfinite(arr).all():
        bad = int((~np.isfinite(arr)).sum())
        raise ValueError(
            f"Layer 'spread_prior' has {bad} non-finite values (NaN or inf)"
        )
    low, high = float(arr.min()), float(arr.max())
    if low < 0.0 or high > 1.0:
        warnings.warn(
            f"Layer 'spread_prior' values outside [0, 1]: min={low:.6g}, max={high:.6g}",
            stacklevel=2,
        )
    return arr


def spread_threat(layers: dict) -> np.ndarray:
    """Heuristic spread threat in [0, 1]: high slope, high fuel, low moisture."""
    slope = layers["slope"]
    slope_norm = slope / max(float(slope.max()), 1e-9)
    threat = (
        0.4 * slope_norm
        + 0.4 * layers["vegetation"]
        + 0.2 * (1.0 - layers["moisture"])
    )
    return np.clip(threat, 0.0, 1.0)
