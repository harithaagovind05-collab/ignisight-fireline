"""Simulation state: constants, synthetic terrain and .npy layer loading.

State is a plain dict of numpy arrays with shape (N, N) where N = grid_size:
    elevation         float32   metres above sea level
    slope             float32   slope in degrees
    aspect            float32   downslope direction in degrees (0..360)
    vegetation        int       fuel class id (see fuel_table in config.yaml)
    moisture          float32   0..1 (1 = very wet)
    risk_map          float32   0..1 (ML risk output)
    vulnerability_map float32   0..1 (ML exposure output)
    spread_prior      float32   0..1 (prior spread likelihood)
    fire_state        int8      0=unburnt, 1=burning, 2=burnt, 3=suppressed/firebreak
    burn_timer        int32     remaining steps a burning cell keeps burning

Plus non-array keys:
    units    list of dicts {id, pos, speed, capacity, cooldown,
             cooldown_remaining, distance_travelled, resources_used}
    weather  dict {t, wind_speed, wind_dir_deg, moisture_scale}
"""

from __future__ import annotations

import copy

import numpy as np

from .weather import weather_at

UNBURNT = 0
BURNING = 1
BURNT = 2
SUPPRESSED = 3
BURNED = BURNT  # convenient alias

#: Layers that can be loaded from .npy files via cfg["layers"].
LAYER_KEYS = (
    "elevation",
    "slope",
    "aspect",
    "vegetation",
    "moisture",
    "risk_map",
    "vulnerability_map",
    "spread_prior",
)


def _smooth_field(n: int, rng: np.random.Generator, passes: int = 4) -> np.ndarray:
    """Return a smooth float32 field in 0..1 built by averaging random noise."""
    field = rng.random((n, n)).astype(np.float64)
    for _ in range(passes):
        field = (
            field
            + np.roll(field, 1, 0)
            + np.roll(field, -1, 0)
            + np.roll(field, 1, 1)
            + np.roll(field, -1, 1)
        ) / 5.0
    lo, hi = float(field.min()), float(field.max())
    if hi > lo:
        field = (field - lo) / (hi - lo)
    return field.astype(np.float32)


def _synthetic_terrain(n: int, cfg: dict, rng: np.random.Generator) -> dict:
    """Build a simple synthetic landscape: one hill, four fuel patches."""
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
    cx, cy = n * 0.35, n * 0.55
    sigma = n / 4.0
    hill = 2000.0 + 600.0 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma**2))
    elevation = (hill + rng.normal(0.0, 3.0, size=(n, n))).astype(np.float32)

    d_row, d_col = np.gradient(elevation.astype(np.float64))
    slope = np.degrees(np.arctan(np.hypot(d_row, d_col))).astype(np.float32)
    # Aspect: direction the slope faces, 0 = north (-row), clockwise.
    aspect = (np.degrees(np.arctan2(-d_col, -d_row)) % 360.0).astype(np.float32)

    vegetation = np.zeros((n, n), dtype=np.int8)
    for fuel_class in (1, 2, 3, 4):
        c_x = int(rng.integers(8, n - 8))
        c_y = int(rng.integers(8, n - 8))
        radius = int(rng.integers(6, 13))
        mask = (xx - c_x) ** 2 + (yy - c_y) ** 2 <= radius**2
        vegetation[mask] = fuel_class

    # Make sure ignition cells sit on burnable ground (grass patch, radius 10).
    for row, col in cfg.get("ignition", []) or []:
        r, c = int(row), int(col)
        if 0 <= r < n and 0 <= c < n:
            mask = (xx - c) ** 2 + (yy - r) ** 2 <= 10**2
            vegetation[mask] = 1

    return {
        "elevation": elevation,
        "slope": slope,
        "aspect": aspect,
        "vegetation": vegetation,
    }


def make_units(cfg: dict) -> list[dict]:
    """Build fresh unit state list from ``cfg["units"]``."""
    units = []
    for i, spec in enumerate(cfg.get("units", []) or []):
        start = spec.get("start", [0, 0])
        units.append(
            {
                "id": spec.get("id", f"u{i + 1}"),
                "pos": (int(start[0]), int(start[1])),
                "speed": float(spec.get("speed_cells_per_step", 2.0)),
                "capacity": int(spec.get("capacity_cells", 5)),
                "cooldown": int(spec.get("cooldown_steps", 0)),
                "cooldown_remaining": 0,
                "distance_travelled": 0.0,
                "resources_used": 0,
            }
        )
    return units


def make_state(cfg: dict, seed: int | None = None) -> dict:
    """Create a state dict.

    Without ``cfg["layers"]`` this builds synthetic test terrain: a hill,
    four vegetation patches, uniform moisture (0.35), smooth random
    risk_map, vulnerability_map and spread_prior. If ``cfg["layers"]`` maps
    a layer name to a ``.npy`` path, that layer is loaded from disk instead
    (shape must be N x N).

    Also adds ``units`` (from ``cfg["units"]``) and initial ``weather``.

    Args:
        cfg: Config dict from :func:`sim.config.load_config`.
        seed: RNG seed. Defaults to ``cfg["rng_default_seed"]``.

    Returns:
        Fresh state dict.
    """
    n = int(cfg["grid_size"])
    if seed is None:
        seed = int(cfg.get("rng_default_seed", 0))
    rng = np.random.default_rng(seed)

    terrain = _synthetic_terrain(n, cfg, rng)
    dry_state = {  # keep rng draw order stable for existing seeds
        "risk_map": _smooth_field(n, rng),
        "spread_prior": _smooth_field(n, rng),
        "vulnerability_map": _smooth_field(n, rng),
    }
    ws, wd, ms = weather_at(0, cfg)
    veg = terrain["vegetation"].astype(np.int32)
    fuel_density_lookup = np.array([0.0, 0.55, 0.85, 0.65, 0.45], dtype=np.float32)
    state = {
        "elevation": terrain["elevation"],
        "slope": terrain["slope"],
        "aspect": terrain["aspect"],
        "vegetation": veg,
        "fuel_density": fuel_density_lookup[np.clip(veg, 0, 4)],
        "moisture": np.full((n, n), float(cfg.get("moisture_base", 0.35)), dtype=np.float32),
        "risk_map": dry_state["risk_map"],
        "vulnerability_map": dry_state["vulnerability_map"],
        "spread_prior": dry_state["spread_prior"],
        "fire_state": np.zeros((n, n), dtype=np.int8),
        "burn_timer": np.zeros((n, n), dtype=np.int32),
        "units": make_units(cfg),
        "weather": {
            "t": 0,
            "wind_speed": float(ws),
            "wind_dir_deg": float(wd),
            "moisture_scale": float(ms),
        },
    }

    layers = cfg.get("layers") or {}
    for key in LAYER_KEYS:
        path = layers.get(key)
        if not path:
            continue
        arr = np.load(path)
        if arr.shape != (n, n):
            raise ValueError(f"Layer {key!r} at {path} has shape {arr.shape}, expected {(n, n)}.")
        state[key] = arr.astype(state[key].dtype)
        if key in ("risk_map", "moisture", "vulnerability_map", "spread_prior"):
            state[key] = np.clip(state[key], 0.0, 1.0).astype(np.float32)

    # Real data from the summit-expedition repo (when enabled in config).
    from .realdata import load_repo_layers

    real = load_repo_layers(cfg)
    if real is not None:
        for key, arr in real.items():
            arr = np.asarray(arr)
            if key in state:
                state[key] = arr.astype(state[key].dtype)
            else:
                state[key] = arr

    # Platform scenario layers and absolute moisture (weather.source='scenario_npz').
    from .realdata import load_scenario_layers

    sc_layers = load_scenario_layers(cfg)
    if sc_layers:
        for key, arr in sc_layers.items():
            if key in state:
                state[key] = arr.astype(state[key].dtype)
            else:
                state[key] = arr
        state["moisture"] = np.ones((n, n), dtype=np.float32)

    # Scenario moisture override replaces the moisture field.
    override = cfg.get("_moisture_override")
    if override is not None:
        state["moisture"] = np.full((n, n), float(override), dtype=np.float32)

    return state


def make_controlled_state(
    cfg: dict,
    elevation: np.ndarray | float = 2000.0,
    fuel: int = 1,
    moisture: float = 0.35,
    risk_map: np.ndarray | float = 0.0,
    spread_prior: np.ndarray | float = 0.0,
    units: list[dict] | None = None,
) -> dict:
    """Build a state with uniform fuel, moisture and risk (for physics tests).

    Args:
        cfg: Config dict (uses ``grid_size``).
        elevation: 2D array or scalar elevation in metres. Default is flat.
        fuel: Fuel class id used everywhere (default 1 = grass).
        moisture: Uniform moisture in 0..1.
        risk_map: 2D array or scalar risk in 0..1. Default is 0 everywhere.
        spread_prior: 2D array or scalar prior in 0..1. Default is 0 everywhere.
        units: Optional unit state list. Default is fresh units from cfg.

    Returns:
        Fresh state dict with flat slope/aspect and no fire.
    """
    n = int(cfg["grid_size"])
    elev = np.broadcast_to(
        np.asarray(elevation, dtype=np.float32), (n, n)
    ).astype(np.float32, copy=True)
    risk = np.broadcast_to(
        np.asarray(risk_map, dtype=np.float32), (n, n)
    ).astype(np.float32, copy=True)
    prior = np.broadcast_to(
        np.asarray(spread_prior, dtype=np.float32), (n, n)
    ).astype(np.float32, copy=True)
    ws, wd, ms = weather_at(0, cfg)
    return {
        "elevation": elev,
        "slope": np.zeros((n, n), dtype=np.float32),
        "aspect": np.zeros((n, n), dtype=np.float32),
        "vegetation": np.full((n, n), int(fuel), dtype=np.int32),
        "fuel_density": np.full((n, n), 0.55, dtype=np.float32),
        "moisture": np.full((n, n), float(moisture), dtype=np.float32),
        "risk_map": risk,
        "vulnerability_map": np.zeros((n, n), dtype=np.float32),
        "spread_prior": prior,
        "fire_state": np.zeros((n, n), dtype=np.int8),
        "burn_timer": np.zeros((n, n), dtype=np.int32),
        "units": make_units(cfg) if units is None else copy.deepcopy(units),
        "weather": {
            "t": 0,
            "wind_speed": float(ws),
            "wind_dir_deg": float(wd),
            "moisture_scale": float(ms),
        },
    }


def copy_state(state: dict) -> dict:
    """Return a deep copy of a state dict (arrays and nested data copied)."""
    out = {}
    for k, v in state.items():
        if isinstance(v, np.ndarray):
            out[k] = v.copy()
        else:
            out[k] = copy.deepcopy(v)
    return out
