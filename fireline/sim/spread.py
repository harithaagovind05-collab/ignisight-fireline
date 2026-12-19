"""Fire spread rule (vectorised with numpy, no per-cell Python loops).

For each unburnt cell, each burning neighbour (8-neighbourhood) gives an
ignition probability::

    p = base_prob * fuel_spread_factor[target] * wind_factor * slope_factor
        * (1 - moisture_weight * moisture_effective)
        * (1 + risk_alpha * risk_map)
        * (1 + prior_beta * spread_prior)

with ``moisture_effective = clip(moisture * moisture_scale, 0, 1)``, clipped
to 0..1. Neighbour probabilities combine as ``1 - prod(1 - p_i)``. Bare fuel
(class 0), burnt cells (2) and suppressed/firebreak cells (3) never ignite.

Wind convention: ``wind_dir_deg`` is the direction the wind blows FROM
(meteorological, 0 = north, 90 = east). Fire is pushed TOWARD
``(wind_dir_deg + 180) % 360``. The loop is over the 8 offsets only, never
over cells.
"""

from __future__ import annotations

import math

import numpy as np

from .state import BURNING, UNBURNT
from .weather import weather_at

#: The 8 neighbour offsets (dr, dc).
NEIGHBOUR_OFFSETS = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1),
)


def _shift(arr: np.ndarray, dr: int, dc: int) -> np.ndarray:
    """Return ``out`` where ``out[r, c] = arr[r + dr, c + dc]`` (zero outside)."""
    n0, n1 = arr.shape
    padded = np.pad(arr, 1, mode="constant", constant_values=0)
    return padded[1 + dr : 1 + dr + n0, 1 + dc : 1 + dc + n1]


def _shift_edge(arr: np.ndarray, dr: int, dc: int) -> np.ndarray:
    """Like :func:`_shift` but repeats edge values instead of zero padding."""
    n0, n1 = arr.shape
    padded = np.pad(arr, 1, mode="edge")
    return padded[1 + dr : 1 + dr + n0, 1 + dc : 1 + dc + n1]


def _spread_bearing_deg(dr: int, dc: int) -> float:
    """Bearing (0 = north, 90 = east) from source to target for offset (dr, dc).

    The source cell is at ``(r + dr, c + dc)`` and the target is ``(r, c)``,
    so the spread step is ``(-dr, -dc)`` (north = up = -row, east = +col).
    """
    return math.degrees(math.atan2(-dc, dr)) % 360.0


def wind_factor(state: dict, cfg: dict, wind_speed: float, wind_dir_deg: float,
                dr: int, dc: int) -> float:
    """Wind multiplier for fire moving in offset direction (dr, dc).

    ``wind_dir_deg`` is the direction the wind blows FROM. Fire is pushed
    toward ``(wind_dir_deg + 180) % 360``. For spread bearing ``b`` of the
    offset and downwind bearing ``d``::

        wind_factor = exp(wind_strength * (wind_speed / wind_speed_ref) * cos(b - d))

    Downwind > 1, upwind < 1, crosswind = 1. The wind is uniform across the
    grid at each step, so the result is a scalar per offset.
    """
    spread_cfg = cfg["spread"]
    wind_strength = float(spread_cfg.get("wind_strength", 0.0))
    speed_ref = float(spread_cfg.get("wind_speed_ref", 10.0))
    if speed_ref <= 0.0:
        speed_ref = 10.0

    downwind_deg = (float(wind_dir_deg) + 180.0) % 360.0
    bearing = _spread_bearing_deg(dr, dc)
    cos_theta = math.cos(math.radians(bearing - downwind_deg))
    exponent = wind_strength * (float(wind_speed) / speed_ref) * cos_theta
    return float(math.exp(exponent))


def slope_factor(state: dict, cfg: dict, dr: int, dc: int) -> np.ndarray:
    """Slope multiplier for fire moving in offset direction (dr, dc).

    Per cell::

        tan_slope = (elevation[target] - elevation[source]) / (cell_size_m * dist)
        slope_factor = clip(exp(slope_strength * tan_slope), min, max)

    ``dist`` is 1 for orthogonal offsets and sqrt(2) for diagonal ones.
    Uphill > 1, downhill < 1. Source is at ``(r + dr, c + dc)``, target is
    ``(r, c)``. Elevation is padded with edge values at the border.
    """
    spread_cfg = cfg["spread"]
    slope_strength = float(spread_cfg.get("slope_strength", 0.0))
    min_sf = float(spread_cfg.get("min_slope_factor", 0.25))
    max_sf = float(spread_cfg.get("max_slope_factor", 4.0))
    cell_size = float(cfg.get("cell_size_m", 100.0))
    if cell_size <= 0.0:
        cell_size = 100.0

    elevation = np.asarray(state["elevation"], dtype=np.float64)
    source_elevation = _shift_edge(elevation, dr, dc)
    dist = math.sqrt(2.0) if (dr != 0 and dc != 0) else 1.0
    tan_slope = (elevation - source_elevation) / (cell_size * dist)
    return np.clip(np.exp(slope_strength * tan_slope), min_sf, max_sf)


def _fuel_spread_lookup(cfg: dict) -> np.ndarray:
    """Return array indexed by fuel class -> spread_factor."""
    table = cfg["fuel_table"]
    max_cls = max(int(k) for k in table)
    lookup = np.zeros(max_cls + 1, dtype=np.float64)
    for cls, row in table.items():
        lookup[int(cls)] = float(row.get("spread_factor", 0.0))
    return lookup


def step_fire(state: dict, cfg: dict, rng: np.random.Generator, t: int) -> np.ndarray:
    """Run one spread step and return the new fire_state array.

    Does not modify ``state``. Uses vectors from ``state`` and the weather in
    ``state["weather"]`` when present (else :func:`weather_at`). Draws from
    ``rng`` so results are deterministic.
    """
    fire_state = state["fire_state"]
    n = fire_state.shape[0]
    burning = fire_state == BURNING
    vegetation = np.asarray(state["vegetation"])

    spread_cfg = cfg["spread"]
    base_prob = float(spread_cfg.get("base_prob", 0.1))
    moisture_weight = float(spread_cfg.get("moisture_weight", 0.0))
    risk_alpha = float(spread_cfg.get("risk_alpha", spread_cfg.get("risk_weight_alpha", 0.0)))
    prior_beta = float(spread_cfg.get("prior_beta", 0.0))

    fuel_lookup = _fuel_spread_lookup(cfg)
    fuel_sf = fuel_lookup[np.clip(vegetation, 0, len(fuel_lookup) - 1)]

    moisture = np.asarray(state["moisture"], dtype=np.float64)
    risk = np.asarray(state["risk_map"], dtype=np.float64)
    prior = np.asarray(state.get("spread_prior", np.zeros_like(risk)), dtype=np.float64)

    weather = state.get("weather")
    if isinstance(weather, dict) and "wind_speed" in weather:
        wind_speed = float(weather["wind_speed"])
        wind_dir = float(weather["wind_dir_deg"])
        moisture_scale = float(weather.get("moisture_scale", 1.0))
    else:
        wind_speed, wind_dir, moisture_scale = weather_at(t, cfg)

    moisture_effective = np.clip(moisture * moisture_scale, 0.0, 1.0)
    cell_factor = (
        fuel_sf
        * np.clip(1.0 - moisture_weight * moisture_effective, 0.0, 1.0)
        * (1.0 + risk_alpha * risk)
        * (1.0 + prior_beta * prior)
    )

    survival = np.ones((n, n), dtype=np.float64)
    for dr, dc in NEIGHBOUR_OFFSETS:
        nb_burning = _shift(burning, dr, dc)
        if not nb_burning.any():
            continue
        wf = wind_factor(state, cfg, wind_speed, wind_dir, dr, dc)
        sf = slope_factor(state, cfg, dr, dc)
        p = base_prob * cell_factor * wf * sf
        np.clip(p, 0.0, 1.0, out=p)
        survival *= np.where(nb_burning, 1.0 - p, 1.0)

    ignite_prob = 1.0 - survival
    eligible = (fire_state == UNBURNT) & (vegetation != 0)
    roll = rng.random((n, n))
    ignited = eligible & (roll < ignite_prob)

    new_fire = fire_state.copy()
    new_fire[ignited] = BURNING
    return new_fire
