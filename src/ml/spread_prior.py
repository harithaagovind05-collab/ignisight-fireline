"""Spread prior for one 10-minute step.

compute_spread_prior returns the probability that fire spreads from each cell
to each of its 8 neighbours in one 10-minute step:

    prior = base_rate
            x fuel_factor
            x moisture_factor
            x wind_alignment_factor
            x slope_factor

clipped to [0, 1].

NOTE: all coefficients in config.yaml under `spread_prior` are placeholders.
They must be calibrated on the real historical fires when the core datasets
arrive. The formula is vectorised with NumPy (no loops over cells).

Array layout: shape (8, H, W). Axis 0 order is
    [N, NE, E, SE, S, SW, W, NW]
Rows are y (north is +row) and columns are x (east is +col), matching the
prediction grid. wind_u is eastward and wind_v is northward.

The `slope` argument is the terrain elevation surface in metres. The elevation
difference to each neighbour gives the local slope direction and steepness
(uphill faster, downhill slower).
"""
import yaml
import numpy as np
from pathlib import Path

# Compass order: name, unit east (dx), unit north (dy)
DIRECTIONS = [
    ('N', 0.0, 1.0),
    ('NE', 1.0, 1.0),
    ('E', 1.0, 0.0),
    ('SE', 1.0, -1.0),
    ('S', 0.0, -1.0),
    ('SW', -1.0, -1.0),
    ('W', -1.0, 0.0),
    ('NW', -1.0, 1.0),
]

DIRECTION_NAMES = [d[0] for d in DIRECTIONS]

DEFAULT_PARAMS = {
    'base_rate': 0.15,
    'fuel_min': 0.1,
    'moisture_decay': 2.0,
    'wind_weight': 1.0,
    'slope_weight': 0.01,
    'min_slope_factor': 0.25,
    'max_slope_factor': 2.0,
    'time_step_minutes': 10,
}


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def get_spread_params(config_path: str = "config.yaml", params: dict = None) -> dict:
    """Merge config spread_prior coefficients with defaults and optional overrides."""
    merged = dict(DEFAULT_PARAMS)
    if params is None and config_path and Path(config_path).exists():
        config = load_config(config_path)
        merged.update(config.get('spread_prior', {}))
    if params:
        merged.update(params)
    return merged


def _shift_neighbour(arr: np.ndarray, drow: int, dcol: int) -> np.ndarray:
    """Neighbour value at offset (drow, dcol) for every cell, using edge padding."""
    padded = np.pad(arr, 1, mode='edge')
    h, w = arr.shape
    return padded[1 + drow:1 + drow + h, 1 + dcol:1 + dcol + w]


def compute_spread_prior(slope: np.ndarray,
                         vegetation: np.ndarray,
                         moisture: np.ndarray,
                         wind_u: np.ndarray,
                         wind_v: np.ndarray,
                         config_path: str = "config.yaml",
                         params: dict = None) -> np.ndarray:
    """
    Compute the 8-neighbour spread prior for one 10-minute step.

    Args:
        slope: 2D terrain elevation surface in metres, shape (H, W)
        vegetation: 2D vegetation density in [0, 1], shape (H, W)
        moisture: 2D moisture in [0, 1] (0 = dry, 1 = wet), shape (H, W)
        wind_u: 2D eastward wind component (or scalar)
        wind_v: 2D northward wind component (or scalar)
        config_path: Config file with the `spread_prior` coefficients
        params: Optional dict overriding individual coefficients

    Returns:
        float32 array of shape (8, H, W) in [0, 1]
    """
    p = get_spread_params(config_path, params)

    elevation = np.asarray(slope, dtype=np.float64)
    vegetation = np.asarray(vegetation, dtype=np.float64)
    moisture = np.asarray(moisture, dtype=np.float64)
    u = np.broadcast_to(np.asarray(wind_u, dtype=np.float64), elevation.shape)
    v = np.broadcast_to(np.asarray(wind_v, dtype=np.float64), elevation.shape)

    fuel_factor = p['fuel_min'] + (1.0 - p['fuel_min']) * np.clip(vegetation, 0.0, 1.0)
    moisture_factor = np.exp(-p['moisture_decay'] * np.clip(moisture, 0.0, 1.0))
    base = p['base_rate'] * fuel_factor * moisture_factor
    wind_speed = np.hypot(u, v)

    out = np.zeros((len(DIRECTIONS),) + elevation.shape, dtype=np.float32)

    for k, (_, dx, dy) in enumerate(DIRECTIONS):
        norm = np.hypot(dx, dy)
        ux, uy = dx / norm, dy / norm
        drow, dcol = int(dy), int(dx)  # rows are y (north +), cols are x (east +)

        # Wind alignment: +1 when the neighbour is straight downwind, -1 upwind
        alignment = (u * ux + v * uy) / (wind_speed + 1e-9)
        alignment = np.clip(alignment, -1.0, 1.0)
        wind_factor = np.clip(1.0 + p['wind_weight'] * alignment, 0.0, None)

        # Slope: uphill (higher neighbour) faster, downhill slower
        elev_neighbour = _shift_neighbour(elevation, drow, dcol)
        dz = elev_neighbour - elevation
        slope_factor = np.exp(p['slope_weight'] * dz)
        slope_factor = np.clip(slope_factor, p['min_slope_factor'], p['max_slope_factor'])

        prior = base * wind_factor * slope_factor
        out[k] = np.clip(prior, 0.0, 1.0)

    return out


def run_spread_prior(config_path: str = "config.yaml") -> np.ndarray:
    """
    Compute and save the spread prior for the current prediction grid.

    Returns:
        float32 array of shape (8, 64, 64)
    """
    from src.ml.vulnerability import get_grid_layers

    config = load_config(config_path)
    sp_config = config.get('spread_prior', {})
    output_path = sp_config.get('output_path', 'models/spread_prior.npy')

    layers = get_grid_layers(config_path)
    moisture = 1.0 - np.clip(layers['dryness_index'], 0.0, 1.0)

    prior = compute_spread_prior(
        layers['elevation'],
        layers['vegetation'],
        moisture,
        layers['wind_u'],
        layers['wind_v'],
        config_path=config_path,
    )

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, prior.astype(np.float32))
    print(f"Spread prior saved to {output_path}")
    print(f"Shape: {prior.shape}, dtype: {prior.dtype}, "
          f"min: {prior.min():.4f}, max: {prior.max():.4f}, mean: {prior.mean():.4f}")
    return prior
