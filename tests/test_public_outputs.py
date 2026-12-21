"""Tests for src.ml.public_outputs."""
import numpy as np

from src.ml.spread_prior import DIRECTIONS, DIRECTION_NAMES
from src.ml.public_outputs import (
    HEURISTIC_LABEL,
    build_public_outputs,
    compute_heuristic_risk,
    compute_spread_prior,
)

SHAPE = (64, 64)
FLAT = np.zeros(SHAPE)


def _idx(name):
    return DIRECTION_NAMES.index(name)


def _shift(arr, drow, dcol):
    padded = np.pad(arr, 1, mode='edge')
    h, w = arr.shape
    return padded[1 + drow:1 + drow + h, 1 + dcol:1 + dcol + w]


def _layers(elevation, vegetation):
    return {'elevation': np.asarray(elevation, dtype=np.float64),
            'vegetation': np.asarray(vegetation, dtype=np.float64)}


def test_wind_east_highest_east_neighbour_probability():
    vegetation = np.full(SHAPE, 0.8)
    layers = _layers(FLAT, vegetation)
    prior = compute_spread_prior(layers, 0.2, 5.0, 0.0)
    cell_priors = prior[:, 32, 32]
    assert DIRECTION_NAMES[int(np.argmax(cell_priors))] == 'E'
    assert cell_priors[_idx('E')] > cell_priors[_idx('W')]
    assert cell_priors[_idx('E')] > cell_priors[_idx('N')]
    assert cell_priors[_idx('E')] > cell_priors[_idx('S')]


def test_uphill_beats_downhill():
    # Terrain rises to the east: 10 m higher per column
    elevation = np.tile(np.arange(SHAPE[1], dtype=float) * 10.0, (SHAPE[0], 1))
    vegetation = np.full(SHAPE, 0.8)
    layers = _layers(elevation, vegetation)
    prior = compute_spread_prior(layers, 0.2, 0.0, 0.0)
    cell_priors = prior[:, 32, 32]
    uphill = cell_priors[_idx('E')]
    downhill = cell_priors[_idx('W')]
    assert uphill > cell_priors[_idx('N')] > downhill


def test_non_burnable_cells_get_zero_risk_and_zero_incoming_spread():
    vegetation = np.full(SHAPE, 0.8)
    vegetation[20:25, 20:25] = 0.0
    moisture = np.full(SHAPE, 0.3)
    slope = np.full(SHAPE, 10.0)

    risk = compute_heuristic_risk(vegetation, moisture, slope)
    assert np.all(risk[vegetation == 0.0] == 0.0)

    layers = _layers(FLAT, vegetation)
    prior = compute_spread_prior(layers, 0.3, 2.0, 1.0)
    burnable = vegetation > 0.0
    # No direction may point into a non-burnable destination cell
    for k, (_, dx, dy) in enumerate(DIRECTIONS):
        target_burnable = _shift(burnable, int(dy), int(dx))
        assert np.all(prior[k][~target_burnable] == 0.0)

    # Adjacent cells pointing into the block get zero; the opposite way stays positive
    assert prior[_idx('N'), 19, 22] == 0.0
    assert prior[_idx('E'), 22, 19] == 0.0
    assert prior[_idx('S'), 25, 22] == 0.0
    assert prior[_idx('W'), 22, 25] == 0.0
    assert prior[_idx('S'), 19, 22] > 0.0
    assert prior[_idx('W'), 22, 19] > 0.0


def test_build_public_outputs_shapes_and_dtype():
    out = build_public_outputs('windy_dry', 0)
    assert out['risk_map'].shape == (64, 64)
    assert out['vulnerability_map'].shape == (64, 64)
    assert out['spread_prior'].shape == (8, 64, 64)
    for key in ('risk_map', 'vulnerability_map', 'spread_prior'):
        assert out[key].dtype == np.float32
        assert float(out[key].min()) >= 0.0
        assert float(out[key].max()) <= 1.0
    assert out['risk_source'] == 'heuristic'
    assert out['risk_label'] == HEURISTIC_LABEL
    assert out['spread_prior_ms'] < 500.0  # milliseconds, not seconds


def test_risk_map_is_not_constant():
    out = build_public_outputs('windy_dry', 0)
    risk = out['risk_map']
    assert float(risk.std()) > 0.0
    assert np.unique(risk).size > 1
    assert float(risk.max()) > float(risk.min())


def test_non_burnable_zero_in_saved_outputs():
    out = build_public_outputs('windy_dry', 0)
    veg = np.load('data/processed/public/vegetation.npy')
    assert np.all(out['risk_map'][veg == 0] == 0.0)
    assert np.all(out['vulnerability_map'][veg == 0] == 0.0)
