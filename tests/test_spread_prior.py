"""Tests for src.ml.spread_prior."""
import numpy as np
import pytest

from src.ml.spread_prior import compute_spread_prior, DIRECTION_NAMES


SHAPE = (64, 64)
FLAT = np.zeros(SHAPE)


def _idx(name):
    return DIRECTION_NAMES.index(name)


def test_shape_dtype_range():
    vegetation = np.full(SHAPE, 0.8)
    moisture = np.full(SHAPE, 0.2)
    prior = compute_spread_prior(
        FLAT, vegetation, moisture, np.zeros(SHAPE), np.zeros(SHAPE),
        config_path="config.yaml",
    )
    assert prior.shape == (8, 64, 64)
    assert prior.dtype == np.float32
    assert prior.min() >= 0.0 and prior.max() <= 1.0


def test_wind_pushing_east_gives_highest_east_neighbour_probability():
    vegetation = np.full(SHAPE, 0.8)
    moisture = np.full(SHAPE, 0.2)
    east_wind = np.ones(SHAPE)    # wind_u > 0, wind_v = 0
    prior = compute_spread_prior(
        FLAT, vegetation, moisture, east_wind, np.zeros(SHAPE),
        config_path="config.yaml",
    )
    cell_priors = prior[:, 32, 32]
    assert DIRECTION_NAMES[int(np.argmax(cell_priors))] == 'E'
    assert cell_priors[_idx('E')] > cell_priors[_idx('N')]
    assert cell_priors[_idx('E')] > cell_priors[_idx('W')]
    # Downwind half (E, NE, SE) beats upwind half (W, NW, SW)
    assert cell_priors[_idx('E')] > cell_priors[_idx('NE')] > cell_priors[_idx('W')]


def test_uphill_exceeds_downhill_all_else_equal():
    # Terrain rises towards the east: 10 m higher per column
    elevation = np.tile(np.arange(SHAPE[1], dtype=float) * 10.0, (SHAPE[0], 1))
    vegetation = np.full(SHAPE, 0.8)
    moisture = np.full(SHAPE, 0.2)
    # No wind so only slope breaks the symmetry
    prior = compute_spread_prior(
        elevation, vegetation, moisture, np.zeros(SHAPE), np.zeros(SHAPE),
        config_path="config.yaml",
    )
    cell_priors = prior[:, 32, 32]
    uphill = cell_priors[_idx('E')]
    downhill = cell_priors[_idx('W')]
    flat = cell_priors[_idx('N')]
    assert uphill > flat > downhill
    assert uphill > downhill


def test_flat_ground_no_wind_is_symmetric():
    vegetation = np.full(SHAPE, 0.8)
    moisture = np.full(SHAPE, 0.2)
    prior = compute_spread_prior(
        FLAT, vegetation, moisture, np.zeros(SHAPE), np.zeros(SHAPE),
        config_path="config.yaml",
    )
    cell_priors = prior[:, 32, 32]
    # All 8 directions equal when ground is flat and there is no wind
    np.testing.assert_allclose(cell_priors, np.full(8, cell_priors[0]), rtol=1e-5)
    assert cell_priors.sum() > 0.0


def test_more_moisture_lowers_spread_prior():
    vegetation = np.full(SHAPE, 0.8)
    dry = compute_spread_prior(
        FLAT, vegetation, np.zeros(SHAPE), np.zeros(SHAPE), np.zeros(SHAPE),
        config_path="config.yaml",
    )
    wet = compute_spread_prior(
        FLAT, vegetation, np.ones(SHAPE), np.zeros(SHAPE), np.zeros(SHAPE),
        config_path="config.yaml",
    )
    assert dry.mean() > wet.mean()


def test_more_fuel_raises_spread_prior():
    moisture = np.full(SHAPE, 0.2)
    low_fuel = compute_spread_prior(
        FLAT, np.zeros(SHAPE), moisture, np.zeros(SHAPE), np.zeros(SHAPE),
        config_path="config.yaml",
    )
    high_fuel = compute_spread_prior(
        FLAT, np.ones(SHAPE), moisture, np.zeros(SHAPE), np.zeros(SHAPE),
        config_path="config.yaml",
    )
    assert high_fuel.mean() > low_fuel.mean()


def test_params_override_from_dict():
    vegetation = np.full(SHAPE, 0.5)
    moisture = np.full(SHAPE, 0.5)
    prior = compute_spread_prior(
        FLAT, vegetation, moisture, np.zeros(SHAPE), np.zeros(SHAPE),
        config_path=None, params={'base_rate': 0.0},
    )
    assert np.all(prior == 0.0)
