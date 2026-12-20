"""Tests for src.ml.api (model-free layer path)."""
import numpy as np

from src.ml.api import predict_all


def _layers(shape=(64, 64), wind_u=1.0, wind_v=0.0):
    rng = np.random.default_rng(0)
    return {
        'risk_map': rng.uniform(0.05, 0.4, shape).astype(np.float32),
        'vegetation': rng.uniform(0.2, 1.0, shape),
        'elevation': np.tile(np.arange(shape[1], dtype=float), (shape[0], 1)),
        'wind_u': wind_u,
        'wind_v': wind_v,
        'moisture': np.full(shape, 0.3),
    }


def test_predict_all_layers_returns_three_maps():
    out = predict_all(_layers(), {'wind_u': 5.0, 'wind_v': 0.0})
    assert set(out.keys()) == {'risk_map', 'vulnerability_map', 'spread_prior'}

    assert out['risk_map'].shape == (64, 64)
    assert out['vulnerability_map'].shape == (64, 64)
    assert out['spread_prior'].shape == (8, 64, 64)

    for key in ('risk_map', 'vulnerability_map', 'spread_prior'):
        assert out[key].dtype == np.float32
        assert np.isfinite(out[key]).all()
        assert out[key].min() >= 0.0 and out[key].max() <= 1.0


def test_predict_all_wind_change_moves_spread_direction():
    layers = _layers(wind_u=0.0, wind_v=0.0)
    east = predict_all(layers, {'wind_u': 5.0, 'wind_v': 0.0})['spread_prior']
    north = predict_all(layers, {'wind_u': 0.0, 'wind_v': 5.0})['spread_prior']

    # Axis 0 order: N, NE, E, SE, S, SW, W, NW
    east_dir = 2
    north_dir = 0
    assert np.allclose(east[east_dir].mean(), east.max(axis=0).mean())
    assert np.allclose(north[north_dir].mean(), north.max(axis=0).mean())


def test_predict_all_layer_dict_requires_risk_map():
    layers = _layers()
    del layers['risk_map']
    try:
        predict_all(layers, {})
        assert False, "expected ValueError"
    except ValueError:
        pass
