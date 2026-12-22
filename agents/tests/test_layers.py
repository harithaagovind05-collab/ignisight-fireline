import numpy as np
import pytest

from agents import stubs
from agents.layers import REQUIRED_LAYERS, load_layers, load_spread_prior


def _write_layers(tmp_path, config, **overrides):
    layers = stubs.make_stub_layers(config, seed=0)
    paths = {}
    for name in REQUIRED_LAYERS:
        path = tmp_path / f"{name}.npy"
        np.save(path, overrides.get(name, layers[name]))
        paths[name] = str(path)
    config["agents"]["layers"] = paths
    return config


def test_stub_layers_are_valid(config):
    layers = stubs.make_stub_layers(config, seed=0)
    for name in REQUIRED_LAYERS:
        assert layers[name].shape == (64, 64)
        assert np.isfinite(layers[name]).all()
    assert 0.0 <= layers["risk_map"].min() <= layers["risk_map"].max() <= 1.0


def test_load_layers_ok(tmp_path, config):
    config = _write_layers(tmp_path, config)
    loaded = load_layers(config=config)
    assert loaded["risk_map"].shape == (64, 64)
    assert loaded["slope"].dtype == float


def test_load_real_layers_with_use_stub_false(config):
    config["agents"]["use_stub"] = False
    loaded = load_layers(config=config)
    assert set(loaded) == set(REQUIRED_LAYERS)
    for name in REQUIRED_LAYERS:
        assert loaded[name].shape == (64, 64)
    prior = load_spread_prior(config=config)
    assert prior.shape == (8, 64, 64)
    assert np.isfinite(prior).all()


def test_load_spread_prior_wrong_shape(tmp_path, config):
    path = tmp_path / "spread_prior.npy"
    np.save(path, np.zeros((64, 64)))
    config["agents"]["layers"]["spread_prior"] = str(path)
    with pytest.raises(ValueError, match="shape"):
        load_spread_prior(config=config)


def test_load_spread_prior_warns_out_of_range(tmp_path, config):
    arr = np.zeros((8, 64, 64))
    arr[0, 0, 0] = -0.1
    arr[0, 0, 1] = 1.2
    path = tmp_path / "spread_prior.npy"
    np.save(path, arr)
    config["agents"]["layers"]["spread_prior"] = str(path)
    with pytest.warns(UserWarning, match=r"min=-0.1, max=1.2"):
        load_spread_prior(config=config)


def test_load_layers_missing_file(tmp_path, config):
    config["agents"]["layers"] = {
        name: str(tmp_path / f"{name}.npy") for name in REQUIRED_LAYERS
    }
    with pytest.raises(FileNotFoundError, match="not found"):
        load_layers(config=config)


def test_load_layers_wrong_shape(tmp_path, config):
    config = _write_layers(tmp_path, config, risk_map=np.zeros((32, 64)))
    with pytest.raises(ValueError, match="shape"):
        load_layers(config=config)


def test_load_layers_non_finite(tmp_path, config):
    bad = stubs.make_stub_layers(config, 0)["elevation"].copy()
    bad[0, 0] = np.nan
    config = _write_layers(tmp_path, config, elevation=bad)
    with pytest.raises(ValueError, match="non-finite"):
        load_layers(config=config)


@pytest.mark.parametrize("value", [-0.01, 1.01])
def test_load_layers_risk_out_of_range(tmp_path, config, value):
    bad = stubs.make_stub_layers(config, 0)["risk_map"].copy()
    bad[0, 0] = value
    config = _write_layers(tmp_path, config, risk_map=bad)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        load_layers(config=config)
