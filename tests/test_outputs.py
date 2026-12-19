"""Tests for prediction outputs and the base-rate check."""
import numpy as np
import pandas as pd
import pytest

from src.ml.predict import save_risk_map, check_base_rate, get_training_fire_rate


def test_save_risk_map_is_float32(tmp_path):
    risk = np.linspace(0, 1, 64 * 64, dtype=np.float64).reshape(64, 64)
    out = tmp_path / 'risk_map.npy'
    save_risk_map(risk, str(out))

    loaded = np.load(out)
    assert loaded.dtype == np.float32
    assert loaded.shape == (64, 64)
    assert loaded.min() >= 0.0
    assert loaded.max() <= 1.0
    np.testing.assert_allclose(loaded, risk.astype(np.float32))


def test_get_training_fire_rate_uses_dataframe():
    df = pd.DataFrame({'fire': [0, 0, 0, 1]})
    assert get_training_fire_rate(df=df) == 0.25


def test_base_rate_check_passes_within_factor_two():
    risk = np.full((8, 8), 0.15, dtype=np.float32)
    res = check_base_rate(risk, 0.10, max_factor=2.0, verbose=False)
    assert res is not None
    assert res['ratio'] == pytest.approx(1.5, rel=1e-5)
    assert res['warning'] is False


def test_base_rate_check_warns_when_ratio_too_high_or_too_low():
    high = np.full((8, 8), 0.35, dtype=np.float32)
    res_high = check_base_rate(high, 0.10, max_factor=2.0, verbose=False)
    assert res_high['ratio'] == pytest.approx(3.5, rel=1e-5)
    assert res_high['warning'] is True

    low = np.full((8, 8), 0.02, dtype=np.float32)
    res_low = check_base_rate(low, 0.10, max_factor=2.0, verbose=False)
    assert res_low['ratio'] == pytest.approx(0.2, rel=1e-5)
    assert res_low['warning'] is True


def test_base_rate_check_skips_without_fire_rate():
    risk = np.zeros((8, 8), dtype=np.float32)
    assert check_base_rate(risk, None, verbose=False) is None
