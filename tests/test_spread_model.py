import numpy as np
import pytest

from src.core.spread_model import (
    predict_spread_prob,
    FEATURE_NAMES,
    prepare_training_data,
    cross_validate,
    choose_model,
)


def test_output_range_and_shape():
    n = 5
    fd = np.full(n, 0.5)
    moist = np.full(n, 0.3)
    slope = np.zeros(n)
    wind = np.zeros(n)
    dist = np.full(n, 100.0)
    p = predict_spread_prob(fd, moist, slope, wind, dist)
    assert isinstance(p, np.ndarray)
    assert p.shape == (n,)
    assert np.all(p >= 0.0) and np.all(p <= 1.0)


def test_scalar_input():
    p = predict_spread_prob(0.5, 0.3, 0.0, 0.0, 100.0)
    assert isinstance(p, (float, np.floating))
    assert 0.0 <= float(p) <= 1.0


def test_more_wind_higher():
    base = predict_spread_prob(np.array([0.5]), np.array([0.3]), np.array([0.0]), np.array([0.0]), np.array([100.0]))
    high = predict_spread_prob(np.array([0.5]), np.array([0.3]), np.array([0.0]), np.array([5.0]), np.array([100.0]))
    assert high[0] > base[0]


def test_wetter_lower():
    dry = predict_spread_prob(np.array([0.5]), np.array([0.1]), np.array([0.0]), np.array([0.0]), np.array([100.0]))
    wet = predict_spread_prob(np.array([0.5]), np.array([0.8]), np.array([0.0]), np.array([0.0]), np.array([100.0]))
    assert wet[0] < dry[0]


def test_denser_higher():
    low = predict_spread_prob(np.array([0.2]), np.array([0.3]), np.array([0.0]), np.array([0.0]), np.array([100.0]))
    high = predict_spread_prob(np.array([0.8]), np.array([0.3]), np.array([0.0]), np.array([0.0]), np.array([100.0]))
    assert high[0] > low[0]


def test_uphill_higher():
    flat = predict_spread_prob(np.array([0.5]), np.array([0.3]), np.array([0.0]), np.array([0.0]), np.array([100.0]))
    up = predict_spread_prob(np.array([0.5]), np.array([0.3]), np.array([10.0]), np.array([0.0]), np.array([100.0]))
    assert up[0] > flat[0]


def test_diagonal_lower_than_straight():
    straight = predict_spread_prob(np.array([0.5]), np.array([0.3]), np.array([0.0]), np.array([0.0]), np.array([100.0]))
    diag = predict_spread_prob(np.array([0.5]), np.array([0.3]), np.array([0.0]), np.array([0.0]), np.array([141.42]))
    assert diag[0] < straight[0]


def test_missing_moisture_handled():
    p = predict_spread_prob(np.array([0.5]), None, np.array([0.0]), np.array([0.0]), np.array([100.0]))
    assert p.shape == (1,)
    assert np.all(np.isfinite(p))
    p2 = predict_spread_prob(np.array([0.5]), np.array([np.nan]), np.array([0.0]), np.array([0.0]), np.array([100.0]))
    assert np.allclose(p, p2)


def test_broadcast_shapes():
    fd = np.array([0.2, 0.5, 0.8])
    p = predict_spread_prob(fd, 0.3, 0.0, 0.0, 100.0)
    assert p.shape == (3,)


def test_cv_no_leakage():
    from pathlib import Path
    import pytest

    root = Path(__file__).resolve().parents[1]
    if not (
        (root / "data" / "raw" / "core_reference" / "historical_transitions.csv").exists()
        or (root / "data" / "core" / "core_reference" / "historical_transitions.csv").exists()
    ):
        pytest.skip("Organisers' data not found in data/raw/core_reference/ or data/core/core_reference/ (historical_transitions.csv). See README section 'Getting the data'.")
    X, y, groups, _ = prepare_training_data()
    cv = cross_validate(X, y, groups)
    for m in cv["models"].values():
        assert m["roc_auc_mean"] < 0.95
    assert choose_model(cv) == "logistic_regression"


def test_platform_wind_importance_matches_scaled_coef():
    import json
    from pathlib import Path

    import joblib

    root = Path(__file__).resolve().parents[1]
    metrics = json.loads(
        (root / "platform" / "data" / "processed" / "model_metrics.json").read_text(encoding="utf-8")
    )
    model = joblib.load(root / "models" / "spread_model.joblib")
    lr = model.named_steps["model"]
    idx = FEATURE_NAMES.index("wind_toward_target_ms")
    expected = abs(float(lr.coef_[0][idx]))
    got = float(metrics["feature_importance"]["wind_toward_target_ms"])
    assert got == pytest.approx(expected, rel=1e-6)


def test_standardised_importance_single_scaling():
    import json
    from pathlib import Path

    import joblib

    root = Path(__file__).resolve().parents[1]
    metrics = json.loads(
        (root / "platform" / "data" / "processed" / "model_metrics.json").read_text(encoding="utf-8")
    )
    model = joblib.load(root / "models" / "spread_model.joblib")
    std = model.named_steps["scaler"].scale_
    raw = model.named_steps["model"].coef_[0] / std
    for i, name in enumerate(FEATURE_NAMES):
        expected = abs(float(raw[i])) * float(std[i])
        got = float(metrics["feature_importance_standardised"][name])
        assert got == pytest.approx(expected, rel=1e-6)
