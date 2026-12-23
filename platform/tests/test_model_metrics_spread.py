"""Verify platform/data/processed/model_metrics.json carries spread-model pr_auc, brier, and base_rate."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

PLATFORM_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PLATFORM_ROOT.parent
METRICS_PATH = PLATFORM_ROOT / "data" / "processed" / "model_metrics.json"
CV_PATH = REPO_ROOT / "docs" / "spread_cv_results.json"


def test_model_metrics_spread_keys_match_saved_cv():
    assert METRICS_PATH.exists(), f"{METRICS_PATH} missing"
    assert CV_PATH.exists(), f"{CV_PATH} missing"
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    cv = json.loads(CV_PATH.read_text(encoding="utf-8"))
    lr = cv["models"]["logistic_regression"]

    for key in ("pr_auc", "brier", "base_rate"):
        assert key in metrics, f"Missing key {key} in model_metrics.json"
        assert 0.0 <= float(metrics[key]) <= 1.0

    assert float(metrics["pr_auc"]) == pytest.approx(float(lr["pr_auc_mean"]), abs=1e-12)
    assert float(metrics["brier"]) == pytest.approx(float(lr["brier_mean"]), abs=1e-12)
    assert float(metrics["base_rate"]) == pytest.approx(float(cv["base_rate"]), abs=1e-12)
    assert round(float(metrics["pr_auc"]), 4) == 0.5775
    assert round(float(metrics["brier"]), 4) == 0.1164
    assert round(float(metrics["base_rate"]), 4) == 0.1967
