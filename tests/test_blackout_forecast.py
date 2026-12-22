"""STEP 5b forecast and blind-prediction tests.

These tests read the run outputs under ``docs/blackout_forecast_results.json`` and
the blind CSVs in ``outputs/blackout/`` so they can be verified without re-running
the long pipeline.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "blackout_forecast_results.json"
BLIND_DIR = ROOT / "outputs" / "blackout"


def test_results_file_exists_and_readable():
    assert RESULTS.exists()
    payload = json.loads(RESULTS.read_text(encoding="utf-8"))
    for key in ("fresh_rows", "warm_rows", "forecast_rows", "wind_summary", "blind", "leakage_blind"):
        assert key in payload


def test_fresh_rows_include_expected_totals_after_18():
    payload = json.loads(RESULTS.read_text(encoding="utf-8"))
    rows = payload["fresh_rows"]
    by18 = [r for r in rows if r["cutoff"] == 18]
    assert len(by18) == 1
    r = by18[0]
    assert r["after_expected_total"] > 0.0
    assert r["before_expected_total"] > 0.0
    assert r["true_burning"] == 94


def test_warm_rows_18_matches_open_loop():
    payload = json.loads(RESULTS.read_text(encoding="utf-8"))
    rows = payload["warm_rows"]
    open_loop_18 = [r for r in rows if r["cutoff"] == 18 and r["system"] == "open_loop"]
    warm_18 = [r for r in rows if r["cutoff"] == 18 and r["system"] == "warm_started"]
    assert len(open_loop_18) == 2 and len(warm_18) == 2
    open_b = open_loop_18[0]
    warm_b = warm_18[0]
    assert np.isclose(warm_b["pr_auc"], open_b["pr_auc"], atol=1e-6)
    assert np.isclose(warm_b["expected_total"], open_b["expected_total"], atol=1e-6)


def test_warm_chains_increasing_forecast_uncertainty():
    payload = json.loads(RESULTS.read_text(encoding="utf-8"))
    rows = payload["warm_rows"]
    burn_rows = sorted([r for r in rows if r["target"] == "burning" and r["system"] == "warm_started"], key=lambda r: r["cutoff"])
    pr = [r["pr_auc"] for r in burn_rows]
    assert len(pr) == 5
    # warm-started burning PR-AUC should fall or stay similar toward later cutoffs
    # because the estimator is more uncertain farther from observations at cutoff 18
    assert pr[1] > pr[2]


def test_fused_forecast_calibrated_constraints():
    payload = json.loads(RESULTS.read_text(encoding="utf-8"))
    rows = payload["forecast_rows"]
    fused = [r for r in rows if r["system"] == "fused_calibrated"]
    assert len(fused) == 10
    for r in fused:
        assert 0.0 <= r["pr_auc"] <= 1.0
        assert 0.0 <= r["brier"] <= 1.0
        assert 0.0 <= r["expected_total"]
        assert r["expected_total"] <= 4096.0
        assert r["true_count"] >= 0
        if r["target"] == "new_30":
            assert r["expected_total"] <= 2000.0  # generous cap for 30-minute window


def test_baseline_forecast_rows_exist():
    payload = json.loads(RESULTS.read_text(encoding="utf-8"))
    rows = payload["forecast_rows"]
    for tag in ("adjacent_baseline", "sim_only_baseline"):
        sub = [r for r in rows if r["system"] == tag]
        assert len(sub) == 10
        for r in sub:
            assert 0.0 <= r["pr_auc"] <= 1.0


def test_wind_stress_summary_exists():
    payload = json.loads(RESULTS.read_text(encoding="utf-8"))
    wind = payload["wind_summary"]
    assert len(wind) == 10  # 5 variants x 2 targets
    variants = {r["variant"] for r in wind}
    assert variants == {"none", "dir_plus_30", "dir_minus_30", "speed_x0.7", "speed_x1.3"}


def test_blind_outputs_format_and_domain():
    for scenario in ("BLIND01", "BLIND02"):
        path = BLIND_DIR / f"{scenario}.csv"
        assert path.exists(), f"{path} missing"
        df = pd.read_csv(path, dtype=str)
        cols = list(df.columns)
        assert cols == ["scenario_id", "checkpoint_step", "cell_id", "p_burning_now", "p_affected_now", "p_new_30", "p_new_60"]
        assert len(df) == 4096 * 5
        assert df["scenario_id"].unique().tolist() == [scenario]
        assert set(df["checkpoint_step"].astype(int)) == {18, 30, 42, 54, 66}
        assert df["cell_id"].str.match(r"^C\d{4}$").all()
        for col in ("p_burning_now", "p_affected_now", "p_new_30", "p_new_60"):
            values = df[col].astype(float)
            assert not values.isna().any()
            assert float(values.min()) >= 0.0
            assert float(values.max()) <= 1.0
        values = df[["p_burning_now", "p_affected_now", "p_new_30", "p_new_60"]].astype(float)
        assert (values["p_affected_now"] >= values["p_burning_now"] - 1e-12).all()
        assert (values["p_new_60"] >= values["p_new_30"] - 1e-12).all()


def test_blind_leakage_flag_passes():
    payload = json.loads(RESULTS.read_text(encoding="utf-8"))
    leak = payload["leakage_blind"]
    assert leak["pass"] is True
    assert leak["max_diff"] <= 1e-9
    by_s = leak["by_scenario"]
    assert set(by_s.keys()) == {"BLIND01", "BLIND02"}
    for s in ("BLIND01", "BLIND02"):
        assert by_s[s]["pass"] is True
        assert by_s[s]["max_diff"] <= 1e-9


def test_blind_mean_forecasts_reasonable():
    payload = json.loads(RESULTS.read_text(encoding="utf-8"))
    summaries = payload["blind"]
    for scenario, s in summaries.items():
        assert s["rows"] == 20480
        assert 0.0 <= s["mean_p_new_30"] <= 1.0
        assert 0.0 <= s["mean_p_new_60"] <= 1.0
        # mean p_new_60 should exceed mean p_new_30
        assert s["mean_p_new_60"] > s["mean_p_new_30"] - 1e-6
