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


def test_open_loop_state_mode_and_rows():
    payload = json.loads(RESULTS.read_text(encoding="utf-8"))
    assert payload.get("state_mode") == "open_loop"
    rows = payload["warm_rows"]
    open_loop = [r for r in rows if r["system"] == "open_loop"]
    assert len(open_loop) == 10  # 5 cutoffs x 2 targets
    warm_rows = [r for r in rows if r["system"] == "warm_started"]
    # Final default run does not use warm-started rows.
    assert len(warm_rows) == 0


def test_open_loop_affected_pr_auc_high_and_grows():
    payload = json.loads(RESULTS.read_text(encoding="utf-8"))
    rows = payload["warm_rows"]
    aff_rows = sorted(
        [r for r in rows if r["target"] == "affected" and r["system"] == "open_loop"],
        key=lambda r: r["cutoff"],
    )
    assert len(aff_rows) == 5
    totals = [r["expected_total"] for r in aff_rows]
    assert all(totals[i] <= totals[i + 1] for i in range(len(totals) - 1))
    assert all(r["pr_auc"] >= 0.70 for r in aff_rows)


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
        assert (values["p_new_60"] <= 1.0 - values["p_affected_now"] + 1e-12).all()


def test_blind_open_loop_totals_non_decreasing_and_bounded():
    """Regression guard against runaway warm-chain compounding in blind outputs."""
    payload = json.loads(RESULTS.read_text(encoding="utf-8"))
    cal_open_aff = {
        int(r["cutoff"]): float(r["expected_total"])
        for r in payload["warm_rows"]
        if r["system"] == "open_loop" and r["target"] == "affected"
    }
    assert set(cal_open_aff.keys()) == {18, 30, 42, 54, 66}
    for scenario in ("BLIND01", "BLIND02"):
        df = pd.read_csv(BLIND_DIR / f"{scenario}.csv")
        aff_totals = [
            float(df.loc[df["checkpoint_step"] == c, "p_affected_now"].sum())
            for c in (18, 30, 42, 54, 66)
        ]
        # Non-decreasing cumulative affected totals across checkpoints.
        for i in range(len(aff_totals) - 1):
            assert aff_totals[i + 1] >= aff_totals[i], (
                f"{scenario} affected total decreased: {aff_totals}"
            )
        # Within a factor of 1.5 of CAL01 open-loop totals at every checkpoint.
        for c, total in zip((18, 30, 42, 54, 66), aff_totals):
            ref = cal_open_aff[c]
            ratio = total / ref
            assert (1.0 / 1.5) <= ratio <= 1.5, (
                f"{scenario} cutoff {c}: affected total {total:.1f} vs CAL01 open-loop {ref:.1f} (ratio {ratio:.2f})"
            )
        # Burning total at cutoff 30 must stay well below the warm-chain spike (~800+).
        burn_30 = float(df.loc[df["checkpoint_step"] == 30, "p_burning_now"].sum())
        assert burn_30 < 400.0, f"{scenario} cutoff 30 burning total too high: {burn_30:.1f}"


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
