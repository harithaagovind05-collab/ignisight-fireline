"""Tests for the Blackout dashboard page and its offline data loaders."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from src.viz import blackout_data

PLATFORM_ROOT = Path(__file__).resolve().parents[1]
PAGE = PLATFORM_ROOT / "app" / "pages" / "9_Blackout.py"


def test_cell_id_to_row_col_bounds():
    assert blackout_data.cell_id_to_row_col("C0000") == (0, 0)
    assert blackout_data.cell_id_to_row_col("C0063") == (0, 63)
    assert blackout_data.cell_id_to_row_col("C2015") == (31, 31)
    assert blackout_data.cell_id_to_row_col("C4095") == (63, 63)
    with pytest.raises(ValueError):
        blackout_data.cell_id_to_row_col("X0001")
    with pytest.raises(ValueError):
        blackout_data.cell_id_to_row_col("C4096")


@pytest.mark.parametrize("scenario_id", blackout_data.SCENARIOS)
def test_blind_forecast_loads_and_satisfies_constraints(scenario_id: str):
    path = blackout_data.blind_forecast_path(PLATFORM_ROOT, scenario_id)
    assert path.exists(), f"Missing {path}"
    df = blackout_data.load_blind_forecast(PLATFORM_ROOT, scenario_id)
    assert len(df) == 20480
    assert sorted(df["checkpoint_step"].unique().tolist()) == [18, 30, 42, 54, 66]

    for col in blackout_data.FORECAST_COLS:
        vals = df[col].to_numpy()
        assert np.all(np.isfinite(vals))
        assert np.all((vals >= 0.0) & (vals <= 1.0))

    assert np.all(df["p_affected_now"].to_numpy() >= df["p_burning_now"].to_numpy() - 1e-12)
    assert np.all(df["p_new_60"].to_numpy() >= df["p_new_30"].to_numpy() - 1e-12)
    assert np.all(df["p_new_60"].to_numpy() <= 1.0 - df["p_affected_now"].to_numpy() + 1e-12)

    grid = blackout_data.grid_for_checkpoint(df, 18, "p_new_60")
    assert grid.shape == (64, 64)


def test_containment_plan_loads():
    path = blackout_data.containment_plan_path(PLATFORM_ROOT)
    assert path.exists(), f"Missing {path}"
    plan = blackout_data.load_containment_plan(PLATFORM_ROOT)
    assert len(plan) == 60
    assert sorted(plan["scenario_id"].unique().tolist()) == ["BLIND01", "BLIND02"]
    assert sorted(plan["checkpoint_step"].unique().tolist()) == [18, 30, 42, 54, 66]
    assert sorted(plan["unit_id"].unique().tolist()) == ["U1", "U2", "U3", "U4", "U5", "U6"]
    for (_, _), grp in plan.groupby(["scenario_id", "checkpoint_step"]):
        assert grp["target_cell"].nunique() == len(grp)


def test_blackout_page_renders_without_exception():
    at = AppTest.from_file(str(PAGE), default_timeout=30).run()
    assert not at.exception, f"9_Blackout.py raised: {at.exception}"
