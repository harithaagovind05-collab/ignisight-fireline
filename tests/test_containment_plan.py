"""Tests for the bonus blackout containment plan."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.blackout.containment_plan import (
    CHECKPOINTS,
    PLAN_COLS,
    PLAN_CSV,
    RESOURCES_PATH,
    SCENARIOS,
    TERRAIN_PATH,
    generate_plan,
    load_terrain_features,
)

_HAS_CORE = RESOURCES_PATH.exists() and TERRAIN_PATH.exists()
pytestmark = pytest.mark.skipif(
    not _HAS_CORE,
    reason="Organisers' data not found in data/raw/core_reference/ (resources.csv, terrain.csv). See README section 'Getting the data'.",
)


def test_containment_plan_file_schema_and_constraints():
    assert PLAN_CSV.exists(), "outputs/blackout/containment_plan.csv missing"
    df = pd.read_csv(PLAN_CSV)
    assert list(df.columns) == PLAN_COLS
    assert len(df) == len(SCENARIOS) * len(CHECKPOINTS) * 6
    assert not df.isna().any().any()
    assert set(df["scenario_id"]) == set(SCENARIOS)
    assert set(df["checkpoint_step"]) == set(CHECKPOINTS)
    assert set(df["action"]).issubset({"firebreak", "suppress", "standby"})

    terrain = load_terrain_features(TERRAIN_PATH).set_index("cell_id")
    resources = pd.read_csv(RESOURCES_PATH).set_index("unit_id")

    for scenario in SCENARIOS:
        s_df = df[df["scenario_id"] == scenario]
        for step in CHECKPOINTS:
            c_df = s_df[(s_df["checkpoint_step"] == step) & (s_df["action"] != "standby")]
            # No duplicate targets across units in the same checkpoint.
            assert c_df["target_cell"].nunique() == len(c_df)
            for _, row in c_df.iterrows():
                assert bool(terrain.loc[row["target_cell"], "burnable"]) is True
                assert row["distance_m"] >= 0.0
                assert row["eta_min"] >= 0.0
                assert row["arrival_min"] >= row["checkpoint_minute"] - 1e-6
                assert row["cooldown_until_min"] >= row["arrival_min"]
                assert row["remaining_capacity"] >= 0
                assert 0.0 <= row["p_burning_now"] <= 1.0
                assert 0.0 <= row["p_affected_now"] <= 1.0
                assert 0.0 <= row["p_new_30"] <= 1.0
                assert 0.0 <= row["p_new_60"] <= 1.0
        # Never exceed unit capacity across all checkpoints.
        for uid, urow in resources.iterrows():
            used = int(((s_df["unit_id"] == uid) & (s_df["action"] != "standby")).sum())
            assert used <= int(urow["capacity_cells"])


def test_containment_plan_beats_nearest_threat_baseline_and_is_deterministic():
    plan1, summary1 = generate_plan()
    plan2, _ = generate_plan()
    pd.testing.assert_frame_equal(plan1, plan2)
    for scenario in SCENARIOS:
        opt = summary1[(summary1["scenario_id"] == scenario) & (summary1["strategy"] == "risk_priority")].iloc[0]
        base = summary1[(summary1["scenario_id"] == scenario) & (summary1["strategy"] == "nearest_threat")].iloc[0]
        assert opt["sum_p_new_60_targeted"] >= base["sum_p_new_60_targeted"]
