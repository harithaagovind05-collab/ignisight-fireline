"""Verify platform/data/processed/validation_cal01.json loads and matches contract 4.1."""
from __future__ import annotations

import json
import math
from pathlib import Path

PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "validation_cal01.json"

TABLE_SECTIONS = (
    "fire_sim",
    "fireline_fitted",
    "blackout_state_estimation",
    "blackout_robustness",
    "blackout_leakage_tests",
    "packet_decay_curve",
    "blackout_final_forecast",
    "orientation_check",
)


def _check_finite(obj) -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float found: {obj}"
    elif isinstance(obj, dict):
        for v in obj.values():
            _check_finite(v)
    elif isinstance(obj, list):
        for v in obj:
            _check_finite(v)


def test_validation_cal01_loads_and_schema():
    assert PATH.exists(), f"{PATH} missing"
    data = json.loads(PATH.read_text(encoding="utf-8"))
    assert data["scenario"] == "CAL01"
    assert data["cutoffs"] == [18, 30, 42, 54, 66]
    assert data["burnable_cells"] == 3890

    for sec in TABLE_SECTIONS:
        assert sec in data, f"Missing section: {sec}"
        block = data[sec]
        assert block["model"] in ("fire_sim", "fireline_fitted")
        assert isinstance(block["description"], str) and block["description"].strip()
        assert "\n" not in block["description"].strip()

    assert data["fire_sim"]["model"] == "fire_sim"
    assert len(data["fire_sim"]["per_cutoff"]) == 5
    assert data["fire_sim"]["fitted_parameters"]["K"] == 5

    assert data["fireline_fitted"]["model"] == "fireline_fitted"
    assert len(data["fireline_fitted"]["per_cutoff_before_tuning"]) == 5
    assert len(data["fireline_fitted"]["per_cutoff_after_tuning"]) == 5
    assert {r["cutoff"] for r in data["fireline_fitted"]["heldout_54_66_comparison"]} == {54, 66}

    assert len(data["blackout_state_estimation"]["per_cutoff"]) == 30  # 5 cutoffs x 3 systems x 2 targets
    assert len(data["blackout_robustness"]["source_drop"]) == 10
    assert len(data["blackout_robustness"]["corruption_20pct"]) == 2
    assert data["blackout_leakage_tests"]["blind_future_packet_check"]["pass"] is True
    assert len(data["packet_decay_curve"]["rows"]) == 7
    assert len(data["blackout_final_forecast"]["cal01_loco_sim_only_calibrated"]) == 10

    caveats = data["caveats"]
    assert isinstance(caveats, list) and len(caveats) >= 5
    joined = " ".join(caveats).lower()
    for term in ("single labelled", "cutoff-54", "orientation", "chance", "two separately fitted"):
        assert term in joined, f"Missing caveat topic: {term}"

    _check_finite(data)
