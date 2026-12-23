from pathlib import Path

import pandas as pd
import pytest

from src.blackout.clean_packets import clean_thermal_packets
from src.blackout.reliability import build_reliability_dataset, loco_evaluation

ROOT = Path(__file__).resolve().parents[1]
_HAS_RAW = (ROOT / "data/raw/thermal_packets.csv").exists() and (ROOT / "data/raw/calibration_truth.csv").exists()
pytestmark = pytest.mark.skipif(
    not _HAS_RAW,
    reason="Organisers' data not found in data/raw/ (thermal_packets.csv, calibration_truth.csv). See README section 'Getting the data'.",
)


def test_reliability_dataset_and_loco():
    raw = pd.read_csv("data/raw/thermal_packets.csv")
    thermal = clean_thermal_packets(raw)
    thermal = thermal[thermal["scenario_id"] == "CAL01"].copy()
    truth = pd.read_csv("data/raw/calibration_truth.csv")
    truth = truth[truth["scenario_id"] == "CAL01"].copy()
    dataset = build_reliability_dataset(thermal, truth)
    assert len(dataset) > 0
    metrics = loco_evaluation(dataset)
    assert set(metrics["source_id"]) == {"DRONE_A", "DRONE_B", "GROUND_A", "SAT_A"}
    assert "roc_auc" in metrics.columns
