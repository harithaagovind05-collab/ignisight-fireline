"""Tests for ML lead answers, closed TODOs, and updated metrics pages."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import yaml
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DOCS = ROOT / "docs"
PAGE1 = ROOT / "app" / "pages" / "1_Data_and_Risk.py"
METHODS = ROOT / "app" / "pages" / "8_Methods.py"
ZIP_FILES = (
    "core_reference/terrain.csv",
    "core_reference/weather.csv",
    "core_reference/historical_transitions.csv",
    "core_reference/resources.csv",
    "calibration_truth.csv",
    "checkpoints.csv",
    "scenario_catalog.csv",
    "sensor_sources.csv",
    "thermal_packets.csv",
    "weather_packets.csv",
)
SOURCE = "Source: ML lead, 2026-12-23"
LICENCE = ("Provided to participants for OOTY HACKS 2026; "
           "licence or terms of use not stated by the organizers.")
ANSWER_A = ("The ROC-AUC of 0.832 in model_metrics.json comes from the organisers' "
            "real core data. It does not come from synthetic data.")
ANSWER_A_RISK = ("The map itself has no ground truth to validate against.")
ANSWER_B = "Yes. fuel_density is the organisers' per-cell column in terrain.csv"
ANSWER_C = ("historical_transitions.csv is used. It trains the spread model, and "
            "the dashboard shows its results (metrics and feature importance) "
            "through model_metrics.json.")
SENTENCE = "The ROC-AUC of 0.832 in model_metrics.json comes from the organisers' real core data."
RISK_ROW = "| Risk map | public | Monte Carlo of the calibrated fire simulator (ML lead), no ground truth |"


def _copy_docs_project(mock_project, tmp_path):
    root = tmp_path / "docs_cleanup"
    shutil.copytree(mock_project, root)
    (root / "docs").mkdir(exist_ok=True)
    for name in ("cleaning_log.md", "cleaning_log_core.md", "assumptions.md", "limitations.md",
                 "datasets.md", "data_sources.md", "known_issues_manual.md"):
        shutil.copy(DOCS / name, root / "docs" / name)
    return root


def _run(root, monkeypatch, page):
    monkeypatch.setenv("FIRELINE_ROOT", str(root))
    at = AppTest.from_file(str(page), default_timeout=30).run()
    assert not at.exception, [e.message for e in at.exception]
    return at


def test_datasets_lists_zip_files_and_code_reads():
    text = (DOCS / "datasets.md").read_text(encoding="utf-8")
    assert "## Core files in `real dataset.zip`" in text
    section = text.split("## Core files in `real dataset.zip`", 1)[1]
    section = section.split("## Supplementary datasets", 1)[0]
    for name in ZIP_FILES:
        assert f"`{name}`" in section, name
    assert "ignition_points.csv" not in text
    assert "suppression_resources.csv" not in text
    reads = text.split("## Which core files the platform reads", 1)[1]
    direct = reads.split("The platform reads these core files from the archive:", 1)[1]
    direct = direct.split("The platform reads these derived layers", 1)[0]
    assert "`core_reference/resources.csv`" in direct
    assert "`scenario_catalog.csv`" in direct
    derived = reads.split("The platform reads these derived layers", 1)[1]
    derived = derived.split("The platform does not read", 1)[0]
    for layer in ("elevation.npy", "slope.npy", "fuel_density.npy",
                  "fuel_moisture.npy", "wind_hourly.npz"):
        assert f"`{layer}`" in derived, layer
    assert "wind_hourly.csv" not in text
    not_read = reads.split("The platform does not read these core files directly:", 1)[1]
    for name in ("core_reference/terrain.csv", "core_reference/weather.csv",
                 "core_reference/historical_transitions.csv", "calibration_truth.csv",
                 "checkpoints.csv", "sensor_sources.csv", "thermal_packets.csv",
                 "weather_packets.csv"):
        assert f"`{name}`" in not_read, name


def test_closed_todos_gone_and_remaining_todos_have_owners():
    docs = {
        "assumptions.md": (DOCS / "assumptions.md").read_text(encoding="utf-8"),
        "limitations.md": (DOCS / "limitations.md").read_text(encoding="utf-8"),
        "datasets.md": (DOCS / "datasets.md").read_text(encoding="utf-8"),
        "README.md": (ROOT / "README.md").read_text(encoding="utf-8"),
    }
    all_text = "\n".join(docs.values())
    for closed in (
        "Licence of the core datasets: TODO",
        "say whether any of the unread core files",
        "state the validation data and metric used for the risk model",
        "is `fuel_density` the same as, or different from, vegetation fuel load?",
        "licence not recorded (TODO owner: ML lead)",
    ):
        assert closed not in all_text, closed
    assert "TODO owner" not in docs["assumptions.md"]
    assert "TODO owner" not in docs["datasets.md"]
    assert "TODO owner" not in docs["README.md"]
    todos = [line for line in docs["limitations.md"].splitlines() if "TODO" in line]
    assert todos == [], todos
    assert "Weather source of the demo scenario" in docs["limitations.md"]
    assert "layers core, weather core, units core" in docs["limitations.md"]
    assert "our own ignition cell (8, 54)" in docs["limitations.md"]
    for name, text in docs.items():
        assert "TODO" not in text, name


def test_ml_lead_answers_and_sources_are_in_docs():
    assumptions = (DOCS / "assumptions.md").read_text(encoding="utf-8")
    limitations = (DOCS / "limitations.md").read_text(encoding="utf-8")
    datasets = (DOCS / "datasets.md").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    assert ANSWER_A in assumptions and ANSWER_A_RISK in assumptions
    assert ANSWER_B in assumptions
    assert ANSWER_A in limitations and ANSWER_A_RISK in limitations
    assert ANSWER_B in limitations
    assert ANSWER_C in datasets
    assert LICENCE in datasets and LICENCE in readme
    for path in (DOCS / "assumptions.md", DOCS / "limitations.md", DOCS / "datasets.md"):
        assert SOURCE in path.read_text(encoding="utf-8"), path.name
    assert SOURCE in readme
    table = datasets.split("## Supplementary datasets", 1)[0]
    assert table.count("| TODO") == 0
    assert table.count("| not recorded |") == 10
    assert "CC BY" not in LICENCE and "MIT" not in LICENCE


def test_methods_renders_new_doc_text(mock_project, monkeypatch, tmp_path):
    root = _copy_docs_project(mock_project, tmp_path)
    at = _run(root, monkeypatch, METHODS)
    md = " ".join(m.value for m in at.markdown)
    caps = " ".join(c.value for c in at.caption)
    assert LICENCE in md
    assert SOURCE in md
    assert ANSWER_A in md
    assert ANSWER_B in md
    assert ANSWER_C in md
    assert "Mock runs are fake and not scenario-labelled; real runs record `scenario_id`." in md
    assert "wind_hourly.npz" in md
    assert "ignition_points.csv" not in md
    assert SENTENCE in caps
    assert "5-fold cross-validation grouped by scenario_id" in caps
    assert "pooled out-of-fold predictions" in caps
    assert ANSWER_A_RISK in caps
    assert "base rate 0.197" in caps
    labels = [m.label for m in at.metric]
    assert "PR-AUC" not in labels and "Brier" not in labels
    assert "Base rate" not in labels


def test_page1_shows_source_sentence_and_metric_tiles(mock_project, monkeypatch, tmp_path):
    root = _copy_docs_project(mock_project, tmp_path)
    at = _run(root, monkeypatch, PAGE1)
    caps = " ".join(c.value for c in at.caption)
    assert SENTENCE in caps
    assert "The spread model was trained on historical_transitions.csv" in caps
    assert "5-fold cross-validation grouped by scenario_id" in caps
    assert "pooled out-of-fold predictions" in caps
    assert ANSWER_A_RISK in caps
    assert "base rate 0.197" in caps
    labels = [m.label for m in at.metric]
    assert "ROC-AUC" in labels and "Precision" in labels and "Recall" in labels
    assert "PR-AUC" not in labels and "Brier" not in labels and "Base rate" not in labels

    metrics_path = root / "data" / "processed" / "model_metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics["pr_auc"] = 0.5775
    metrics["brier"] = 0.1164
    metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
    at2 = _run(root, monkeypatch, PAGE1)
    labels2 = [m.label for m in at2.metric]
    assert "PR-AUC" in labels2 and "Brier" in labels2
    assert "Base rate" not in labels2
    assert "base rate 0.197" in " ".join(c.value for c in at2.caption)


def test_methods_risk_map_row_and_pr_auc_brier(mock_project, monkeypatch, tmp_path):
    root = _copy_docs_project(mock_project, tmp_path)
    cfg_path = root / "config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["data_profile"] = "real"
    cfg.setdefault("paths", {})
    cfg["paths"]["real_root"] = "data_real"
    cfg["paths"]["real_results"] = "results_real"
    cfg["paths"]["real_processed"] = "data/processed"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    real_dir = root / "data_real"
    real_dir.mkdir(exist_ok=True)
    (real_dir / "data_source.json").write_text(json.dumps({
        "source": "real",
        "layer_source": "core",
        "core_layers_missing": [],
        "layers": {"elevation": "core", "slope": "core",
                   "vegetation": "core", "moisture": "core"},
        "risk_map": {"source": "public"},
        "weather": {"source": "core", "file": "data/processed/core/wind_hourly.npz"},
        "units": {"source": "core_resources", "found": True,
                  "file": "data_real/units.json", "count": 2},
    }), encoding="utf-8")
    metrics_path = root / "data" / "processed" / "model_metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics["pr_auc"] = 0.5775
    metrics["brier"] = 0.1164
    metrics_path.write_text(json.dumps(metrics), encoding="utf-8")

    at = _run(root, monkeypatch, METHODS)
    md = " ".join(m.value for m in at.markdown)
    caps = " ".join(c.value for c in at.caption)
    assert RISK_ROW in md
    assert SENTENCE in caps
    labels = [m.label for m in at.metric]
    assert "PR-AUC" in labels and "Brier" in labels
    assert "Base rate" not in labels
    assert "base rate 0.197" in caps
