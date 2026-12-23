"""Tests for the cleaned datasets file list and TODO text."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DOCS = ROOT / "docs"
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


def test_datasets_has_one_core_licence_todo():
    text = (DOCS / "datasets.md").read_text(encoding="utf-8")
    todos = [line for line in text.splitlines() if "TODO owner" in line]
    assert len(todos) == 2, todos
    assert "Licence of the core datasets: TODO owner: ML lead (one answer covers all ten files)" in todos[0]
    assert "TODO owner: ML lead: say whether any of the unread core files" in todos[1]
    table = text.split("## Supplementary datasets", 1)[0]
    assert table.count("| TODO") == 0
    assert table.count("| not recorded |") == 10


def test_limitations_scenario_todo_replaced_and_other_todos_kept():
    text = (DOCS / "limitations.md").read_text(encoding="utf-8")
    assert "Mock runs are fake and not scenario-labelled; real runs record `scenario_id`." in text
    assert "which scenario id should be recorded" not in text
    todos = [line for line in text.splitlines() if "TODO owner" in line]
    assert len(todos) == 3, todos
    for line in todos:
        assert "owner:" in line and line.split("owner:")[1].strip(), line
    joined = "\n".join(todos)
    assert "Agents lead" in joined
    assert "ML lead: state the validation data and metric" in joined
    assert "ML lead: is `fuel_density` the same as" in joined


def test_methods_renders_new_doc_text(mock_project, monkeypatch, tmp_path):
    root = tmp_path / "docs_cleanup"
    shutil.copytree(mock_project, root)
    (root / "docs").mkdir(exist_ok=True)
    for name in ("cleaning_log.md", "assumptions.md", "limitations.md",
                 "datasets.md", "data_sources.md", "known_issues_manual.md"):
        shutil.copy(DOCS / name, root / "docs" / name)
    monkeypatch.setenv("FIRELINE_ROOT", str(root))
    at = AppTest.from_file(str(METHODS), default_timeout=30).run()
    assert not at.exception, [e.message for e in at.exception]
    md = " ".join(m.value for m in at.markdown)
    assert "Licence of the core datasets: TODO owner: ML lead (one answer covers all ten files)" in md
    assert "Mock runs are fake and not scenario-labelled; real runs record `scenario_id`." in md
    assert "wind_hourly.npz" in md
    assert "ignition_points.csv" not in md
