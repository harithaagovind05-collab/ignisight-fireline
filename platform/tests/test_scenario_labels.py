"""Scenario label tests (Phase 5 F).

The label comes from the run's scenario_id. Known ids use config scenario_labels.
Unknown ids show the raw id plus "unlabelled". Missing ids show unlabelled.
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.viz import player  # noqa: E402

PAGES = {
    "2_Simulation": ROOT / "app" / "pages" / "2_Simulation.py",
    "3_Uncertainty": ROOT / "app" / "pages" / "3_Uncertainty.py",
    "4_Leaderboard": ROOT / "app" / "pages" / "4_Leaderboard.py",
    "5_Adaptability": ROOT / "app" / "pages" / "5_Adaptability.py",
    "6_Sensitivity": ROOT / "app" / "pages" / "6_Sensitivity.py",
}

DEMO_LABEL = "Demo scenario: core layers, core weather, core units; our own ignition cell (8,54)"


def _cfg(root):
    return yaml.safe_load((Path(root) / "config.yaml").read_text(encoding="utf-8"))


def _add_scenario_id(root, scenario_id):
    """Add scenario_id to every run .npz file in a temp mock project."""
    results = Path(root) / "results"
    for path in sorted(results.glob("*.npz")):
        with np.load(path, allow_pickle=True) as data:
            if "fire_state" not in data.files:
                continue
            payload = {key: data[key] for key in data.files if key != "scenario_id"}
        payload["scenario_id"] = np.array(scenario_id)
        np.savez(path, **payload)


def _page_captions(root, monkeypatch, page_path):
    monkeypatch.setenv("FIRELINE_ROOT", str(root))
    at = AppTest.from_file(str(page_path), default_timeout=30).run()
    assert not at.exception, [e.message for e in at.exception]
    return " ".join(c.value for c in at.caption)


def test_scenario_labels_in_config():
    labels = _cfg(ROOT)["scenario_labels"]
    assert labels["windy_shift"] == DEMO_LABEL
    for scenario_id in ("CAL01", "BLIND01", "BLIND02"):
        assert labels[scenario_id] == f"Organizer scenario {scenario_id}"


def test_scenario_label_known_unknown_missing():
    cfg = _cfg(ROOT)
    assert player.scenario_label(cfg, "windy_shift") == DEMO_LABEL
    assert player.scenario_label(cfg, "CAL01") == "Organizer scenario CAL01"
    assert player.scenario_label(cfg, "XYZ99") == "XYZ99 (unlabelled)"
    assert "unlabelled" in player.scenario_label(cfg, None)
    assert player.scenario_caption(cfg, "BLIND02") == "Scenario: Organizer scenario BLIND02"


def test_pages_2_to_6_show_known_scenario_label(mock_project, monkeypatch, tmp_path):
    root = tmp_path / "known_scenario"
    shutil.copytree(mock_project, root)
    _add_scenario_id(root, "windy_shift")
    for page_name, page_path in PAGES.items():
        captions = _page_captions(root, monkeypatch, page_path)
        assert f"Scenario: {DEMO_LABEL}" in captions, f"{page_name}: {captions!r}"


def test_page_shows_raw_id_and_unlabelled_for_unknown_scenario(mock_project, monkeypatch, tmp_path):
    root = tmp_path / "unknown_scenario"
    shutil.copytree(mock_project, root)
    _add_scenario_id(root, "XYZ99")
    captions = _page_captions(root, monkeypatch, PAGES["4_Leaderboard"])
    assert "Scenario: XYZ99 (unlabelled)" in captions, captions


def test_page_shows_unlabelled_when_run_has_no_scenario_id(mock_project, monkeypatch):
    captions = _page_captions(mock_project, monkeypatch, PAGES["6_Sensitivity"])
    assert "Scenario: unlabelled (no scenario_id in run)" in captions, captions


def test_methods_table_shows_scenario_label(mock_project, monkeypatch, tmp_path):
    root = tmp_path / "methods_scenario"
    shutil.copytree(mock_project, root)
    _add_scenario_id(root, "CAL01")
    (root / "docs").mkdir(exist_ok=True)
    for name in ("cleaning_log.md", "cleaning_log_core.md", "assumptions.md", "limitations.md", "datasets.md", "data_sources.md"):
        shutil.copy(ROOT / "docs" / name, root / "docs" / name)

    rows = player.core_vs_supplementary_rows(root)
    scenario_rows = [row for row in rows if row[0] == "Scenario"]
    assert scenario_rows, rows
    assert scenario_rows[0][1] == "CAL01"
    assert scenario_rows[0][2] == "Organizer scenario CAL01"

    monkeypatch.setenv("FIRELINE_ROOT", str(root))
    at = AppTest.from_file(str(ROOT / "app" / "pages" / "8_Methods.py"), default_timeout=30).run()
    assert not at.exception, [e.message for e in at.exception]
    md = " ".join(m.value for m in at.markdown)
    assert "Organizer scenario CAL01" in md
