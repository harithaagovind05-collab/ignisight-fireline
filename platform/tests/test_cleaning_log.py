"""Tests for the core cleaning log and the two-part cleaning panels."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DOCS = ROOT / "docs"
PAGE1 = ROOT / "app" / "pages" / "1_Data_and_Risk.py"
METHODS = ROOT / "app" / "pages" / "8_Methods.py"
CORE_HEADING = "Core data cleaning"
OLD_HEADING = "Earlier synthetic demo (not used for the dashboard results)"
DOC_NAMES = ("cleaning_log.md", "cleaning_log_core.md", "assumptions.md",
             "limitations.md", "datasets.md", "data_sources.md",
             "known_issues_manual.md")


def _run(root, monkeypatch, page):
    monkeypatch.setenv("FIRELINE_ROOT", str(root))
    at = AppTest.from_file(str(page), default_timeout=30).run()
    assert not at.exception, [e.message for e in at.exception]
    return at


def _copy_docs_project(mock_project, tmp_path, with_core_log=True):
    root = tmp_path / "cleaning_panel"
    shutil.copytree(mock_project, root)
    (root / "docs").mkdir(exist_ok=True)
    for name in DOC_NAMES:
        if name == "cleaning_log_core.md" and not with_core_log:
            continue
        shutil.copy(DOCS / name, root / "docs" / name)
    return root


def test_core_log_quotes_counts_with_source_paths():
    text = (DOCS / "cleaning_log_core.md").read_text(encoding="utf-8")
    assert text.startswith("# Core data cleaning")
    rows = [line for line in text.splitlines() if line.startswith("| ") and "Source path" not in line]
    assert len(rows) == 5, rows
    for row in rows:
        assert "docs/core_cleaning_log.md:" in row, row
    for count in ("4186", "4096", "90", "186", "180", "71", "70", "134", "130",
                  "206", "3,890", "1870", "1015", "1005", "1571", "1536", "35", "815",
                  "794", "75", "47", "12120", "12000", "303", "300", "0.277",
                  "32,017"):
        assert count in text, count
    assert "docs/core_cleaning_log.md:16" in text
    assert "docs/core_cleaning_log.md:28" in text
    assert "C0000" not in text
    assert "TODO" not in text


def test_methods_renders_core_and_labelled_old_log(mock_project, monkeypatch, tmp_path):
    root = _copy_docs_project(mock_project, tmp_path)
    at = _run(root, monkeypatch, METHODS)
    subs = [s.value for s in at.subheader]
    assert CORE_HEADING in subs, subs
    assert OLD_HEADING in subs, subs
    md = " ".join(m.value for m in at.markdown)
    assert "Core data cleaning" in md
    assert "docs/core_cleaning_log.md:10-25" in md
    assert "Dropped 90 exact duplicate rows -> 4096 rows" in md
    assert "Converted 794 rows from km/h to m/s (/3.6)" in md
    assert "Earlier synthetic demo (not used for the dashboard results)" in subs


def test_page1_renders_core_and_labelled_old_log(mock_project, monkeypatch, tmp_path):
    root = _copy_docs_project(mock_project, tmp_path)
    at = _run(root, monkeypatch, PAGE1)
    subs = [s.value for s in at.subheader]
    assert CORE_HEADING in subs, subs
    assert OLD_HEADING in subs, subs
    md = " ".join(m.value for m in at.markdown)
    assert "docs/core_cleaning_log.md:28-38" in md
    assert "Filled 75 NaN wind speeds" in md


def test_missing_core_log_shows_owner_message(mock_project, monkeypatch, tmp_path):
    root = _copy_docs_project(mock_project, tmp_path, with_core_log=False)
    for page in (METHODS, PAGE1):
        at = _run(root, monkeypatch, page)
        errors = " ".join(e.value for e in at.error)
        assert "docs/cleaning_log_core.md" in errors, errors
        assert "ML lead" in errors, errors
        subs = [s.value for s in at.subheader]
        assert OLD_HEADING in subs, subs
