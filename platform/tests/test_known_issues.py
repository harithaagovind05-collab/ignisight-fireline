"""Tests for split manual/generated known issues files."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import check_contract  # noqa: E402
import run_all  # noqa: E402
from mock import make_mock as mock_module  # noqa: E402

METHODS = ROOT / "app" / "pages" / "8_Methods.py"
MANUAL = ROOT / "docs" / "known_issues_manual.md"
GENERATED_REL = Path("results_generated") / "known_issues_generated.md"


def _methods_root(mock_project, tmp_path):
    root = tmp_path / "known_issues_project"
    shutil.copytree(mock_project, root)
    (root / "docs").mkdir(exist_ok=True)
    for name in ("cleaning_log.md", "cleaning_log_core.md", "assumptions.md", "limitations.md",
                 "datasets.md", "data_sources.md"):
        shutil.copy(ROOT / "docs" / name, root / "docs" / name)
    shutil.copy(MANUAL, root / "docs" / "known_issues_manual.md")
    return root


def _run_methods(root, monkeypatch):
    monkeypatch.setenv("FIRELINE_ROOT", str(root))
    at = AppTest.from_file(str(METHODS), default_timeout=30).run()
    assert not at.exception, [e.message for e in at.exception]
    return at


def test_methods_shows_manual_and_generated_parts(mock_project, monkeypatch, tmp_path):
    root = _methods_root(mock_project, tmp_path)
    gen = root / GENERATED_REL
    gen.parent.mkdir(parents=True, exist_ok=True)
    gen.write_text(
        "# Known issues (generated)\n\n"
        "Generated at: 2026-12-23T10:00:00+05:30\n\n"
        "- WARN: sample checker finding\n",
        encoding="utf-8",
    )
    at = _run_methods(root, monkeypatch)
    assert not at.error, [e.value for e in at.error]
    assert "Known issues" in " ".join(h.value for h in at.header)
    subs = " ".join(s.value for s in at.subheader)
    assert "Manual notes" in subs
    assert "Current checker findings" in subs
    md = " ".join(m.value for m in at.markdown)
    assert "Conflict notes (moved from platform/README.md)" in md
    assert "summit-expedition" in md
    assert "Generated at: 2026-12-23T10:00:00+05:30" in md
    assert "sample checker finding" in md


def test_methods_missing_generated_shows_run_real_message(mock_project, monkeypatch, tmp_path):
    root = _methods_root(mock_project, tmp_path)
    assert not (root / GENERATED_REL).exists()
    at = _run_methods(root, monkeypatch)
    captions = " ".join(c.value for c in at.caption)
    assert "python run_all.py --real" in captions
    md = " ".join(m.value for m in at.markdown)
    assert "Conflict notes (moved from platform/README.md)" in md


def test_real_twice_keeps_manual_file_byte_identical(tmp_path, monkeypatch):
    root = tmp_path / "real_twice"
    (root / "docs").mkdir(parents=True)
    manual = root / "docs" / "known_issues_manual.md"
    manual.write_text(MANUAL.read_text(encoding="utf-8"), encoding="utf-8")
    before = manual.read_bytes()
    writes = []
    rows = [{"item": "data_real/processed/elevation.npy", "found": True,
             "passes": "yes", "owner": "ML lead", "detail": ""}]

    def fake_check(argv=None):
        argv = list(argv or [])
        assert "--write-known-issues" in argv
        path = Path(argv[argv.index("--write-known-issues") + 1])
        writes.append(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            f"# Known issues (generated)\n\nGenerated at: t{len(writes)}\n",
            encoding="utf-8",
        )
        return 0

    monkeypatch.setattr(run_all, "ROOT", root)
    monkeypatch.setattr(run_all, "run_real_adapters",
                        lambda r: {"rows": rows, "missing": []})
    monkeypatch.setattr(run_all, "print_coverage", lambda rows: None)
    monkeypatch.setattr(check_contract, "main", fake_check)

    assert run_all.main(["--real"]) == 0
    assert run_all.main(["--real"]) == 0
    assert manual.read_bytes() == before
    expected = root / GENERATED_REL
    assert writes == [expected, expected]
    assert expected.exists()
    assert not (root / "docs" / "known_issues.md").exists()


def test_mock_leaves_manual_and_generated_untouched(tmp_path, monkeypatch):
    root = tmp_path / "mock_untouched"
    (root / "docs").mkdir(parents=True)
    manual = root / "docs" / "known_issues_manual.md"
    manual.write_text(MANUAL.read_text(encoding="utf-8"), encoding="utf-8")
    generated = root / GENERATED_REL
    generated.parent.mkdir(parents=True)
    generated.write_bytes(b"generated sentinel\n")
    manual_before = manual.read_bytes()
    generated_before = generated.read_bytes()
    seen = []

    def fake_check(argv=None):
        seen.append(list(argv or []))
        return 0

    monkeypatch.setattr(run_all, "ROOT", root)
    monkeypatch.setattr(mock_module, "build_all", lambda root=None: None)
    monkeypatch.setattr(check_contract, "main", fake_check)
    monkeypatch.setenv("FIRELINE_IN_TEST", "1")

    assert run_all.main(["--mock"]) == 0
    assert manual.read_bytes() == manual_before
    assert generated.read_bytes() == generated_before
    assert seen
    assert "--write-known-issues" not in seen[0]
