"""Tests for the Methods page fixes: per-unit table, rule text, strategy note,
pipeline order, key limits and the thermal packets citation.

All page tests work on temp copies of the mock project.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.viz import player  # noqa: E402

METHODS = ROOT / "app" / "pages" / "8_Methods.py"
DOC_NAMES = ("cleaning_log.md", "cleaning_log_core.md", "assumptions.md",
             "limitations.md", "datasets.md", "data_sources.md",
             "known_issues_manual.md")
RULE_SENTENCE = ("Per step a unit moves at most floor(speed) cells in 8 directions "
                 "and may stop next to its target.")


def _copy_project(mock_project, tmp_path, name="case"):
    base = tmp_path / name
    root = base / "platform_root"
    shutil.copytree(mock_project, root)
    (root / "docs").mkdir(exist_ok=True)
    for doc_name in DOC_NAMES:
        shutil.copy(ROOT / "docs" / doc_name, root / "docs" / doc_name)
    return root


def _run(root, monkeypatch, page=METHODS):
    monkeypatch.setenv("FIRELINE_ROOT", str(root))
    at = AppTest.from_file(str(page), default_timeout=30).run()
    assert not at.exception, [e.message for e in at.exception]
    return at


def _write_units_json(root, starts, speeds=None, cooldowns=None):
    cfg = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    per = cfg["units"].get("per_unit") or []
    units = []
    for k, start in enumerate(starts):
        entry = per[k] if k < len(per) else {}
        units.append({
            "unit_id": k,
            "name": f"U{k + 1}",
            "start": [int(start[0]), int(start[1])],
            "speed_cells_per_step": float(speeds[k] if speeds and k < len(speeds) else entry["speed_cells_per_step"]),
            "capacity_cells_per_step": int(entry["capacity_cells_per_step"]),
            "cooldown_steps": int(cooldowns[k] if cooldowns and k < len(cooldowns) else entry["cooldown_steps"]),
        })
    payload = {
        "source": "core_resources",
        "resources_path": "../real dataset/core_reference/resources.csv",
        "grid_size": int(cfg["grid"]["size"]),
        "units": units,
    }
    path = root / "data_real" / "units.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _run_starts(root):
    cfg = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    runs = Path(player.results_rel(cfg, f"{player.STRATEGIES[0]}_{cfg['runs']['seeds'][0]}.npz"))
    with np.load(root / runs, allow_pickle=True) as z:
        return [tuple(int(v) for v in row) for row in z["unit_positions"][0].tolist()]


def _rewrite_burned(path, burned):
    with np.load(path, allow_pickle=True) as z:
        packed = {key: z[key] for key in z.files}
    metrics = dict(packed["metrics"].item())
    metrics["burned_cells"] = int(burned)
    packed["metrics"] = np.array(metrics, dtype=object)
    np.savez(path, **packed)


def test_units_table_source_rows_and_no_warning(mock_project, monkeypatch, tmp_path):
    root = _copy_project(mock_project, tmp_path, "units_ok")
    starts = _run_starts(root)
    _write_units_json(root, starts)
    cfg = player.load_config(root)
    table = player.units_table(root, cfg)
    assert table["source"] == "from core_reference/resources.csv"
    assert [r["start"] for r in table["rows"]] == starts
    assert table["warnings"] == [], table["warnings"]

    at = _run(root, monkeypatch)
    md = " ".join(m.value for m in at.markdown)
    caps = " ".join(c.value for c in at.caption)
    assert "| Unit | Start (row, col, north-up) | Configured speed (cells/step) | Capacity | Cooldown (steps) |" in md
    assert "from core_reference/resources.csv" in caps
    assert "data_real/units.json" in caps
    assert f"({starts[0][0]}, {starts[0][1]})" in md


def test_units_table_warns_when_file_and_runs_differ(mock_project, monkeypatch, tmp_path):
    root = _copy_project(mock_project, tmp_path, "units_bad")
    starts = _run_starts(root)
    bad_starts = [(starts[0][0] + 1, starts[0][1])] + starts[1:]
    _write_units_json(root, bad_starts, speeds=[1.0], cooldowns=[9])
    cfg = player.load_config(root)
    table = player.units_table(root, cfg)
    text = " ".join(table["warnings"])
    assert "speed/cooldown differ" in text
    assert "data_real/units.json" in text
    assert "check_contract" in text
    assert "Start positions differ" in text
    assert "unit_positions[0]" in text

    at = _run(root, monkeypatch)
    warn = " ".join(w.value for w in at.warning)
    assert "speed/cooldown differ" in warn
    assert "Start positions differ" in warn
    assert "data_real/units.json" in warn
    assert "unit_positions[0]" in warn


def test_strategy_note_equal_and_different(mock_project, monkeypatch, tmp_path):
    root = _copy_project(mock_project, tmp_path, "strategy_note")
    cfg = player.load_config(root)
    seeds = [int(s) for s in cfg["runs"]["seeds"]]
    risk = {s: player._run_metrics(Path(root), cfg, "risk", s)["burned_cells"] for s in seeds}
    for s in seeds:
        _rewrite_burned(Path(root) / player.results_rel(cfg, f"risk_firebreak_{s}.npz"), risk[s])
    note = player.strategy_equality_note(root, cfg)
    assert note.startswith(f"risk_firebreak equals risk in {len(seeds)} of {len(seeds)} seeds; firebreak orders: ")
    assert note.endswith(f" in {len(seeds)} runs")
    at = _run(root, monkeypatch)
    assert note in " ".join(m.value for m in at.markdown)

    for s in seeds:
        _rewrite_burned(Path(root) / player.results_rel(cfg, f"risk_firebreak_{s}.npz"), risk[s] + 5)
    note_diff = player.strategy_equality_note(root, cfg)
    assert note_diff.startswith(f"risk_firebreak equals risk in 0 of {len(seeds)} seeds; firebreak orders: ")
    assert note_diff.endswith(f" in {len(seeds)} runs")


def test_strategy_note_reads_firebreak_usage_md(mock_project, tmp_path):
    root = _copy_project(mock_project, tmp_path, "strategy_md")
    md = root.parent / "fireline" / "outputs" / "firebreak_usage.md"
    md.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(REPO / "fireline" / "outputs" / "firebreak_usage.md", md)
    note = player.strategy_equality_note(root)
    assert note == "risk_firebreak equals risk in 28 of 30 seeds; firebreak orders: 6 in 30 runs"


def test_rule_text_and_no_chebyshev(mock_project, monkeypatch, tmp_path):
    root = _copy_project(mock_project, tmp_path, "rule_text")
    at = _run(root, monkeypatch)
    md = " ".join(m.value for m in at.markdown)
    assert RULE_SENTENCE in md
    assert "Chebyshev" not in md


def test_pipeline_order_and_page_count(mock_project, monkeypatch, tmp_path):
    root = _copy_project(mock_project, tmp_path, "pipeline")
    at = _run(root, monkeypatch)
    steps = player.pipeline_steps()
    expected_pages = len([p for p in (ROOT / "app" / "pages").glob("*.py") if p.name[:1].isdigit()])
    assert expected_pages == player.page_count(ROOT / "app" / "pages")
    assert f"{expected_pages} page files" in steps[-1]
    text = " ".join(c.value for c in at.code)
    positions = [text.index(name) for name in (
        "Organizer data (core + supplementary)",
        "Cleaning",
        "Spread model (validated)",
        "Fire simulation",
        "Risk map (Monte Carlo of the simulation)",
        "Units and strategies",
        "Dashboard",
    )]
    assert positions == sorted(positions), positions
    assert "Technical details: files" in [e.label for e in at.expander]
    codes = [c.value for c in at.code]
    assert len(codes) >= 2
    assert "data/processed/*.npy" not in codes[0]
    assert "data/processed/*.npy" in codes[1]
    assert f"{expected_pages} page files" in codes[1]


def test_key_limits_shown_and_doc_sections_kept(mock_project, monkeypatch, tmp_path):
    root = _copy_project(mock_project, tmp_path, "key_limits")
    at = _run(root, monkeypatch)
    headers = [h.value for h in at.header]
    assert "Key limits" in headers
    md = " ".join(m.value for m in at.markdown)
    cfg = player.load_config(root)
    lb_seeds = len(cfg["runs"]["seeds"])
    for line in player.key_limits_lines(root, cfg):
        assert line in md
    assert f"Leaderboard uses {lb_seeds} seeds; sensitivity uses {lb_seeds} seeds." in md
    labels = [e.label for e in at.expander]
    assert "Show limitations" in labels
    assert "Audit logs (checker findings & manual notes)" in labels
    assert "Show simulation rules and assumptions" in labels


def test_core_cleaning_log_thermal_citation():
    core_log = (ROOT / "docs" / "cleaning_log_core.md").read_text(encoding="utf-8")
    assert "platform/docs/core_cleaning_log.md:28" in core_log
    lines = (ROOT / "docs" / "core_cleaning_log.md").read_text(encoding="utf-8").splitlines()
    assert "32,017" in lines[27]
