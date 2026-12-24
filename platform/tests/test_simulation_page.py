"""Streamlit AppTest tests for the Phase 2 simulation player page.

The page reads the session-scoped temp mock through FIRELINE_ROOT.
Covers every strategy, side-by-side mode, slider/clock/replan jump sync and
the missing-file message (path + owner role, no traceback).
"""
import shutil
import sys
from pathlib import Path

import pytest
import yaml
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.viz import player  # noqa: E402

PAGE = ROOT / "app" / "pages" / "2_Simulation.py"


def _widget(elements, key):
    for element in elements:
        if getattr(element, "key", None) == key:
            return element
    raise AssertionError(f"widget {key!r} not found")


def _cfg(root):
    return yaml.safe_load((Path(root) / "config.yaml").read_text(encoding="utf-8"))


def _app(root, monkeypatch, **session):
    monkeypatch.setenv("FIRELINE_ROOT", str(root))
    at = AppTest.from_file(str(PAGE), default_timeout=30)
    for key, value in session.items():
        at.session_state[key] = value
    return at.run()


@pytest.mark.parametrize("strategy", player.STRATEGIES)
def test_page_loads_for_each_strategy(mock_project, monkeypatch, strategy):
    at = _app(mock_project, monkeypatch, sim_mode="Single strategy", sim_strategy=strategy)
    assert not at.exception, [e.message for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    cfg = _cfg(mock_project)
    clock = player.step_to_clock(0, int(cfg["time"]["step_minutes"]))
    assert any(clock in md.value for md in at.markdown)
    assert any(strategy in md.value for md in at.markdown)
    assert len(at.metric) == 3  # Burned (cells & ha), Active fires, Units active
    slider = _widget(at.slider, "sim_step")
    assert slider.max == int(cfg["time"]["n_steps"])
    assert slider.value == 0


def test_page_side_by_side_shows_two_grids(mock_project, monkeypatch):
    at = _app(
        mock_project,
        monkeypatch,
        sim_mode="Side by side",
        sim_strategy_a="nearest",
        sim_strategy_b="risk_firebreak",
        sim_step=12,
    )
    assert not at.exception, [e.message for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    cfg = _cfg(mock_project)
    clock = player.step_to_clock(12, int(cfg["time"]["step_minutes"]))
    assert any(clock in md.value for md in at.markdown)
    assert any("nearest" in md.value for md in at.markdown)
    assert any("risk_firebreak" in md.value for md in at.markdown)
    assert len(at.metric) == 6  # two grids x three live counters
    assert len([s for s in at.slider if s.key == "sim_step"]) == 1  # one shared slider


def test_slider_clock_and_replan_jump_stay_in_sync(mock_project, monkeypatch):
    cfg = _cfg(mock_project)
    minutes = int(cfg["time"]["step_minutes"])
    first_seed = int(cfg["runs"]["seeds"][0])
    at = _app(mock_project, monkeypatch, sim_strategy="risk_firebreak", sim_seed=first_seed)
    assert not at.exception
    assert any(player.step_to_clock(0, minutes) in md.value for md in at.markdown)

    # Move the slider: clock and session state follow.
    _widget(at.slider, "sim_step").set_value(5).run()
    assert at.session_state["sim_step"] == 5
    assert any(player.step_to_clock(5, minutes) in md.value for md in at.markdown)

    # Pick a replan event: the slider (session step) jumps to that event step.
    jump = _widget(at.selectbox, "sim_replan_jump")
    assert jump.options, "mock risk_firebreak should have replan events"
    label = jump.options[0]
    expected_step = int(label.split()[1])
    jump.select(label).run()
    assert not at.exception, [e.message for e in at.exception]
    assert at.session_state["sim_step"] == expected_step
    assert _widget(at.slider, "sim_step").value == expected_step
    assert any(player.step_to_clock(expected_step, minutes) in md.value for md in at.markdown)

    # A manual slider move clears the replan choice, so the same event can jump again.
    _widget(at.slider, "sim_step").set_value(3).run()
    assert at.session_state["sim_step"] == 3
    assert at.session_state["sim_replan_jump"] is None
    _widget(at.selectbox, "sim_replan_jump").select(label).run()
    assert at.session_state["sim_step"] == expected_step


def test_missing_file_shows_path_and_owner_not_traceback(mock_project, tmp_path, monkeypatch):
    root = tmp_path / "missing_case"
    shutil.copytree(mock_project, root)
    cfg = _cfg(root)
    strategy = player.STRATEGIES[-1]  # page default
    seed = int(cfg["runs"]["seeds"][0])
    rel = player.results_rel(cfg, f"{strategy}_{seed}.npz")
    (root / rel).unlink()

    at = _app(root, monkeypatch, sim_mode="Single strategy", sim_strategy=strategy)
    assert not at.exception, "the page showed a traceback"
    messages = [e.value for e in at.error]
    assert messages, "no error message shown"
    text = " ".join(messages)
    assert "file missing" in text.lower()
    assert rel in text
    owner = player.owner_for(cfg, rel)
    assert "owner" in text.lower()
    assert owner.lower() in text.lower()


def test_missing_config_shows_integration_owner(tmp_path, monkeypatch):
    at = _app(tmp_path, monkeypatch)
    assert not at.exception, "the page showed a traceback"
    text = " ".join(e.value for e in at.error)
    assert "config.yaml" in text
    assert "Integration" in text


def test_explainability_panel_shows_unit_decision_at_step(mock_project, monkeypatch):
    at = _app(
        mock_project, monkeypatch,
        sim_mode="Single strategy", sim_strategy="risk_firebreak", sim_seed=7, sim_step=0, sim_explain_unit=1,
    )
    assert not at.exception, [e.message for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    md = " ".join(m.value for m in at.markdown)
    assert "Last decision at step 0" in md
    assert "Unit 1 went to" in md
    assert "risk " in md and "wind alignment" in md and "cells away" in md
    for field in ("action:", "target:", "risk_score:", "wind_alignment:", "distance:"):
        assert field in md


def test_explainability_panel_no_action_message(mock_project, monkeypatch):
    at = _app(
        mock_project, monkeypatch,
        sim_mode="Single strategy", sim_strategy="none", sim_step=0, sim_explain_unit=0,
    )
    assert not at.exception, [e.message for e in at.exception]
    md = " ".join(m.value for m in at.markdown)
    assert "No action for unit 0 at step 0." in md
