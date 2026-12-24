"""Auto-play tests for the Phase 2 simulation player.

Covers step advance, stop at the last step, pause, and speed delay.
All steps and delays come from config.yaml.
"""
import sys
import time
from pathlib import Path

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


def test_auto_play_moves_slider_forward(mock_project, monkeypatch):
    cfg = _cfg(mock_project)
    n_steps = int(cfg["time"]["n_steps"])
    minutes = int(cfg["time"]["step_minutes"])
    assert player.advance_step(3, n_steps) == 4

    at = _app(
        mock_project,
        monkeypatch,
        sim_strategy="risk_firebreak",
        sim_step=3,
        sim_playing=True,
        sim_last_tick=None,
    )
    assert not at.exception, [e.message for e in at.exception]
    assert at.session_state["sim_step"] == 4
    assert _widget(at.slider, "sim_step").value == 4
    assert at.session_state["sim_playing"] is True
    assert any(player.step_to_clock(4, minutes) in md.value for md in at.markdown)


def test_auto_play_stops_at_last_step(mock_project, monkeypatch):
    cfg = _cfg(mock_project)
    n_steps = int(cfg["time"]["n_steps"])
    assert player.advance_step(n_steps - 1, n_steps) == n_steps
    assert player.advance_step(n_steps, n_steps) == n_steps
    assert player.advance_step(n_steps + 5, n_steps) == n_steps

    at = _app(
        mock_project,
        monkeypatch,
        sim_strategy="risk_firebreak",
        sim_step=n_steps - 1,
        sim_playing=True,
        sim_last_tick=None,
    )
    assert not at.exception, [e.message for e in at.exception]
    assert at.session_state["sim_step"] == n_steps
    assert _widget(at.slider, "sim_step").value == n_steps
    assert at.session_state["sim_playing"] is False


def test_pause_stops_auto_play(mock_project, monkeypatch):
    cfg = _cfg(mock_project)
    n_steps = int(cfg["time"]["n_steps"])
    # A future tick ensures the delay cannot elapse during slow AppTest startup.
    at = _app(
        mock_project,
        monkeypatch,
        sim_strategy="risk_firebreak",
        sim_step=2,
        sim_playing=True,
        sim_last_tick=time.monotonic() + 3600,
    )
    assert not at.exception
    assert at.session_state["sim_step"] == 2
    button = _widget(at.button, "sim_play_button")
    assert button.label == "Pause"

    button.click().run()
    assert not at.exception, [e.message for e in at.exception]
    assert at.session_state["sim_playing"] is False
    paused_step = int(at.session_state["sim_step"])
    assert _widget(at.button, "sim_play_button").label == "Play"

    # Even after the delay has passed, a paused player does not advance.
    at.session_state["sim_last_tick"] = time.monotonic() - 10.0
    at.run()
    assert not at.exception
    assert at.session_state["sim_step"] == paused_step
    assert paused_step < n_steps


def test_speed_changes_play_delay(mock_project, monkeypatch):
    cfg = _cfg(mock_project)
    names = player.speed_names(cfg)
    delays = [player.play_delay_ms(cfg, name) for name in names]
    assert len(names) >= 2
    assert all(isinstance(value, int) and value > 0 for value in delays)
    assert len(set(delays)) == len(delays), "each speed must give its own delay"
    assert delays[names.index("slow")] > delays[names.index("fast")]
    assert delays == [int(cfg["player"]["speed_delays_ms"][name]) for name in names]

    # The speed chosen in the sidebar is stored in session state.
    at = _app(mock_project, monkeypatch, sim_strategy="risk_firebreak",
              sim_speed="fast", sim_playing=False)
    assert not at.exception
    assert at.session_state["sim_speed"] == "fast"
    assert _widget(at.selectbox, "sim_speed").value == "fast"
