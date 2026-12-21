"""Pure helper tests for the Phase 2 simulation player.

Covers step-to-clock, hectares from burned cells, the 4-state colour map,
wind arrow angle, jump-to-replan, cooling units, grid counters and trails.
All numbers come from config.yaml. The plotly chart builder itself is
exercised by the AppTest page tests (the page builds the figure every run).
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.viz import player  # noqa: E402


def _cfg():
    return player.load_config(ROOT)


# --------------------------------------------------------------------------
# Step-to-clock
# --------------------------------------------------------------------------
def test_step_to_clock_uses_step_minutes_from_config():
    cfg = _cfg()
    minutes = int(cfg["time"]["step_minutes"])
    n_steps = int(cfg["time"]["n_steps"])
    assert player.step_to_clock(0, minutes) == "00:00"
    assert player.step_to_clock(1, minutes) == f"00:{minutes:02d}"
    steps_per_hour = 60 // minutes
    assert player.step_to_clock(steps_per_hour, minutes) == "01:00"
    assert player.step_to_clock(6 * steps_per_hour, minutes) == "06:00"
    total = n_steps * minutes
    assert player.step_to_clock(n_steps, minutes) == f"{total // 60:02d}:{total % 60:02d}"


# --------------------------------------------------------------------------
# Hectares from burned cells
# --------------------------------------------------------------------------
def test_hectares_from_burned_cells():
    cfg = _cfg()
    cell = float(cfg["grid"]["cell_size_m"])
    one_hectare_cells = int(round(player.SQUARE_METRES_PER_HECTARE / (cell ** 2)))
    assert player.hectares_from_cells(0, cell) == 0.0
    assert player.hectares_from_cells(one_hectare_cells, cell) == pytest.approx(1.0)
    n = int(cfg["grid"]["size"])
    assert player.hectares_from_cells(n, cell) == pytest.approx(n * cell * cell / 10_000.0)


# --------------------------------------------------------------------------
# Colour map and fixed legend
# --------------------------------------------------------------------------
def test_colour_map_has_all_four_states():
    legend = player.fire_legend()
    assert [item["key"] for item in legend] == ["unburnt", "burning", "burnt", "protected"]
    colours = [item["color"] for item in legend]
    assert len(set(colours)) == 4
    for colour in colours:
        assert isinstance(colour, str) and colour.startswith("#") and len(colour) == 7
    # The heatmap colourscale holds all four colours, one block per state value.
    scale_colours = {colour for _, colour in player.fire_colorscale()}
    assert set(colours) <= scale_colours
    # Each fire_state value maps to its own colour.
    state_colours = [player.state_color(value) for value in range(4)]
    assert state_colours == colours


# --------------------------------------------------------------------------
# Wind arrow angle
# --------------------------------------------------------------------------
def test_wind_arrow_angle_and_vector():
    assert player.wind_vector_rc(0) == pytest.approx((-1.0, 0.0))      # toward north
    assert player.wind_vector_rc(90) == pytest.approx((0.0, 1.0))     # toward east
    assert player.wind_vector_rc(180) == pytest.approx((1.0, 0.0))    # toward south
    assert player.wind_vector_rc(270) == pytest.approx((0.0, -1.0))   # toward west

    assert player.wind_arrow_angle(0) == pytest.approx(90.0)          # north = up
    assert player.wind_arrow_angle(90) == pytest.approx(0.0)          # east = right
    assert player.wind_arrow_angle(180) == pytest.approx(270.0)
    assert player.wind_arrow_angle(270) == pytest.approx(180.0)

    (x0, y0), (x1, y1) = player.wind_arrow_segment(0, 5.0, 5.0, 2.0)
    assert x1 == pytest.approx(x0)
    assert y1 - y0 == pytest.approx(2.0)
    (x0, y0), (x1, y1) = player.wind_arrow_segment(90, 5.0, 5.0, 2.0)
    assert y1 == pytest.approx(y0)
    assert x1 - x0 == pytest.approx(2.0)


# --------------------------------------------------------------------------
# Jump to replan
# --------------------------------------------------------------------------
def test_jump_to_replan_returns_event_step():
    events = [(30, "fire_jump"), (12, "wind_shift")]
    options = player.replan_options(events)
    assert [option["step"] for option in options] == [12, 30]
    assert options[0]["label"] == "Step 12 - wind_shift"
    assert player.jump_to_replan(events, options[0]["label"]) == 12
    assert player.jump_to_replan(events, options[1]["label"]) == 30
    assert player.jump_to_replan(events, None) is None
    assert player.jump_to_replan(events, "") is None
    assert player.jump_to_replan(events, "Step 99 - unknown") is None

    merged = player.merge_replan_events(
        [[(12, "wind_shift")], [(30, "fire_jump"), (12, "wind_shift")]]
    )
    assert merged == [(12, "wind_shift"), (30, "fire_jump")]


# --------------------------------------------------------------------------
# Counters, cooling units, trails, play step
# --------------------------------------------------------------------------
def test_counters_and_cooling_from_actions():
    cfg = _cfg()
    cell = float(cfg["grid"]["cell_size_m"])
    frame = np.zeros((4, 4), dtype=np.int8)
    frame[0, 0] = 1   # burning
    frame[1, 1] = 2   # burnt
    frame[2, 2] = 2   # burnt
    frame[3, 3] = 3   # protected
    actions = [
        {"unit_id": 0, "step": 0, "action": "move"},
        {"unit_id": 1, "step": 0, "action": "suppress"},
        {"unit_id": 2, "step": 1, "action": "firebreak"},
    ]
    counters = player.grid_counters(frame, actions, step=2, cell_size_m=cell)
    assert counters["burned_cells"] == 2
    assert counters["active_fires"] == 1
    assert counters["hectares"] == pytest.approx(player.hectares_from_cells(2, cell))
    assert counters["units_active"] == 3

    assert player.cooling_unit_ids(actions, step=0, n_units=4, cooldown_steps=1) == []
    assert player.cooling_unit_ids(actions, step=1, n_units=4, cooldown_steps=1) == [1]
    assert player.cooling_unit_ids(actions, step=2, n_units=4, cooldown_steps=1) == [2]
    assert player.cooling_unit_ids(actions, step=3, n_units=4, cooldown_steps=1) == []

    n_steps = int(cfg["time"]["n_steps"])
    assert player.advance_step(0, n_steps) == 1
    assert player.advance_step(n_steps - 1, n_steps) == n_steps
    assert player.advance_step(n_steps, n_steps) == n_steps

    positions = np.zeros((5, 2, 2), dtype=np.int16)
    positions[:, 0] = [1, 2]
    positions[:, 1] = [3, 4]
    trails = player.unit_trails(positions, step=4, trail_steps=2)
    assert len(trails) == 2
    assert trails[0].shape == (3, 2)
    assert trails[0][0].tolist() == [1.0, 2.0]


# --------------------------------------------------------------------------
# Missing file owner lookup (same rule as the contract)
# --------------------------------------------------------------------------
def test_owner_lookup_matches_config():
    cfg = _cfg()
    assert player.owner_for(cfg, "results/risk_7.npz") == "Simulation engineer"
    assert player.owner_for(cfg, player.processed_rel(cfg, "risk_map.npy")) == "ML lead"
    assert player.owner_for(cfg, player.results_rel(cfg, "leaderboard.csv")) == "Agents lead"
    assert player.owner_for(cfg, "config.yaml") == "Integration"
    err = player.MissingFileError("results/x.npz", "Agents lead")
    assert str(err) == "file missing: results/x.npz (owner: Agents lead)"


# --------------------------------------------------------------------------
# Chart layers, fixed legend, firebreak outline, wind arrow, replan timeline
# --------------------------------------------------------------------------
def test_chart_layers_legend_outline_wind_and_timeline():
    import plotly.graph_objects as go
    from src.viz import player_chart

    cfg = _cfg()
    size, n_units, n_steps = 8, 2, 4
    frame = np.zeros((size, size), dtype=np.int8)
    frame[0, 0] = 1  # burning
    frame[1, 1] = 2  # burnt
    frame[2, 2] = 3  # firebreak
    risk = np.zeros((size, size), dtype=np.float32)
    risk[3, 3] = 0.5
    positions = np.zeros((n_steps + 1, n_units, 2), dtype=np.int16)
    for k in range(n_units):
        positions[:, k] = [size - 2 - k, 1 + k]
    step = 2
    actions = [{"unit_id": 0, "step": 1, "action": "suppress"}]
    cooling = player.cooling_unit_ids(actions, step, n_units, int(cfg["units"]["cooldown_steps"]))
    assert cooling == [0]

    base = dict(
        frame=frame, risk_map=risk, wind_row=np.array([20.0, 90.0]),
        unit_positions_hist=positions, step=step, cooling_ids=cooling,
        trail_steps=int(cfg["player"]["trail_steps"]),
        wind_arrow_frac=float(cfg["player"]["wind_arrow_frac"]),
        height_px=int(cfg["player"]["grid_height_px"]),
    )
    off = player_chart.build_grid_figure(
        **base, show_risk=False, risk_opacity=0.0, show_wind=False,
        show_paths=False, show_firebreaks=False,
    )
    legend_names = [trace.name for trace in off.data if trace.showlegend]
    assert legend_names == [player.STATE_LABELS[key] for key in player.LEGEND_ORDER]
    assert len(off.layout.shapes) == 0

    on = player_chart.build_grid_figure(
        **base, show_risk=True, risk_opacity=0.5, show_wind=True,
        show_paths=True, show_firebreaks=True,
    )
    heatmaps = [trace for trace in on.data if isinstance(trace, go.Heatmap)]
    assert any(trace.opacity == pytest.approx(0.5) for trace in heatmaps), "risk overlay opacity"
    assert len(on.layout.shapes) == 1, "firebreak outline missing"
    assert on.layout.shapes[0].line.color == "#000000"
    assert [a for a in on.layout.annotations if getattr(a, "showarrow", False)], "wind arrow missing"
    units = [t for t in on.data if isinstance(t, go.Scatter) and t.name == "units"]
    assert len(units) == 1
    symbols = list(units[0].marker.symbol)
    assert symbols[0] == "diamond" and "circle" in symbols  # cooling unit marked
    paths = [t for t in on.data if isinstance(t, go.Scatter) and t.mode == "lines+markers"
             and not t.showlegend]
    assert len(paths) == n_units, "unit paths missing"

    timeline = player_chart.build_replan_timeline(
        [(4, "fire_jump"), (2, "wind_shift")], n_steps, 3,
        int(cfg["player"]["timeline_height_px"]),
    )
    markers = [t for t in timeline.data if t.mode and "markers" in t.mode]
    assert list(markers[0].x) == [2, 4]
    assert float(timeline.layout.shapes[0].x0) == pytest.approx(3.0)


def test_shift_window_metrics_before_and_after():
    n_steps, shift = 4, 2

    def frames(specs):
        out = np.zeros((n_steps + 1, 2, 2), dtype=np.int8)
        for step, (n_burned, n_burning) in enumerate(specs):
            out[step].flat[:n_burned] = 2
            out[step].flat[n_burned:n_burned + n_burning] = 1
        return out

    run_a = frames([(0, 1), (1, 1), (2, 1), (3, 0), (4, 0)])
    run_b = frames([(0, 0), (0, 2), (2, 1), (2, 0), (4, 0)])
    metrics = player.shift_window_metrics([run_a, run_b], shift, n_steps)
    assert metrics["gained_before"] == pytest.approx(0.5)
    assert metrics["gained_after"] == pytest.approx(2.0)
    assert metrics["active_before"] == pytest.approx(1.0)
    assert metrics["active_after"] == pytest.approx(1.0 / 3.0)
    assert player.shift_window_metrics([], shift, n_steps) is None


def test_last_unit_action_and_explanation_sentences():
    actions = [
        {"unit_id": 2, "step": 5, "action": "move", "target": [10, 12],
         "risk_score": 0.806, "wind_alignment": 0.94, "distance": 300.0},
        {"unit_id": 2, "step": 6, "action": "suppress", "target": [11, 13],
         "risk_score": 0.5, "wind_alignment": 0.0, "distance": 0.0},
        {"unit_id": 2, "step": 7, "action": "firebreak", "target": [12, 14],
         "risk_score": 0.4, "wind_alignment": -0.5, "distance": 0.0},
    ]
    move = player.last_unit_action(actions, 2, 5)
    assert move is actions[0]
    assert player.last_unit_action(actions, 1, 5) is None
    assert player.last_unit_action(actions, 2, 9) is None

    assert player.explanation_sentence(move, 100.0, unit_id=2, step=5) == (
        "Unit 2 went to (10,12): risk 0.81, wind alignment 0.9, 3 cells away."
    )
    suppress = player.explanation_sentence(actions[1], 100.0, unit_id=2, step=6)
    assert suppress.startswith("Unit 2 went to (11,13) and suppressed:")
    assert "0 cells away." in suppress
    firebreak = player.explanation_sentence(actions[2], 100.0, unit_id=2, step=7)
    assert firebreak.startswith("Unit 2 went to (12,14) and built a firebreak:")
    assert "0 cells away." in firebreak


def test_explanation_sentence_no_action_and_missing_field():
    assert player.explanation_sentence(None, 100.0, unit_id=2, step=9) == (
        "No action for unit 2 at step 9."
    )
    incomplete = {"unit_id": 2, "step": 5, "action": "move", "target": [10, 12],
                  "risk_score": 0.8, "distance": 300.0}
    sentence = player.explanation_sentence(incomplete, 100.0)
    assert "incomplete" in sentence and "missing wind_alignment" in sentence
    bad_target = dict(incomplete, wind_alignment=0.1, target=[10])
    assert "invalid target" in player.explanation_sentence(bad_target, 100.0)
