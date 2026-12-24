"""Simulation player page (Phase 2).

Offline view for one strategy or for two strategies side by side.
Reads mock data from data/processed/ and results/ only. All paths and sizes
come from config.yaml. A missing file shows its path and owner role from
config.yaml -> owners, without a traceback.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.viz import player, player_chart, player_data, theme  # noqa: E402

st.set_page_config(page_title="Ignisight — Simulation", page_icon=":material/local_fire_department:", layout="wide")
player.render_sidebar_nav()

root = player.project_root()
root_str = str(root)
try:
    cfg = player_data.load_config(root_str)
except player.MissingFileError as exc:
    theme.render_page_header(
    "Simulation player",
    "Step-by-step replay of fire spread, unit movement, and live burned-cell counts.",
)
    st.error(str(exc))
    st.stop()

_notice = player.data_source_notice(root)
if _notice:
    st.warning(_notice)

# --------------------------------------------------------------------------
# Session state defaults (slider, play/pause, speed and widgets stay in sync)
# --------------------------------------------------------------------------
n_steps = int(cfg["time"]["n_steps"])
step_minutes = int(cfg["time"]["step_minutes"])
cell_size_m = float(cfg["grid"]["cell_size_m"])
seeds = [int(s) for s in cfg["runs"]["seeds"]]
speed_choices = player.speed_names(cfg)
state = st.session_state
state.setdefault("sim_mode", "Single strategy")
state.setdefault("sim_seed", seeds[0])
_default_step = 0 if player.data_profile(cfg) == "mock" else min(48, max(0, n_steps // 3))
state.setdefault("sim_step", _default_step)
state.setdefault("sim_playing", False)
state.setdefault("sim_last_tick", None)
state.setdefault("sim_speed", speed_choices[0])
state.setdefault("sim_show_risk", True)
state.setdefault("sim_risk_opacity", float(cfg["player"]["risk_opacity_default"]))
state.setdefault("sim_show_wind", True)
state.setdefault("sim_show_paths", True)
state.setdefault("sim_show_firebreaks", True)
state.setdefault("sim_replan_jump", None)
state.setdefault("sim_explain_unit", 0)

# --------------------------------------------------------------------------
# Sidebar: strategy, seed, layers, play speed
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("Simulation player")
    st.radio("View", ["Single strategy", "Side by side"], key="sim_mode")
    mode = str(state["sim_mode"])
    if mode == "Single strategy":
        state.setdefault("sim_strategy", player.STRATEGIES[-1])
        st.selectbox("Strategy", player.STRATEGIES, key="sim_strategy")
    else:
        state.setdefault("sim_strategy_a", player.STRATEGIES[1])
        state.setdefault("sim_strategy_b", player.STRATEGIES[-1])
        st.selectbox("Left strategy", player.STRATEGIES, key="sim_strategy_a")
        st.selectbox("Right strategy", player.STRATEGIES, key="sim_strategy_b")
    st.selectbox("Seed", seeds, key="sim_seed")
    st.subheader("Layers")
    st.checkbox("Risk overlay", key="sim_show_risk")
    st.slider("Risk overlay opacity", min_value=0.0, max_value=1.0, step=0.05,
              key="sim_risk_opacity")
    st.checkbox("Wind arrow", key="sim_show_wind")
    st.checkbox("Unit paths", key="sim_show_paths")
    st.checkbox("Firebreaks", key="sim_show_firebreaks")
    st.selectbox("Play speed", speed_choices, key="sim_speed")

seed = int(state["sim_seed"])
if mode == "Single strategy":
    selected = [str(state["sim_strategy"])]
else:
    selected = [str(state["sim_strategy_a"]), str(state["sim_strategy_b"])]

# --------------------------------------------------------------------------
# Load mock data (cached). Missing files show path + owner, never a traceback.
# --------------------------------------------------------------------------
risk_map = None
wind = None
runs: dict[str, dict] = {}
try:
    risk_map = player_data.load_risk_map(root_str)
    wind = player_data.load_wind(root_str)
    for strategy in selected:
        if strategy not in runs:
            runs[strategy] = player_data.load_run(root_str, strategy, seed)
except player.MissingFileError as exc:
    theme.render_page_header(
    "Simulation player",
    "Step-by-step replay of fire spread, unit movement, and live burned-cell counts.",
)
    st.error(str(exc))
    st.stop()
except player.InvalidFileError as exc:
    theme.render_page_header(
    "Simulation player",
    "Step-by-step replay of fire spread, unit movement, and live burned-cell counts.",
)
    st.error(str(exc))
    st.stop()
except Exception as exc:  # keep tracebacks off the screen
    theme.render_page_header(
    "Simulation player",
    "Step-by-step replay of fire spread, unit movement, and live burned-cell counts.",
)
    st.error(f"Could not read the data files: {exc}")
    st.stop()

_ds_warn = player.data_sources_warning([runs[s] for s in selected if s in runs])
if _ds_warn:
    st.warning(_ds_warn)

event_lists = [runs[strategy]["replan_events"] for strategy in selected]
events = player.merge_replan_events(event_lists)
replan_labels = [option["label"] for option in player.replan_options(events)]
if state.get("sim_replan_jump") not in replan_labels:
    state["sim_replan_jump"] = None
state["_sim_replan_events"] = events


def _jump_to_replan() -> None:
    label = st.session_state.get("sim_replan_jump")
    new_step = player.jump_to_replan(st.session_state.get("_sim_replan_events", []), label)
    if new_step is not None:
        st.session_state["sim_step"] = int(new_step)
        st.session_state["sim_playing"] = False
        st.session_state["sim_last_tick"] = None


def _on_step_change() -> None:
    """Clear the replan choice after a manual slider move, so it can be picked again."""
    if st.session_state.get("sim_replan_jump") is not None:
        st.session_state["sim_replan_jump"] = None


def render_grid(strategy: str, run: dict, chart_key: str) -> None:
    st_step = max(0, min(int(st.session_state["sim_step"]), n_steps))
    frame = run["fire_state"][st_step]
    actions = run["unit_actions"]
    cooling = player.cooling_unit_ids(
        actions, st_step, int(cfg["units"]["n_units"]), int(cfg["units"]["cooldown_steps"])
    )
    wind_row = None
    if wind is not None and len(wind) > 0:
        wind_row = wind[min(st_step, len(wind) - 1)]

    st.markdown(f"#### {strategy}")
    fig = player_chart.build_grid_figure(
        frame=frame,
        risk_map=risk_map,
        wind_row=wind_row,
        unit_positions_hist=run["unit_positions"],
        step=st_step,
        cooling_ids=cooling,
        show_risk=bool(st.session_state["sim_show_risk"]),
        risk_opacity=float(st.session_state["sim_risk_opacity"]),
        show_wind=bool(st.session_state["sim_show_wind"]),
        show_paths=bool(st.session_state["sim_show_paths"]),
        show_firebreaks=bool(st.session_state["sim_show_firebreaks"]),
        trail_steps=int(cfg["player"]["trail_steps"]),
        wind_arrow_frac=float(cfg["player"]["wind_arrow_frac"]),
        height_px=int(cfg["player"]["grid_height_px"]),
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False}, key=chart_key)

    counters = player.grid_counters(frame, actions, st_step, cell_size_m)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Burned cells", f"{counters['burned_cells']:,}", delta=f"{counters['hectares']:,.1f} ha")
    c2.metric("Hectares", f"{counters['hectares']:,.1f}")
    c3.metric("Active fires", f"{counters['active_fires']:,}")
    c4.metric("Units active", f"{counters['units_active']:,}")
    if cooling:
        st.caption("Cooling down: " + ", ".join(f"unit {k}" for k in cooling))


def render_explainability(step: int) -> None:
    """Panel: selected unit's last decision at the current step, plus feature importance."""
    st.header("Explainability")
    if len(selected) > 1:
        if st.session_state.get("sim_explain_strategy") not in selected:
            st.session_state["sim_explain_strategy"] = selected[0]
        explain_strategy = st.selectbox("Strategy to explain", selected, key="sim_explain_strategy")
    else:
        explain_strategy = selected[0]
    n_units = int(cfg["units"]["n_units"])
    if st.session_state.get("sim_explain_unit") not in list(range(n_units)):
        st.session_state["sim_explain_unit"] = 0
    unit_id = st.selectbox("Unit", list(range(n_units)), key="sim_explain_unit")
    run = runs[explain_strategy]
    action = player.last_unit_action(run["unit_actions"], unit_id, step)
    sentence = player.explanation_sentence(action, cell_size_m, unit_id=unit_id, step=step)
    st.markdown(f"**Last decision at step {step}, strategy `{explain_strategy}`**")
    st.markdown(sentence)
    if action is not None and all(
        key in action and action.get(key) is not None for key in player.EXPLANATION_FIELDS
    ):
        try:
            tr, tc = action["target"]
            target_txt = f"({int(tr)},{int(tc)})"
        except (TypeError, ValueError):
            target_txt = "n/a"
        details = (
            f"action: **{action['action']}** | target: **{target_txt}** | "
            f"risk_score: **{float(action['risk_score']):.2f}** | "
            f"wind_alignment: **{float(action['wind_alignment']):.1f}** | "
            f"distance: **{float(action['distance']):.0f} m**"
        )
        st.markdown(details)
    elif action is not None:
        missing = [key for key in player.EXPLANATION_FIELDS if key not in action or action.get(key) is None]
        st.markdown("Missing fields: " + ", ".join(missing))

    with st.expander("Feature importance (same chart as Data and Risk)"):
        st.markdown("See the full model panel on the [Data and Risk page](Data_and_Risk).")
        metrics_rel = player.processed_rel(cfg, "model_metrics.json")
        try:
            metrics = player_data.load_json(root_str, metrics_rel)
        except player.InvalidFileError as exc:
            st.error(str(exc))
            metrics = None
            metrics_invalid = True
        else:
            metrics_invalid = False
        if not metrics_invalid and metrics is None:
            owner = player.owner_for(cfg, metrics_rel)
            st.error(f"file missing: {metrics_rel} (owner: {owner})")
        elif not metrics_invalid:
            fig_fi = player_chart.build_feature_importance_figure(metrics)
            if fig_fi is None:
                st.caption("No feature importance data in model_metrics.json.")
            else:
                st.plotly_chart(
                    fig_fi, use_container_width=True,
                    config={"displayModeBar": False}, key="sim_feature_importance",
                )


theme.render_page_header(
    "Simulation player",
    "Step-by-step replay of fire spread, unit movement, and live burned-cell counts.",
)

_scenario_id = None
for _run in runs.values():
    _scenario_id = player.run_scenario_id(_run)
    if _scenario_id is not None:
        break
st.caption(player.scenario_caption(cfg, _scenario_id))

delay_ms = player.play_delay_ms(cfg, str(state["sim_speed"]))
run_every = f"{delay_ms}ms" if state.get("sim_playing") else None


@st.fragment(run_every=run_every)
def player_body() -> None:
    ss = st.session_state
    playing = bool(ss.get("sim_playing", False))

    # Auto-advance while playing. The elapsed check keeps slider moves from
    # also jumping a step in the same moment.
    if playing:
        now = time.monotonic()
        last = ss.get("sim_last_tick")
        if last is None or (now - float(last)) * 1000.0 >= delay_ms:
            ss["sim_last_tick"] = now
            current = int(ss.get("sim_step", 0))
            if current >= n_steps:
                ss["sim_playing"] = False
                playing = False
            else:
                ss["sim_step"] = player.advance_step(current, n_steps)
                ss["sim_replan_jump"] = None
                if int(ss["sim_step"]) >= n_steps:
                    ss["sim_playing"] = False
                    playing = False

    ctrl_play, ctrl_clock, ctrl_burned, ctrl_seed = st.columns([1.1, 1.8, 1.4, 0.9])
    with ctrl_play:
        if st.button(
            "Pause" if playing else "Play",
            icon=":material/pause:" if playing else ":material/play_arrow:",
            key="sim_play_button",
            type="primary",
            use_container_width=True,
        ):
            ss["sim_playing"] = not playing
            ss["sim_last_tick"] = time.monotonic()
            st.rerun()
    step = max(0, min(int(ss.get("sim_step", 0)), n_steps))
    with ctrl_clock:
        st.markdown(
            f'<div class="ign-sim-bar">'
            f'<div class="ign-clock">{player.step_to_clock(step, step_minutes)}</div>'
            f'<div class="ign-clock-sub">Step {step} of {n_steps}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with ctrl_burned:
        _lead_run = runs[selected[0]]
        _lead_cnt = player.grid_counters(
            _lead_run["fire_state"][step], _lead_run["unit_actions"], step, cell_size_m
        )
        st.markdown(
            f'<div class="ign-sim-bar">'
            f'<div class="ign-clock">{_lead_cnt["burned_cells"]:,} cells</div>'
            f'<div class="ign-clock-sub">Burned ({selected[0]})</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with ctrl_seed:
        st.markdown(
            f'<div class="ign-sim-bar">'
            f'<div class="ign-clock">#{seed}</div>'
            f'<div class="ign-clock-sub">Seed</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    # Time slider, shared by both grids in side-by-side mode.
    st.slider("Time step (10 min per step)", min_value=0, max_value=n_steps, step=1,
              key="sim_step", on_change=_on_step_change)

    # Replan mini timeline under the slider, then the jump selectbox.
    timeline = player_chart.build_replan_timeline(
        events, n_steps, step, int(cfg["player"]["timeline_height_px"])
    )
    st.plotly_chart(timeline, use_container_width=True,
                    config={"displayModeBar": False}, key="sim_replan_timeline")
    if replan_labels:
        st.selectbox(
            "Jump to replan event",
            replan_labels,
            index=None,
            placeholder="Pick a replan event to jump there",
            key="sim_replan_jump",
            on_change=_jump_to_replan,
        )
    else:
        st.caption("No replan events for this strategy.")

    if mode == "Single strategy":
        render_grid(selected[0], runs[selected[0]], "sim_grid_single")
    else:
        left, right = st.columns(2)
        with left:
            render_grid(selected[0], runs[selected[0]], "sim_grid_left")
        with right:
            render_grid(selected[1], runs[selected[1]], "sim_grid_right")

    render_explainability(step)


player_body()
