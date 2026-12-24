"""Adaptability page.

Wind-shift scenario, two strategies side by side, burned area over time,
replan markers on the curve. Metrics before and after the shift step
(from config): burned cells gained and active fires, per window.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.viz import player, player_data, theme  # noqa: E402

ROOT = player.project_root()


def _mock_data_banner() -> None:
    notice = player.data_source_notice(ROOT)
    if notice:
        st.warning(notice)


st.set_page_config(page_title="Ignisight — Adaptability", page_icon=":material/air:", layout="wide")
player.render_sidebar_nav()
theme.render_page_header(
    "Adaptability",
    "Checks how strategies respond around a wind shift when present in the run.",
)

_mock_data_banner()

import json

cfg = player_data.load_config(str(ROOT))
n_steps = int(cfg["time"]["n_steps"])
st.caption(player.scenario_caption(cfg, player.profile_scenario_id(ROOT, cfg)))
scenario_cfg = cfg.get("scenario") or {}
shift_step = int(scenario_cfg.get("wind_shift_step", cfg["wind"]["shift_step"]))
shift_angle = float(scenario_cfg.get("wind_shift_deg", cfg["wind"]["shift_angle_deg"]))
seeds = [int(s) for s in cfg["runs"]["seeds"]]

with st.sidebar:
    st.header("Adaptability")
    strategy_a = st.selectbox("Left strategy", player.STRATEGIES, index=1)
    strategy_b = st.selectbox("Right strategy", player.STRATEGIES, index=3)

# Refuse to start when the active profile misses the files this page needs.
player_data.require_items(str(ROOT), [
    f"results/burn_prob_{strategy_a}.npz",
    f"results/burn_prob_{strategy_b}.npz",
] + [
    f"results/{s}_{seed}.npz" for s in (strategy_a, strategy_b) for seed in seeds
])

# Load burn_prob data if available
bp_paths = {}
for s in [strategy_a, strategy_b]:
    try:
        bp_paths[s] = player_data.load_burn_prob(str(ROOT), s)
    except player.MissingFileError:
        pass
    except player.InvalidFileError as exc:
        st.error(str(exc))

# Compute burned area over time for each strategy
st.sidebar.header("Shift parameters")
st.sidebar.caption(f"Shift step: {shift_step}")
st.sidebar.caption(f"Shift angle: {shift_angle:.1f}°")

# Warning when run data_sources is missing or not all core.
_ds_runs = []
for _s in (strategy_a, strategy_b):
    try:
        _ds_runs.append(player_data.load_run(str(ROOT), _s, seeds[0]))
    except Exception:  # noqa: BLE001
        pass
_ds_warn = player.data_sources_warning(_ds_runs)
if _ds_warn:
    st.warning(_ds_warn)

# Caption: injected wind shift only when the run wind actually turns.
_shift_detected = False
for _s in (strategy_a, strategy_b):
    try:
        _run = player_data.load_run(str(ROOT), _s, seeds[0])
    except Exception:  # noqa: BLE001
        continue
    _wind = _run.get("wind_schedule") if isinstance(_run, dict) else None
    if _wind is None:
        try:
            _wind = player_data.load_wind(str(ROOT))
        except Exception:  # noqa: BLE001
            _wind = None
    if _wind is not None and player.wind_shift_in_run(
            _wind, shift_step, shift_angle):
        _shift_detected = True
        break
if not _shift_detected:
    st.info("This scenario has no wind shift, so adaptability is not demonstrated here")

# Injected wind shift (what-if) from teammate wind_override outputs (read only).
_wo_base = ROOT.parent / "fireline" / "outputs" / "wind_override"
_wo_summary_path = _wo_base / "summary.csv"
_wo_wind_path = _wo_base / "wind_schedule.csv"
if _wo_summary_path.exists() and _wo_wind_path.exists():
    try:
        _wo_wind = pd.read_csv(_wo_wind_path)
        _wo_step = int(_wo_wind["shift_step"].iloc[0])
        _wo_angle = float(_wo_wind["shift_deg"].iloc[0])
        st.caption(f"Injected wind shift (what-if), not an organizer scenario (step {_wo_step}, angle {_wo_angle:.1f}°)")
        _wo_summary = pd.read_csv(_wo_summary_path)
        _show_cols = ["strategy", "seeds", "burned_mean", "burned_std",
                      "burned_gained_before_72", "burned_gained_after_72",
                      "not_contained_rate", "replan_events_mean"]
        _show_cols = [c for c in _show_cols if c in _wo_summary.columns]
        st.dataframe(_wo_summary[_show_cols], use_container_width=True)
        # Containment sentence
        if "not_contained_rate" in _wo_summary.columns and "strategy" in _wo_summary.columns:
            _parts = [f"{r['strategy']} contained the fire in {1.0 - float(r['not_contained_rate']):.0%} of seeds"
                      for _, r in _wo_summary.iterrows()]
            st.markdown("Containment: " + "; ".join(_parts) + ".")
        # Burned area after the shift sentence
        if "burned_gained_after_72" in _wo_summary.columns:
            _after = _wo_summary.set_index("strategy")["burned_gained_after_72"]
            _stds = _wo_summary.set_index("strategy")["burned_std"] if "burned_std" in _wo_summary.columns else None
            _gap = float(_after.max() - _after.min())
            _spread = float(_stds.max()) if _stds is not None else 0.0
            if _gap <= _spread:
                _sent = "Burned area after the shift: no clear difference between strategies."
            else:
                _best = _after.idxmin()
                _worst = _after.idxmax()
                _sent = (f"Burned area after the shift: {_best} gained {_after[_best]:.1f} cells "
                         f"vs {_worst} {_after[_worst]:.1f} cells.")
            # Replanning help?
            _replan_helps = False
            for _s in list(_after.index):
                _base = _s.replace("_replanning", "")
                if _base in _after.index and _base != _s:
                    if float(_after[_s]) < float(_after[_base]) - _spread:
                        _replan_helps = True
            if not _replan_helps and any("replan" in str(s) for s in _after.index):
                _sent += " Replanning does not help."
            st.markdown(_sent)
    except Exception as _exc:  # noqa: BLE001
        st.caption(f"Could not read wind_override outputs: {_exc}")

# Burned area over time curves
fig = go.Figure()
for strategy in [strategy_a, strategy_b]:
    try:
        bp = bp_paths.get(strategy)
        if bp:
            snap_steps = bp["snapshot_steps"]
            bp_vals = bp["burn_prob"]
        else:
            # compute from run files
            bp_vals = []
            for seed in seeds:
                try:
                    run = player_data.load_run(str(ROOT), strategy, seed)
                except player.MissingFileError:
                    continue
                except player.InvalidFileError as exc:
                    st.error(str(exc))
                    continue
                fs = run["fire_state"]
                counts = np.array([(fs[t] == 2).sum() for t in range(fs.shape[0])], dtype=float)
                bp_vals.append(counts)
            if bp_vals:
                bp_vals = np.array(bp_vals)
            else:
                continue
            snap_steps = np.arange(n_steps + 1)
        # Interpolate to all steps
        arr = np.array(bp_vals)
        mean = arr.mean(axis=0) if arr.ndim == 2 else arr[0]
        std = arr.std(axis=0, ddof=1) if arr.ndim == 2 and arr.shape[0] > 1 else np.zeros_like(mean) if arr.ndim == 2 else np.zeros(n_steps + 1)
        # Plot against snapshot steps
        fig.add_trace(go.Scatter(
            x=list(snap_steps), y=mean, mode="lines", name=strategy,
            line=dict(color=theme.strategy_color(strategy), width=2.5),
        ))
        if arr.ndim == 2 and arr.shape[0] > 1:
            fig.add_trace(go.Scatter(
                x=list(snap_steps), y=mean + std, mode="lines", line=dict(width=0),
                showlegend=False, hoverinfo="skip",
            ))
            fig.add_trace(go.Scatter(
                x=list(snap_steps), y=mean - std, mode="lines", line=dict(width=0),
                fill="tonexty", showlegend=False, hoverinfo="skip",
            ))
    except Exception as e:
        st.sidebar.caption(f"Error computing {strategy}: {e}")

if _shift_detected:
    theme.style_plotly(fig, height=440, margin=dict(l=54, r=18, t=28, b=46))
    fig.update_layout(xaxis_title="Step", yaxis_title="Burned cells")
    st.plotly_chart(fig, use_container_width=True)

# Metrics before and after wind-shift step from config

def _compute_metrics(strategy_label: str) -> dict | None:
    """Compute burned cells gained and active fires before/after wind shift."""
    fire_states = []
    try:
        for seed in seeds:
            run_path = ROOT / player.results_rel(cfg, f"{strategy_label}_{seed}.npz")
            if not run_path.exists():
                continue
            try:
                run = player_data.load_run(str(ROOT), strategy_label, seed)
            except player.InvalidFileError as exc:
                st.error(str(exc))
                return None
            fire_states.append(run["fire_state"])
    except player.MissingFileError as exc:
        st.caption(str(exc))
        return None
    return player.shift_window_metrics(fire_states, shift_step, n_steps)


def _render_shift_metrics() -> None:
    st.header("Metrics around wind shift")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader(f"Strategy A ({strategy_a})")
        m_a = _compute_metrics(strategy_a)
        if m_a:
            st.metric("Burned cells gained (before shift)", f"{m_a['gained_before']:.1f}")
            st.metric("Burned cells gained (after shift)", f"{m_a['gained_after']:.1f}")
            st.metric("Active fires (before shift, mean)", f"{m_a['active_before']:.1f}")
            st.metric("Active fires (after shift, mean)", f"{m_a['active_after']:.1f}")
    with col2:
        st.subheader(f"Strategy B ({strategy_b})")
        m_b = _compute_metrics(strategy_b)
        if m_b:
            st.metric("Burned cells gained (before shift)", f"{m_b['gained_before']:.1f}")
            st.metric("Burned cells gained (after shift)", f"{m_b['gained_after']:.1f}")
            st.metric("Active fires (before shift, mean)", f"{m_b['active_before']:.1f}")
            st.metric("Active fires (after shift, mean)", f"{m_b['active_after']:.1f}")


if _shift_detected:
    _render_shift_metrics()
else:
    with st.expander(f"split at step {shift_step}, not a wind change"):
        _render_shift_metrics()

# Replan events
st.header("Replan events")
replan_data = {}
for strategy in [strategy_a, strategy_b]:
    try:
        run = player_data.load_run(str(ROOT), strategy, seeds[0])
    except player.MissingFileError:
        continue
    except player.InvalidFileError as exc:
        st.error(str(exc))
        continue
    replan_data[strategy] = run.get("replan_events", [])

# Show replan events in timeline
for strategy, events in replan_data.items():
    st.subheader(f"{strategy} replan events")
    if events:
        for step, reason in events:
            st.caption(f"Step {step}: {reason}")
    else:
        st.caption("No replan events")