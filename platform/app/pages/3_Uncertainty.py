"""Uncertainty page.

burn_prob map with snapshot-aligned slider, line-only contour overlays at
25%, 50%, and 75%, and optional unit target markers plotted on top of the map.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.viz import player, player_data, theme  # noqa: E402

ROOT = player.project_root()

# High-contrast line-only contour styles visible on both YlOrRd heatmap and dark legend.
CONTOUR_STYLES = (
    (0.25, "#0EA5E9", "dot", 2.4, "25% contour"),
    (0.50, "#D946EF", "dash", 2.4, "50% contour"),
    (0.75, "#FFFFFF", "solid", 2.6, "75% contour"),
)


def _mock_data_banner() -> None:
    notice = player.data_source_notice(ROOT)
    if notice:
        st.warning(notice)


def _owner_message(rel: str) -> None:
    cfg = player_data.load_config(str(ROOT))
    owner = player.owner_for(cfg, rel)
    st.error(f"file missing: {rel} (owner: {owner})")


def snapshot_index(steps: np.ndarray, step: int) -> int:
    """Return the index in snapshot_steps closest to step."""
    steps = np.asarray(steps)
    idx = int(np.searchsorted(steps, step, side="right") - 1)
    idx = max(0, min(idx, len(steps) - 1))
    return idx


st.set_page_config(page_title="Ignisight — Uncertainty", page_icon=":material/analytics:", layout="wide")
player.render_sidebar_nav()
theme.render_page_header(
    "Uncertainty",
    "Monte Carlo burn probability with 25%, 50%, and 75% contours over time",
)

_mock_data_banner()

cfg = player_data.load_config(str(ROOT))
n_steps = int(cfg["time"]["n_steps"])
st.caption(player.scenario_caption(cfg, player.profile_scenario_id(ROOT, cfg)))
step_minutes = int(cfg["time"]["step_minutes"])

with st.sidebar:
    st.header("Uncertainty")
    strategy = st.selectbox("Strategy", player.STRATEGIES)
    seed = st.selectbox("Seed", [int(s) for s in cfg["runs"]["seeds"]])
    show_targets = st.checkbox("Show unit targets", value=False)

# Refuse to start when the active profile misses the files this page needs.
player_data.require_items(str(ROOT), [f"results/burn_prob_{strategy}.npz"])

# Load burn_prob for the active data_profile
try:
    bp_data = player_data.load_burn_prob(str(ROOT), strategy)
except (player.MissingFileError, player.InvalidFileError) as exc:
    st.error(str(exc))
    st.stop()
burn_prob = bp_data["burn_prob"]
snap_steps = bp_data["snapshot_steps"]
st.caption(f"Strategy: {strategy}; seeds: {', '.join(str(s) for s in cfg['runs']['seeds'])}")

# Slider snapped strictly to available snapshot steps so displayed step == snapshot.
hour_steps = sorted(set(int(s) for s in snap_steps))
if not hour_steps:
    st.error("No snapshot steps found in burn_prob file.")
    st.stop()

_means = np.asarray(burn_prob).reshape(np.asarray(burn_prob).shape[0], -1).mean(axis=1)
_pass_idx = np.where(_means > 0.5)[0]
if len(_pass_idx):
    _target_default = int(snap_steps[int(_pass_idx[0])])
else:
    _target_default = int(snap_steps[-1])
_default_snap = min(hour_steps, key=lambda s: abs(s - _target_default))
if len(hour_steps) > 1:
    selected_step = st.select_slider(
        "Time step (snapshot interval)",
        options=hour_steps,
        value=_default_snap,
        format_func=lambda s: f"Step {s} ({player.step_to_clock(s, step_minutes)})",
    )
else:
    selected_step = hour_steps[0]

idx = snapshot_index(snap_steps, selected_step)
snap_step = int(snap_steps[idx])
bp_slice = burn_prob[idx]
size_r, size_c = bp_slice.shape
z_flipped = np.flipud(bp_slice)

# Optional load of unit targets so markers draw on top of the heatmap.
targets: list[tuple] = []
if show_targets:
    try:
        run = player_data.load_run(str(ROOT), strategy, seed)
    except (player.MissingFileError, player.InvalidFileError) as exc:
        st.error(str(exc))
    else:
        for a in list(run["unit_actions"]):
            if int(a["step"]) == snap_step and a.get("target") is not None:
                targets.append((a["unit_id"], a["target"], a["action"]))

# Plot burn_prob heatmap with line-only contours on top
fig = go.Figure()
fig.add_trace(go.Heatmap(
    z=z_flipped,
    x=list(range(size_c)),
    y=list(range(size_r)),
    zmin=0.0,
    zmax=1.0,
    colorscale="YlOrRd",
    showscale=True,
    colorbar=dict(
        title=dict(text="Burn prob", font=dict(color=theme.TEXT, size=13)),
        tickfont=dict(color=theme.TEXT, size=13),
    ),
    hovertemplate="row=%{customdata}, col=%{x}<br>burn_prob=%{z:.3f}<extra></extra>",
    customdata=np.flipud(np.broadcast_to(np.arange(size_r)[:, None], (size_r, size_c))),
    name="burn_prob",
))

# Line-only contours (coloring="none" keeps the YlOrRd heatmap completely visible)
for level, color, dash, width, label in CONTOUR_STYLES:
    fig.add_trace(go.Contour(
        z=z_flipped,
        x=list(range(size_c)),
        y=list(range(size_r)),
        contours=dict(start=level, end=level, size=1, coloring="none", showlabels=False),
        line=dict(color=color, width=width, dash=dash),
        showscale=False,
        hoverinfo="skip",
        showlegend=False,
        name=label,
    ))
    # Proxy legend entry so all three contour styles appear clearly in the legend.
    fig.add_trace(go.Scatter(
        x=[None],
        y=[None],
        mode="lines",
        line=dict(color=color, width=width, dash=dash),
        name=label,
        showlegend=True,
        hoverinfo="skip",
    ))

# Visible unit target markers on top of the heatmap and contours
if show_targets and targets:
    tx = [int(t[1][1]) for t in targets]
    ty = [(size_r - 1) - int(t[1][0]) for t in targets]
    tlabels = [f"U{t[0]}" for t in targets]
    thover = [f"Unit {t[0]}: {t[2]} at ({int(t[1][0])}, {int(t[1][1])})" for t in targets]
    fig.add_trace(go.Scatter(
        x=tx,
        y=ty,
        mode="markers+text",
        marker=dict(
            symbol="x",
            size=12,
            color="#38BDF8",
            line=dict(color="#0F1115", width=1.6),
        ),
        text=tlabels,
        textposition="top center",
        textfont=dict(color="#FFFFFF", size=11),
        hovertext=thover,
        hoverinfo="text",
        name="Unit targets",
        showlegend=True,
    ))

fig.update_layout(
    height=620,
    margin=dict(l=12, r=12, t=42, b=12),
    paper_bgcolor=theme.CARD_BG,
    plot_bgcolor=theme.CARD_BG,
    font=dict(color=theme.TEXT, size=13),
    legend=dict(
        orientation="h",
        yanchor="bottom", y=1.01,
        xanchor="left", x=0,
        bgcolor="rgba(0,0,0,0)",
        font=dict(color=theme.TEXT, size=13),
    ),
    xaxis=dict(range=[-0.5, size_c - 0.5], showgrid=False, zeroline=False,
               showticklabels=False, constrain="domain"),
    yaxis=dict(range=[-0.5, size_r - 0.5], showgrid=False, zeroline=False,
               showticklabels=False, scaleanchor="x", scaleratio=1, constrain="domain"),
)
st.plotly_chart(fig, use_container_width=True)

st.caption(f"Snapshot step: {snap_step} ({player.step_to_clock(snap_step, step_minutes)})")

if show_targets:
    if targets:
        st.subheader(f"Unit targets at step {snap_step}")
        for uid, target, action in targets:
            st.caption(f"Unit {uid}: {action} at ({int(target[0])}, {int(target[1])})")
    else:
        st.caption(f"No unit actions at step {snap_step}.")
