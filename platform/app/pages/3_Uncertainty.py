"""Uncertainty page.

burn_prob map with hour slider (snapshots from config).
Contour lines at 25, 50, 75 percent.
Optional overlay of unit targets from unit_actions.
Strategy and seed picker.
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
    "Monte Carlo burn probability with 25%, 50%, and 75% contours over time.",
)

_mock_data_banner()

cfg = player_data.load_config(str(ROOT))
n_steps = int(cfg["time"]["n_steps"])
st.caption(player.scenario_caption(cfg, player.profile_scenario_id(ROOT, cfg)))
step_minutes = int(cfg["time"]["step_minutes"])
snap_every = int(cfg["monte_carlo"]["snapshot_every"])
snapshot_steps = list(range(0, n_steps + 1, snap_every))
if snapshot_steps[-1] != n_steps:
    snapshot_steps = snapshot_steps + [n_steps]
snapshot_steps = sorted(set(snapshot_steps))

with st.sidebar:
    st.header("Uncertainty")
    strategy = st.selectbox("Strategy", player.STRATEGIES)
    seed = st.selectbox("Seed", [int(s) for s in cfg["runs"]["seeds"]])
    show_targets = st.checkbox("Show unit targets", value=False)

# Refuse to start when the active profile misses the files this page needs.
player_data.require_items(str(ROOT), [f"results/burn_prob_{strategy}.npz"])

# Load burn_prob for the active data_profile
bp_rel = player.results_rel(cfg, f"burn_prob_{strategy}.npz")
try:
    bp_data = player_data.load_burn_prob(str(ROOT), strategy)
except (player.MissingFileError, player.InvalidFileError) as exc:
    st.error(str(exc))
    st.stop()
burn_prob = bp_data["burn_prob"]
snap_steps = bp_data["snapshot_steps"]

# Hour slider
hour_steps = sorted(set(int(s) for s in snap_steps))
hour_labels = [f"Step {s} ({player.step_to_clock(s, step_minutes)})" for s in hour_steps]

_default_u_step = 0 if player.data_profile(cfg) == "mock" else min(48, max(0, n_steps // 3))
selected_step = st.slider("Time step", min_value=0, max_value=n_steps, value=_default_u_step, step=1)
idx = snapshot_index(snap_steps, selected_step)

bp_slice = burn_prob[idx]

# Plot burn_prob with contours
fig = go.Figure()
fig.add_trace(go.Heatmap(
    z=np.flipud(bp_slice),
    x=list(range(bp_slice.shape[1])),
    y=list(range(bp_slice.shape[0])),
    zmin=0.0,
    zmax=1.0,
    colorscale="YlOrRd",
    showscale=True,
    hoverinfo="skip",
    name="burn_prob",
))

# Contour lines at 25, 50, 75 percent
for level in (0.25, 0.50, 0.75):
    fig.add_trace(go.Contour(
        z=np.flipud(bp_slice),
        x=list(range(bp_slice.shape[1])),
        y=list(range(bp_slice.shape[0])),
        contours=dict(start=level, end=level, size=1),
        line=dict(color="black", width=2),
        showscale=False,
        hoverinfo="skip",
        name=f"{int(level * 100)}%",
    ))

fig.update_layout(
    height=600,
    margin=dict(l=10, r=10, t=30, b=10),
    paper_bgcolor=theme.CARD_BG,
    plot_bgcolor=theme.CARD_BG,
    font=dict(color=theme.TEXT, size=13),
    xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, constrain="domain"),
    yaxis=dict(showgrid=False, zeroline=False, showticklabels=False,
               scaleanchor="x", scaleratio=1, constrain="domain"),
)
st.plotly_chart(fig, use_container_width=True)

st.caption(f"Snapshot step: {int(snap_steps[idx])} ({player.step_to_clock(int(snap_steps[idx]), step_minutes)})")

# Optional overlay of unit targets from unit_actions
if show_targets:
    run_rel = player.results_rel(cfg, f"{strategy}_{seed}.npz")
    try:
        run = player_data.load_run(str(ROOT), strategy, seed)
    except (player.MissingFileError, player.InvalidFileError) as exc:
        st.error(str(exc))
    else:
        actions = list(run["unit_actions"])
        # Show targets at the selected step
        targets = []
        for a in actions:
            if int(a["step"]) == selected_step:
                targets.append((a["unit_id"], a["target"], a["action"]))
        if targets:
            st.subheader("Unit targets at this step")
            for uid, target, action in targets:
                st.caption(f"Unit {uid}: {action} at {target}")
        else:
            st.caption("No unit actions at this step.")