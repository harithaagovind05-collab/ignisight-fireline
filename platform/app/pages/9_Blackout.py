"""Blackout page — offline blind forecasts, dispatch plan, and CAL01 calibration.

Displays derived outputs produced offline by ``src/blackout/``:
- ``outputs/blackout/BLIND01.csv`` and ``outputs/blackout/BLIND02.csv``
- ``outputs/blackout/containment_plan.csv``
- ``platform/data/processed/validation_cal01.json``
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PLATFORM_ROOT = Path(__file__).resolve().parents[2]
if str(PLATFORM_ROOT) not in sys.path:
    sys.path.insert(0, str(PLATFORM_ROOT))

from src.viz import blackout_data, player  # noqa: E402

ROOT = player.project_root()


def _heatmap(
    grid: np.ndarray,
    title: str,
    colorscale: str = "YlOrRd",
    targets: Optional[pd.DataFrame] = None,
) -> go.Figure:
    """Create a 64x64 heatmap matching ``1_Data_and_Risk.py`` orientation."""
    size = int(grid.shape[0])
    coords = list(range(size))
    fig = go.Figure(
        data=go.Heatmap(
            z=np.flipud(grid),
            x=coords,
            y=coords,
            zmin=0.0,
            zmax=1.0,
            colorscale=colorscale,
            showscale=True,
            hovertemplate="col=%{x}, row_plot=%{y}, p=%{z:.3f}<extra></extra>",
        )
    )
    if targets is not None and not targets.empty:
        xs, ys, labels = [], [], []
        for _, rec in targets.iterrows():
            row, col = blackout_data.cell_id_to_row_col(rec["target_cell"], grid_size=size)
            xs.append(col)
            ys.append((size - 1) - row)
            labels.append(str(rec["unit_id"]))
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="markers+text",
                text=labels,
                textposition="top center",
                marker=dict(size=9, color="#0055aa", symbol="x", line=dict(width=2, color="white")),
                name="Dispatched units",
                hovertemplate="unit=%{text}<extra></extra>",
            )
        )
    fig.update_layout(
        title=title,
        height=380,
        margin=dict(l=10, r=10, t=36, b=10),
        paper_bgcolor="white",
        plot_bgcolor="white",
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
    )
    return fig


st.set_page_config(page_title="The Blackout", page_icon="🛰️", layout="wide")
st.title("The Blackout — Partial Observability Forecasts & Dispatch")
st.caption(
    "Offline mission outputs | 64×64 grid, 100 m cells, 10-minute steps | "
    "Strict packet arrival rule: available_step <= cutoff_step"
)

_notice = player.data_source_notice(ROOT)
if _notice:
    st.warning(_notice)

scenario_id = st.selectbox("Blind scenario", blackout_data.SCENARIOS, index=0)
blind_path = blackout_data.blind_forecast_path(ROOT, scenario_id)

if not blind_path.exists():
    st.error(f"Missing blind forecast file: {blind_path}")
    st.stop()

blind_df = blackout_data.load_blind_forecast(ROOT, scenario_id)
checkpoints = sorted(blind_df["checkpoint_step"].unique().tolist())
checkpoint_step = st.selectbox(
    "Checkpoint step (10 min/step)",
    checkpoints,
    index=0,
    format_func=lambda s: f"Step {s} ({s * 10} min)",
)

cur_df = blind_df[blind_df["checkpoint_step"] == checkpoint_step]
plan_path = blackout_data.containment_plan_path(ROOT)
plan_slice = pd.DataFrame()
if plan_path.exists():
    plan_df = blackout_data.load_containment_plan(ROOT)
    plan_slice = plan_df[
        (plan_df["scenario_id"] == scenario_id)
        & (plan_df["checkpoint_step"] == checkpoint_step)
    ].copy()

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Expected burning now", f"{cur_df['p_burning_now'].sum():.1f} cells")
k2.metric("Expected affected now", f"{cur_df['p_affected_now'].sum():.1f} cells")
k3.metric("Expected new (30 min)", f"{cur_df['p_new_30'].sum():.1f} cells")
k4.metric("Expected new (60 min)", f"{cur_df['p_new_60'].sum():.1f} cells")
k5.metric("Units dispatched", f"{len(plan_slice)}")

st.subheader(f"{scenario_id} — Step {checkpoint_step} ({checkpoint_step * 10} min) probability maps")
c1, c2 = st.columns(2)
with c1:
    g_burn = blackout_data.grid_for_checkpoint(blind_df, checkpoint_step, "p_burning_now")
    st.plotly_chart(_heatmap(g_burn, "p_burning_now (warm-started fusion)"), use_container_width=True)
with c2:
    g_aff = blackout_data.grid_for_checkpoint(blind_df, checkpoint_step, "p_affected_now")
    st.plotly_chart(_heatmap(g_aff, "p_affected_now (warm-started fusion)"), use_container_width=True)

c3, c4 = st.columns(2)
with c3:
    g_n30 = blackout_data.grid_for_checkpoint(blind_df, checkpoint_step, "p_new_30")
    st.plotly_chart(_heatmap(g_n30, "p_new_30 (CAL01-calibrated sim_only)", colorscale="Cividis"), use_container_width=True)
with c4:
    g_n60 = blackout_data.grid_for_checkpoint(blind_df, checkpoint_step, "p_new_60")
    st.plotly_chart(
        _heatmap(
            g_n60,
            "p_new_60 (CAL01-calibrated sim_only + unit targets)",
            colorscale="Cividis",
            targets=plan_slice,
        ),
        use_container_width=True,
    )

st.subheader("Offline containment dispatch plan")
if not plan_path.exists():
    st.warning(f"Missing containment plan file: {plan_path}")
elif plan_slice.empty:
    st.info(f"No dispatch rows found for {scenario_id} at step {checkpoint_step}.")
else:
    st.caption(
        "Plan-quality dispatch using existing U1–U6 constraints from resources.csv "
        "(linear_sum_assignment, no duplicate targets per checkpoint). "
        "Open-loop decision support: plans were not simulated back through the fire engine; "
        "straight-line Euclidean distance is used; current weights pick firebreak for all 30/30 assignments."
    )
    display_cols = [
        c
        for c in (
            "unit_id",
            "start_cell",
            "target_cell",
            "action",
            "distance_m",
            "eta_min",
            "arrival_min",
            "cooldown_until_min",
            "remaining_capacity",
            "p_burning_now",
            "p_new_30",
            "p_new_60",
            "priority_score",
        )
        if c in plan_slice.columns
    ]
    st.dataframe(plan_slice[display_cols], use_container_width=True, hide_index=True)

st.subheader("CAL01 calibration & leakage checks")
cal_path = blackout_data.cal01_summary_path(ROOT)
if not cal_path.exists():
    st.warning(f"Missing calibration summary: {cal_path}")
else:
    cal = blackout_data.load_cal01_summary(ROOT)
    leak = cal["blackout_leakage_tests"]["blind_future_packet_check"]
    l1, l2, l3 = st.columns(3)
    l1.metric("Future-packet leakage pass", "PASS" if leak["pass"] else "FAIL")
    l2.metric("Max diff (BLIND01)", f"{leak['by_scenario']['BLIND01']['max_diff']:.1e}")
    l3.metric("Max diff (BLIND02)", f"{leak['by_scenario']['BLIND02']['max_diff']:.1e}")

    with st.expander("Column methods & CAL01 LOCO metrics", expanded=False):
        methods = cal["blackout_final_forecast"]["column_methods"]
        st.dataframe(
            pd.DataFrame([{"column": k, "method": v} for k, v in methods.items()]),
            use_container_width=True,
            hide_index=True,
        )
        st.markdown("**State estimation (CAL01 LOCO, `fire_sim`):**")
        st.dataframe(
            pd.DataFrame(cal["blackout_state_estimation"]["per_cutoff"]),
            use_container_width=True,
            hide_index=True,
        )
        st.markdown("**New-spread forecast (CAL01 LOCO, `sim_only_calibrated`):**")
        st.dataframe(
            pd.DataFrame(cal["blackout_final_forecast"]["cal01_loco_sim_only_calibrated"]),
            use_container_width=True,
            hide_index=True,
        )

    with st.expander("Caveats & honest limitations", expanded=True):
        for note in cal.get("caveats", []):
            st.markdown(f"- {note}")
        st.markdown(
            "- Agent-simulated platform run files for CAL01, BLIND01 and BLIND02 are not in "
            "`platform/results/`; this page displays the offline Blackout forecasts and dispatch plan."
        )
