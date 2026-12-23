"""Sensitivity page.

Burned area vs number of units per strategy, with CI band from sensitivity.csv.
One sentence about diminishing returns, only if the data shows it (check slope).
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

from src.viz import player, player_data  # noqa: E402

ROOT = player.project_root()


def _mock_data_banner() -> None:
    notice = player.data_source_notice(ROOT)
    if notice:
        st.warning(notice)


st.set_page_config(page_title="Sensitivity", page_icon="📈", layout="wide")
st.title("Sensitivity")

_mock_data_banner()

import json

cfg = player_data.load_config(str(ROOT))
st.caption(player.scenario_caption(cfg, player.profile_scenario_id(ROOT, cfg)))
player_data.require_items(str(ROOT), ["results/sensitivity.csv"])
sens_rel = player.results_rel(cfg, "sensitivity.csv")
try:
    sens = player_data.load_csv(str(ROOT), sens_rel)
except player.InvalidFileError as exc:
    st.error(str(exc))
    st.stop()

# Computed from sensitivity_runs.csv (labelled) and compared to sensitivity.csv.
raw_rel = player.results_rel(cfg, "sensitivity_runs.csv")
raw_path = ROOT / raw_rel
raw_df = None
if raw_path.exists():
    try:
        raw_df = pd.read_csv(raw_path)
    except Exception:  # noqa: BLE001
        raw_df = None
if raw_df is not None and not raw_df.empty:
    st.caption("Computed from results/sensitivity_runs.csv")
    # Compare means with sensitivity.csv
    try:
        computed = raw_df.groupby(["strategy", "n_units"])["burned_cells"].mean().reset_index()
        merged = computed.merge(sens, on=["strategy", "n_units"], suffixes=("_raw", "_csv"))
        tol = float((cfg.get("checks") or {}).get("summary_tolerance", 0.01))
        mismatch = False
        for _, row in merged.iterrows():
            if abs(float(row["burned_cells"]) - float(row["mean_burned"])) > tol:
                mismatch = True
                break
        if mismatch:
            st.warning(
                "results/sensitivity.csv disagrees with results/sensitivity_runs.csv "
                "(Agents lead)."
            )
    except Exception:  # noqa: BLE001
        pass

with st.sidebar:
    st.header("Sensitivity")
    strategy = st.selectbox("Strategy", player.STRATEGIES)

if sens.empty:
    st.info("No sensitivity data found. Run `python run_all.py --mock` to build it.")
    st.stop()

with st.sidebar:
    n_units_list = sorted(sens["n_units"].unique().tolist())
    selected_n = st.selectbox("n_units", n_units_list)

# Filter data
strategy_sens = sens[sens["strategy"] == strategy].sort_values("n_units")

# Plot burned area vs n_units
fig = go.Figure()
if not strategy_sens.empty:
    n_units_vals = strategy_sens["n_units"].tolist()
    mean_vals = strategy_sens["mean_burned"].tolist()
    ci_low_vals = strategy_sens["ci_low"].tolist()
    ci_high_vals = strategy_sens["ci_high"].tolist()

    fig.add_trace(go.Scatter(
        x=n_units_vals, y=mean_vals, mode="lines+markers", name="mean",
    ))
    fig.add_trace(go.Scatter(
        x=n_units_vals, y=ci_high_vals, mode="lines", line=dict(width=0),
        showlegend=False, hoverinfo="skip", name="CI upper",
    ))
    fig.add_trace(go.Scatter(
        x=n_units_vals, y=ci_low_vals, mode="lines", line=dict(width=0),
        fill="tonexty", showlegend=False, hoverinfo="skip", name="CI lower",
    ))

    # Check for diminishing returns: if slope is negative (mean_burned decreases as n_units rises)
    from numpy import polyfit
    if len(n_units_vals) >= 2:
        slope, intercept = polyfit(n_units_vals, mean_vals, 1)
        if slope < 0:
            diminishing = "Diminishing returns observed: burned area decreases as unit count increases."
        else:
            diminishing = "No diminishing returns trend detected."
    else:
        diminishing = ""

fig.update_layout(
    height=400,
    margin=dict(l=10, r=10, t=30, b=10),
    paper_bgcolor="white",
    plot_bgcolor="white",
    xaxis_title="Number of units (n_units)",
    yaxis_title="Mean burned cells",
)
st.plotly_chart(fig, use_container_width=True)

# Diminishing returns sentence
if diminishing:
    st.info(diminishing)
else:
    st.info("No diminishing returns trend detected (slope >= 0).")