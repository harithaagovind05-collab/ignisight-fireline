"""Data and Risk page.

Maps of elevation, slope, vegetation, moisture. Risk heatmap.
From model_metrics.json: ROC-AUC, precision, recall, confusion matrix,
feature importance bar chart.
"What we cleaned" panel that renders docs/cleaning_log.md.
If file is empty or missing, show owner message (ML lead).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.viz import player, player_chart, player_data, theme  # noqa: E402

ROOT = player.project_root()


def _figure_from_array(arr: np.ndarray, title: str, height: int = 300) -> go.Figure:
    """Create a square plotly heatmap figure from a 2D numpy array."""
    size = int(arr.shape[0])
    coords = list(range(size))
    fig = go.Figure(data=go.Heatmap(
        z=np.flipud(arr),
        x=coords,
        y=coords,
        colorscale="viridis",
        showscale=True,
        colorbar=dict(tickfont=dict(size=13, color=theme.TEXT)),
        hoverinfo="skip",
    ))
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=34, b=8),
        paper_bgcolor=theme.CARD_BG,
        plot_bgcolor=theme.CARD_BG,
        font=dict(color=theme.TEXT, size=13),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, constrain="domain"),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False,
                   scaleanchor="x", scaleratio=1, constrain="domain"),
    )
    fig.update_layout(title=title)
    return fig


def _mock_data_banner() -> None:
    notice = player.data_source_notice(ROOT)
    if notice:
        st.warning(notice)
    layer_notice = player.layer_source_notice(ROOT)
    if layer_notice:
        st.warning(layer_notice)


cfg = player_data.load_config(str(ROOT))


def _owner_message(rel: str) -> None:
    """Show missing-file message with path and owner role from config.yaml -> owners."""
    owner = player.owner_for(cfg, rel)
    st.error(f"file missing: {rel} (owner: {owner})")


st.set_page_config(page_title="Ignisight — Data and Risk", page_icon=":material/map:", layout="wide")
player.render_sidebar_nav()
theme.render_page_header(
    "Data and Risk",
    "Terrain inputs, 6-hour Monte Carlo burn risk map, and spread-model checks on CORE data.",
)

_mock_data_banner()

# --------------------------------------------------------------------------
# Load processed layers for the active data_profile (mock or real)
# --------------------------------------------------------------------------
proc_dir = ROOT / player.processed_dir(cfg)
layers = {
    "elevation": proc_dir / "elevation.npy",
    "slope": proc_dir / "slope.npy",
    "vegetation": proc_dir / "vegetation.npy",
    "moisture": proc_dir / "moisture.npy",
}

st.header("Fire risk layers")
cols = st.columns(4)
for i, name in enumerate(("elevation", "slope", "vegetation", "moisture")):
    with cols[i]:
        try:
            data = player_data.load_layer(str(ROOT), name)
        except (player.MissingFileError, player.InvalidFileError) as exc:
            st.error(str(exc))
        else:
            st.caption(f"{name} ({data.shape[0]}×{data.shape[1]}): {float(data.min()):.1f}–{float(data.max()):.1f}")
            st.plotly_chart(
                _figure_from_array(data, name),
                use_container_width=True,
            )

# Risk heatmap
st.header("Risk heatmap")
_risk_rel = player.processed_rel(cfg, "risk_map.npy")
try:
    risk = player_data.load_layer(str(ROOT), "risk_map")
except (player.MissingFileError, player.InvalidFileError) as exc:
    st.error(str(exc))
else:
    st.caption(f"{_risk_rel}: shape {risk.shape}, range [{float(risk.min()):.3f}, {float(risk.max()):.3f}]")
    st.plotly_chart(
        _figure_from_array(risk, "Risk map (6-hour Monte Carlo burn probability)", height=460),
        use_container_width=True,
    )

# Model metrics
st.header("Model metrics")
metrics_rel = player.processed_rel(cfg, "model_metrics.json")
metrics_invalid = False
try:
    metrics = player_data.load_json(str(ROOT), metrics_rel)
except player.InvalidFileError as exc:
    st.error(str(exc))
    metrics = None
    metrics_invalid = True
if metrics_invalid:
    pass
elif metrics is None:
    _owner_message(metrics_rel)
else:
    c1, c2, c3 = st.columns(3)
    c1.metric("ROC-AUC", f"{metrics.get('roc_auc', 0):.3f}")
    c2.metric("Precision", f"{metrics.get('precision', 0):.3f}")
    c3.metric("Recall", f"{metrics.get('recall', 0):.3f}")
    if metrics.get("pr_auc") is not None or metrics.get("brier") is not None:
        c4, c5, _c6 = st.columns(3)
        if metrics.get("pr_auc") is not None:
            c4.metric("PR-AUC", f"{float(metrics['pr_auc']):.3f}")
        if metrics.get("brier") is not None:
            c5.metric("Brier", f"{float(metrics['brier']):.3f}")
    with st.expander("How these numbers were computed", expanded=False):
        st.caption(player.MODEL_METRICS_SOURCE_SENTENCE)

    cm = metrics.get("confusion_matrix", [])
    if cm and len(cm) == 2 and len(cm[0]) == 2:
        with st.expander("Show confusion matrix", expanded=False):
            st.subheader("Confusion matrix")
            cm_df = pd.DataFrame(
                [[int(cm[0][0]), int(cm[0][1])], [int(cm[1][0]), int(cm[1][1])]],
                index=["Actual: no ignition", "Actual: ignition"],
                columns=["Predicted: no ignition", "Predicted: ignition"],
            )
            st.dataframe(cm_df, use_container_width=True)

    fi = metrics.get("feature_importance", {})
    if fi:
        st.subheader("Feature importance")
        fig = player_chart.build_feature_importance_figure(metrics)
        if fig is not None:
            st.plotly_chart(fig, use_container_width=True)

# "What we cleaned" panel (Core + Blackout collapsed; legacy raw logs sibling expander)
st.header("What we cleaned")
with st.expander("Show data cleaning details", expanded=False):
    st.subheader("Core data cleaning")
    _core_log_rel = "docs/cleaning_log_core.md"
    try:
        _core_log_text = player_data.load_text(str(ROOT), _core_log_rel)
    except player.InvalidFileError as exc:
        st.error(str(exc))
        _core_log_text = None
    if not _core_log_text or not _core_log_text.strip():
        _owner_message(_core_log_rel)
    else:
        # Drop duplicate leading H1 if present so the section heading appears once.
        _lines = _core_log_text.splitlines()
        if _lines and _lines[0].strip().lower() == "# core data cleaning":
            _core_log_text = "\n".join(_lines[1:]).lstrip()
        st.markdown(_core_log_text)

with st.expander("Audit logs (raw logs & legacy synthetic demo notes)", expanded=False):
    st.subheader("Earlier synthetic demo (not used for the dashboard results)")
    cl_rel = player.profile_rel(cfg, "docs/cleaning_log.md")
    cl_invalid = False
    try:
        text = player_data.load_text(str(ROOT), cl_rel)
    except player.InvalidFileError as exc:
        st.error(str(exc))
        text = None
        cl_invalid = True
    if cl_invalid:
        pass
    elif not text or not text.strip():
        _owner_message(cl_rel)
    else:
        st.markdown(text)