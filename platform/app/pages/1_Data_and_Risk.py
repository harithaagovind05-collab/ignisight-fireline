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

from src.viz import player, player_data  # noqa: E402

ROOT = player.project_root()


def _figure_from_array(arr: np.ndarray, title: str) -> go.Figure:
    """Create a plotly heatmap figure from a 2D numpy array."""
    size = int(arr.shape[0])
    coords = list(range(size))
    fig = go.Figure(data=go.Heatmap(
        z=np.flipud(arr),
        x=coords,
        y=coords,
        colorscale="viridis",
        showscale=True,
        hoverinfo="skip",
    ))
    fig.update_layout(
        height=400,
        margin=dict(l=10, r=10, t=30, b=10),
        paper_bgcolor="white",
        plot_bgcolor="white",
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
    )
    fig.update_layout(title=title)
    return fig


def _mock_data_banner() -> None:
    notice = player.data_source_notice(ROOT)
    if notice:
        st.warning(notice)


def _owner_message(rel: str) -> None:
    """Show missing-file message with path and owner role from config.yaml -> owners."""
    cfg = player_data.load_config(str(ROOT))
    owner = player.owner_for(cfg, rel)
    st.error(f"file missing: {rel} (owner: {owner})")


st.set_page_config(page_title="Data and Risk", page_icon="📊", layout="wide")
st.title("Data and Risk")

_mock_data_banner()

# --------------------------------------------------------------------------
# Load processed layers from data/processed/
# --------------------------------------------------------------------------
proc_dir = ROOT / "data" / "processed"
layers = {
    "elevation": proc_dir / "elevation.npy",
    "slope": proc_dir / "slope.npy",
    "vegetation": proc_dir / "vegetation.npy",
    "moisture": proc_dir / "moisture.npy",
}

st.header("Fire risk layers")
cols = st.columns(4)
for i, (name, path) in enumerate(layers.items()):
    with cols[i]:
        if path.exists():
            data = np.load(path)
            st.caption(f"{name}: shape {data.shape}, range [{float(data.min()):.1f}, {float(data.max()):.1f}]")
            st.plotly_chart(
                _figure_from_array(data, name),
                use_container_width=True,
            )
        else:
            _owner_message(str(path.relative_to(ROOT)))

# Risk heatmap
risk_path = proc_dir / "risk_map.npy"
st.header("Risk heatmap")
if risk_path.exists():
    risk = np.load(risk_path)
    st.caption(f"risk_map: shape {risk.shape}, range [{float(risk.min()):.3f}, {float(risk.max()):.3f}]")
    st.plotly_chart(
        _figure_from_array(risk, "Risk map"),
        use_container_width=True,
    )
else:
    _owner_message("data/processed/risk_map.npy")

# Model metrics
st.header("Model metrics")
metrics_path = proc_dir / "model_metrics.json"
if metrics_path.exists():
    import json
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    c1, c2, c3 = st.columns(3)
    c1.metric("ROC-AUC", f"{metrics.get('roc_auc', 0):.3f}")
    c2.metric("Precision", f"{metrics.get('precision', 0):.3f}")
    c3.metric("Recall", f"{metrics.get('recall', 0):.3f}")

    cm = metrics.get("confusion_matrix", [])
    if cm and len(cm) == 2 and len(cm[0]) == 2:
        st.subheader("Confusion matrix")
        st.text(str([[str(cm[r][c]) for c in range(len(cm[0]))] for r in range(len(cm))]))

    fi = metrics.get("feature_importance", {})
    if fi:
        st.subheader("Feature importance")
        df_fi = pd.DataFrame({"feature": list(fi.keys()), "importance": list(fi.values())})
        fig = go.Figure(go.Bar(x=df_fi["feature"], y=df_fi["importance"]))
        fig.update_layout(height=300, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, use_container_width=True)
else:
    _owner_message("data/processed/model_metrics.json")

# "What we cleaned" panel
st.header("What we cleaned")
cl_path = ROOT / "docs" / "cleaning_log.md"
if cl_path.exists():
    text = cl_path.read_text(encoding="utf-8").strip()
    if text:
        st.markdown(text)
    else:
        _owner_message("docs/cleaning_log.md")
else:
    _owner_message("docs/cleaning_log.md")