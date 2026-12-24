"""Ignisight root entry point — points to the platform dashboard and real outputs."""
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent

st.set_page_config(page_title="Ignisight — The Fireline", page_icon="🔥", layout="wide")
st.title("Ignisight — Mission 01: The Fireline & The Blackout")
st.caption("Autonomous wildfire simulation, partial-observability forecasting, and containment intelligence (offline).")

st.markdown(
    "Launch the full 9-page dashboard (including **Data & Risk**, **Simulation**, **Leaderboard**, "
    "**Methods**, and **The Blackout**):"
)
st.code("streamlit run platform/app/Home.py", language="powershell")

st.subheader("Verified output files")
items = [
    ("BLIND01 forecasts", ROOT / "outputs" / "blackout" / "BLIND01.csv"),
    ("BLIND02 forecasts", ROOT / "outputs" / "blackout" / "BLIND02.csv"),
    ("Blackout containment plan", ROOT / "outputs" / "blackout" / "containment_plan.csv"),
    ("CAL01 calibration summary", ROOT / "platform" / "data" / "processed" / "validation_cal01.json"),
    ("Spread model metrics", ROOT / "platform" / "data" / "processed" / "model_metrics.json"),
]
rows = []
for label, path in items:
    exists = path.exists()
    detail = "missing"
    if exists and path.suffix == ".csv":
        detail = f"{len(pd.read_csv(path)):,} rows"
    elif exists:
        detail = f"{path.stat().st_size:,} bytes"
    rows.append({"artifact": label, "path": str(path.relative_to(ROOT)), "status": "present" if exists else "missing", "detail": detail})

st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
