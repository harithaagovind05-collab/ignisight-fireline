"""Mission 01: The Fireline - dashboard home page."""
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.viz import player  # noqa: E402

st.set_page_config(page_title="The Fireline", page_icon="🔥", layout="wide")
st.title("Mission 01: The Fireline")

_notice = player.data_source_notice(player.project_root())
if _notice:
    st.warning(_notice)

st.write("Offline wildfire simulation, partial-observability forecasting, and decision-support platform (real CORE data).")
st.write("Use the sidebar to open any view: Data and Risk, Simulation, Uncertainty, Leaderboard, Adaptability, Sensitivity, Methods, and Blackout.")
