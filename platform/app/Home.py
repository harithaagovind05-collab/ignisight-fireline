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

st.write("Wildfire simulation and decision-support platform.")
st.info("The dashboard pages are built in the next phases.")
st.write("Use the pages in the sidebar to open each view.")
