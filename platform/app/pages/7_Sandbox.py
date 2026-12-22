"""Sandbox page (placeholder, built in Phase 2)."""
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.viz import player  # noqa: E402

st.title("Sandbox")

_notice = player.data_source_notice(player.project_root())
if _notice:
    st.warning(_notice)

st.info("This page is built in Phase 2.")
st.caption("Not in this build")
