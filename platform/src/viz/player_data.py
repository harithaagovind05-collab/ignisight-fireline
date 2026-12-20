"""Streamlit cached loaders for the Phase 2 simulation player.

Reads mock handover data only from data/processed/ and results/, with paths
and sizes taken from config.yaml. Missing files raise player.MissingFileError
with the path and the owner role from config.yaml -> owners.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import streamlit as st

from src.viz import player


@st.cache_data(show_spinner=False)
def load_config(root_str: str) -> dict:
    return player.load_config(Path(root_str))


@st.cache_data(show_spinner=False)
def load_risk_map(root_str: str) -> np.ndarray:
    root = Path(root_str)
    cfg = player.load_config(root)
    rel = player.processed_rel(cfg, "risk_map.npy")
    path = root / rel
    player.require_file(path, rel, cfg)
    return np.asarray(np.load(path), dtype=np.float32)


@st.cache_data(show_spinner=False)
def load_wind(root_str: str) -> np.ndarray:
    root = Path(root_str)
    cfg = player.load_config(root)
    rel = player.processed_rel(cfg, "wind_schedule.npy")
    path = root / rel
    player.require_file(path, rel, cfg)
    return np.asarray(np.load(path), dtype=np.float32)


@st.cache_data(show_spinner=False)
def load_run(root_str: str, strategy: str, seed: int) -> dict:
    root = Path(root_str)
    cfg = player.load_config(root)
    rel = player.results_rel(cfg, f"{strategy}_{int(seed)}.npz")
    path = root / rel
    player.require_file(path, rel, cfg)
    with np.load(path, allow_pickle=True) as data:
        metrics = data["metrics"]
        metrics_dict = metrics.item() if getattr(metrics, "shape", ()) == () else dict(metrics)
        return {
            "fire_state": np.asarray(data["fire_state"]),
            "unit_positions": np.asarray(data["unit_positions"]),
            "unit_actions": list(data["unit_actions"].tolist()),
            "replan_events": [tuple(item) for item in data["replan_events"].tolist()],
            "metrics": metrics_dict,
        }
