"""Streamlit cached loaders for the dashboard data files.

Reads mock handover data only from data/processed/ and results/, with paths
and sizes taken from config.yaml. Missing files raise player.MissingFileError
with the path and the owner role from config.yaml -> owners.

Every cached loader is keyed on the file modification time (mtime_ns), so a
pipeline rerun shows new data without restarting the app.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src.viz import player


def file_mtime_ns(path: Path) -> int:
    """Modification time in nanoseconds, or 0 if the file does not exist."""
    try:
        return int(Path(path).stat().st_mtime_ns)
    except OSError:
        return 0


@st.cache_data(show_spinner=False)
def _load_config_cached(root_str: str, mtime_ns: int) -> dict:
    return player.load_config(Path(root_str))


def load_config(root_str: str) -> dict:
    root = Path(root_str)
    return _load_config_cached(root_str, file_mtime_ns(root / "config.yaml"))


@st.cache_data(show_spinner=False)
def _load_csv_cached(path_str: str, mtime_ns: int) -> pd.DataFrame:
    return pd.read_csv(path_str)


def load_csv(root_str: str, rel: str) -> pd.DataFrame:
    """Cached CSV loader keyed on the file mtime. Missing file -> empty frame."""
    path = Path(root_str) / rel
    if not path.exists():
        return pd.DataFrame()
    return _load_csv_cached(str(path), file_mtime_ns(path))


@st.cache_data(show_spinner=False)
def _load_json_cached(path_str: str, mtime_ns: int):
    return json.loads(Path(path_str).read_text(encoding="utf-8"))


def load_json(root_str: str, rel: str):
    """Cached JSON loader keyed on the file mtime. Missing file -> None."""
    path = Path(root_str) / rel
    if not path.exists():
        return None
    return _load_json_cached(str(path), file_mtime_ns(path))


@st.cache_data(show_spinner=False)
def _load_text_cached(path_str: str, mtime_ns: int) -> str:
    return Path(path_str).read_text(encoding="utf-8")


def _resolve_rel(root_str: str, rel: str) -> str:
    """Map a canonical contract path to the active profile folder."""
    root = Path(root_str)
    if (root / "config.yaml").exists():
        cfg = player.load_config(root)
        return player.profile_rel(cfg, rel)
    return rel


def load_text(root_str: str, rel: str) -> str | None:
    """Cached text loader keyed on the file mtime. Missing file -> None.

    Canonical paths such as docs/cleaning_log.md follow the active data_profile.
    """
    rel = _resolve_rel(root_str, rel)
    path = Path(root_str) / rel
    if not path.exists():
        return None
    return _load_text_cached(str(path), file_mtime_ns(path))


def missing_items(root_str: str, rels: list[str]) -> list[str]:
    """Profile-resolved paths from rels that do not exist."""
    cfg = load_config(root_str)
    missing: list[str] = []
    for rel in rels:
        resolved = player.profile_rel(cfg, rel)
        if not (Path(root_str) / resolved).exists():
            missing.append(resolved)
    return missing


def require_items(root_str: str, rels: list[str]) -> None:
    """Stop the page with owner messages when required data files are missing."""
    cfg = load_config(root_str)
    missing = missing_items(root_str, rels)
    if not missing:
        return
    for resolved in missing:
        owner = player.owner_for(cfg, resolved)
        st.error(f"file missing: {resolved} (owner: {owner})")
    st.stop()


@st.cache_data(show_spinner=False)
def _load_risk_map_cached(path_str: str, mtime_ns: int) -> np.ndarray:
    return np.asarray(np.load(path_str), dtype=np.float32)


def load_risk_map(root_str: str) -> np.ndarray:
    root = Path(root_str)
    cfg = player.load_config(root)
    rel = player.processed_rel(cfg, "risk_map.npy")
    path = root / rel
    player.require_file(path, rel, cfg)
    return _load_risk_map_cached(str(path), file_mtime_ns(path))


@st.cache_data(show_spinner=False)
def _load_wind_cached(path_str: str, mtime_ns: int) -> np.ndarray:
    return np.asarray(np.load(path_str), dtype=np.float32)


def load_wind(root_str: str) -> np.ndarray:
    root = Path(root_str)
    cfg = player.load_config(root)
    rel = player.processed_rel(cfg, "wind_schedule.npy")
    path = root / rel
    player.require_file(path, rel, cfg)
    return _load_wind_cached(str(path), file_mtime_ns(path))


@st.cache_data(show_spinner=False)
def _load_run_cached(path_str: str, mtime_ns: int) -> dict:
    with np.load(path_str, allow_pickle=True) as data:
        metrics = data["metrics"]
        metrics_dict = metrics.item() if getattr(metrics, "shape", ()) == () else dict(metrics)
        return {
            "fire_state": np.asarray(data["fire_state"]),
            "unit_positions": np.asarray(data["unit_positions"]),
            "unit_actions": list(data["unit_actions"].tolist()),
            "replan_events": [tuple(item) for item in data["replan_events"].tolist()],
            "metrics": metrics_dict,
        }


def load_run(root_str: str, strategy: str, seed: int) -> dict:
    root = Path(root_str)
    cfg = player.load_config(root)
    rel = player.results_rel(cfg, f"{strategy}_{int(seed)}.npz")
    path = root / rel
    player.require_file(path, rel, cfg)
    return _load_run_cached(str(path), file_mtime_ns(path))
