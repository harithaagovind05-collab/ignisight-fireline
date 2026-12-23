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


def _invalid(root_str: str, rel: str, reason: str) -> player.InvalidFileError:
    cfg = player.load_config(root_str)
    return player.InvalidFileError(rel, player.owner_for(cfg, rel), reason)


def load_csv(root_str: str, rel: str) -> pd.DataFrame:
    """Cached CSV loader keyed on the file mtime. Missing file -> empty frame."""
    rel = _resolve_rel(root_str, rel)
    path = Path(root_str) / rel
    if not path.exists():
        return pd.DataFrame()
    try:
        return _load_csv_cached(str(path), file_mtime_ns(path))
    except Exception as exc:  # noqa: BLE001 - show a clear invalid-file message
        raise _invalid(root_str, rel, f"cannot read CSV: {exc}") from exc


@st.cache_data(show_spinner=False)
def _load_json_cached(path_str: str, mtime_ns: int):
    return json.loads(Path(path_str).read_text(encoding="utf-8"))


def load_json(root_str: str, rel: str):
    """Cached JSON loader keyed on the file mtime. Missing file -> None."""
    rel = _resolve_rel(root_str, rel)
    path = Path(root_str) / rel
    if not path.exists():
        return None
    try:
        return _load_json_cached(str(path), file_mtime_ns(path))
    except Exception as exc:  # noqa: BLE001 - show a clear invalid-file message
        raise _invalid(root_str, rel, f"cannot read JSON: {exc}") from exc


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
    try:
        return _load_text_cached(str(path), file_mtime_ns(path))
    except Exception as exc:  # noqa: BLE001 - show a clear invalid-file message
        raise _invalid(root_str, rel, f"cannot read text: {exc}") from exc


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
def _load_npy_cached(path_str: str, mtime_ns: int) -> np.ndarray:
    return np.asarray(np.load(path_str, allow_pickle=False), dtype=np.float32)


_LAYER_RANGES = {
    "elevation": (0.0, 6000.0),
    "slope": (0.0, 90.0),
    "vegetation": (0.0, 1.0),
    "moisture": (0.0, 1.0),
    "risk_map": (0.0, 1.0),
}


def validate_layer(root_str: str, name: str, arr: np.ndarray) -> np.ndarray:
    """Check layer shape, finite values and range against config.yaml."""
    cfg = player.load_config(root_str)
    size = int(cfg["grid"]["size"])
    a = np.asarray(arr)
    if a.shape != (size, size):
        raise ValueError(f"shape {a.shape} != {(size, size)}")
    if not bool(np.isfinite(a).all()):
        raise ValueError("contains NaN or inf")
    lo, hi = float(a.min()), float(a.max())
    rlo, rhi = _LAYER_RANGES.get(name, (0.0, 1.0))
    if lo < rlo or hi > rhi:
        raise ValueError(f"range [{lo:.3g}, {hi:.3g}] outside {rlo:g}..{rhi:g}")
    return a


def load_layer(root_str: str, name: str) -> np.ndarray:
    """Load one processed layer (.npy) and check it. Missing or invalid -> error."""
    root = Path(root_str)
    cfg = player.load_config(root)
    rel = player.processed_rel(cfg, f"{name}.npy")
    path = root / rel
    player.require_file(path, rel, cfg)
    try:
        arr = _load_npy_cached(str(path), file_mtime_ns(path))
    except Exception as exc:  # noqa: BLE001 - corrupt or truncated .npy
        raise _invalid(root_str, rel, f"cannot read .npy file: {exc}") from exc
    try:
        return validate_layer(root_str, name, arr)
    except ValueError as exc:
        raise _invalid(root_str, rel, str(exc)) from exc


def load_risk_map(root_str: str) -> np.ndarray:
    return load_layer(root_str, "risk_map")


def load_wind(root_str: str) -> np.ndarray:
    """Load wind_schedule.npy and check shape and values. Missing or invalid -> error."""
    root = Path(root_str)
    cfg = player.load_config(root)
    rel = player.processed_rel(cfg, "wind_schedule.npy")
    path = root / rel
    player.require_file(path, rel, cfg)
    try:
        wind = _load_npy_cached(str(path), file_mtime_ns(path))
    except Exception as exc:  # noqa: BLE001 - corrupt or truncated .npy
        raise _invalid(root_str, rel, f"cannot read .npy file: {exc}") from exc
    n_steps = int(cfg["time"]["n_steps"])
    if wind.shape != (n_steps, 2):
        raise _invalid(root_str, rel, f"shape {wind.shape} != {(n_steps, 2)}")
    if not bool(np.isfinite(wind).all()):
        raise _invalid(root_str, rel, "contains NaN or inf")
    return wind


def load_burn_prob(root_str: str, strategy: str) -> dict:
    """Load burn_prob_<strategy>.npz and check shapes and values."""
    root = Path(root_str)
    cfg = player.load_config(root)
    rel = player.results_rel(cfg, f"burn_prob_{strategy}.npz")
    path = root / rel
    player.require_file(path, rel, cfg)
    try:
        with np.load(path, allow_pickle=False) as data:
            burn_prob = np.asarray(data["burn_prob"], dtype=np.float32)
            snap_steps = np.asarray(data["snapshot_steps"])
    except Exception as exc:  # noqa: BLE001 - corrupt, truncated or missing keys
        raise _invalid(root_str, rel, f"cannot read burn_prob file: {exc}") from exc
    size = int(cfg["grid"]["size"])
    if burn_prob.ndim != 3 or burn_prob.shape[1:] != (size, size):
        raise _invalid(root_str, rel, f"shape {burn_prob.shape} != (n, {size}, {size})")
    if snap_steps.ndim != 1 or len(snap_steps) != burn_prob.shape[0]:
        raise _invalid(root_str, rel, "snapshot_steps length does not match burn_prob")
    if not bool(np.isfinite(burn_prob).all()):
        raise _invalid(root_str, rel, "contains NaN or inf")
    if float(burn_prob.min()) < 0.0 or float(burn_prob.max()) > 1.0:
        raise _invalid(root_str, rel, "values outside 0..1")
    return {"burn_prob": burn_prob, "snapshot_steps": snap_steps}


@st.cache_data(show_spinner=False)
def _load_run_cached(path_str: str, mtime_ns: int) -> dict:
    with np.load(path_str, allow_pickle=True) as data:
        metrics = data["metrics"]
        metrics_dict = metrics.item() if getattr(metrics, "shape", ()) == () else dict(metrics)
        out = {
            "fire_state": np.asarray(data["fire_state"]),
            "unit_positions": np.asarray(data["unit_positions"]),
            "unit_actions": list(data["unit_actions"].tolist()),
            "replan_events": [tuple(item) for item in data["replan_events"].tolist()],
            "metrics": metrics_dict,
        }
        if "wind_schedule" in data.files:
            try:
                out["wind_schedule"] = np.asarray(data["wind_schedule"])
            except Exception:  # noqa: BLE001
                out["wind_schedule"] = None
        if "scenario_id" in data.files:
            try:
                v = data["scenario_id"]
                out["scenario_id"] = v.item() if isinstance(v, np.ndarray) and v.shape == () else (v.tolist() if isinstance(v, np.ndarray) else v)
            except Exception:  # noqa: BLE001
                out["scenario_id"] = None
        if "data_sources" in data.files:
            try:
                v = data["data_sources"]
                out["data_sources"] = v.item() if isinstance(v, np.ndarray) and v.shape == () else (v.tolist() if isinstance(v, np.ndarray) else v)
            except Exception:  # noqa: BLE001
                out["data_sources"] = None
        return out


def load_run(root_str: str, strategy: str, seed: int) -> dict:
    root = Path(root_str)
    cfg = player.load_config(root)
    rel = player.results_rel(cfg, f"{strategy}_{int(seed)}.npz")
    path = root / rel
    player.require_file(path, rel, cfg)
    try:
        run = _load_run_cached(str(path), file_mtime_ns(path))
    except Exception as exc:  # noqa: BLE001 - corrupt, truncated or missing keys
        raise _invalid(root_str, rel, f"cannot read run file: {exc}") from exc
    fs = run["fire_state"]
    up = run["unit_positions"]
    if fs.ndim != 3 or up.ndim != 3 or up.shape[-1] != 2:
        raise _invalid(
            root_str, rel,
            f"bad array shape: fire_state {fs.shape}, unit_positions {up.shape}")
    if fs.shape[0] != up.shape[0]:
        raise _invalid(
            root_str, rel,
            f"step count mismatch: fire_state {fs.shape[0]} != unit_positions {up.shape[0]}")
    return run
