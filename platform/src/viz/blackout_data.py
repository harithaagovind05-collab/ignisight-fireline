"""Offline data loaders for the Blackout dashboard page.

Reads derived outputs only:
- ``<repo>/outputs/blackout/BLIND01.csv`` and ``BLIND02.csv``
- ``<repo>/outputs/blackout/containment_plan.csv``
- ``<platform>/data/processed/validation_cal01.json``
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

GRID_SIZE = 64
SCENARIOS = ("BLIND01", "BLIND02")
CHECKPOINTS = (18, 30, 42, 54, 66)
FORECAST_COLS = ("p_burning_now", "p_affected_now", "p_new_30", "p_new_60")


def repo_root(platform_root: Path) -> Path:
    """Return the repository root directory above ``platform/``."""
    return Path(platform_root).resolve().parent


def cell_id_to_row_col(cell_id: str, grid_size: int = GRID_SIZE) -> Tuple[int, int]:
    """Convert ``C0000``..``C4095`` cell identifiers to ``(row, col)`` indices."""
    cid = str(cell_id).strip()
    if not cid.startswith("C"):
        raise ValueError(f"Unexpected cell_id format: {cell_id!r}")
    idx = int(cid[1:])
    if idx < 0 or idx >= grid_size * grid_size:
        raise ValueError(f"cell_id out of bounds for {grid_size}x{grid_size} grid: {cell_id!r}")
    return divmod(idx, grid_size)


def blind_forecast_path(platform_root: Path, scenario_id: str) -> Path:
    if scenario_id not in SCENARIOS:
        raise ValueError(f"Unsupported Blackout scenario: {scenario_id!r}")
    return repo_root(platform_root) / "outputs" / "blackout" / f"{scenario_id}.csv"


def containment_plan_path(platform_root: Path) -> Path:
    return repo_root(platform_root) / "outputs" / "blackout" / "containment_plan.csv"


def cal01_summary_path(platform_root: Path) -> Path:
    return Path(platform_root).resolve() / "data" / "processed" / "validation_cal01.json"


def load_blind_forecast(platform_root: Path, scenario_id: str) -> pd.DataFrame:
    """Load blind Blackout cell probabilities for ``BLIND01`` or ``BLIND02``."""
    path = blind_forecast_path(platform_root, scenario_id)
    df = pd.read_csv(path)
    required = ("scenario_id", "checkpoint_step", "cell_id", *FORECAST_COLS)
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name} missing required columns: {missing}")
    df["checkpoint_step"] = df["checkpoint_step"].astype(int)
    for col in FORECAST_COLS:
        df[col] = pd.to_numeric(df[col], errors="raise").astype(float)
    return df


def grid_for_checkpoint(
    df: pd.DataFrame,
    checkpoint_step: int,
    column: str,
    grid_size: int = GRID_SIZE,
) -> np.ndarray:
    """Build a ``(64, 64)`` probability grid for one checkpoint and column."""
    if column not in FORECAST_COLS:
        raise ValueError(f"Unsupported forecast column: {column!r}")
    sub = df[df["checkpoint_step"] == int(checkpoint_step)]
    if sub.empty:
        raise ValueError(f"No rows for checkpoint_step={checkpoint_step}")
    grid = np.zeros((grid_size, grid_size), dtype=float)
    for cell_id, val in zip(sub["cell_id"].to_numpy(), sub[column].to_numpy()):
        row, col = cell_id_to_row_col(cell_id, grid_size=grid_size)
        grid[row, col] = float(val)
    return grid


def load_containment_plan(platform_root: Path) -> pd.DataFrame:
    """Load the offline Blackout unit dispatch plan CSV."""
    path = containment_plan_path(platform_root)
    df = pd.read_csv(path)
    if "checkpoint_step" in df.columns:
        df["checkpoint_step"] = df["checkpoint_step"].astype(int)
    return df


def load_cal01_summary(platform_root: Path) -> Dict:
    """Load the CAL01 calibration, robustness, and leakage summary JSON."""
    path = cal01_summary_path(platform_root)
    return json.loads(path.read_text(encoding="utf-8"))
