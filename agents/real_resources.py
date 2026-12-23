"""Load real CORE unit resources for the FIRELINE runner (Role 3).

Source: ``data/raw/core_reference/resources.csv``.
Columns: unit_id, start_cell, speed_m_per_min, capacity_cells, cooldown_min.

Conversion to engine units (1 step = 10 min, 1 cell = 100 m):
- start_cell: C<index> on the 64x64 CORE grid. CORE data has row 0 = south.
  Engine grid has row 0 = north, so engine_row = 63 - core_row.
  The column does not change.
- speed_cells_per_step: floor(speed_m_per_min * 10 / 100). The engine moves
  ``floor(speed)`` cells per step, so floor keeps units no faster than real.
- capacity_cells: as given.
- cooldown_steps: ceil(cooldown_min / 10). Round up so a unit is never more
  available than in reality.
"""
from __future__ import annotations

import copy
import csv
import math
from pathlib import Path

from agents.config import resolve_path

DEFAULT_RESOURCES_PATH = "data/raw/core_reference/resources.csv"
STEP_MINUTES = 10.0
CELL_SIZE_M = 100.0
GRID_SIZE = 64

SIM_DEFAULTS_SOURCE = "sim_defaults"
REAL_RESOURCES_SOURCE = "real_resources"


def _cell_id_to_core_row_col(cell_id: str, grid_size: int = GRID_SIZE):
    """Parse ``C0012`` into (row, col, 0) on the CORE grid (row 0 = south)."""
    text = str(cell_id).strip()
    if text[:1].upper() == "C":
        text = text[1:]
    idx = int(text)
    if idx < 0 or idx >= grid_size * grid_size:
        raise ValueError(f"start_cell {cell_id!r} is outside a {grid_size}x{grid_size} grid")
    return idx // grid_size, idx % grid_size


def core_start_to_engine_start(cell_id: str, grid_size: int = GRID_SIZE):
    """Convert a CORE start_cell to an engine [row, col].

    Engine row = (grid_size - 1) - core_row. Column stays the same.
    """
    core_row, col = _cell_id_to_core_row_col(cell_id, grid_size)
    engine_row = (grid_size - 1) - core_row
    return [int(engine_row), int(col)]


def speed_to_cells_per_step(speed_m_per_min: float) -> float:
    """m/min -> whole cells per step, rounded down (never faster than real)."""
    raw = float(speed_m_per_min) * STEP_MINUTES / CELL_SIZE_M
    return float(math.floor(raw + 1e-9))


def cooldown_to_steps(cooldown_min: float) -> int:
    """Minutes -> whole steps, rounded up (never more available than real)."""
    return int(math.ceil(float(cooldown_min) / STEP_MINUTES))


def load_real_units(
    path: str | Path | None = None, grid_size: int = GRID_SIZE
) -> list[dict]:
    """Read real units as FIRELINE unit specs (all 6 real units, in file order)."""
    csv_path = resolve_path(DEFAULT_RESOURCES_PATH if path is None else path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Real resources file not found: {csv_path}. "
            f"Set agents.use_real_resources: false to use scenario defaults."
        )
    units: list[dict] = []
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {
            "unit_id",
            "start_cell",
            "speed_m_per_min",
            "capacity_cells",
            "cooldown_min",
        }
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{csv_path} is missing columns: {sorted(missing)}")
        for row in reader:
            if not row.get("unit_id"):
                continue
            units.append(
                {
                    "id": str(row["unit_id"]).strip(),
                    "start": core_start_to_engine_start(row["start_cell"], grid_size),
                    "speed_cells_per_step": speed_to_cells_per_step(
                        row["speed_m_per_min"]
                    ),
                    "capacity_cells": int(row["capacity_cells"]),
                    "cooldown_steps": cooldown_to_steps(row["cooldown_min"]),
                }
            )
    if not units:
        raise ValueError(f"{csv_path} has no unit rows")
    return units


def use_real_resources(root_agents: dict | None) -> bool:
    """True when agents.use_real_resources is set and truthy."""
    return bool((root_agents or {}).get("use_real_resources", False))


def config_source_from_agents(root_agents: dict | None) -> str:
    """Output label for the unit configuration source."""
    return REAL_RESOURCES_SOURCE if use_real_resources(root_agents) else SIM_DEFAULTS_SOURCE


def apply_real_resources(
    cfg: dict, root_agents: dict | None, path: str | Path | None = None
) -> dict:
    """Return a deepcopy of ``cfg`` with all real unit specs.

    All 6 real units are used for every scenario. The scenario's ``num_units``
    subset (2 or 4 in fireline/config.yaml) is ignored when the flag is on.
    The input ``cfg`` is never mutated.
    """
    out = copy.deepcopy(cfg)
    if not use_real_resources(root_agents):
        return out
    grid_size = int(out.get("grid_size", GRID_SIZE) or GRID_SIZE)
    units = load_real_units(path, grid_size=grid_size)
    # All 6 real units for every scenario; ignore scenario num_units subset.
    out["units"] = copy.deepcopy(units)
    out.pop("num_units", None)
    return out


def apply_real_resources_with_n_units(
    cfg: dict, root_agents: dict | None, n: int, path: str | Path | None = None
) -> dict:
    """Like ``apply_real_resources``, but keep only the first ``n`` real units.

    The full 6-unit real list is loaded in file order, then truncated to the
    first ``n`` entries. Positions, speed, capacity and cooldown are the real
    values; no synthetic scaling or extra synthetic units are created. If
    ``n`` is larger than the loaded unit count, all loaded units are kept.
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n!r}")
    out = apply_real_resources(cfg, root_agents, path=path)
    units = out.get("units") or []
    out["units"] = copy.deepcopy(units[:n])
    return out
