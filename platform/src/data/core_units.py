"""Core resource unit adapter (Phase 5 B2b).

Reads core_reference/resources.csv (path from config.yaml -> paths.core_resources)
and builds per-unit rules:
    speed_cells_per_step = speed_m_per_min * step_minutes / cell_size_m
    capacity_cells_per_step = capacity_cells
    cooldown_steps = ceil(cooldown_min / step_minutes)   (assumption, see docs/assumptions.md)
    start cell "Cxxxx" -> row = id // grid_size, col = id % grid_size

Writes {real_root}/units.json. Never edits teammate files.
"""
from __future__ import annotations

import csv
import json
import math
from datetime import date
from pathlib import Path

from src.viz import player

import sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

RESOURCE_COLUMNS = ("unit_id", "start_cell", "speed_m_per_min", "capacity_cells", "cooldown_min")
DEFAULT_RESOURCES_REL = "../real dataset/core_reference/resources.csv"

try:
    from fireline.sim import coredata as _coredata
except Exception:  # noqa: BLE001
    _coredata = None


# Per-unit rules are shared with the standalone checker so temp projects
# (which copy only check_contract.py and mock/) work without the src package.
from check_contract import unit_rules  # noqa: E402,F401


def cooldown_steps(cooldown_min: float, step_minutes: float) -> int:
    """Steps between actions: ceil(cooldown_min / step_minutes)."""
    return int(math.ceil(float(cooldown_min) / float(step_minutes)))


def parse_c_id(cell: str, size: int) -> tuple[int, int]:
    """Start cell 'Cxxxx' -> north-up (row, col).

    The core resources use row 0 = south. Platform layers use row 0 = north,
    so the south-up row is flipped: north_row = size - 1 - south_row.
    """
    s = str(cell).strip().upper()
    if len(s) < 2 or s[0] != "C" or not s[1:].isdigit():
        raise ValueError(f"bad start cell {cell!r}: expected Cxxxx")
    idx = int(s[1:])
    south_row, col = divmod(idx, int(size))
    row = int(size) - 1 - south_row
    if not (0 <= row < int(size) and 0 <= col < int(size)):
        raise ValueError(f"start cell {cell!r} is outside the {size} x {size} grid")
    return row, col


def resources_rel(cfg: dict) -> str:
    paths = cfg.get("paths") or {}
    return str(paths.get("core_resources", DEFAULT_RESOURCES_REL)).replace("\\", "/")


def read_resources(cfg: dict, platform_root: Path | str) -> list[dict]:
    """Read resources.csv and build the unit list. Raises MissingFileError with owner."""
    root = Path(platform_root)
    rel = resources_rel(cfg)
    path = root / rel
    if not path.exists():
        raise player.MissingFileError(rel, player.owner_for(cfg, rel))
    size = int(cfg["grid"]["size"])
    cell_m = float(cfg["grid"]["cell_size_m"])
    step_min = float(cfg["time"]["step_minutes"])
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        cols = [c.strip() for c in (reader.fieldnames or [])]
        missing_cols = [c for c in RESOURCE_COLUMNS if c not in cols]
        if missing_cols:
            raise ValueError(f"{rel}: missing columns {missing_cols}")
        units: list[dict] = []
        for i, raw in enumerate(reader):
            row = {str(k).strip(): (v.strip() if isinstance(v, str) else v) for k, v in raw.items()}
            if not any(row.values()):
                continue
            start_cell = row["start_cell"]
            start = parse_c_id(start_cell, size)
            speed_m = float(row["speed_m_per_min"])
            cooldown_min = float(row["cooldown_min"])
            units.append({
                "unit_id": i,
                "name": row["unit_id"],
                "start_cell": start_cell,
                "start": [int(start[0]), int(start[1])],
                "speed_m_per_min": speed_m,
                "speed_cells_per_step": speed_m * step_min / cell_m,
                "capacity_cells_per_step": int(float(row["capacity_cells"])),
                "cooldown_min": cooldown_min,
                "cooldown_steps": cooldown_steps(cooldown_min, step_min),
            })
    if not units:
        raise ValueError(f"{rel}: no unit rows")
    return units


def build_units_json(platform_root: Path | str, cfg: dict, rel: str | None = None) -> dict:
    """Build units from core resources and write {real_root}/units.json.

    rel overrides the output path relative to platform_root (tests).
    """
    root = Path(platform_root)
    units = read_resources(cfg, root)
    real_root = str((cfg.get("paths") or {}).get("real_root", "data_real")).replace("\\", "/").strip("/")
    out_rel = f"{real_root}/units.json" if rel is None else rel
    out_path = root / out_rel
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source": "core_resources",
        "resources_path": resources_rel(cfg),
        "grid_size": int(cfg["grid"]["size"]),
        "cell_size_m": float(cfg["grid"]["cell_size_m"]),
        "step_minutes": float(cfg["time"]["step_minutes"]),
        "assumption": "cooldown_steps = ceil(cooldown_min / step_minutes); organizer spec unclear",
        "units": units,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    # Also write the committed derived table so fresh clones (no organizer
    # file) can recover the unit table. Derived from the csv via
    # fireline/sim/coredata.units_from_resources (engine conversion).
    step_min = float(cfg["time"]["step_minutes"])
    cell_m = float(cfg["grid"]["cell_size_m"])
    core_units = _coredata.units_from_resources(
        str(root / resources_rel(cfg)), time_step_minutes=step_min,
        cell_size_m=cell_m, orientation="engine")
    core_path = root / "data" / "processed" / "units_core.json"
    core_path.parent.mkdir(parents=True, exist_ok=True)
    core_payload = {
        "source": "core_reference/resources.csv",
        "derived_by": "platform adapter",
        "date": date.today().isoformat(),
        "note": ("source resources.csv; speed x10/100, no rounding; "
                "cooldown ceil(min/10); starts flipped (row = 63 - core row)"),
        "units": core_units,
    }
    core_path.write_text(json.dumps(core_payload, indent=2), encoding="utf-8")

    return {"source": "core_resources", "found": True, "file": out_rel,
            "count": len(units), "units": units}


def build_units_core_json(platform_root: Path | str, cfg: dict) -> dict:
    """Derive and write platform/data/processed/units_core.json from resources.csv."""
    root = Path(platform_root)
    step_min = float(cfg["time"]["step_minutes"])
    cell_m = float(cfg["grid"]["cell_size_m"])
    units = _coredata.units_from_resources(
        str(root / resources_rel(cfg)), time_step_minutes=step_min,
        cell_size_m=cell_m, orientation="engine")
    core_path = root / "data" / "processed" / "units_core.json"
    core_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source": "core_reference/resources.csv",
        "derived_by": "platform adapter",
        "date": date.today().isoformat(),
        "note": ("source resources.csv; speed x10/100, no rounding; "
                "cooldown ceil(min/10); starts flipped (row = 63 - core row)"),
        "units": units,
    }
    core_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {"source": "core_reference/resources.csv", "found": True,
            "file": "data/processed/units_core.json", "count": len(units)}
