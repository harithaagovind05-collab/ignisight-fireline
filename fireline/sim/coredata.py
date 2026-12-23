"""Clean loaders for the CORE (blackout) dataset.

Reads the CSV files in ``data/core`` (a copy of the provided blackout zip)
and builds the 64 x 64 layers and weather series used by the core
calibration.

Orientation: the CORE grid has cell_id ``Cnnnn`` with
``row = nnnn // 64``, ``col = nnnn % 64``, ``x_m = col * 100`` and
``y_m = row * 100``. Row 0 is the south edge and +row points north.
The fireline engine uses row 0 = north, so callers that feed the engine
must flip rows once with :func:`to_engine_orientation` (np.flipud) for
the layers and for the truth masks.

No pandas here: only the standard library and numpy.
"""

from __future__ import annotations

import csv
import math
import os
from pathlib import Path

import numpy as np

GRID_SIZE = 64
CELL_SIZE_M = 100.0
ROOT = Path(__file__).resolve().parents[1]  # fireline/ folder
DEFAULT_CORE_DIR = ROOT.parent / "data" / "core"
RAW_CORE_DIR = ROOT.parent / "data" / "raw"
MISSING_CORE_DATA_MSG = (
    "Organisers' CORE dataset not found (expected data/core/core_reference "
    "or data/raw/core_reference, or set FIRELINE_CORE_DIR). "
    "See README section 'Getting the data'."
)

#: Land-cover name -> engine fuel class (see config.yaml fuel_table).
LAND_COVER_FUEL_CLASS = {"rock": 0, "grass": 1, "forest": 2, "shrub": 4}

_WEATHER_CACHE: dict[tuple, tuple[np.ndarray, np.ndarray, dict]] = {}


def resolve_core_dir(core_dir: str | Path | None = None) -> Path:
    """Resolve the core data folder.

    Precedence:
    1. Explicit ``core_dir`` argument
    2. ``FIRELINE_CORE_DIR`` environment variable
    3. ``<repo>/data/core`` (when ``core_reference/`` exists there)
    4. ``<repo>/data/raw`` (when ``core_reference/`` exists there)
    5. Fallback ``<repo>/data/core``
    """
    if core_dir is not None:
        return Path(core_dir)
    env_dir = os.environ.get("FIRELINE_CORE_DIR")
    if env_dir:
        return Path(env_dir)
    for candidate in (DEFAULT_CORE_DIR, RAW_CORE_DIR):
        if (candidate / "core_reference").is_dir():
            return candidate
    return DEFAULT_CORE_DIR


def resolve_core_reference_file(
    filename: str, configured_path: str | Path | None = None
) -> Path:
    """Resolve a file under ``core_reference/``.

    Precedence:
    1. ``FIRELINE_CORE_DIR`` env var (``<env>/core_reference/<file>`` or ``<env>/<file>``)
    2. Explicit ``configured_path`` if it exists on disk
    3. ``<repo>/data/core/core_reference/<file>``
    4. ``<repo>/data/raw/core_reference/<file>``
    5. Fallback to ``configured_path`` or ``<repo>/data/core/core_reference/<file>``
    """
    env_dir = os.environ.get("FIRELINE_CORE_DIR")
    if env_dir:
        env_path = Path(env_dir)
        for cand in (env_path / "core_reference" / filename, env_path / filename):
            if cand.exists():
                return cand
        return env_path / "core_reference" / filename

    cfg_path = Path(configured_path) if configured_path is not None else None
    if cfg_path is not None and cfg_path.exists():
        return cfg_path

    for base in (DEFAULT_CORE_DIR, RAW_CORE_DIR):
        cand = base / "core_reference" / filename
        if cand.exists():
            return cand

    if cfg_path is not None:
        return cfg_path
    return DEFAULT_CORE_DIR / "core_reference" / filename


def _read_csv(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _is_blank(value) -> bool:
    return value is None or str(value).strip() == "" or str(value).lower() == "nan"


def _to_float(value) -> float:
    if _is_blank(value):
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def cell_id_to_row_col(cell_id) -> tuple[int, int]:
    """Map ``Cnnnn`` (or an integer index) to (row, col) on the 64 x 64 grid."""
    text = str(cell_id).strip().upper()
    if text.startswith("C"):
        text = text[1:]
    idx = int(text)
    return idx // GRID_SIZE, idx % GRID_SIZE


def to_engine_orientation(arr) -> np.ndarray:
    """Flip rows: CORE (row 0 = south) -> engine (row 0 = north)."""
    return np.flipud(np.asarray(arr)).copy()


def load_terrain(core_dir: str | Path | None = None) -> tuple[dict, dict]:
    """Clean ``core_reference/terrain.csv`` and build 64 x 64 layers.

    Returns ``(layers, report)``. Layers use CORE orientation (row 0 south)
    and keys ``elevation``, ``slope_deg``, ``fuel_density``, ``moisture``,
    ``burnable`` (bool), ``land_cover_code``.
    """
    root = resolve_core_dir(core_dir)
    rows = _read_csv(root / "core_reference" / "terrain.csv")
    report: dict = {"terrain_rows_raw": len(rows)}

    # 1. Drop exact duplicate rows.
    seen = set()
    unique: list[dict] = []
    for row in rows:
        key = tuple(sorted(row.items()))
        if key in seen:
            continue
        seen.add(key)
        unique.append(row)
    report["terrain_exact_duplicates"] = len(rows) - len(unique)
    report["terrain_rows_clean"] = len(unique)

    # 2. Verify the documented cell mapping against x_m / y_m.
    mismatches = 0
    for row in unique:
        r, c = cell_id_to_row_col(row["cell_id"])
        if abs(_to_float(row["x_m"]) - c * CELL_SIZE_M) > 1e-6:
            mismatches += 1
        elif abs(_to_float(row["y_m"]) - r * CELL_SIZE_M) > 1e-6:
            mismatches += 1
    report["mapping_mismatches"] = mismatches
    if mismatches:
        raise ValueError(
            f"cell_id -> (row, col) mapping does not match x_m/y_m in {mismatches} rows"
        )

    # 3. Elevation ft -> m.
    ft_rows = 0
    ft_cells = set()
    for row in unique:
        unit = str(row.get("elevation_unit", "")).strip().lower()
        if unit == "ft":
            row["elevation"] = str(_to_float(row["elevation"]) * 0.3048)
            row["elevation_unit"] = "m"
            ft_rows += 1
            ft_cells.add(row["cell_id"])
    report["elevation_ft_rows_converted"] = ft_rows
    report["elevation_ft_cells_converted"] = len(ft_cells)
    units_seen = sorted({str(r.get("elevation_unit", "")).strip().lower() for r in unique})
    report["elevation_units_after"] = units_seen

    # 4. fuel_density -999 -> missing; parse numeric columns.
    sentinel_rows = 0
    for row in unique:
        val = _to_float(row.get("fuel_density"))
        if val == -999.0:
            sentinel_rows += 1
            row["fuel_density"] = ""
        row["land_cover"] = str(row.get("land_cover", "")).strip().lower()
    report["fuel_density_minus999_rows"] = sentinel_rows

    # 5. Impute missing fuel_density and moisture with the same land-cover median.
    land_covers = sorted({row["land_cover"] for row in unique})
    report["land_cover_counts"] = {
        lc: sum(1 for row in unique if row["land_cover"] == lc) for lc in land_covers
    }
    report["land_cover_medians"] = {}
    filled = {"fuel_density": 0, "moisture": 0}
    for column, source_col in (("fuel_density", "fuel_density"), ("moisture", "fuel_moisture")):
        medians: dict[str, float] = {}
        all_vals: list[float] = []
        for lc in land_covers:
            vals = [
                _to_float(row[source_col])
                for row in unique
                if row["land_cover"] == lc
            ]
            vals = [v for v in vals if np.isfinite(v)]
            med = float(np.median(vals)) if vals else float("nan")
            medians[lc] = med
            all_vals.extend(vals)
        global_med = float(np.median(all_vals)) if all_vals else 0.0
        report["land_cover_medians"][column] = {
            lc: (None if not np.isfinite(medians[lc]) else round(medians[lc], 4))
            for lc in land_covers
        }
        for row in unique:
            val = _to_float(row[source_col])
            if not np.isfinite(val):
                med = medians.get(row["land_cover"], global_med)
                if not np.isfinite(med):
                    med = global_med
                row[column] = str(med)
                filled[column] += 1
            else:
                row[column] = str(val)
    report["imputed_fuel_density"] = filled["fuel_density"]
    report["imputed_moisture"] = filled["moisture"]

    # 6. Build grids (CORE orientation: row = cell_id // 64, col = cell_id % 64).
    shape = (GRID_SIZE, GRID_SIZE)
    elevation = np.zeros(shape, dtype=np.float64)
    fuel_density = np.zeros(shape, dtype=np.float64)
    moisture = np.zeros(shape, dtype=np.float64)
    fuel_class = np.zeros(shape, dtype=np.int32)
    land_cover_code = np.zeros(shape, dtype=np.int32)
    burnable = np.zeros(shape, dtype=bool)
    code_map = {name: i for i, name in enumerate(land_covers)}
    for row in unique:
        r, c = cell_id_to_row_col(row["cell_id"])
        elevation[r, c] = _to_float(row["elevation"])
        fuel_density[r, c] = _to_float(row["fuel_density"])
        moisture[r, c] = _to_float(row["moisture"])
        lc = row["land_cover"]
        land_cover_code[r, c] = code_map.get(lc, 0)
        fuel_class[r, c] = LAND_COVER_FUEL_CLASS.get(lc, 1)
        burnable[r, c] = lc != "rock"

    rock_cells = int((~burnable).sum())
    report["rock_unburnable_cells"] = rock_cells
    report["burnable_cells"] = int(burnable.sum())
    report["land_cover_code_map"] = code_map

    # Slope layer in degrees (central differences, 100 m cells).
    dr, dc = np.gradient(elevation, CELL_SIZE_M)
    slope_deg = np.degrees(np.arctan(np.hypot(dc, dr)))

    # 7. Check the unburnable mask against calibration_truth.csv (CAL01).
    try:
        truth = load_truth(core_dir=root, scenario="CAL01", cutoff=18)
        truth_burnable = truth["burnable"].astype(bool)
        report["truth_burnable_cells"] = int(truth_burnable.sum())
        report["burnable_mismatch_vs_truth"] = int((truth_burnable != burnable).sum())
    except FileNotFoundError:
        report["truth_burnable_cells"] = None
        report["burnable_mismatch_vs_truth"] = None

    layers = {
        "elevation": elevation.astype(np.float32),
        "slope_deg": slope_deg.astype(np.float32),
        "fuel_density": fuel_density.astype(np.float32),
        "moisture": moisture.astype(np.float32),
        "burnable": burnable,
        "land_cover_code": land_cover_code,
        "fuel_class": fuel_class,
    }
    return layers, report


def load_truth(core_dir: str | Path | None = None, scenario: str = "CAL01",
               cutoff: int | None = None) -> dict:
    """Load ``calibration_truth.csv`` into 64 x 64 arrays (CORE orientation).

    Returns a dict with ``burning_now``, ``affected_now``, ``new_affected_3``,
    ``new_affected_6``, ``burnable``; if ``cutoff`` is None the dict has one
    entry per cutoff keyed by step in ``by_cutoff``.
    """
    root = resolve_core_dir(core_dir)
    rows = _read_csv(root / "calibration_truth.csv")
    rows = [r for r in rows if r.get("scenario_id") == scenario]
    cutoffs = sorted({int(r["cutoff_step"]) for r in rows})
    fields = ("burning_now", "affected_now", "new_affected_3", "new_affected_6", "burnable")

    def _grid(step: int) -> dict:
        arrs = {name: np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.int32) for name in fields}
        for row in rows:
            if int(row["cutoff_step"]) != int(step):
                continue
            r, c = cell_id_to_row_col(row["cell_id"])
            for name in fields:
                arrs[name][r, c] = int(float(row[name]))
        return arrs

    if cutoff is not None:
        return _grid(int(cutoff))
    return {"by_cutoff": {c: _grid(c) for c in cutoffs}, "cutoffs": cutoffs}


def _circular_median_deg(values: np.ndarray) -> float:
    """Circular median of angles in degrees (shortest half-arc midpoint)."""
    vals = np.sort(np.mod(np.asarray(values, dtype=float), 360.0))
    n = vals.size
    if n == 0:
        return float("nan")
    if n == 1:
        return float(vals[0])
    extended = np.concatenate([vals, vals + 360.0])
    half = n // 2
    spans = extended[half:half + n] - extended[:n]
    i = int(np.argmin(spans))
    return float(np.mod(vals[i] + spans[i] / 2.0, 360.0))


def _median_series(packets: list[dict], n_steps: int, wrap_invalid: bool,
                   verbose: bool = False) -> dict:
    """Aggregate packets by step with availability and forward fill."""
    steps_with_packets = set()
    for row in packets:
        steps_with_packets.add(int(row["event_step"]))

    speed = np.full(n_steps, np.nan, dtype=float)
    direction = np.full(n_steps, np.nan, dtype=float)
    source_step = np.full(n_steps, -1, dtype=int)
    forwarded = 0
    leading_gap = 0

    for t in range(n_steps):
        eligible = [
            r for r in packets
            if int(r["available_step"]) <= t and int(r["event_step"]) <= t
        ]
        if not eligible:
            continue
        latest = max(int(r["event_step"]) for r in eligible)
        subset = [r for r in eligible if int(r["event_step"]) == latest]
        speeds = [r["_speed_ms"] for r in subset if np.isfinite(r["_speed_ms"])]
        dirs = [r["_direction"] for r in subset if np.isfinite(r["_direction"])]
        if speeds:
            speed[t] = float(np.median(speeds))
        if dirs:
            direction[t] = _circular_median_deg(np.asarray(dirs, dtype=float))
        source_step[t] = latest

    # Count steps whose value comes from an earlier event step (forward fill).
    for t in range(n_steps):
        if source_step[t] >= 0 and source_step[t] < t:
            forwarded += 1
        elif source_step[t] < 0:
            leading_gap += 1

    # Forward-fill gaps in time (speed first, then direction).
    last_s = np.nan
    last_d = np.nan
    for t in range(n_steps):
        if np.isfinite(speed[t]):
            last_s = speed[t]
        elif np.isfinite(last_s):
            speed[t] = last_s
        if np.isfinite(direction[t]):
            last_d = direction[t]
        elif np.isfinite(last_d):
            direction[t] = last_d

    # Leading gaps (no previous value): use the first value available later.
    first_s = next((speed[i] for i in range(n_steps) if np.isfinite(speed[i])), np.nan)
    first_d = next((direction[i] for i in range(n_steps) if np.isfinite(direction[i])), np.nan)
    for t in range(n_steps):
        if not np.isfinite(speed[t]):
            speed[t] = first_s
        if not np.isfinite(direction[t]):
            direction[t] = first_d
    return {
        "speed_ms": speed,
        "direction_deg": direction,
        "source_event_step": source_step,
        "event_steps_present": sorted(steps_with_packets),
        "steps_forward_filled": int(forwarded),
        "steps_leading_filled": int(leading_gap),
    }


def load_weather_packets(core_dir: str | Path | None = None, scenario: str = "CAL01",
                         n_steps: int = 73, wrap_invalid: bool = False,
                         max_available_step: int | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
    """Build the per-step wind series (m/s speed, FROM degrees) for a scenario.

    Rules: keep rows for the scenario, drop duplicate packet_ids, convert
    km/h -> m/s, mark direction outside 0..360 as invalid, take the median
    across stations per step, forward-fill gaps, and use only packets with
    ``available_step <= current step``. If ``max_available_step`` is given,
    packets with ``available_step > max_available_step`` are also dropped
    (used by checkpoint forecasts, where no future packet is visible).
    """
    root = resolve_core_dir(core_dir)
    rows = _read_csv(root / "weather_packets.csv")
    rows = [r for r in rows if r.get("scenario_id") == scenario]
    report: dict = {"scenario": scenario, "packets_raw": len(rows)}

    # Drop duplicate packet_ids (keep first occurrence).
    seen = set()
    unique = []
    for row in rows:
        pid = row.get("packet_id", "")
        if pid in seen:
            continue
        seen.add(pid)
        unique.append(row)
    report["duplicate_packet_ids_dropped"] = len(rows) - len(unique)
    report["packets_after_dedup"] = len(unique)
    if max_available_step is not None:
        cutoff = int(max_available_step)
        before = len(unique)
        unique = [r for r in unique if int(r["available_step"]) <= cutoff]
        report["max_available_step"] = cutoff
        report["packets_after_availability_filter"] = len(unique)
        report["packets_dropped_by_availability"] = before - len(unique)

    # Speed conversion and parsing. Negative and > 30 m/s values are sensor
    # errors (the existing fire_sim cleaner also rejects > 30 m/s).
    kmh = 0
    ms = 0
    bad_blank = 0
    bad_negative = 0
    bad_high = 0
    for row in unique:
        raw = row.get("wind_speed")
        val = _to_float(raw)
        unit = str(row.get("speed_unit", "")).strip().lower()
        if not np.isfinite(val):
            bad_blank += 1
            row["_speed_ms"] = float("nan")
            continue
        if unit in ("km/h", "kmh", "kph"):
            val = val / 3.6
            kmh += 1
        elif unit == "m/s":
            ms += 1
        if val < 0.0:
            bad_negative += 1
            row["_speed_ms"] = float("nan")
        elif val > 30.0:
            bad_high += 1
            row["_speed_ms"] = float("nan")
        else:
            row["_speed_ms"] = float(val)
    report["speed_kmh_converted"] = kmh
    report["speed_ms_kept"] = ms
    report["speed_missing_blank"] = bad_blank
    report["speed_negative_dropped"] = bad_negative
    report["speed_above_30ms_dropped"] = bad_high
    report["speed_missing_or_invalid"] = bad_blank + bad_negative + bad_high

    # Direction validation.
    invalid_blank = 0
    invalid_out_of_range = 0
    invalid_negative = 0
    invalid_gt360 = 0
    invalid_values: list[float] = []
    for row in unique:
        raw = row.get("wind_from_deg")
        val = _to_float(raw)
        if _is_blank(raw) or not np.isfinite(val):
            invalid_blank += 1
            row["_direction"] = float("nan")
            continue
        if val < 0.0 or val > 360.0:
            invalid_out_of_range += 1
            if val < 0.0:
                invalid_negative += 1
            if val > 360.0:
                invalid_gt360 += 1
            invalid_values.append(val)
            row["_direction"] = float(np.mod(val, 360.0)) if wrap_invalid else float("nan")
        else:
            row["_direction"] = float(val % 360.0)
    report["direction_missing_blank"] = invalid_blank
    report["direction_out_of_range"] = invalid_out_of_range
    report["direction_below_0"] = invalid_negative
    report["direction_above_360"] = invalid_gt360
    report["direction_invalid_total"] = invalid_blank + invalid_out_of_range

    availability = [int(r["available_step"]) - int(r["event_step"]) for r in unique]
    report["packet_delay_steps_min"] = int(min(availability)) if availability else 0
    report["packet_delay_steps_max"] = int(max(availability)) if availability else 0
    report["packets_with_delay_gt0"] = int(sum(1 for d in availability if d > 0))

    base = _median_series(unique, n_steps, wrap_invalid=False)
    report["event_steps_present"] = base["event_steps_present"]
    report["steps_forward_filled"] = base["steps_forward_filled"]
    report["steps_leading_filled"] = base["steps_leading_filled"]
    report["wind_speed_ms_min"] = float(np.nanmin(base["speed_ms"])) if n_steps else 0.0
    report["wind_speed_ms_max"] = float(np.nanmax(base["speed_ms"])) if n_steps else 0.0
    report["wind_direction_min"] = float(np.nanmin(base["direction_deg"])) if n_steps else 0.0
    report["wind_direction_max"] = float(np.nanmax(base["direction_deg"])) if n_steps else 0.0

    # How the series would behave if out-of-range directions were wrapped.
    if invalid_out_of_range:
        wrapped_unique = []
        for row in unique:
            copy_row = dict(row)
            raw = row.get("wind_from_deg")
            val = _to_float(raw)
            if np.isfinite(val) and (val < 0.0 or val > 360.0):
                copy_row["_direction"] = float(np.mod(val, 360.0))
            wrapped_unique.append(copy_row)
        wrapped = _median_series(wrapped_unique, n_steps, wrap_invalid=True)
        diff = np.abs((wrapped["direction_deg"] - base["direction_deg"] + 180.0) % 360.0 - 180.0)
        report["wrap_invalid_count"] = int(invalid_out_of_range)
        report["wrap_steps_direction_changed_gt_1deg"] = int((diff > 1.0).sum())
        report["wrap_max_abs_direction_diff_deg"] = float(diff.max()) if diff.size else 0.0
        report["wrap_mean_abs_direction_diff_deg"] = float(diff.mean()) if diff.size else 0.0
    else:
        report["wrap_invalid_count"] = 0
        report["wrap_steps_direction_changed_gt_1deg"] = 0
        report["wrap_max_abs_direction_diff_deg"] = 0.0
        report["wrap_mean_abs_direction_diff_deg"] = 0.0

    return base["speed_ms"].copy(), base["direction_deg"].copy(), report


def weather_for_config(cfg: dict, t: int) -> tuple[float, float]:
    """Cached core weather (speed m/s, FROM degrees) at step ``t`` for weather_at."""
    w = cfg.get("weather", {}) or {}
    core_dir = w.get("core_dir")
    if core_dir:
        base = Path(cfg.get("_config_dir", ROOT))
        path = Path(core_dir)
        core_dir = path if path.is_absolute() else (base / path)
    scenario = str(w.get("scenario_id", "CAL01"))
    t = int(t)
    available_cutoff = w.get("available_step_cutoff")
    if available_cutoff is not None:
        available_cutoff = int(available_cutoff)
    n_steps = max(int(w.get("n_steps", 73)), t + 1, int(cfg.get("max_steps", 144)) + 1)
    # Keep a stable cache size: build 144 steps once for normal runs.
    key = (str(resolve_core_dir(core_dir)), scenario, n_steps, available_cutoff)
    if key not in _WEATHER_CACHE:
        speed, direction, _report = load_weather_packets(
            core_dir=core_dir, scenario=scenario, n_steps=n_steps,
            max_available_step=available_cutoff,
        )
        _WEATHER_CACHE[key] = (speed, direction, _report)
    speed, direction, _report = _WEATHER_CACHE[key]
    idx = min(max(t, 0), len(speed) - 1)
    return float(speed[idx]), float(direction[idx])


def load_resources(core_dir: str | Path | None = None) -> list[dict]:
    """Load ``core_reference/resources.csv`` in CORE orientation units."""
    root = resolve_core_dir(core_dir)
    rows = _read_csv(root / "core_reference" / "resources.csv")
    units = []
    for row in rows:
        r, c = cell_id_to_row_col(row["start_cell"])
        units.append({
            "id": str(row["unit_id"]),
            "start": [r, c],
            "speed_m_per_min": float(row["speed_m_per_min"]),
            "capacity_cells": int(float(row["capacity_cells"])),
            "cooldown_min": float(row["cooldown_min"]),
            "start_cell": str(row["start_cell"]),
        })
    return units


def units_from_resources(path: str | Path, time_step_minutes: float = 10.0,
                         cell_size_m: float = 100.0,
                         orientation: str = "engine") -> list[dict]:
    """Load resources.csv as engine unit config entries.

    speed_m_per_min -> cells per step: speed_m_per_min * time_step_minutes / cell_size_m
    cooldown_min    -> steps: ceil(cooldown_min / time_step_minutes)
    start_cell      -> [row, col]; if orientation is "engine" rows are flipped
                       (63 - row) to match the engine's row 0 = north.
    """
    rows = _read_csv(Path(path))
    units = []
    for row in rows:
        r, c = cell_id_to_row_col(row["start_cell"])
        if orientation == "engine":
            r = GRID_SIZE - 1 - r
        speed = float(row["speed_m_per_min"]) * float(time_step_minutes) / float(cell_size_m)
        cooldown = int(math.ceil(float(row["cooldown_min"]) / float(time_step_minutes)))
        units.append({
            "id": str(row["unit_id"]),
            "speed_cells_per_step": float(speed),
            "capacity_cells": int(float(row["capacity_cells"])),
            "cooldown_steps": cooldown,
            "start": [int(r), int(c)],
            "source": "resources_csv",
        })
    return units


def data_quality_report(core_dir: str | Path | None = None, scenario: str = "CAL01",
                        n_steps: int = 73) -> dict:
    """Build and print the data-quality report for terrain and weather."""
    _layers, terrain_report = load_terrain(core_dir)
    _speed, _direction, weather_report = load_weather_packets(
        core_dir=core_dir, scenario=scenario, n_steps=n_steps
    )
    report = {"terrain": terrain_report, "weather": weather_report}
    print("CORE data-quality report")
    print("  terrain:")
    for key, value in terrain_report.items():
        print(f"    {key}: {value}")
    print(f"  weather ({scenario}):")
    for key, value in weather_report.items():
        if key == "event_steps_present":
            value = f"{len(value)} steps: {value}"
        print(f"    {key}: {value}")
    return report


if __name__ == "__main__":
    data_quality_report()
