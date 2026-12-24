"""Real-data adapters for Mission 01: The Fireline (Phase 5 B1).

Read-only on teammate files:
    ../data/processed/public/{elevation,slope,vegetation,moisture}.npy
    ../data/processed/public/outputs/<scenario>/risk_map.npy
    ../data/processed/public/scenarios/<scenario>.npz
    ../docs/data_issues_log.md

Writes only under platform/data_real/ and platform/results_real/:
    data_real/processed/{elevation,slope,vegetation,moisture,risk_map,wind_schedule}.npy
    data_real/docs/cleaning_log.md
    data_real/data_source.json  {"source": "real", "missing": [...]}
    results_real/               (created, empty until runs exist)

Wind direction: the scenario files store wind_speed in m/s and wind_direction
as the meteorological FROM direction (degrees clockwise from north). The
platform contract wants km/h and the direction the wind blows TOWARD, so:
    speed_kmh = wind_speed * 3.6
    direction_toward = (wind_direction_from + 180) % 360
A wind blowing FROM west (270) therefore becomes TOWARD east (90), and the
arrow on page 2 points east.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import yaml

PLATFORM_ROOT = Path(__file__).resolve().parents[2]
if str(PLATFORM_ROOT) not in sys.path:
    sys.path.insert(0, str(PLATFORM_ROOT))

SPEED_MS_TO_KMH = 3.6
HALF_TURN_DEG = 180.0
FULL_TURN_DEG = 360.0
MAX_WIND_KMH = 120.0
REAL_LAYERS = ("elevation", "slope", "vegetation", "moisture")
DEFAULT_CORE_LAYER_FILES = {
    "elevation": "elevation.npy",
    "slope": "slope.npy",
    "vegetation": "fuel_density.npy",
    "moisture": "fuel_moisture.npy",
}
CORE_WIND_FILE = "wind_hourly.npz"
LAYER_RANGES = {
    "elevation": (0.0, 6000.0),
    "slope": (0.0, 90.0),
    "vegetation": (0.0, 1.0),
    "moisture": (0.0, 1.0),
    "risk_map": (0.0, 1.0),
}
CLEANING_LOG_NOTICE = """# Cleaning log

> **Notice (Integration, Phase 5):** this is the synthetic-data log copied from
> `docs/data_issues_log.md` until the ML lead replaces it. It describes the
> synthetic training dataset, not the real Nilgiris layers. Treat it as a
> synthetic-data log only.

## Synthetic-data log (source: docs/data_issues_log.md)

"""


def wind_schedule_from_sources(wind_speed_ms, wind_direction_from_deg) -> np.ndarray:
    """Build the contract wind schedule (n, 2) float32 from m/s and FROM degrees.

    Column 0 is km/h; column 1 is the direction the wind blows TOWARD.
    """
    speed_ms = np.asarray(wind_speed_ms, dtype=np.float64).reshape(-1)
    direction_from = np.asarray(wind_direction_from_deg, dtype=np.float64).reshape(-1)
    if speed_ms.shape != direction_from.shape:
        raise ValueError(
            f"wind speed shape {speed_ms.shape} != direction shape {direction_from.shape}")
    if speed_ms.size == 0:
        raise ValueError("wind series is empty")
    if not (np.isfinite(speed_ms).all() and np.isfinite(direction_from).all()):
        raise ValueError("wind series contains NaN or inf")
    speed_kmh = speed_ms * SPEED_MS_TO_KMH
    direction_toward = (direction_from + HALF_TURN_DEG) % FULL_TURN_DEG
    direction_toward = direction_toward % FULL_TURN_DEG
    if float(speed_kmh.min()) < 0.0 or float(speed_kmh.max()) > MAX_WIND_KMH:
        raise ValueError(
            f"wind speed {float(speed_kmh.min()):.3g}..{float(speed_kmh.max()):.3g} km/h "
            f"outside 0..{MAX_WIND_KMH:g}")
    if float(direction_toward.min()) < 0.0 or float(direction_toward.max()) >= FULL_TURN_DEG:
        raise ValueError(
            f"wind direction {float(direction_toward.min()):.3g}.."
            f"{float(direction_toward.max()):.3g} deg outside 0..{FULL_TURN_DEG:g}")
    return np.stack([speed_kmh, direction_toward], axis=1).astype(np.float32)


def wind_schedule_from_scenario(scenario_path: Path) -> np.ndarray:
    """Contract wind schedule from a scenario .npz (wind_speed m/s, FROM deg)."""
    scenario_path = Path(scenario_path)
    if not scenario_path.exists():
        raise FileNotFoundError(f"scenario file missing: {scenario_path}")
    with np.load(scenario_path, allow_pickle=False) as z:
        for key in ("wind_speed", "wind_direction"):
            if key not in z.files:
                raise ValueError(f"{scenario_path.name} has no key {key!r}")
        return wind_schedule_from_sources(z["wind_speed"], z["wind_direction"])


def wind_schedule_from_core_hourly(npz_path: Path, n_steps: int,
                                    step_minutes: int = 10) -> np.ndarray:
    """Contract wind schedule from core wind_hourly.npz (hourly, 24 h).

    wind_u / wind_v are in m/s and are averaged over the grid to one series.
    The hourly series is interpolated linearly to 10-minute steps. Steps after
    the last hour (23) hold the last hourly value. Direction in the file is
    meteorological FROM; the contract wants TOWARD and km/h.
    """
    npz_path = Path(npz_path)
    if not npz_path.exists():
        raise FileNotFoundError(f"core wind file missing: {npz_path}")
    with np.load(npz_path, allow_pickle=False) as z:
        for key in ("hours", "wind_u", "wind_v"):
            if key not in z.files:
                raise ValueError(f"{npz_path.name} has no key {key!r}")
        hours = np.asarray(z["hours"], dtype=np.float64).reshape(-1)
        u = np.asarray(z["wind_u"], dtype=np.float64)
        v = np.asarray(z["wind_v"], dtype=np.float64)
    if u.ndim != 3 or v.ndim != 3 or u.shape != v.shape or u.shape[0] != hours.size:
        raise ValueError(f"core wind shapes u={u.shape}, v={v.shape}, hours={hours.shape} do not match")
    if hours.size < 24 or hours[0] != 0 or hours[-1] < 23 or not np.allclose(np.diff(hours), 1.0):
        raise ValueError(f"core wind hours {hours.tolist()[:3]}..{hours.tolist()[-1:]} do not cover 24 hourly values")
    if not (np.isfinite(u).all() and np.isfinite(v).all()):
        raise ValueError("core wind contains NaN or inf")
    u_hourly = u.mean(axis=(1, 2))
    v_hourly = v.mean(axis=(1, 2))
    t_hours = np.arange(n_steps, dtype=np.float64) * float(step_minutes) / 60.0
    u_step = np.interp(t_hours, hours, u_hourly)
    v_step = np.interp(t_hours, hours, v_hourly)
    speed_ms = np.hypot(u_step, v_step)
    direction_from = (np.degrees(np.arctan2(-u_step, -v_step))) % FULL_TURN_DEG
    return wind_schedule_from_sources(speed_ms, direction_from)


def validate_layer(name: str, arr, size: int) -> np.ndarray:
    """Check shape (size, size), dtype float32, finite values and contract range."""
    if name not in LAYER_RANGES:
        raise ValueError(f"unknown layer name: {name!r}")
    a = np.asarray(arr)
    if a.shape != (size, size):
        raise ValueError(f"{name}: shape {a.shape} != {(size, size)}")
    if a.dtype != np.float32:
        raise ValueError(f"{name}: dtype {a.dtype} != float32")
    if not bool(np.isfinite(a).all()):
        raise ValueError(f"{name}: contains NaN or inf")
    lo, hi = float(a.min()), float(a.max())
    rlo, rhi = LAYER_RANGES[name]
    if lo < rlo or hi > rhi:
        raise ValueError(f"{name}: range [{lo:.3g}, {hi:.3g}] outside {rlo:g}..{rhi:g}")
    return a


def risk_map_from_scenario(output_dir: Path, size: int) -> np.ndarray:
    """Risk map from outputs/<scenario>/risk_map.npy (Monte Carlo of the calibrated fire simulator, ML lead; no ground truth)."""
    path = Path(output_dir) / "risk_map.npy"
    if not path.exists():
        raise FileNotFoundError(f"scenario risk map missing: {path}")
    return validate_layer("risk_map", np.load(path, allow_pickle=False), size)


def select_layers(cfg: dict, platform_root: Path | str, size: int) -> tuple[dict, str, list[str]]:
    """Pick the four fire layers from core (default) or public.

    paths.layer_source = core | public. With core, all four layers must exist
    in paths.core_layers with the contract shape/dtype/range. If any is missing
    or invalid, all four come from public and the missing names are returned.
    Returns (layers, layer_source, core_layers_missing).
    """
    root = Path(platform_root)
    cfg = cfg or {}
    paths = cfg.get("paths") or {}
    requested = str(paths.get("layer_source", "core")).lower()
    if requested not in ("core", "public"):
        raise ValueError(f"paths.layer_source={requested!r} must be 'core' or 'public'")
    repo_root = root.parent
    public = repo_root / "data" / "processed" / "public"
    core_dir = root / str(paths.get("core_layers", "../data/processed/core"))
    layer_files = {**DEFAULT_CORE_LAYER_FILES, **dict(paths.get("core_layer_files") or {})}

    core_missing: list[str] = []
    if requested == "core":
        core_layers: dict[str, np.ndarray] = {}
        for name in REAL_LAYERS:
            src = core_dir / str(layer_files[name])
            if not src.exists():
                core_missing.append(name)
                continue
            try:
                core_layers[name] = validate_layer(name, np.load(src, allow_pickle=False), size)
            except Exception:  # noqa: BLE001 - bad core layer means missing for selection
                core_missing.append(name)
        if not core_missing:
            return core_layers, "core", []

    if not public.exists():
        raise FileNotFoundError(f"teammate public data folder missing: {public}")
    layers: dict[str, np.ndarray] = {}
    for name in REAL_LAYERS:
        source = public / f"{name}.npy"
        if not source.exists():
            raise FileNotFoundError(f"teammate layer missing: {source}")
        layers[name] = validate_layer(name, np.load(source, allow_pickle=False), size)
    return layers, "public", core_missing


def cleaning_log_text(source_log: Path) -> str:
    """Copy of docs/data_issues_log.md with the synthetic-data notice on top."""
    source_log = Path(source_log)
    body = source_log.read_text(encoding="utf-8") if source_log.exists() else ""
    return CLEANING_LOG_NOTICE + body


def build_real(platform_root: Path | str | None = None) -> dict:
    """Build data_real/ and results_real/ from the teammate files (read-only)."""
    root = Path(platform_root) if platform_root is not None else PLATFORM_ROOT
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    cfg_path = root / "config.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"config.yaml missing under {root}")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    paths = cfg.get("paths") or {}
    scenario = str(paths.get("scenario", "wind_shift"))
    real_root = root / str(paths.get("real_root", "data_real"))
    real_results = root / str(paths.get("real_results", "results_real"))
    size = int(cfg["grid"]["size"])
    n_steps = int(cfg["time"]["n_steps"])

    repo_root = root.parent
    public = repo_root / "data" / "processed" / "public"
    if not public.exists():
        raise FileNotFoundError(f"teammate public data folder missing: {public}")

    proc_out = real_root / "processed"
    proc_out.mkdir(parents=True, exist_ok=True)
    real_results.mkdir(parents=True, exist_ok=True)

    layers, layer_source, core_missing = select_layers(cfg, root, size)
    core_dir = root / str(paths.get("core_layers", "../data/processed/core"))
    for name in REAL_LAYERS:
        np.save(proc_out / f"{name}.npy", layers[name].astype(np.float32, copy=False))

    risk = risk_map_from_scenario(public / "outputs" / scenario, size)
    np.save(proc_out / "risk_map.npy", risk.astype(np.float32, copy=False))

    scenario_path = public / "scenarios" / f"{scenario}.npz"
    core_wind_path = core_dir / CORE_WIND_FILE
    core_wind_rel = f"data/processed/core/{CORE_WIND_FILE}"
    weather_info: dict = {}
    wind = None
    if core_wind_path.exists():
        try:
            wind = wind_schedule_from_core_hourly(
                core_wind_path, n_steps, int(cfg["time"].get("step_minutes", 10)))
            weather_info = {"source": "core", "file": core_wind_rel}
        except Exception as exc:  # noqa: BLE001 - bad core wind falls back to public
            weather_info = {"source": "public",
                            "file": f"data/processed/public/scenarios/{scenario}.npz",
                            "note": f"core wind not used: {exc}"}
    if wind is None:
        wind = wind_schedule_from_scenario(scenario_path)
        if not weather_info:
            weather_info = {"source": "public",
                            "file": f"data/processed/public/scenarios/{scenario}.npz"}
    if wind.shape != (n_steps, 2):
        raise ValueError(f"wind_schedule shape {wind.shape} != {(n_steps, 2)}")
    np.save(proc_out / "wind_schedule.npy", wind.astype(np.float32, copy=False))

    docs_out = real_root / "docs"
    docs_out.mkdir(parents=True, exist_ok=True)
    log_text = cleaning_log_text(repo_root / "docs" / "data_issues_log.md")
    (docs_out / "cleaning_log.md").write_text(log_text, encoding="utf-8")

    # Units from core_reference/resources.csv -> {real_root}/units.json.
    from src.data import core_units
    from src.viz import player as _player

    try:
        units_info = core_units.build_units_json(root, cfg)
    except (_player.MissingFileError, ValueError) as exc:
        rel = core_units.resources_rel(cfg)
        owner = _player.owner_for(cfg, rel)
        units_core_path = root / "data" / "processed" / "units_core.json"
        fallback_used = False
        if isinstance(exc, _player.MissingFileError) and units_core_path.is_file():
            try:
                _payload = json.loads(units_core_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                _payload = None
            if isinstance(_payload, dict) and isinstance(_payload.get("units"), list):
                _payload["source"] = "committed derived table (organizer file not in repo)"
                _payload.pop("resources_path", None)
                real_root.mkdir(parents=True, exist_ok=True)
                (real_root / "units.json").write_text(
                    json.dumps(_payload, indent=2), encoding="utf-8")
                units_info = {
                    "source": "committed derived table (organizer file not in repo)",
                    "found": True,
                    "file": f"{real_root.name}/units.json",
                    "count": len(_payload.get("units") or []),
                }
                fallback_used = True
        if not fallback_used:
            if isinstance(exc, _player.MissingFileError):
                message = str(exc)
                missing_rel = exc.rel_path
            else:
                message = f"file invalid: {rel} (owner: {owner}): {exc}"
                missing_rel = rel
            units_info = {
                "source": "core_resources",
                "found": False,
                "file": f"{real_root.name}/units.json",
                "missing": missing_rel,
                "owner": owner,
                "message": message,
            }

    from src.data import coverage

    rows = coverage.coverage_rows(root, cfg, profile="real")
    missing = coverage.missing_items(rows)
    layer_names = {name: layer_source for name in REAL_LAYERS}
    risk_source = "core" if (layer_source == "core" and (root / "data" / "processed" / "risk_map.npy").exists()) else "public"
    payload = {
        "source": "real",
        "layer_source": layer_source,
        "core_layers_missing": core_missing,
        "layers": layer_names,
        "risk_map": {"source": risk_source},
        "weather": weather_info,
        "units": {k: v for k, v in units_info.items() if k != "units"},
        "missing": missing,
    }
    (real_root / "data_source.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {
        "rows": rows,
        "missing": missing,
        "real_root": real_root,
        "real_results": real_results,
        "scenario": scenario,
        "layer_source": layer_source,
        "core_layers_missing": core_missing,
        "core_layer_files": {k: str(v) for k, v in ({**DEFAULT_CORE_LAYER_FILES, **dict(paths.get("core_layer_files") or {})}).items() if k in REAL_LAYERS},
        "weather": weather_info,
        "units": units_info,
    }
