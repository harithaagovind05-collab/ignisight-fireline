"""Load real Nilgiris layers and weather from the summit-expedition repo.

The repo stores processed 64x64 layers in ``data/processed/public/`` and ML
outputs in ``models/``. This module converts them to the FIRELINE state
format:

    vegetation (float density 0..1) -> fuel class 0..4
    spread_prior (8, 64, 64)        -> (64, 64) mean over the 8 directions
    weather_10min.npz               -> wind speed, wind FROM direction and
                                       moisture_scale per 10-minute step

With ``repo_data.source: "core"`` (the default) the engine reads the same CORE
files as the dashboard: ``data/processed/core/`` (flipped from dataset row 0 =
south to engine row 0 = north) and ``wind_hourly.npz`` (hourly u/v interpolated
to 10-minute steps). ``legacy_public`` keeps the old public path as a fallback.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

_CACHE: dict = {}


def config_root(cfg: dict) -> Path:
    """Directory that holds config.yaml (used to resolve relative paths)."""
    return Path(cfg.get("_config_dir") or ".").resolve()


def repo_root(cfg: dict) -> Path:
    """Resolve ``repo_data.root`` against the config directory.

    Falls back to ``<root>/repo`` so the same config works in the workspace
    (fireline/ next to repo/) and inside the repo (fireline/ in repo/).
    """
    rd = cfg.get("repo_data") or {}
    root = Path(rd.get("root", ".."))
    if not root.is_absolute():
        root = config_root(cfg) / root
    root = root.resolve()
    source = str(rd.get("source", "core")).strip().lower()
    if source == "core":
        sub = rd.get("core_layers_dir", "data/processed/core")
    else:
        sub = rd.get("layers_dir", "data/processed/public")
    if not (root / sub).is_dir() and (root / "repo" / sub).is_dir():
        root = root / "repo"
    return root


def resolve_path(cfg: dict, path: str | Path) -> Path:
    """Resolve a config path: absolute, cwd-relative, or config-relative."""
    p = Path(path)
    if p.is_absolute() or p.exists():
        return p
    cand = config_root(cfg) / p
    return cand if cand.exists() else p


def _fuel_from_density(density: np.ndarray) -> np.ndarray:
    """Map vegetation density (0..1) to fuel class id (0..4).

    0 bare rock, 1 grass, 2 shola, 3 plantation, 4 scrub.
    """
    d = np.asarray(density, dtype=np.float32)
    fuel = np.zeros(d.shape, dtype=np.int32)
    fuel[(d >= 0.10) & (d < 0.50)] = 4   # sparse cover -> scrub
    fuel[(d >= 0.50) & (d < 0.70)] = 1   # medium cover -> grass
    fuel[(d >= 0.70) & (d < 0.95)] = 3   # dense cover -> plantation
    fuel[d >= 0.95] = 2                  # full canopy -> shola
    return fuel


def _repo_dir(cfg: dict, key: str, default: str) -> Path:
    rd = cfg.get("repo_data") or {}
    return repo_root(cfg) / rd.get(key, default)


def scenario_canonical_name(cfg: dict) -> str | None:
    """Platform scenario name for the active run (aliases applied)."""
    w = cfg.get("weather") or {}
    name = (
        cfg.get("_weather_scenario")
        or cfg.get("_scenario_name")
        or w.get("scenario")
        or w.get("window")
    )
    if name is None:
        return None
    aliases = w.get("scenario_aliases") or {}
    return aliases.get(name, name)


def scenario_npz_path(cfg: dict, name: str | None = None) -> str:
    """Path to data/processed/public/scenarios/<name>.npz."""
    name = name or scenario_canonical_name(cfg)
    if not name:
        raise ValueError(
            "weather.source='scenario_npz' needs a scenario name "
            "(use apply_scenario or set weather.scenario)."
        )
    path = _repo_dir(cfg, "scenarios_dir", "data/processed/public/scenarios") / f"{name}.npz"
    if not path.exists():
        raise FileNotFoundError(f"scenario weather file missing: {path}")
    return str(path)


@lru_cache(maxsize=8)
def _load_scenario_series(path: str) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {
            "wind_speed": z["wind_speed"].astype(np.float32),
            "wind_direction": z["wind_direction"].astype(np.float32),
            "moisture": z["moisture"].astype(np.float32),
        }


def scenario_weather_at(t: int, path: str) -> tuple[float, float, float]:
    """Weather from a platform scenario npz at step ``t``.

    Returns (wind_speed m/s, wind_direction FROM deg, moisture 0..1).
    ``moisture`` is absolute: make_state sets the moisture layer to 1.0 when
    weather.source='scenario_npz', so moisture * moisture_scale = moisture[t].
    """
    s = _load_scenario_series(path)
    n = len(s["wind_speed"])
    i = int(t) % n
    return (
        float(s["wind_speed"][i]),
        float(s["wind_direction"][i]),
        float(s["moisture"][i]),
    )


def load_scenario_layers(cfg: dict) -> dict | None:
    """Risk / vulnerability / spread prior from outputs/<scenario>/.

    Active only when ``weather.source == 'scenario_npz'`` and the run does
    not override wind or moisture.
    """
    w = cfg.get("weather") or {}
    if str(w.get("source", "weather_10min")) != "scenario_npz":
        return None
    if cfg.get("_wind_override", False):
        return None
    name = scenario_canonical_name(cfg)
    if not name:
        return None
    out_dir = _repo_dir(cfg, "outputs_dir", "data/processed/public/outputs") / name
    if not out_dir.is_dir():
        return None
    layers: dict = {}
    p = out_dir / "risk_map.npy"
    if p.exists():
        layers["risk_map"] = np.clip(np.load(p).astype(np.float32), 0.0, 1.0)
    p = out_dir / "vulnerability_map.npy"
    if p.exists():
        layers["vulnerability_map"] = np.clip(np.load(p).astype(np.float32), 0.0, 1.0)
    p = out_dir / "spread_prior_example_step.npy"
    if p.exists():
        prior = np.load(p).astype(np.float32)
        if prior.ndim == 3:
            prior = prior.mean(axis=0)
        layers["spread_prior"] = np.clip(prior, 0.0, 1.0)
    return layers or None


_CORE_LAND_COVER_FUEL = np.array([2, 1, 0, 4], dtype=np.int32)


def _risk_map_source_path(cfg: dict, root: Path, rd: dict,
                          models_dir: Path) -> Path:
    """Resolve the risk map file for the configured source.

    ``platform`` (default) reads the official platform map at
    ``risk_map.path`` (relative to the repo root, no flip). If that key is
    absent, fall back to ``repo_data.platform_risk_file``. ``models_legacy``
    keeps the old ``models/risk_map.npy`` path selectable.
    """
    rm_cfg = cfg.get("risk_map") or {}
    source = str(rm_cfg.get("source", "platform")).strip().lower()
    if source == "models_legacy":
        return models_dir / "risk_map.npy"
    if source != "platform":
        raise ValueError(
            f"risk_map.source={source!r} must be 'platform' or 'models_legacy'"
        )
    rel = rm_cfg.get("path")
    if rel is None:
        rel = (rd or {}).get(
            "platform_risk_file", "platform/data/processed/risk_map.npy"
        )
    path = Path(rel)
    if not path.is_absolute():
        path = root / path
    if not path.exists():
        raise FileNotFoundError(f"platform risk map not found: {path}")
    return path


def _load_risk_map(cfg: dict, root: Path, rd: dict,
                   models_dir: Path) -> np.ndarray:
    path = _risk_map_source_path(cfg, root, rd, models_dir)
    risk = np.load(path).astype(np.float32)
    return np.clip(risk, 0.0, 1.0).astype(np.float32)


def _model_layers(cfg: dict, root: Path, rd: dict, models_dir: Path) -> dict:
    risk = _load_risk_map(cfg, root, rd, models_dir)
    vuln = np.load(models_dir / "vulnerability_map.npy").astype(np.float32)
    prior = np.load(models_dir / "spread_prior.npy").astype(np.float32)
    if prior.ndim == 3:
        prior = prior.mean(axis=0)
    return {
        "risk_map": risk,
        "vulnerability_map": np.clip(vuln, 0.0, 1.0).astype(np.float32),
        "spread_prior": np.clip(prior, 0.0, 1.0).astype(np.float32),
    }


def _aspect_from_elevation(elevation: np.ndarray) -> np.ndarray:
    d_row, d_col = np.gradient(elevation.astype(np.float64))
    return (np.degrees(np.arctan2(-d_col, -d_row)) % 360.0).astype(np.float32)


def _load_core_repo_layers(cfg: dict, root: Path, rd: dict,
                           models_dir: Path) -> dict:
    core_dir = root / rd.get("core_layers_dir", "data/processed/core")

    def _load(name: str) -> np.ndarray:
        path = core_dir / f"{name}.npy"
        if not path.exists():
            raise FileNotFoundError(f"CORE layer missing: {path}")
        return np.load(path, allow_pickle=False)

    # CORE files use dataset orientation (row 0 = south). The engine and the
    # dashboard use row 0 = north, so flip rows once.
    elevation = np.flipud(_load("elevation")).astype(np.float32)
    slope = np.flipud(_load("slope")).astype(np.float32)
    fuel_density = np.clip(np.flipud(_load("fuel_density")).astype(np.float32), 0.0, 1.0)
    moisture = np.clip(np.flipud(_load("fuel_moisture")).astype(np.float32), 0.0, 1.0)
    burnable = np.flipud(_load("burnable")).astype(np.float32) > 0.5
    land_cover_code = np.rint(
        np.flipud(_load("land_cover_code")).astype(np.float32)
    ).astype(np.int32)
    code = np.clip(land_cover_code, 0, len(_CORE_LAND_COVER_FUEL) - 1)
    vegetation = _CORE_LAND_COVER_FUEL[code].astype(np.int32)
    vegetation[~burnable] = 0

    layers = {
        "elevation": elevation,
        "slope": slope,
        "aspect": _aspect_from_elevation(elevation),
        "vegetation": vegetation,
        "fuel_density": fuel_density,
        "moisture": moisture,
        "burnable": burnable,
        "land_cover_code": land_cover_code,
    }
    layers.update(_model_layers(cfg, root, rd, models_dir))
    return layers

def _load_legacy_public_repo_layers(cfg: dict, rd: dict, root: Path,
                                    models_dir: Path) -> dict:
    layers_dir = root / rd.get("layers_dir", "data/processed/public")
    elevation = np.load(layers_dir / "elevation.npy").astype(np.float32)
    slope = np.load(layers_dir / "slope.npy").astype(np.float32)
    density = np.clip(
        np.load(layers_dir / "vegetation.npy").astype(np.float32), 0.0, 1.0
    )
    vegetation = _fuel_from_density(density)
    moisture = np.clip(
        np.load(layers_dir / "moisture.npy").astype(np.float32), 0.0, 1.0
    )
    layers = {
        "elevation": elevation,
        "slope": slope,
        "aspect": _aspect_from_elevation(elevation),
        "vegetation": vegetation,
        "fuel_density": density,
        "moisture": moisture,
    }
    layers.update(_model_layers(cfg, root, rd, models_dir))
    return layers


def risk_map_path(cfg: dict):
    """Resolved path to the risk map used for a run, or None if synthetic."""
    rd = cfg.get("repo_data") or {}
    if not rd.get("enabled", False):
        return None
    root = repo_root(cfg)
    models_dir = root / rd.get("models_dir", "models")
    try:
        return _risk_map_source_path(cfg, root, rd, models_dir)
    except Exception:
        return None


def risk_map_sha256(cfg: dict) -> str | None:
    """SHA-256 of the resolved risk map file, or None if unavailable."""
    import hashlib

    path = risk_map_path(cfg)
    if path is None:
        return None
    path = Path(path)
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_repo_layers(cfg: dict) -> dict | None:
    """Return layer dict from the repo, or None when repo_data is disabled."""
    rd = cfg.get("repo_data") or {}
    if not rd.get("enabled", False):
        return None
    root = repo_root(cfg)
    source = str(rd.get("source", "core")).strip().lower()
    if source not in ("core", "legacy_public"):
        raise ValueError(
            f"repo_data.source={source!r} must be 'core' or 'legacy_public'"
        )
    models_dir = root / rd.get("models_dir", "models")
    if source == "core":
        core_dir = root / rd.get("core_layers_dir", "data/processed/core")
        key = ("layers_core", str(core_dir), str(models_dir),
               str(cfg.get("risk_map")))
    else:
        layers_dir = root / rd.get("layers_dir", "data/processed/public")
        key = ("layers_legacy_public", str(layers_dir), str(models_dir),
               str(cfg.get("risk_map")))
    if key in _CACHE:
        return _CACHE[key]

    if source == "core":
        layers = _load_core_repo_layers(cfg, root, rd, models_dir)
    else:
        layers = _load_legacy_public_repo_layers(cfg, rd, root, models_dir)
    _CACHE[key] = layers
    return layers


@lru_cache(maxsize=8)
def _load_weather_series(path: str) -> dict:
    with np.load(path, allow_pickle=False) as z:
        speed = z["wind_speed"].astype(np.float32)
        direction = z["wind_direction"].astype(np.float32)
        m = np.clip(
            0.6 * z["relative_humidity"] / 100.0
            + 0.25 * (1.0 - np.clip(z["temperature"] / 45.0, 0.0, 1.0))
            + 0.15 * (z["precipitation"] > 0),
            0.0,
            1.0,
        ).astype(np.float32)
        precipitation = z["precipitation"].astype(np.float32)
    return {
        "wind_speed": speed,
        "wind_dir_deg": direction,
        "moisture": m,
        "moisture_mean": float(m.mean()) if m.size else 1.0,
        "precipitation": precipitation,
    }


def weather_series_path(cfg: dict) -> str | None:
    """Path to the repo 10-minute weather npz, or None."""
    rd = cfg.get("repo_data") or {}
    if rd.get("enabled", False) and rd.get("weather", True):
        p = repo_root(cfg) / rd.get(
            "weather_file", "data/processed/public/weather_10min.npz"
        )
        if p.exists():
            return str(p)
    w = cfg.get("weather", {}) or {}
    raw = w.get("series_path")
    if raw:
        return str(resolve_path(cfg, raw))
    return None


def core_weather_path(cfg: dict) -> str | None:
    """Path to CORE wind_hourly.npz when repo_data source is core."""
    rd = cfg.get("repo_data") or {}
    if not (rd.get("enabled", False) and rd.get("weather", True)):
        return None
    if str(rd.get("source", "core")).strip().lower() != "core":
        return None
    p = repo_root(cfg) / rd.get(
        "core_weather_file", "data/processed/core/wind_hourly.npz"
    )
    return str(p) if p.exists() else None


@lru_cache(maxsize=8)
def _load_core_wind_hourly(path: str):
    """Hourly CORE wind arrays, reduced to domain-mean u/v components."""
    with np.load(path, allow_pickle=False) as z:
        hours = z["hours"].astype(np.float64)
        u = z["wind_u"].astype(np.float64)
        v = z["wind_v"].astype(np.float64)
    order = np.argsort(hours)
    hours = hours[order]
    u = u[order]
    v = v[order]
    axes = tuple(range(1, u.ndim))
    u_mean = u.mean(axis=axes) if axes else u
    v_mean = v.mean(axis=axes) if axes else v
    return hours, u_mean, v_mean


@lru_cache(maxsize=16)
def _core_wind_series_cached(path: str, n_steps: int,
                             step_minutes: float):
    hours, u_h, v_h = _load_core_wind_hourly(path)
    t_hours = np.arange(int(n_steps), dtype=np.float64) * (float(step_minutes) / 60.0)
    # Interpolate u/v components, not the angle. Hold first/last value outside
    # the hourly series (including when the series is shorter than the run).
    u = np.interp(t_hours, hours, u_h, left=float(u_h[0]), right=float(u_h[-1]))
    v = np.interp(t_hours, hours, v_h, left=float(v_h[0]), right=float(v_h[-1]))
    speed = np.hypot(u, v)
    # Meteorological FROM direction from the wind components (u east, v north):
    # u = -speed*sin(dir), v = -speed*cos(dir).
    direction = np.degrees(np.arctan2(-u, -v)) % 360.0
    direction = np.where(speed > 1e-12, direction, 0.0)
    return speed, direction, u, v


def core_wind_series(cfg: dict) -> dict:
    """Engine wind series from CORE wind_hourly.npz (m/s, FROM deg)."""
    path = core_weather_path(cfg)
    if path is None:
        raise FileNotFoundError(
            "CORE wind_hourly.npz not found (repo_data.core_weather_file)"
        )
    n_steps = int(cfg.get("max_steps", 144))
    step_minutes = float(cfg.get("time_step_minutes", 10))
    speed, direction, u, v = _core_wind_series_cached(
        path, n_steps, step_minutes
    )
    hours, _u_h, _v_h = _load_core_wind_hourly(path)
    return {
        "path": path,
        "hours": hours,
        "speed": speed,
        "direction_from_deg": direction,
        "u": u,
        "v": v,
    }


def core_weather_at(t: int, cfg: dict) -> tuple[float, float]:
    """Wind at step t from CORE wind: (speed m/s, FROM deg)."""
    series = core_wind_series(cfg)
    speed = series["speed"]
    idx = int(np.clip(int(t), 0, len(speed) - 1))
    return float(speed[idx]), float(series["direction_from_deg"][idx])


def data_source_report(cfg: dict) -> str:
    """One-screen report of the layer, wind and unit files used by a run."""
    rd = cfg.get("repo_data") or {}
    if not rd.get("enabled", False):
        return ("[FIRELINE] data source: synthetic (repo_data.enabled=false); "
                f"units={cfg.get('units_options', {}).get('source', 'list')} "
                f"({len(cfg.get('units', []) or [])} units)")
    root = repo_root(cfg)
    source = str(rd.get("source", "core")).strip().lower()
    models_dir = root / rd.get("models_dir", "models")
    risk_path = _risk_map_source_path(cfg, root, rd, models_dir)
    model_files = ", ".join(
        str(p)
        for p in (
            risk_path,
            models_dir / "vulnerability_map.npy",
            models_dir / "spread_prior.npy",
        )
    )
    if source == "core":
        core_dir = root / rd.get("core_layers_dir", "data/processed/core")
        layer_files = ", ".join(
            str(core_dir / f"{name}.npy")
            for name in ("elevation", "slope", "fuel_density", "fuel_moisture",
                         "burnable", "land_cover_code")
        )
        wind_path = core_weather_path(cfg) or (
            root / rd.get("core_weather_file", "data/processed/core/wind_hourly.npz")
        )
        wind_line = (f"{wind_path} (hourly wind_u/wind_v -> 10-min steps; "
                     "m/s, direction FROM, 0=N; spatial mean)")
    else:
        layers_dir = root / rd.get("layers_dir", "data/processed/public")
        layer_files = ", ".join(
            str(layers_dir / f"{name}.npy")
            for name in ("elevation", "slope", "vegetation", "moisture")
        )
        weather_file = root / rd.get(
            "weather_file", "data/processed/public/weather_10min.npz"
        )
        wind_line = f"{weather_file} (10-min public weather; m/s, direction FROM)"

    opts = cfg.get("units_options") or {}
    unit_source = str(opts.get("source", "list"))
    if unit_source == "resources_csv":
        from .coredata import resolve_core_reference_file

        rel = str(opts.get(
            "resources_file", "../data/core/core_reference/resources.csv"
        ))
        upath = Path(rel)
        if not upath.is_absolute():
            upath = config_root(cfg) / upath
        upath = resolve_core_reference_file(upath.name, upath)
        units_line = f"{upath.resolve()} ({len(cfg.get('units', []) or [])} units)"
    else:
        units_line = f"config units list ({len(cfg.get('units', []) or [])} units)"
    return "\n".join([
        f"[FIRELINE] data source: {source}",
        f"  layers: {layer_files} (CORE flipud -> row 0=north; models: {model_files})"
        if source == "core" else
        f"  layers: {layer_files} (legacy public; models: {model_files})",
        f"  wind:   {wind_line}",
        f"  units:  {units_line}",
    ])


def find_weather_windows(path: str, length: int = 144) -> dict:
    """Pick calm, windy and dry windows from the weather series.

    Returns ``{name: {"start_step": int, "length": int}}``:
      calm  - low wind speed and high humidity (high moisture)
      windy - high mean wind speed
      dry   - low humidity (low moisture) and no rain, away from the
              windy window so the three windows are distinct.
    """
    s = _load_weather_series(path)
    ws = s["wind_speed"].astype(np.float64)
    m = s["moisture"].astype(np.float64)
    rain = (s["precipitation"] > 0).astype(np.float64)
    n = len(ws)
    length = max(1, min(int(length), n))

    def _window_sums(score: np.ndarray) -> np.ndarray:
        cs = np.concatenate([[0.0], np.cumsum(score)])
        return cs[length:] - cs[:-length]

    def _best(score: np.ndarray, mode: str, banned: set[int] | None = None) -> int:
        sums = _window_sums(score)
        order = np.argsort(sums) if mode == "min" else np.argsort(-sums)
        for i in order:
            i = int(i)
            if not banned or all(abs(i - b) >= length for b in banned):
                return i
        return int(order[0])

    windy = _best(ws, "max")
    calm = _best(ws - 2.0 * m, "min")
    dry_score = m + 10.0 * rain  # rain adds a big penalty
    dry = _best(dry_score, "min", banned={windy, calm})
    return {
        "calm": {"start_step": calm, "length": length},
        "windy": {"start_step": windy, "length": length},
        "dry": {"start_step": dry, "length": length},
    }


def series_weather_at(t: int, path: str, window: dict | None = None
                      ) -> tuple[float, float, float]:
    """Weather at step ``t`` from the 10-minute repo series.

    ``window`` is an optional ``{start_step, length}`` dict. Step ``t`` maps
    to ``start_step + (t % length)`` so the window repeats inside the series.
    A window that is outside the series or has a bad length raises
    ``ValueError`` (no silent clamping). Without a window the whole series
    wraps.

    Returns (wind_speed, wind_dir_deg FROM, moisture_scale). The scale
    multiplies the mean moisture field, so the result equals the series
    moisture at step ``t``.
    """
    s = _load_weather_series(path)
    n = len(s["wind_speed"])
    if window:
        start = int(window.get("start_step", 0))
        length = int(window.get("length", n - start))
        if start < 0 or length <= 0 or start + length > n:
            raise ValueError(
                f"Weather window {window!r} is outside the series "
                f"(length {n}); need 0 <= start_step and start_step + length <= {n}."
            )
        i = start + (int(t) % length)
    else:
        i = int(t) % n
    mean = s["moisture_mean"] or 1.0
    return (
        float(s["wind_speed"][i]),
        float(s["wind_dir_deg"][i]),
        float(s["moisture"][i] / mean),
    )
