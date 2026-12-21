"""Load real Nilgiris layers and weather from the summit-expedition repo.

The repo stores processed 64x64 layers in ``data/processed/public/`` and ML
outputs in ``models/``. This module converts them to the FIRELINE state
format:

    vegetation (float density 0..1) -> fuel class 0..4
    spread_prior (8, 64, 64)        -> (64, 64) mean over the 8 directions
    weather_10min.npz               -> wind speed, wind FROM direction and
                                       moisture_scale per 10-minute step

Set ``repo_data.enabled: true`` in config.yaml to use it.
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


def load_repo_layers(cfg: dict) -> dict | None:
    """Return layer dict from the repo, or None when repo_data is disabled."""
    rd = cfg.get("repo_data") or {}
    if not rd.get("enabled", False):
        return None
    root = repo_root(cfg)
    layers_dir = root / rd.get("layers_dir", "data/processed/public")
    models_dir = root / rd.get("models_dir", "models")

    key = ("layers", str(layers_dir), str(models_dir))
    if key in _CACHE:
        return _CACHE[key]

    elevation = np.load(layers_dir / "elevation.npy").astype(np.float32)
    slope = np.load(layers_dir / "slope.npy").astype(np.float32)
    vegetation = _fuel_from_density(np.load(layers_dir / "vegetation.npy"))
    moisture = np.clip(
        np.load(layers_dir / "moisture.npy").astype(np.float32), 0.0, 1.0
    )

    d_row, d_col = np.gradient(elevation.astype(np.float64))
    aspect = (np.degrees(np.arctan2(-d_col, -d_row)) % 360.0).astype(np.float32)

    risk = np.load(models_dir / "risk_map.npy").astype(np.float32)
    vuln = np.load(models_dir / "vulnerability_map.npy").astype(np.float32)
    prior = np.load(models_dir / "spread_prior.npy").astype(np.float32)
    if prior.ndim == 3:
        prior = prior.mean(axis=0)

    layers = {
        "elevation": elevation,
        "slope": slope,
        "aspect": aspect,
        "vegetation": vegetation,
        "moisture": moisture,
        "risk_map": np.clip(risk, 0.0, 1.0).astype(np.float32),
        "vulnerability_map": np.clip(vuln, 0.0, 1.0).astype(np.float32),
        "spread_prior": np.clip(prior, 0.0, 1.0).astype(np.float32),
    }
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
