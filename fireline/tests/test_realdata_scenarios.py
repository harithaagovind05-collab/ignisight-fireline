"""Real-data scenario tests: stochastic spread, strategy benefit, windows."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim.config import apply_scenario, load_config  # noqa: E402
from sim.engine import simulate  # noqa: E402
from sim.realdata import (  # noqa: E402
    _load_weather_series,
    series_weather_at,
    weather_series_path,
)
from sim.state import make_state  # noqa: E402
from sim.strategy import NearestBurningStrategy, NoOpStrategy  # noqa: E402
from sim.weather import weather_at  # noqa: E402

SCENARIOS = ("calm", "windy_shift", "dry_multi_ignition")
SEEDS = 30


@pytest.fixture(scope="module")
def base_cfg():
    from sim import coredata

    if not coredata.resolve_core_reference_file("resources.csv").exists():
        pytest.skip(coredata.MISSING_CORE_DATA_MSG)
    return load_config(ROOT / "config.yaml")


def _burnable_fraction(state, result) -> float:
    veg = np.asarray(state["vegetation"])
    n_burnable = int((veg != 0).sum())
    return int(result["burned_area_cells"]) / float(n_burnable)


@pytest.fixture(scope="module")
def scenario_runs(base_cfg):
    """NoOp and NearestBurning burned fractions on real data per scenario."""
    out = {}
    for name in SCENARIOS:
        cfg = apply_scenario(base_cfg, name)
        noop = []
        for s in range(SEEDS):
            state = make_state(cfg, seed=s)
            res = simulate(state, NoOpStrategy(), seed=s, cfg=cfg)
            noop.append(_burnable_fraction(state, res))
        nb = []
        for s in range(SEEDS):
            state = make_state(cfg, seed=s)
            res = simulate(state, NearestBurningStrategy(), seed=s, cfg=cfg)
            nb.append(_burnable_fraction(state, res))
        out[name] = {
            "noop": np.asarray(noop, dtype=np.float64),
            "nb": np.asarray(nb, dtype=np.float64),
        }
    return out


@pytest.mark.slow
def test_realdata_noop_burned_area_varies_per_scenario(scenario_runs):
    for name in SCENARIOS:
        noop = scenario_runs[name]["noop"]
        assert np.std(noop) > 0.0, f"{name}: burned area is the same in all runs"
        assert len(np.unique(noop)) > 1, f"{name}: all runs burned the same area"


@pytest.mark.slow
def test_nearest_burning_beats_noop_on_realdata(scenario_runs):
    for name in SCENARIOS:
        noop_mean = float(scenario_runs[name]["noop"].mean())
        nb_mean = float(scenario_runs[name]["nb"].mean())
        assert nb_mean < noop_mean, (
            f"{name}: NearestBurning mean {nb_mean:.3f} >= NoOp mean {noop_mean:.3f}"
        )


@pytest.mark.slow
def test_realdata_run_deterministic_fixed_seed(base_cfg):
    for name in SCENARIOS:
        cfg = apply_scenario(base_cfg, name)
        state = make_state(cfg, seed=0)
        r1 = simulate(state, NoOpStrategy(), seed=0, cfg=cfg)
        r2 = simulate(state, NoOpStrategy(), seed=0, cfg=cfg)
        assert r1["burned_area_cells"] == r2["burned_area_cells"]
        assert r1["containment_step"] == r2["containment_step"]
        assert r1["weather_history"] == r2["weather_history"]
        assert np.array_equal(r1["fire_history"], r2["fire_history"])


def test_weather_windows_stay_inside_series(base_cfg):
    cfg = load_config(ROOT / "config.yaml")
    path = weather_series_path(cfg)
    assert path is not None, "real weather series not found"
    n_series = len(_load_weather_series(path)["wind_speed"])
    max_steps = int(cfg["max_steps"])
    windows = cfg["weather"]["scenarios_real"]

    for name in SCENARIOS:
        sc = base_cfg["scenarios"][name]
        win = windows[sc["weather_window"]]
        start = int(win["start_step"])
        length = int(win["length"])
        assert 0 <= start < n_series
        assert length > 0
        assert start + length <= n_series

        run_cfg = apply_scenario(base_cfg, name)
        for t in list(range(max_steps)) + [-3, 150, 10_000]:
            ws, wd, ms = weather_at(t, run_cfg)
            assert np.isfinite(ws) and np.isfinite(wd) and np.isfinite(ms)
            ws2, wd2, ms2 = series_weather_at(t, path, window=win)
            assert np.isfinite(ws2) and np.isfinite(wd2) and np.isfinite(ms2)

    # Default config (no window) wraps the whole series without error.
    for t in [-1, 0, max_steps - 1, n_series + 5]:
        ws, wd, ms = weather_at(t, cfg)
        assert np.isfinite(ws) and np.isfinite(wd) and np.isfinite(ms)

    # Out-of-range windows raise a clear error (no silent clamping).
    bad_win = {"start_step": n_series - 5, "length": 100}
    with pytest.raises(ValueError):
        series_weather_at(50, path, window=bad_win)
    with pytest.raises(ValueError):
        series_weather_at(0, path, window={"start_step": -1, "length": 10})
    with pytest.raises(ValueError):
        series_weather_at(0, path, window={"start_step": 0, "length": 0})


def test_named_weather_windows_vary_inside_series(base_cfg):
    cfg = load_config(ROOT / "config.yaml")
    path = weather_series_path(cfg)
    assert path is not None, "real weather series not found"
    n_series = len(_load_weather_series(path)["wind_speed"])
    max_steps = int(cfg["max_steps"])
    for name, win in cfg["weather"]["scenarios_real"].items():
        start = int(win["start_step"])
        length = int(win["length"])
        assert 0 <= start, f"{name}: start_step < 0"
        assert length > 0, f"{name}: length <= 0"
        assert start + length <= n_series, f"{name}: window runs past series"

        run_cfg = apply_scenario(cfg, None)
        run_cfg["weather"]["window"] = name
        speeds, dirs = [], []
        for t in range(max_steps):
            ws, wd, _ = weather_at(t, run_cfg)
            speeds.append(ws)
            dirs.append(wd)
        assert len(np.unique(speeds)) > 1, f"{name}: wind speed is constant"
        assert len(np.unique(dirs)) > 1, f"{name}: wind direction is constant"
