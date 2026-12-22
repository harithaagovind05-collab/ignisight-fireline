"""Physics sanity tests for wind, slope, moisture, risk and prior.

Each test uses a controlled terrain (flat or tilted, uniform fuel and
moisture) with a single ignition at the centre, and averages over 30 seeds.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim.config import load_config  # noqa: E402
from sim.engine import simulate  # noqa: E402
from sim.state import BURNED, BURNING, make_controlled_state  # noqa: E402
from sim.strategy import NoOpStrategy  # noqa: E402

pytestmark = pytest.mark.slow

SEEDS = 30
BASE_SEED = 2000
HORIZON = 30  # short enough that fire does not fill the whole uniform grid


@pytest.fixture(scope="module")
def base_cfg():
    return load_config(ROOT / "config.yaml")


def _cfg_for(base_cfg, wind_speed=0.0, wind_dir=270.0, wind_strength=None,
             slope_strength=None, risk_alpha=0.0, prior_beta=0.0):
    cfg = copy.deepcopy(base_cfg)
    n = int(cfg["grid_size"])
    cfg["ignition"] = [[n // 2, n // 2]]
    cfg["max_steps"] = HORIZON
    cfg["spread"]["model"] = "legacy"  # pins the legacy wind/slope/risk/prior formula
    cfg.setdefault("units_options", {})["dispatch_after_step"] = 0
    cfg["weather"]["wind_speed_base"] = float(wind_speed)
    cfg["weather"]["wind_dir_base_deg"] = float(wind_dir)
    cfg["weather"]["wind_shifts"] = []
    cfg["weather"]["moisture_daily_amplitude"] = 0.0
    cfg["weather"]["gust_std"] = 0.0
    if wind_strength is not None:
        cfg["spread"]["wind_strength"] = float(wind_strength)
    if slope_strength is not None:
        cfg["spread"]["slope_strength"] = float(slope_strength)
    cfg["spread"]["risk_alpha"] = float(risk_alpha)
    cfg["spread"]["risk_weight_alpha"] = float(risk_alpha)
    cfg["spread"]["prior_beta"] = float(prior_beta)
    return cfg


def _final_burned(history):
    final = history[-1]
    return (final == BURNED) | (final == BURNING)


def _mean_extent(cfg, state, seeds=SEEDS, start=BASE_SEED):
    n = int(cfg["grid_size"])
    c = n // 2
    totals = {"N": 0.0, "S": 0.0, "E": 0.0, "W": 0.0}
    burned_total = 0
    for s in range(seeds):
        res = simulate(state, NoOpStrategy(), seed=start + s, cfg=cfg)
        burned = _final_burned(res["fire_history"])
        burned_total += int(burned.sum())
        rows, cols = np.nonzero(burned)
        if rows.size == 0:
            continue
        totals["N"] += max(0, c - int(rows.min()))
        totals["S"] += max(0, int(rows.max()) - c)
        totals["W"] += max(0, c - int(cols.min()))
        totals["E"] += max(0, int(cols.max()) - c)
    return {k: v / seeds for k, v in totals.items()}, burned_total


def _final_burned_east_west(cfg, state, seeds=SEEDS, start=BASE_SEED):
    n = int(cfg["grid_size"])
    east = west = 0
    for s in range(seeds):
        res = simulate(state, NoOpStrategy(), seed=start + s, cfg=cfg)
        burned = _final_burned(res["fire_history"])
        east += int(burned[:, n // 2 :].sum())
        west += int(burned[:, : n // 2].sum())
    return east, west


def test_flat_no_wind_is_roughly_circular(base_cfg):
    cfg = _cfg_for(base_cfg, wind_speed=0.0)
    state = make_controlled_state(cfg, fuel=1, moisture=0.35)
    ext, burned = _mean_extent(cfg, state)
    assert burned > 0, "fire never burned in the circular-shape test"
    vals = [ext["N"], ext["S"], ext["E"], ext["W"]]
    assert min(vals) > 0, f"no spread in one direction: {ext}"
    ratio = max(vals) / min(vals)
    assert ratio < 1.4, f"shape is not roughly circular: {ext}, ratio={ratio:.2f}"


def test_west_wind_pushes_fire_east(base_cfg):
    cfg = _cfg_for(base_cfg, wind_speed=8.0, wind_dir=270.0)
    state = make_controlled_state(cfg, fuel=1, moisture=0.35)
    ext, burned = _mean_extent(cfg, state)
    assert burned > 0, "fire never burned in the wind test"
    assert ext["E"] > ext["W"] * 1.15 and ext["E"] - ext["W"] >= 2.0, (
        f"wind from west did not push fire east: {ext}"
    )
    assert ext["E"] > ext["N"], f"east extent is not above north: {ext}"
    assert ext["E"] > ext["S"], f"east extent is not above south: {ext}"


def test_uphill_north_spread(base_cfg):
    cfg = _cfg_for(base_cfg, wind_speed=0.0)
    n = int(cfg["grid_size"])
    rows = np.arange(n, dtype=np.float32)[:, None]
    elevation = np.broadcast_to((n - 1 - rows) * 60.0, (n, n))
    state = make_controlled_state(cfg, elevation=elevation, fuel=1, moisture=0.35)
    ext, burned = _mean_extent(cfg, state)
    assert burned > 0, "fire never burned in the uphill test"
    assert ext["N"] > ext["S"], f"uphill spread did not beat downhill: {ext}"


def test_higher_moisture_burns_less(base_cfg):
    cfg = _cfg_for(base_cfg, wind_speed=0.0, wind_dir=90.0)
    n = int(cfg["grid_size"])
    totals = {}
    for label, moisture in (("dry", 0.15), ("wet", 0.75)):
        state = make_controlled_state(cfg, fuel=1, moisture=moisture)
        total = 0
        for s in range(SEEDS):
            res = simulate(state, NoOpStrategy(), seed=BASE_SEED + s, cfg=cfg)
            total += int(_final_burned(res["fire_history"]).sum())
        totals[label] = total
    assert totals["dry"] > 0, "fire never burned on dry terrain"
    assert totals["wet"] < totals["dry"], totals


def test_risk_and_prior_boost_high_half(base_cfg):
    cfg0 = _cfg_for(base_cfg, wind_speed=0.0)
    cfg_risk = _cfg_for(base_cfg, wind_speed=0.0, risk_alpha=1.0)
    cfg_prior = _cfg_for(base_cfg, wind_speed=0.0, prior_beta=1.0)
    n = int(cfg0["grid_size"])
    field = np.zeros((n, n), dtype=np.float32)
    field[:, n // 2 :] = 1.0  # high only in the east half

    base_state = make_controlled_state(cfg0, fuel=1, moisture=0.35)
    risk_state = make_controlled_state(cfg0, fuel=1, moisture=0.35, risk_map=field)
    prior_state = make_controlled_state(cfg0, fuel=1, moisture=0.35, spread_prior=field)

    east0, west0 = _final_burned_east_west(cfg0, base_state)
    east_risk, _ = _final_burned_east_west(cfg_risk, risk_state)
    east_prior, _ = _final_burned_east_west(cfg_prior, prior_state)

    assert east0 + west0 > 0, "fire never burned in the risk test"
    assert east_risk > east0, f"risk_alpha did not boost east: {east_risk} vs {east0}"
    assert east_prior > east0, f"prior_beta did not boost east: {east_prior} vs {east0}"
