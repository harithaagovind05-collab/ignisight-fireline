"""Unit, engine and Monte Carlo tests."""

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
from sim.montecarlo import burn_probability  # noqa: E402
from sim.state import (  # noqa: E402
    BURNING,
    UNBURNT,
    make_controlled_state,
    make_state,
)
from sim.strategy import NearestBurningStrategy, NoOpStrategy  # noqa: E402
from sim.weather import weather_at  # noqa: E402


@pytest.fixture(scope="module")
def base_cfg():
    from sim import coredata

    if not coredata.resolve_core_reference_file("resources.csv").exists():
        pytest.skip(coredata.MISSING_CORE_DATA_MSG)
    return load_config(ROOT / "config.yaml")


def _unit(uid, start, speed=3.0, capacity=4, cooldown=1):
    return {
        "id": uid,
        "speed_cells_per_step": speed,
        "capacity_cells": capacity,
        "cooldown_steps": cooldown,
        "start": start,
    }


def _cfg(base_cfg, max_steps=25, units=None, ignition=None):
    cfg = copy.deepcopy(base_cfg)
    cfg["max_steps"] = int(max_steps)
    cfg["ignition"] = [[32, 32]] if ignition is None else ignition
    cfg["weather"]["wind_speed_base"] = 0.0
    cfg["weather"]["wind_dir_base_deg"] = 270.0
    cfg["weather"]["wind_shifts"] = []
    cfg["weather"]["moisture_daily_amplitude"] = 0.0
    cfg["weather"]["gust_std"] = 0.0
    cfg["spread"]["risk_alpha"] = 0.0
    cfg["spread"]["risk_weight_alpha"] = 0.0
    cfg["spread"]["prior_beta"] = 0.0
    cfg.setdefault("units_options", {})["dispatch_after_step"] = 0
    if units is not None:
        cfg["units"] = units
    return cfg


class OrdersStrategy:
    """Fixture strategy that returns fixed orders per step."""

    def __init__(self, order_fn):
        self.order_fn = order_fn

    def act(self, state, t):
        return {"orders": self.order_fn(state, t)}


def test_unit_never_enters_burning_cell(base_cfg):
    cfg = _cfg(base_cfg, max_steps=25, units=[_unit("u1", [32, 30], speed=4)], ignition=[])
    state = make_controlled_state(cfg, fuel=1, moisture=0.35)
    state["fire_state"][28:37, 33] = BURNING
    state["burn_timer"][28:37, 33] = 1000
    strat = OrdersStrategy(
        lambda s, t: [{"unit_id": "u1", "target": (32, 36), "action": "hold"}]
    )
    res = simulate(state, strat, seed=5, cfg=cfg)
    initial_burning = state["fire_state"] == BURNING
    pos = res["unit_positions"][:, 0]
    assert len(pos) > 1
    assert not initial_burning[int(pos[0, 0]), int(pos[0, 1])]
    for t in range(1, len(pos)):
        if np.array_equal(pos[t], pos[t - 1]):
            continue  # staying put is not entering a cell
        r, c = int(pos[t, 0]), int(pos[t, 1])
        ref = res["fire_history"][t - 1] == BURNING
        assert not ref[r, c], f"unit entered a burning cell at step {t}: {(r, c)}"
    assert not np.array_equal(pos[-1], pos[0]), "unit never moved"


def test_cooldown_respected(base_cfg):
    cfg = _cfg(base_cfg, max_steps=12,
               units=[_unit("u1", [32, 30], speed=4, capacity=4, cooldown=3)])
    state = make_controlled_state(cfg, fuel=1, moisture=0.35)
    # Keep a far burning cell so the run never stops on containment.
    state["fire_state"][5, 5] = BURNING
    state["burn_timer"][5, 5] = 1000

    def orders(state, t):
        target = (32, 32) if t == 0 else (32, 60)
        return [{"unit_id": "u1", "target": target, "action": "suppress"}]

    res = simulate(state, OrdersStrategy(orders), seed=1, cfg=cfg)
    pos = res["unit_positions"][:, 0]
    assert len(pos) >= 5
    assert res["resources_used_total"] == 1
    for t in (1, 2, 3):
        assert np.array_equal(pos[t], pos[0]), f"unit moved during cooldown at step {t}"
    assert not np.array_equal(pos[4], pos[0]), "unit did not resume after cooldown"


def test_distance_travelled_matches_positions(base_cfg):
    cfg = _cfg(base_cfg, max_steps=10, units=[_unit("u1", [32, 10], speed=2)],
               ignition=[])
    state = make_controlled_state(cfg, fuel=1, moisture=0.35)
    state["fire_state"][0, 0] = BURNING
    state["burn_timer"][0, 0] = 1000
    strat = OrdersStrategy(
        lambda s, t: [{"unit_id": "u1", "target": (32, 20), "action": "hold"}]
    )
    res = simulate(state, strat, seed=2, cfg=cfg)
    pos = res["unit_positions"][:, 0]
    prev = np.array([32, 10], dtype=np.float64)
    total = 0.0
    for p in pos:
        cur = p.astype(np.float64)
        total += float(np.hypot(cur[0] - prev[0], cur[1] - prev[1]))
        prev = cur
    assert total > 0.0
    assert total == pytest.approx(res["distance_travelled_per_unit"]["u1"], abs=1e-9)
    assert total == pytest.approx(res["distance_travelled_total"], abs=1e-9)


def test_firebreak_order_sets_state3_and_changes_result(base_cfg):
    cfg = _cfg(base_cfg, max_steps=4, units=[_unit("u1", [32, 11], speed=3,
                                                   capacity=9, cooldown=1)],
               ignition=[])
    state = make_controlled_state(cfg, fuel=1, moisture=0.35)
    state["fire_state"][0, 0] = BURNING
    state["burn_timer"][0, 0] = 1000

    class HoldStrategy:
        def act(self, s, t):
            return {"orders": [{"unit_id": "u1", "target": (32, 11), "action": "hold"}]}

    class FirebreakStrategy:
        def act(self, s, t):
            return {"orders": [{"unit_id": "u1", "target": (32, 11), "action": "firebreak"}]}

    r_hold = simulate(state, HoldStrategy(), seed=0, cfg=cfg)
    r_fb = simulate(state, FirebreakStrategy(), seed=0, cfg=cfg)
    assert int((r_hold["fire_history"][-1] == 3).sum()) == 0
    fb_cells = int((r_fb["fire_history"][-1] == 3).sum())
    assert fb_cells > 0, "firebreak order did not set any cell to fire_state 3"
    fb_events = [e for e in r_fb["unit_events"] if e["kind"] == "firebreak"]
    assert fb_events and fb_events[0]["cells_treated"] == fb_cells
    assert r_fb["resources_used_total"] == fb_cells
    assert not np.array_equal(r_fb["fire_history"], r_hold["fire_history"])


def test_invalid_orders_do_not_crash_and_are_logged(base_cfg):
    cfg = _cfg(base_cfg, max_steps=5, units=[_unit("u1", [32, 10])])
    state = make_controlled_state(cfg, fuel=1, moisture=0.35)
    bad_orders = [
        {"unit_id": "ghost", "target": (10, 10), "action": "suppress"},
        {"unit_id": "u1", "target": (999, 999), "action": "suppress"},
        {"unit_id": "u1", "target": (5, 5), "action": "dance"},
        {"unit_id": "u1", "target": (5,), "action": "hold"},
        "not a dict",
    ]
    strat = OrdersStrategy(lambda s, t: bad_orders)
    res = simulate(state, strat, seed=4, cfg=cfg)
    assert len(res["actions_log"]) >= 1
    assert len(res["actions_log"][0]["rejected_orders"]) == 5
    assert res["resources_used_total"] == 0
    assert res["distance_travelled_total"] == 0.0
    assert np.all(res["unit_positions"][:, 0, 0] == 32)


@pytest.mark.slow
def test_nearest_burning_lowers_burned_area(base_cfg):
    cfg = copy.deepcopy(base_cfg)
    cfg["max_steps"] = 72
    noop_total = 0
    nb_total = 0
    seeds = list(range(30))
    for s in seeds:
        state = make_state(cfg, seed=s)
        noop_total += simulate(state, NoOpStrategy(), seed=s, cfg=cfg)["burned_area_cells"]
        nb_total += simulate(
            state, NearestBurningStrategy(), seed=s, cfg=cfg
        )["burned_area_cells"]
    assert noop_total > 0
    assert nb_total < noop_total, f"NearestBurning {nb_total} vs NoOp {noop_total}"


def test_determinism_with_units(base_cfg):
    cfg = _cfg(base_cfg, max_steps=25)
    state = make_controlled_state(cfg, fuel=1, moisture=0.35)
    r1 = simulate(state, NearestBurningStrategy(), seed=7, cfg=cfg)
    r2 = simulate(state, NearestBurningStrategy(), seed=7, cfg=cfg)
    assert np.array_equal(r1["fire_history"], r2["fire_history"])
    assert np.array_equal(r1["unit_positions"], r2["unit_positions"])
    assert r1["weather_history"] == r2["weather_history"]
    assert r1["actions_log"] == r2["actions_log"]
    assert r1["burned_area_cells"] == r2["burned_area_cells"]
    assert r1["resources_used_total"] == r2["resources_used_total"]
    assert r1["resources_used_per_unit"] == r2["resources_used_per_unit"]
    assert r1["distance_travelled_total"] == r2["distance_travelled_total"]
    assert r1["distance_travelled_per_unit"] == r2["distance_travelled_per_unit"]
    assert r1["containment_step"] == r2["containment_step"]


def test_input_state_unmodified(base_cfg):
    cfg = _cfg(base_cfg, max_steps=15)
    state = make_controlled_state(cfg, fuel=1, moisture=0.35)
    before = copy.deepcopy(state)
    simulate(state, NearestBurningStrategy(), seed=3, cfg=cfg)
    assert set(state.keys()) == set(before.keys())
    for key in before:
        if isinstance(before[key], np.ndarray):
            assert np.array_equal(state[key], before[key]), f"state[{key!r}] changed"
        else:
            assert state[key] == before[key], f"state[{key!r}] changed"


def test_resumed_run_with_start_t(base_cfg):
    cfg = _cfg(base_cfg, max_steps=6, ignition=[[0, 0]])
    state = make_controlled_state(cfg, fuel=1, moisture=0.35)
    state["fire_state"][32, 32] = BURNING
    state["burn_timer"][32, 32] = 3

    res = simulate(state, NoOpStrategy(), seed=11, cfg=cfg, start_t=10, max_steps=6)
    hist = res["fire_history"]
    t_len = hist.shape[0]
    assert 1 <= t_len <= 6
    assert len(res["weather_history"]) == t_len
    assert res["weather_history"][0]["t"] == 10
    for i, w in enumerate(res["weather_history"]):
        assert w["t"] == 10 + i
    exp_speed, exp_dir, exp_scale = weather_at(10, cfg)
    assert res["weather_history"][0]["wind_speed"] == pytest.approx(exp_speed)
    assert res["weather_history"][0]["wind_dir_deg"] == pytest.approx(exp_dir)
    assert res["weather_history"][0]["moisture_scale"] == pytest.approx(exp_scale)
    # Ignition from cfg must NOT be applied when resuming (start_t > 0).
    assert hist[-1, 0, 0] == UNBURNT
    assert res["burned_area_cells"] + int((hist[-1] == BURNING).sum()) > 0


def test_burn_probability_map(base_cfg):
    cfg = _cfg(base_cfg, max_steps=20)
    state = make_controlled_state(cfg, fuel=1, moisture=0.35)
    p1 = burn_probability(state, cfg, n_runs=5, horizon_steps=10, seed=100)
    p2 = burn_probability(state, cfg, n_runs=5, horizon_steps=10, seed=100)
    assert p1.shape == (64, 64)
    assert np.array_equal(p1, p2)
    assert float(p1.min()) >= 0.0 and float(p1.max()) <= 1.0
    assert p1[32, 32] > 0.0
    assert p1[0, 0] == 0.0
