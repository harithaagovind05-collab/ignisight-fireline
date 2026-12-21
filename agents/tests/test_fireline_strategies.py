import copy

import numpy as np

from agents.config import PROJECT_ROOT
from agents.fireline_strategies import BaselineFirelineStrategy

VALID_ACTIONS = ("suppress", "firebreak", "hold")


def _state(burning=(), units=None):
    fire_state = np.zeros((64, 64), dtype=np.int8)
    for row, col, value in burning:
        fire_state[row, col] = value
    default_units = [
        {
            "id": f"u{i + 1}",
            "pos": (10 + 5 * i, 10),
            "speed": 3.0,
            "capacity": 8,
            "cooldown": 2,
            "cooldown_remaining": 0,
            "distance_travelled": 0.0,
            "resources_used": 0,
        }
        for i in range(2)
    ]
    return {
        "fire_state": fire_state,
        "burn_timer": np.zeros((64, 64), dtype=np.int32),
        "units": units if units is not None else default_units,
        "weather": {"t": 0, "wind_speed": 3.0, "wind_dir_deg": 90.0, "moisture_scale": 1.0},
        "risk_map": np.zeros((64, 64), dtype=np.float32),
    }


def _assert_same(before, after):
    assert type(before) is type(after)
    if isinstance(before, np.ndarray):
        np.testing.assert_array_equal(before, after)
    elif isinstance(before, dict):
        assert set(before) == set(after)
        for key in before:
            _assert_same(before[key], after[key])
    elif isinstance(before, (list, tuple)):
        assert len(before) == len(after)
        for left, right in zip(before, after):
            _assert_same(left, right)
    else:
        assert before == after


def _cfg(directory):
    return {"actions": {"suppress_radius": 2.0, "firebreak_length": 9}, "layers": {}}


def test_orders_are_valid_and_targets_are_in_grid(tmp_path=None):
    cfg = _cfg(tmp_path)
    state = _state(
        burning=[(20, 20, 1), (20, 21, 1), (21, 20, 1), (30, 30, 3)],
        units=[
            {"id": "u1", "pos": (10, 10), "cooldown_remaining": 0},
            {"id": "u2", "pos": (20, 19), "cooldown_remaining": 0},
            {"id": "u3", "pos": (40, 40), "cooldown_remaining": 0},
            {"id": "u4", "pos": (20, 19), "cooldown_remaining": 0},
        ],
    )
    orders = BaselineFirelineStrategy(cfg).act(state, 0)["orders"]
    ids = {u["id"] for u in state["units"]}
    assert orders
    for order in orders:
        assert order["unit_id"] in ids
        assert order["action"] in VALID_ACTIONS
        target = order["target"]
        if target is None:
            assert order["action"] == "hold"
        else:
            assert isinstance(target, tuple) and len(target) == 2
            row, col = target
            assert 0 <= row < 64 and 0 <= col < 64
            assert state["fire_state"][row, col] != 3
            assert state["fire_state"][row, col] == 1


def test_no_duplicate_targets_and_cooldown_gets_hold_without_target():
    cfg = _cfg(None)
    state = _state(
        burning=[(20, 20, 1), (30, 30, 1)],
        units=[
            {"id": "u1", "pos": (20, 19), "cooldown_remaining": 0},
            {"id": "u2", "pos": (20, 21), "cooldown_remaining": 0},
            {"id": "u3", "pos": (20, 20), "cooldown_remaining": 1},
        ],
    )
    orders = BaselineFirelineStrategy(cfg).act(state, 0)["orders"]
    by_id = {order["unit_id"]: order for order in orders}
    targets = [order["target"] for order in orders if order["target"] is not None]
    assert len(targets) == len(set(targets))
    assert by_id["u3"] == {"unit_id": "u3", "target": None, "action": "hold"}


def test_suppress_in_range_else_hold_with_target():
    cfg = _cfg(None)
    state = _state(
        burning=[(20, 20, 1), (55, 55, 1)],
        units=[
            {"id": "near", "pos": (20, 22), "cooldown_remaining": 0},
            {"id": "far", "pos": (50, 50), "cooldown_remaining": 0},
        ],
    )
    orders = BaselineFirelineStrategy(cfg).act(state, 0)["orders"]
    by_id = {order["unit_id"]: order for order in orders}
    assert by_id["near"]["action"] == "suppress"
    assert by_id["near"]["target"] == (20, 20)
    assert by_id["far"]["action"] == "hold"
    assert by_id["far"]["target"] == (55, 55)


def test_same_input_gives_same_output():
    cfg = _cfg(None)
    state = _state(burning=[(20, 20, 1), (20, 21, 1), (21, 20, 1)])
    strategy = BaselineFirelineStrategy(cfg)
    first = strategy.act(state, 0)
    second = BaselineFirelineStrategy(cfg).act(copy.deepcopy(state), 0)
    assert first == second


def test_input_state_is_not_changed():
    cfg = _cfg(None)
    state = _state(
        burning=[(20, 20, 1), (21, 20, 1)],
        units=[
            {"id": "u1", "pos": (20, 19), "cooldown_remaining": 0},
            {"id": "u2", "pos": (21, 21), "cooldown_remaining": 2},
        ],
    )
    before = copy.deepcopy(state)
    BaselineFirelineStrategy(cfg).act(state, 0)
    _assert_same(before, state)


def test_runs_20_steps_in_fireline_simulate():
    from fireline.sim.config import load_config as load_sim_config
    from fireline.sim.engine import simulate
    from fireline.sim.state import make_state

    cfg = load_sim_config(PROJECT_ROOT / "fireline" / "config.yaml")
    cfg["max_steps"] = 20
    state = make_state(cfg, seed=1)
    strategy = BaselineFirelineStrategy(cfg)
    res = simulate(state, strategy, seed=1, cfg=cfg, max_steps=20)
    steps = len(res["burning_cells_per_step"])
    assert 1 <= steps <= 20
    assert res["burned_area_cells"] > 0
    assert res["runtime_seconds"] >= 0.0
    assert len(res["actions_log"]) == steps
    positions = np.asarray(res["unit_positions"])
    assert positions.shape[1] == len(cfg["units"])
    assert positions.min() >= 0 and positions.max() < 64
