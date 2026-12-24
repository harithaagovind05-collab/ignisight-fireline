import copy

import numpy as np

from agents.config import PROJECT_ROOT
from agents.fireline_strategies import (
    BaselineFirelineStrategy,
    PriorityFirelineStrategy,
    downwind_bearing,
    spread_prior_by_offset,
)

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


def test_cooldown_unit_has_no_order_in_orders_list():
    cfg = _cfg(None)
    state = _state(
        burning=[(20, 20, 1), (50, 50, 1)],
        units=[
            {"id": "u1", "pos": (20, 19), "cooldown_remaining": 0},
            {"id": "u2", "pos": (20, 21), "cooldown_remaining": 0},
            {"id": "u3", "pos": (20, 20), "cooldown_remaining": 1},
        ],
    )
    orders = BaselineFirelineStrategy(cfg).act(state, 0)["orders"]
    ids_in_orders = {order["unit_id"] for order in orders}
    assert ids_in_orders == {"u1", "u2"}
    assert "u3" not in ids_in_orders

    # A ready unit with no burning cell also gets no order.
    state2 = _state(
        burning=[],
        units=[
            {"id": "u1", "pos": (20, 19), "cooldown_remaining": 0},
        ],
    )
    orders2 = BaselineFirelineStrategy(cfg).act(state2, 0)["orders"]
    assert orders2 == []


def test_priority_cooldown_and_no_target_units_have_no_order():
    cfg = _sim_cfg()
    cfg["agents"] = {"use_firebreaks": True, "max_firebreak_units": 1, "firebreak_distance": 2}
    state = _priority_state(
        burning=[(20, 20, 1)],
        units=[
            {"id": "u1", "pos": (18, 18), "speed": 3.0, "cooldown_remaining": 0},
            {"id": "u2", "pos": (18, 46), "speed": 3.0, "cooldown_remaining": 2},
            {"id": "u3", "pos": (46, 46), "speed": 3.0, "cooldown_remaining": 0},
        ],
    )
    state["weather"]["wind_dir_deg"] = 270.0
    orders = PriorityFirelineStrategy(cfg).act(state, 0)["orders"]
    ids_in_orders = {order["unit_id"] for order in orders}
    assert "u2" not in ids_in_orders

    # Also confirm the no-target case does not emit a target=None hold.
    state3 = _priority_state(
        burning=[],
        units=[
            {"id": "u1", "pos": (18, 18), "speed": 3.0, "cooldown_remaining": 0},
        ],
    )
    orders3 = PriorityFirelineStrategy(cfg).act(state3, 0)["orders"]
    assert all(order["target"] is not None for order in orders3)
    assert orders3 == []


def test_baseline_repeats_nearest_target_and_cooldown_gets_hold():
    cfg = _cfg(None)
    state = _state(
        burning=[(20, 20, 1), (55, 55, 1)],
        units=[
            {"id": "u1", "pos": (20, 22), "cooldown_remaining": 0},
            {"id": "u2", "pos": (50, 50), "cooldown_remaining": 0},
            {"id": "u3", "pos": (20, 20), "cooldown_remaining": 1},
        ],
    )
    orders = BaselineFirelineStrategy(cfg).act(state, 0)["orders"]
    by_id = {order["unit_id"]: order for order in orders}
    # Cooldown units are omitted from the orders list entirely, not given a
    # hold/target=None order that fireline/sim/units.py would reject as
    # "invalid target".
    assert "u3" not in by_id
    assert by_id["u1"] == {
        "unit_id": "u1",
        "target": (20, 20),
        "action": "suppress",
    }
    assert by_id["u2"] == {
        "unit_id": "u2",
        "target": (55, 55),
        "action": "suppress",
    }


def test_ready_units_always_suppress_with_target():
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
    assert by_id["near"] == {
        "unit_id": "near",
        "target": (20, 20),
        "action": "suppress",
    }
    assert by_id["far"] == {
        "unit_id": "far",
        "target": (55, 55),
        "action": "suppress",
    }


def test_baseline_repeats_nearest_when_units_exceed_cells():
    cfg = _cfg(None)
    state = _state(
        burning=[(20, 20, 1), (50, 50, 1)],
        units=[
            {"id": "u1", "pos": (19, 19), "cooldown_remaining": 0},
            {"id": "u2", "pos": (19, 19), "cooldown_remaining": 0},
            {"id": "u3", "pos": (19, 19), "cooldown_remaining": 0},
        ],
    )
    orders = BaselineFirelineStrategy(cfg).act(state, 0)["orders"]
    assert all(order["action"] == "suppress" for order in orders)
    assert all(order["target"] is not None for order in orders)
    assert {order["target"] for order in orders} == {(20, 20)}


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


def _sim_cfg():
    from fireline.sim.config import load_config as load_sim_config

    return load_sim_config(PROJECT_ROOT / "fireline" / "config.yaml")


def _priority_state(burning=(), units=None, vegetation=None, prior=None):
    state = _state(burning, units)
    state["elevation"] = np.zeros((64, 64), dtype=np.float32)
    state["slope"] = np.zeros((64, 64), dtype=np.float32)
    state["moisture"] = np.full((64, 64), 0.35, dtype=np.float32)
    state["risk_map"] = np.full((64, 64), 0.5, dtype=np.float32)
    state["vegetation"] = (
        np.ones((64, 64), dtype=np.int32) if vegetation is None else vegetation
    )
    state["spread_prior"] = (
        np.full((64, 64), 0.1, dtype=np.float32) if prior is None else prior
    )
    return state


def _check_priority_orders(orders, state, allow_duplicates=False):
    ids = {u["id"] for u in state["units"]}
    targets = []
    assert orders
    for order in orders:
        assert order["unit_id"] in ids
        assert order["action"] in VALID_ACTIONS
        target = order["target"]
        if target is None:
            assert order["action"] == "hold"
            continue
        assert isinstance(target, tuple) and len(target) == 2
        row, col = target
        assert 0 <= row < 64 and 0 <= col < 64
        assert state["fire_state"][row, col] in (0, 1)
        assert state["fire_state"][row, col] != 3
        targets.append(target)
    if not allow_duplicates:
        assert len(targets) == len(set(targets))


def test_spread_prior_maps_axis0_to_offsets_by_direction_name():
    prior = np.stack(
        [np.full((64, 64), i + 1, dtype=float) for i in range(8)]
    )
    mapped = spread_prior_by_offset(prior)
    expected = {
        (-1, 0): 1,   # N
        (-1, 1): 2,   # NE
        (0, 1): 3,    # E
        (1, 1): 4,    # SE
        (1, 0): 5,    # S
        (1, -1): 6,   # SW
        (0, -1): 7,   # W
        (-1, -1): 8,  # NW
    }
    assert set(mapped) == set(expected)
    for offset, value in expected.items():
        assert mapped[offset][5, 5] == value


def test_downwind_bearing_wraps_from_wind_direction():
    assert downwind_bearing(90.0) == 270.0   # from east -> blows west
    assert downwind_bearing(270.0) == 90.0   # from west -> blows east
    assert downwind_bearing(0.0) == 180.0    # from north -> blows south
    assert downwind_bearing(180.0) == 0.0
    assert downwind_bearing(350.0) == 170.0


def test_priority_orders_valid_and_spare_reuses_cells():
    cfg = _sim_cfg()
    state = _priority_state(
        burning=[(20, 20, 1), (20, 21, 1), (20, 22, 1), (30, 30, 3)],
        units=[
            {"id": "u1", "pos": (18, 18), "speed": 3.0, "cooldown_remaining": 0},
            {"id": "u2", "pos": (18, 46), "speed": 3.0, "cooldown_remaining": 0},
            {"id": "u3", "pos": (46, 18), "speed": 3.0, "cooldown_remaining": 0},
            {"id": "u4", "pos": (46, 46), "speed": 3.0, "cooldown_remaining": 0},
        ],
    )
    orders = PriorityFirelineStrategy(cfg).act(state, 0)["orders"]
    _check_priority_orders(orders, state, allow_duplicates=True)
    targets = [o["target"] for o in orders if o["target"] is not None]
    assert len(targets) == 4
    assert len(set(targets)) == 3


def test_priority_same_input_gives_same_output():
    cfg = _sim_cfg()
    state = _priority_state(burning=[(20, 20, 1), (20, 21, 1), (30, 30, 1)])
    strategy = PriorityFirelineStrategy(cfg)
    first = strategy.act(state, 0)
    second = PriorityFirelineStrategy(cfg).act(copy.deepcopy(state), 0)
    assert first == second


def test_priority_input_state_is_not_changed():
    cfg = _sim_cfg()
    state = _priority_state(
        burning=[(20, 20, 1), (21, 20, 1)],
        units=[
            {"id": "u1", "pos": (18, 18), "speed": 3.0, "cooldown_remaining": 0},
            {"id": "u2", "pos": (20, 19), "speed": 3.0, "cooldown_remaining": 1},
        ],
    )
    before = copy.deepcopy(state)
    PriorityFirelineStrategy(cfg).act(state, 0)
    _assert_same(before, state)


def test_priority_spare_units_reuse_best_scored_cell():
    cfg = _sim_cfg()
    state = _priority_state(
        burning=[(20, 20, 1), (30, 30, 1)],
        units=[
            {"id": "u1", "pos": (18, 18), "speed": 3.0, "cooldown_remaining": 0},
            {"id": "u2", "pos": (18, 46), "speed": 3.0, "cooldown_remaining": 0},
            {"id": "u3", "pos": (46, 18), "speed": 3.0, "cooldown_remaining": 0},
            {"id": "u4", "pos": (46, 46), "speed": 3.0, "cooldown_remaining": 0},
        ],
    )
    orders = PriorityFirelineStrategy(cfg).act(state, 0)["orders"]
    _check_priority_orders(orders, state, allow_duplicates=True)
    targets = [o["target"] for o in orders if o["target"] is not None]
    assert len(targets) == 4
    assert set(targets) == {(20, 20), (30, 30)}


def test_priority_allow_duplicate_targets_concentrates_on_best_cell():
    cfg = _sim_cfg()
    state = _priority_state(
        burning=[(20, 20, 1), (20, 25, 1), (30, 30, 1)],
        units=[
            {"id": "u1", "pos": (18, 20), "speed": 3.0, "cooldown_remaining": 0},
            {"id": "u2", "pos": (18, 25), "speed": 3.0, "cooldown_remaining": 0},
        ],
    )
    state["risk_map"][:] = 0.1
    state["risk_map"][20, 20] = 0.9
    state["risk_map"][20, 25] = 0.2

    unique = PriorityFirelineStrategy(cfg).act(copy.deepcopy(state), 0)["orders"]
    assert len({o["target"] for o in unique}) == 2
    assert priority_allow_default(cfg) is False

    conc = PriorityFirelineStrategy(cfg, allow_duplicate_targets=True).act(
        copy.deepcopy(state), 0
    )["orders"]
    _check_priority_orders(conc, state, allow_duplicates=True)
    assert [o["target"] for o in conc] == [(20, 20), (20, 20)]

    cfg_toggle = copy.deepcopy(cfg)
    cfg_toggle["agents"] = {"allow_duplicate_targets": True}
    from_cfg = PriorityFirelineStrategy(cfg_toggle).act(
        copy.deepcopy(state), 0
    )["orders"]
    assert [o["target"] for o in from_cfg] == [(20, 20), (20, 20)]


def priority_allow_default(cfg):
    return PriorityFirelineStrategy(cfg).allow_duplicate_targets


def test_priority_custom_ones_risk_map_differs_from_real_map():
    cfg = _sim_cfg()
    state = _priority_state(
        burning=[(20, 18, 1), (20, 22, 1)],
        units=[{"id": "u1", "pos": (20, 20), "speed": 3.0, "cooldown_remaining": 0}],
        prior=np.full((8, 64, 64), 0.1, dtype=np.float32),
    )
    state["risk_map"][:] = 0.2
    state["risk_map"][20, 22] = 0.9
    real = PriorityFirelineStrategy(cfg).act(copy.deepcopy(state), 0)["orders"]
    assert real[0]["target"] == (20, 22)

    ones = np.ones((64, 64), dtype=np.float32)
    flat = PriorityFirelineStrategy(cfg, risk_map=ones).act(
        copy.deepcopy(state), 0
    )["orders"]
    assert flat[0]["target"] != real[0]["target"]
    assert flat[0]["target"] == (20, 18)


def test_priority_prefers_higher_risk_cell():
    cfg = _sim_cfg()
    state = _priority_state(
        burning=[(30, 28, 1), (32, 30, 1)],
        units=[{"id": "u1", "pos": (30, 30), "speed": 3.0, "cooldown_remaining": 0}],
        prior=np.full((8, 64, 64), 0.1, dtype=np.float32),
    )
    state["risk_map"][:] = 0.1
    state["risk_map"][30, 28] = 0.9
    orders = PriorityFirelineStrategy(cfg).act(state, 0)["orders"]
    assert orders[0]["target"] == (30, 28)


def test_priority_handles_2d_and_3d_prior_and_both_vegetation_forms():
    cfg = _sim_cfg()
    strategy = PriorityFirelineStrategy(cfg)
    priors = [
        np.full((64, 64), 0.1, dtype=np.float32),
        np.full((8, 64, 64), 0.1, dtype=np.float32),
    ]
    vegetation_arrays = [
        np.ones((64, 64), dtype=np.int32),   # fuel class 1
        np.full((64, 64), 0.6, dtype=np.float32),  # density -> fuel class 1
    ]
    for prior in priors:
        for vegetation in vegetation_arrays:
            state = _priority_state(
                burning=[(20, 20, 1), (20, 21, 1)],
                vegetation=vegetation,
                prior=prior,
            )
            orders = strategy.act(state, 0)["orders"]
            _check_priority_orders(orders, state)


def _firebreak_cfg(max_units=1):
    cfg = _sim_cfg()
    cfg["agents"] = {
        "use_firebreaks": True,
        "max_firebreak_units": max_units,
        "firebreak_distance": 2,
    }
    return cfg


def test_firebreak_target_ahead_downwind_and_code0():
    cfg = _firebreak_cfg(max_units=1)
    state = _priority_state(
        burning=[(20, 20, 1)],
        units=[
            {"id": "u1", "pos": (18, 18), "speed": 3.0, "cooldown_remaining": 0},
            {"id": "u2", "pos": (18, 46), "speed": 3.0, "cooldown_remaining": 0},
        ],
    )
    state["weather"]["wind_dir_deg"] = 270.0  # wind from west -> downwind east
    orders = PriorityFirelineStrategy(cfg).act(state, 0)["orders"]
    _check_priority_orders(orders, state)
    firebreaks = [o for o in orders if o["action"] == "firebreak"]
    assert len(firebreaks) == 1
    target = firebreaks[0]["target"]
    assert target == (20, 22)
    assert state["fire_state"][target] == 0
    assert target[1] > 20  # east of the burning cell


def test_firebreak_never_targets_code3():
    cfg = _firebreak_cfg(max_units=1)
    state = _priority_state(
        burning=[(20, 20, 1), (20, 22, 3)],
        units=[
            {"id": "u1", "pos": (18, 18), "speed": 3.0, "cooldown_remaining": 0},
            {"id": "u2", "pos": (18, 46), "speed": 3.0, "cooldown_remaining": 0},
        ],
    )
    state["weather"]["wind_dir_deg"] = 270.0
    orders = PriorityFirelineStrategy(cfg).act(state, 0)["orders"]
    _check_priority_orders(orders, state)
    assert not [o for o in orders if o["action"] == "firebreak"]
    for order in orders:
        if order["target"] is not None:
            assert order["target"] != (20, 22)


def test_firebreak_prefers_high_fuel_and_high_slope_and_risk_tiebreak():
    units = [
        {"id": "u1", "pos": (18, 18), "speed": 3.0, "cooldown_remaining": 0},
        {"id": "u2", "pos": (18, 46), "speed": 3.0, "cooldown_remaining": 0},
        {"id": "u3", "pos": (46, 18), "speed": 3.0, "cooldown_remaining": 0},
    ]
    burning = [(20, 20, 1), (30, 20, 1)]

    # High fuel wins: grass (class 1) vs bare rock (class 0).
    cfg = _firebreak_cfg(max_units=1)
    state = _priority_state(burning=burning, units=units)
    state["weather"]["wind_dir_deg"] = 270.0
    state["vegetation"][30, 22] = 0
    orders = PriorityFirelineStrategy(cfg).act(state, 0)["orders"]
    fb = [o for o in orders if o["action"] == "firebreak"]
    assert len(fb) == 1 and fb[0]["target"] == (20, 22)

    # High slope wins when fuel is equal.
    state = _priority_state(burning=burning, units=units)
    state["weather"]["wind_dir_deg"] = 270.0
    state["slope"][20, 22] = 40.0
    state["slope"][30, 22] = 5.0
    orders = PriorityFirelineStrategy(cfg).act(state, 0)["orders"]
    fb = [o for o in orders if o["action"] == "firebreak"]
    assert len(fb) == 1 and fb[0]["target"] == (20, 22)

    # Risk is the tie-break when fuel and slope are equal.
    state = _priority_state(burning=burning, units=units)
    state["weather"]["wind_dir_deg"] = 270.0
    state["risk_map"][20, 22] = 0.9
    state["risk_map"][30, 22] = 0.1
    orders = PriorityFirelineStrategy(cfg).act(state, 0)["orders"]
    fb = [o for o in orders if o["action"] == "firebreak"]
    assert len(fb) == 1 and fb[0]["target"] == (20, 22)


def test_firebreak_unit_limit_and_no_duplicate_targets():
    cfg = _firebreak_cfg(max_units=1)
    state = _priority_state(
        burning=[(20, 20, 1), (30, 20, 1)],
        units=[
            {"id": "u1", "pos": (18, 18), "speed": 3.0, "cooldown_remaining": 0},
            {"id": "u2", "pos": (18, 46), "speed": 3.0, "cooldown_remaining": 0},
            {"id": "u3", "pos": (46, 18), "speed": 3.0, "cooldown_remaining": 0},
            {"id": "u4", "pos": (46, 46), "speed": 3.0, "cooldown_remaining": 0},
        ],
    )
    state["weather"]["wind_dir_deg"] = 270.0
    orders = PriorityFirelineStrategy(cfg).act(state, 0)["orders"]
    _check_priority_orders(orders, state)
    assert len([o for o in orders if o["action"] == "firebreak"]) == 1
    assert sum(1 for o in orders if o["target"] is not None) == 3
    # Cooldown unit gets no target, and firebreak toggle off gives no code-0 targets.
    state["units"].append(
        {"id": "u5", "pos": (10, 10), "speed": 3.0, "cooldown_remaining": 2}
    )
    orders2 = PriorityFirelineStrategy(cfg).act(state, 0)["orders"]
    by_id = {o["unit_id"]: o for o in orders2}
    # Cooldown units now produce no order at all, instead of a rejected
    # hold/target=None order.
    assert "u5" not in by_id
    orders_off = PriorityFirelineStrategy(_sim_cfg()).act(state, 0)["orders"]
    assert not [o for o in orders_off if o["action"] == "firebreak"]


def test_firebreak_same_input_same_output_and_state_unchanged():
    cfg = _firebreak_cfg(max_units=1)
    state = _priority_state(
        burning=[(20, 20, 1), (30, 20, 1)],
        units=[
            {"id": "u1", "pos": (18, 18), "speed": 3.0, "cooldown_remaining": 0},
            {"id": "u2", "pos": (18, 46), "speed": 3.0, "cooldown_remaining": 0},
            {"id": "u3", "pos": (46, 18), "speed": 3.0, "cooldown_remaining": 0},
        ],
    )
    state["weather"]["wind_dir_deg"] = 270.0
    before = copy.deepcopy(state)
    first = PriorityFirelineStrategy(cfg).act(state, 0)
    second = PriorityFirelineStrategy(cfg).act(copy.deepcopy(before), 0)
    assert first == second
    _assert_same(before, state)


def _replan_cfg(n=2, margin=1.25, hysteresis=True, commitment=True, use_firebreaks=False):
    cfg = _sim_cfg()
    cfg["agents"] = {
        "use_replanning": True,
        "replan_every_n_steps": n,
        "replan_margin": margin,
        "commitment": commitment,
        "hysteresis": hysteresis,
        "use_firebreaks": use_firebreaks,
        "max_firebreak_units": 1,
        "firebreak_distance": 2,
    }
    return cfg


def _replan_state(risk_a=0.6, risk_b=0.3):
    state = _priority_state(
        burning=[(20, 18, 1), (20, 22, 1)],
        units=[{"id": "u1", "pos": (20, 20), "speed": 3.0, "cooldown_remaining": 0}],
        prior=np.full((8, 64, 64), 0.1, dtype=np.float32),
    )
    state["risk_map"][:] = 0.2
    state["risk_map"][20, 18] = risk_a
    state["risk_map"][20, 22] = risk_b
    return state


def test_replanning_switches_at_once_when_score_above_margin():
    cfg = _replan_cfg(n=2)
    state = _replan_state(0.6, 0.3)
    strategy = PriorityFirelineStrategy(cfg)
    first = strategy.act(state, 0)["orders"]
    assert first[0]["target"] == (20, 18)

    strategy.risk_map[20, 18] = 0.1
    strategy.risk_map[20, 22] = 0.9
    second = strategy.act(state, 1)["orders"]
    assert second[0]["target"] == (20, 22)
    assert strategy.target_changes["u1"] == 1
    assert strategy.voluntary_switches["u1"] == 1


def test_replanning_switches_at_once_when_front_cell_is_much_nearer():
    cfg = _replan_cfg(n=10, margin=1.25)
    state = _priority_state(
        burning=[(20, 26, 1)],
        units=[{"id": "u1", "pos": (20, 20), "speed": 3.0, "cooldown_remaining": 0}],
        prior=np.full((8, 64, 64), 0.1, dtype=np.float32),
    )
    state["risk_map"][:] = 0.2
    state["risk_map"][20, 26] = 0.9
    strategy = PriorityFirelineStrategy(cfg)
    assert strategy.act(state, 0)["orders"][0]["target"] == (20, 26)

    # New front cell is nearer: travel_time 2 -> 1 (2 > 1.25 * 1).
    state["fire_state"][20, 22] = 1
    state["risk_map"][20, 22] = 0.55
    order = strategy.act(state, 1)["orders"][0]
    assert order["target"] == (20, 22)
    assert strategy.voluntary_switches["u1"] == 1


def test_replanning_switches_at_once_when_old_target_leaves_front():
    cfg = _replan_cfg(n=10, margin=1.25)
    state = _replan_state(0.6, 0.3)
    strategy = PriorityFirelineStrategy(cfg)
    assert strategy.act(state, 0)["orders"][0]["target"] == (20, 18)

    # Old target stays code 1 but becomes an interior burning cell (not front).
    for rr in range(19, 22):
        for cc in range(17, 20):
            state["fire_state"][rr, cc] = 1
    orders = strategy.act(state, 1)["orders"]
    assert orders[0]["target"] != (20, 18)
    assert strategy.forced_changes["u1"] == 1


def test_cooldown_unit_keeps_target_in_memory():
    cfg = _replan_cfg(n=2, margin=1.25)
    state = _replan_state(0.6, 0.3)
    strategy = PriorityFirelineStrategy(cfg)
    assert strategy.act(state, 0)["orders"][0]["target"] == (20, 18)

    state["units"][0]["cooldown_remaining"] = 2
    state["fire_state"][20, 18] = 2  # old target burnt while unit is cooling
    orders = strategy.act(state, 1)["orders"]
    # Cooldown units now produce no order, but memory and change counts still apply.
    assert orders == []
    assert strategy.targets["u1"] == ("suppress", (20, 18))
    # No order is submitted for the cooldown unit, so this path does not count as
    # a forced change either.
    assert strategy.forced_changes["u1"] == 0
    assert strategy.target_changes["u1"] == 0


def test_max_acting_units_per_step_caps_actions():
    cfg = _sim_cfg()
    cfg["agents"] = {"max_acting_units_per_step": 1}
    state = _priority_state(
        burning=[(20, 20, 1), (30, 30, 1)],
        units=[
            {"id": "u1", "pos": (18, 18), "speed": 3.0, "cooldown_remaining": 0},
            {"id": "u2", "pos": (18, 46), "speed": 3.0, "cooldown_remaining": 0},
        ],
    )
    orders = PriorityFirelineStrategy(cfg).act(state, 0)["orders"]
    actions = [o["action"] for o in orders]
    assert actions.count("suppress") == 1
    assert actions.count("hold") == 1
    held = [o for o in orders if o["action"] == "hold"][0]
    assert held["target"] is not None


def test_max_acting_units_per_step_default_off():
    cfg = _sim_cfg()
    cfg["agents"] = {}
    state = _priority_state(
        burning=[(20, 20, 1), (30, 30, 1)],
        units=[
            {"id": "u1", "pos": (18, 18), "speed": 3.0, "cooldown_remaining": 0},
            {"id": "u2", "pos": (18, 46), "speed": 3.0, "cooldown_remaining": 0},
        ],
    )
    orders = PriorityFirelineStrategy(cfg).act(state, 0)["orders"]
    assert all(o["action"] == "suppress" for o in orders)


def test_replanning_switches_only_above_margin():
    cfg = _replan_cfg(n=2, margin=1.25)
    state = _replan_state(0.6, 0.3)
    strategy = PriorityFirelineStrategy(cfg)
    assert strategy.act(state, 0)["orders"][0]["target"] == (20, 18)

    # New score 0.55 is not greater than old 0.5 * 1.25 = 0.625 -> keep.
    strategy.risk_map[20, 18] = 0.5
    strategy.risk_map[20, 22] = 0.55
    assert strategy.act(state, 2)["orders"][0]["target"] == (20, 18)
    assert strategy.target_changes["u1"] == 0

    # New score 0.8 is greater than 0.625 -> switch.
    strategy.risk_map[20, 22] = 0.8
    assert strategy.act(state, 4)["orders"][0]["target"] == (20, 22)
    assert strategy.target_changes["u1"] == 1
    assert strategy.voluntary_switches["u1"] == 1
    assert strategy.forced_changes["u1"] == 0


def test_replanning_invalid_target_gets_new_target_on_non_replan_step():
    cfg = _replan_cfg(n=10)
    state = _replan_state(0.6, 0.3)
    strategy = PriorityFirelineStrategy(cfg)
    assert strategy.act(state, 0)["orders"][0]["target"] == (20, 18)

    state["fire_state"][20, 18] = 2  # no longer code 1
    state["risk_map"][20, 22] = 0.9
    second = strategy.act(state, 1)["orders"]
    assert second[0]["target"] == (20, 22)
    assert strategy.target_changes["u1"] == 1
    assert strategy.forced_changes["u1"] == 1
    assert strategy.voluntary_switches["u1"] == 0


def test_replanning_target_to_none_is_not_counted():
    cfg = _replan_cfg(n=2)
    state = _replan_state(0.6, 0.3)
    strategy = PriorityFirelineStrategy(cfg)
    assert strategy.act(state, 0)["orders"][0]["target"] == (20, 18)

    state["fire_state"][:] = 0
    orders = strategy.act(state, 1)["orders"]
    # No front cells -> no orders; the forced-change counter stays at 0 because
    # this path omits the order entirely rather than submitting a rejected
    # hold/target=None order.
    assert orders == []
    assert strategy.target_changes["u1"] == 0
    assert strategy.forced_changes["u1"] == 0
    assert strategy.voluntary_switches["u1"] == 0


def test_replanning_memory_resets_at_t0_and_reset():
    cfg = _replan_cfg(n=10, margin=1.25)
    strategy = PriorityFirelineStrategy(cfg)
    first_state = _replan_state(0.6, 0.3)
    assert strategy.act(first_state, 0)["orders"][0]["target"] == (20, 18)

    # Ratio 1.1 is below margin, so leaked memory would keep (20, 18).
    second_state = _replan_state(0.5, 0.55)
    second = strategy.act(second_state, 0)["orders"]
    assert second[0]["target"] == (20, 22)
    assert strategy.target_changes["u1"] == 0

    strategy.reset()
    assert strategy.targets == {}
    assert strategy.target_changes == {}
    assert strategy.forced_changes == {}
    assert strategy.voluntary_switches == {}


def test_replanning_same_input_same_output_and_state_unchanged():
    cfg = _replan_cfg(n=2)
    state = _replan_state(0.6, 0.3)
    before = copy.deepcopy(state)
    first_strategy = PriorityFirelineStrategy(cfg)
    second_strategy = PriorityFirelineStrategy(cfg)
    first_outputs = [
        first_strategy.act(copy.deepcopy(state), 0),
        first_strategy.act(copy.deepcopy(state), 1),
    ]
    second_outputs = [
        second_strategy.act(copy.deepcopy(state), 0),
        second_strategy.act(copy.deepcopy(state), 1),
    ]
    assert first_outputs == second_outputs
    assert first_strategy.target_changes == second_strategy.target_changes
    assert first_strategy.targets == second_strategy.targets
    _assert_same(before, state)


def test_replanning_targets_stay_distinct():
    cfg = _replan_cfg(n=2)
    state = _priority_state(
        burning=[(20, 20, 1), (20, 21, 1)],
        units=[
            {"id": "u1", "pos": (18, 18), "speed": 3.0, "cooldown_remaining": 0},
            {"id": "u2", "pos": (18, 46), "speed": 3.0, "cooldown_remaining": 0},
        ],
    )
    strategy = PriorityFirelineStrategy(cfg)
    for t in (0, 1, 2):
        orders = strategy.act(state, t)["orders"]
        _check_priority_orders(orders, state)


def _ready_units(*positions):
    return [
        {
            "id": f"u{i + 1}",
            "pos": pos,
            "speed": 3.0,
            "capacity": 8,
            "cooldown": 2,
            "cooldown_remaining": 0,
            "distance_travelled": 0.0,
            "resources_used": 0,
        }
        for i, pos in enumerate(positions)
    ]


def test_baseline_orders_equal_fixture_when_cells_ge_units():
    from fireline.sim.strategy import NearestBurningStrategy

    cfg = _cfg(None)
    fixture = NearestBurningStrategy()

    states = [
        _state(
            burning=[(12, 12, 1), (30, 30, 1), (50, 50, 1)],
            units=_ready_units((10, 10)),
        ),
        _state(
            burning=[(12, 12, 1), (48, 48, 1)],
            units=_ready_units((10, 10), (50, 50)),
        ),
        _state(
            burning=[(11, 11, 1), (12, 12, 1), (49, 49, 1), (50, 50, 1), (20, 20, 3)],
            units=_ready_units((10, 10), (50, 50)),
        ),
        _state(
            burning=[
                (12, 12, 1),
                (12, 48, 1),
                (48, 12, 1),
                (30, 30, 1),
                (50, 50, 1),
            ],
            units=_ready_units((10, 10), (10, 50), (50, 10)),
        ),
        _state(
            burning=[
                (12, 12, 1),
                (12, 48, 1),
                (48, 12, 1),
                (48, 48, 1),
                (30, 30, 1),
            ],
            units=_ready_units((10, 10), (10, 50), (50, 10), (50, 50)),
        ),
    ]

    for state in states:
        ready_units = [
            u for u in state["units"] if int(u.get("cooldown_remaining", 0)) <= 0
        ]
        burning_cells = int((state["fire_state"] == 1).sum())
        assert burning_cells >= len(ready_units)
        baseline_orders = BaselineFirelineStrategy(cfg).act(
            copy.deepcopy(state), 0
        )["orders"]
        fixture_orders = fixture.act(copy.deepcopy(state), 0)["orders"]
        assert baseline_orders == fixture_orders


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
    assert res["burned_area_cells"] >= 0
    assert res["resources_used_total"] > 0
    assert res["runtime_seconds"] >= 0.0
    assert len(res["actions_log"]) == steps
    positions = np.asarray(res["unit_positions"])
    assert positions.shape[1] == len(cfg["units"])
    assert positions.min() >= 0 and positions.max() < 64


def _fuelslope_state():
    cfg = _sim_cfg()
    vegetation = np.ones((64, 64), dtype=np.int32)
    vegetation[20, 18] = 1  # grass, fuel 1.0
    vegetation[20, 22] = 2  # shola, fuel 0.6
    state = _priority_state(
        burning=[(20, 18, 1), (20, 22, 1)],
        units=[{"id": "u1", "pos": (20, 20), "speed": 3.0, "cooldown_remaining": 0}],
        vegetation=vegetation,
    )
    state["risk_map"][:] = 0.5  # constant risk
    return cfg, state


def test_priority_fuelslope_orders_valid_and_same_input_same_output():
    cfg, state = _fuelslope_state()
    first = PriorityFirelineStrategy(cfg, scoring="fuelslope").act(state, 0)
    second = PriorityFirelineStrategy(cfg, scoring="fuelslope").act(
        copy.deepcopy(state), 0
    )
    assert first == second
    _check_priority_orders(first["orders"], state, allow_duplicates=True)


def test_priority_fuelslope_input_state_is_not_changed():
    cfg, state = _fuelslope_state()
    before = copy.deepcopy(state)
    PriorityFirelineStrategy(cfg, scoring="fuelslope").act(state, 0)
    _assert_same(before, state)


def test_priority_fuelslope_threat_and_score_differ_from_priority_with_varied_fuel():
    import math

    cfg, state = _fuelslope_state()
    priority = PriorityFirelineStrategy(cfg)
    fuelslope = PriorityFirelineStrategy(cfg, scoring="fuelslope")
    threat_p = priority.spread_threat(state)
    threat_f = fuelslope.spread_threat(state)
    assert threat_p.shape == threat_f.shape
    assert not np.allclose(threat_p, threat_f)

    # Same risk everywhere, so score differences come from threat only.
    risk = state["risk_map"]
    for cell in [(20, 18), (20, 22)]:
        row, col = cell
        assert not math.isclose(
            float(risk[row, col] * threat_p[row, col]),
            float(math.sqrt(risk[row, col]) * threat_f[row, col]),
        )


def test_priority_fuelslope_ignores_wind_unlike_priority():
    cfg, state = _fuelslope_state()
    windy = copy.deepcopy(state)
    windy["weather"] = {
        "t": 0,
        "wind_speed": 9.0,
        "wind_dir_deg": 270.0,
        "moisture_scale": 1.0,
    }
    priority = PriorityFirelineStrategy(cfg)
    fuelslope = PriorityFirelineStrategy(cfg, scoring="fuelslope")
    assert not np.allclose(
        priority.spread_threat(state), priority.spread_threat(windy)
    )
    assert np.allclose(
        fuelslope.spread_threat(state), fuelslope.spread_threat(windy)
    )
