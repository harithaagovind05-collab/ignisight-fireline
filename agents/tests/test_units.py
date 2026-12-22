import numpy as np

from agents import stubs
from agents.units import STATUSES, Unit, make_action, make_units


def test_units_never_leave_grid(config):
    grid = config["agents"]["grid_size"]
    units = make_units(config)
    assert len(units) == config["agents"]["unit_count"]

    rng = np.random.default_rng(1)
    for _ in range(300):
        for unit in units:
            target = (
                int(rng.integers(-20, grid + 20)),
                int(rng.integers(-20, grid + 20)),
            )
            unit.move_toward(target, grid)
            assert 0 <= unit.position[0] < grid
            assert 0 <= unit.position[1] < grid
            assert unit.status in STATUSES

    # The simulator clamps an out-of-grid move request too.
    layers = stubs.make_stub_layers(config, 0)
    state = stubs.make_initial_state(config, layers)
    unit = units[0]
    unit.position = (0, 0)
    stubs.apply_actions(
        state, [make_action(unit.unit_id, "move_to", (-5, -5))], units, config
    )
    assert unit.position == (0, 0)


def test_water_never_exceeds_capacity_or_goes_negative(config):
    layers = stubs.make_stub_layers(config, 0)
    state = stubs.make_initial_state(config, layers)
    units = make_units(config)
    capacity = config["agents"]["water_capacity"]

    unit = units[0]
    row, col = (int(x) for x in np.argwhere(state["fire"])[0])
    unit.position = (row, col)
    for _ in range(capacity * 3):
        state["fire"][row, col] = True  # keep a target burning
        stubs.apply_actions(
            state, [make_action(unit.unit_id, "suppress", (row, col))], units, config
        )
        assert 0 <= unit.water <= capacity
        unit.end_step(config)
        assert 0 <= unit.water <= capacity


def test_cooldown_blocks_suppress(config):
    a = config["agents"]
    unit = Unit(0, (0, 0), a["speed_cells_per_step"], a["water_capacity"])
    unit.start_suppress(config)
    assert not unit.can_suppress()
    for _ in range(a["cooldown_steps"]):
        unit.end_step(config)
        assert not unit.can_suppress()
    unit.end_step(config)
    assert unit.can_suppress()


def test_suppress_extinguishes_one_cell_and_uses_water(config):
    layers = stubs.make_stub_layers(config, 0)
    state = stubs.make_initial_state(config, layers)
    state["fire"][5, 5] = True
    radius = config["agents"]["suppress_radius"]
    units = make_units(config)
    unit = units[0]
    unit.position = (5, min(5 + radius, config["agents"]["grid_size"] - 1))
    before = unit.water

    stats = stubs.apply_actions(
        state, [make_action(unit.unit_id, "suppress", (5, 5))], units, config
    )
    assert stats["suppress"] == 1
    assert not state["fire"][5, 5]
    assert unit.water == before - config["agents"]["suppress_cost"]
