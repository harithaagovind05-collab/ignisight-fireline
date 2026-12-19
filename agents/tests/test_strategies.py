import numpy as np

from agents import stubs
from agents.strategies import OptimisedStrategy, make_strategy
from agents.units import make_units

FULL = {"priority": True, "firebreaks": True, "replanning": True}


def _run(config, flags, seed):
    layers = stubs.make_stub_layers(config, seed)
    return stubs.run_episode(make_strategy(config, **flags), layers, config, seed)


def test_same_seed_gives_identical_results(config):
    for flags in ({}, FULL):
        first = _run(config, flags, seed=3)
        second = _run(config, flags, seed=3)
        assert first == second


def test_optimised_beats_baseline_on_stub(config):
    seeds = range(5)
    baseline = [_run(config, {}, seed)["burned_area"] for seed in seeds]
    optimised = [_run(config, FULL, seed)["burned_area"] for seed in seeds]
    assert np.mean(optimised) < np.mean(baseline)


def test_priority_assignment_gives_distinct_cells(config):
    layers = stubs.make_stub_layers(config, 0)
    state = stubs.make_initial_state(config, layers)
    state["fire"][30:35, 30:35] = True
    state["burned"] = state["fire"].copy()
    units = make_units(config)
    strategy = make_strategy(config, priority=True)
    strategy.reset()
    strategy.act(state, units, layers)

    suppress_cells = [
        cell for kind, cell in strategy.targets.values() if kind == "suppress"
    ]
    assert len(suppress_cells) >= 2
    assert len(suppress_cells) == len(set(suppress_cells))


def test_actions_stay_in_grid(config):
    grid = config["agents"]["grid_size"]
    layers = stubs.make_stub_layers(config, 0)
    state = stubs.make_initial_state(config, layers)
    units = make_units(config)
    strategy = make_strategy(config, **FULL)
    strategy.reset()
    for _ in range(5):
        actions = strategy.act(state, units, layers)
        for action in actions:
            row, col = action["cell"]
            assert 0 <= row < grid and 0 <= col < grid
