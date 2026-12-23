import copy

import pandas as pd

from agents.config import load_config, resolve_path
from agents.real_resources import (
    apply_real_resources,
    apply_real_resources_with_n_units,
    load_real_units,
    use_real_resources,
)
from agents.run_fireline_experiments import (
    RUN_REAL_COUNTS,
    SCENARIOS,
    build_scenario_cfg,
    build_scenario_cfg_with_n_units,
    run_resource_sweep,
)
from fireline.sim.config import load_config as load_sim_config
from fireline.sim.engine import simulate
from fireline.sim.state import make_state


REAL_UNIT_IDS = ["U1", "U2", "U3", "U4", "U5", "U6"]


def _all_real_units():
    return load_real_units()


def test_build_scenario_cfg_with_n_units_truncates_to_n():
    root = load_config()
    base = load_sim_config(resolve_path("fireline/config.yaml"))
    root_agents = dict(root["agents"])
    root_agents["use_real_resources"] = True

    for n in range(1, 7):
        cfg = build_scenario_cfg_with_n_units(base, "calm", root_agents, n)
        assert len(cfg["units"]) == n, n
        assert [u["id"] for u in cfg["units"]] == REAL_UNIT_IDS[:n], n
        assert "num_units" not in cfg

    full = build_scenario_cfg(base, "calm", root_agents)
    assert len(full["units"]) == 6


def test_build_scenario_cfg_with_n_units_specs_match_first_n_real_units():
    root = load_config()
    base = load_sim_config(resolve_path("fireline/config.yaml"))
    root_agents = dict(root["agents"])
    root_agents["use_real_resources"] = True

    full_real = {u["id"]: u for u in _all_real_units()}

    for n in range(1, 7):
        cfg = build_scenario_cfg_with_n_units(base, "calm", root_agents, n)
        for i, unit in enumerate(cfg["units"]):
            expected = full_real[REAL_UNIT_IDS[i]]
            assert unit["id"] == expected["id"]
            assert unit["start"] == expected["start"]
            assert unit["speed_cells_per_step"] == expected["speed_cells_per_step"]
            assert unit["capacity_cells"] == expected["capacity_cells"]
            assert unit["cooldown_steps"] == expected["cooldown_steps"]


def test_build_scenario_cfg_with_n_units_raises_when_real_resources_off():
    root = load_config()
    base = load_sim_config(resolve_path("fireline/config.yaml"))
    root_agents = dict(root["agents"])
    root_agents["use_real_resources"] = False

    try:
        build_scenario_cfg_with_n_units(base, "calm", root_agents, 3)
    except ValueError as e:
        assert "use_real_resources" in str(e)
        return
    raise AssertionError("expected ValueError when use_real_resources is false")


def test_n_6_reproduces_existing_real_resources_baseline_sanity():
    root = load_config()
    base = load_sim_config(resolve_path("fireline/config.yaml"))
    root_agents = dict(root["agents"])
    root_agents["use_real_resources"] = True
    root_with_flag = copy.deepcopy(root)
    root_with_flag["agents"] = root_agents

    n6_runs = run_resource_sweep(
        seeds=[0],
        scenarios=["calm"],
        n_units=[6],
        base_cfg=base,
        root_config=root_with_flag,
        n_workers=1,
    )
    row = n6_runs[(n6_runs["scenario"] == "calm") & (n6_runs["n_units"] == 6)].iloc[0]

    assert row["n_units"] == 6
    assert row["scenario"] == "calm"
    assert row["seed"] == 0
    assert row["burned_area_cells"] == 0
    assert row["ended_naturally_or_contained"] == 100.0


def test_run_resource_sweep_writes_csv_with_right_columns():
    root = load_config()
    base = load_sim_config(resolve_path("fireline/config.yaml"))
    root_agents = dict(root["agents"])
    root_agents["use_real_resources"] = True
    root_with_flag = copy.deepcopy(root)
    root_with_flag["agents"] = root_agents

    runs = run_resource_sweep(
        seeds=[0, 1],
        scenarios=["calm"],
        n_units=[1, 2],
        base_cfg=base,
        root_config=root_with_flag,
        n_workers=1,
    )

    assert set(runs.columns) == {
        "n_units",
        "scenario",
        "seed",
        "burned_area_cells",
        "ended_naturally_or_contained",
    }
    assert len(runs) == 2 * 1 * 2
    assert set(runs["n_units"]) == {1, 2}
    assert set(runs["scenario"]) == {"calm"}
    assert set(runs["seed"]) == {0, 1}
    assert runs["ended_naturally_or_contained"].isin((0.0, 100.0)).all()


def test_run_resource_sweep_actual_full_output():
    root = load_config()
    base = load_sim_config(resolve_path("fireline/config.yaml"))
    root_agents = dict(root["agents"])
    root_agents["use_real_resources"] = True
    root_with_flag = copy.deepcopy(root)
    root_with_flag["agents"] = root_agents

    # Small smoke test of the full default sweep shape (30 seeds, 6 scenarios).
    # We do not run all 30 seeds here; the committed CLI does that with --sweep.
    runs = run_resource_sweep(
        seeds=[0],
        scenarios=list(SCENARIOS),
        n_units=list(RUN_REAL_COUNTS),
        base_cfg=base,
        root_config=root_with_flag,
        n_workers=1,
    )
    # 1 seed * 6 scenarios * 6 n_units = 36 rows
    assert len(runs) == 36
    assert set(runs["n_units"]) == set(RUN_REAL_COUNTS)
