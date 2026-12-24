"""Evaluation harness tests."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluate import run_experiment  # noqa: E402
from sim.config import apply_scenario, load_config  # noqa: E402
from sim.engine import simulate  # noqa: E402
from sim.state import make_state  # noqa: E402
from sim.strategy import NearestBurningStrategy, NoOpStrategy  # noqa: E402


@pytest.fixture(scope="module")
def base_cfg():
    from sim import coredata

    if not coredata.resolve_core_reference_file("resources.csv").exists():
        pytest.skip(coredata.MISSING_CORE_DATA_MSG)
    return load_config(ROOT / "config.yaml")


def test_run_experiment_deterministic_and_same_seeds(base_cfg):
    cfg = copy.deepcopy(base_cfg)
    cfg["max_steps"] = 8
    seeds = [0, 1, 2]
    strategies = {"noop": NoOpStrategy, "nb": NearestBurningStrategy}
    factory = lambda s: make_state(cfg, seed=s)

    r1 = run_experiment(strategies, seeds, cfg, factory)
    r2 = run_experiment(strategies, seeds, cfg, factory)
    assert r1 == r2

    for name in strategies:
        per_seed = r1["strategies"][name]["per_seed"]
        assert [row["seed"] for row in per_seed] == seeds

    # Every strategy sees the identical state for each seed.
    for row in r1["strategies"]["noop"]["per_seed"]:
        s = row["seed"]
        direct = simulate(factory(s), NoOpStrategy(), seed=s, cfg=cfg)
        assert row["burned_area_cells"] == direct["burned_area_cells"]
        assert row["resources_used_total"] == direct["resources_used_total"]
        assert row["distance_travelled_total"] == direct["distance_travelled_total"]


def test_scenarios_run_deterministic_and_nb_beats_noop(base_cfg):
    names = ["calm", "windy_shift", "dry_multi_ignition"]
    for name in names:
        assert name in (base_cfg.get("scenarios") or {})
        cfg = apply_scenario(base_cfg, name)
        state = make_state(cfg, seed=0)

        # Deterministic for a fixed seed.
        r1 = simulate(state, NearestBurningStrategy(), seed=0, cfg=cfg)
        r2 = simulate(state, NearestBurningStrategy(), seed=0, cfg=cfg)
        assert r1["burned_area_cells"] == r2["burned_area_cells"]
        assert r1["containment_step"] == r2["containment_step"]
        assert r1["resources_used_total"] == r2["resources_used_total"]
        assert r1["distance_travelled_total"] == r2["distance_travelled_total"]
        assert (r1["fire_history"] == r2["fire_history"]).all()

        # NearestBurning beats NoOp on average over several seeds.
        seeds = [0, 1, 2, 3, 4]
        results = run_experiment(
            {"noop": NoOpStrategy, "nb": NearestBurningStrategy},
            seeds,
            cfg,
            lambda s: make_state(cfg, seed=s),
        )
        noop_mean = results["strategies"]["noop"]["summary"]["burned_area_cells"]["mean"]
        nb_mean = results["strategies"]["nb"]["summary"]["burned_area_cells"]["mean"]
        assert nb_mean < noop_mean, (
            f"{name}: NearestBurning mean {nb_mean:.1f} >= NoOp mean {noop_mean:.1f}"
        )
