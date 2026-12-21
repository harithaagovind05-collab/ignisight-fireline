import numpy as np
import pytest

from src.core.fire_sim import (
    wind_components,
    load_core_layers,
    run_simulation,
)


def test_wind_from_east_pushes_west():
    # FROM 90 (east): u negative, v 0
    u, v = wind_components(5.0, 90.0)
    u = float(np.asarray(u).ravel()[0])
    v = float(np.asarray(v).ravel()[0])
    # west neighbour offset source->target = (-1,0): dcol=-1
    wt = (u * (-1) + v * 0) / 1.0
    assert wt > 0
    # east neighbour offset (+1,0) should be negative
    wt2 = (u * 1 + v * 0) / 1.0
    assert wt2 < 0


def test_wind_from_south_pushes_north():
    u, v = wind_components(5.0, 180.0)
    u = float(np.asarray(u).ravel()[0])
    v = float(np.asarray(v).ravel()[0])
    # north neighbour offset (0,+1): drow=+1
    wt = (u * 0 + v * 1) / 1.0
    assert wt > 0


def test_rock_never_ignites():
    layers = load_core_layers()
    burnable = layers["burnable"]
    res = run_simulation(n_runs=5, max_step=5, wind_speed=np.array([5.0]*6), wind_dir=np.array([90.0]*6),
                        layers=layers, K=4, seed=1, record_steps=[5])
    aff = res["affected"][5]
    # rock cells should have ~0 affected probability
    rock_mask = burnable == 0
    assert np.all(aff[rock_mask] == 0.0)


def test_ignition_at_step0():
    layers = load_core_layers()
    res = run_simulation(n_runs=3, max_step=2, wind_speed=np.array([5.0]*3), wind_dir=np.array([90.0]*3),
                        layers=layers, K=4, seed=2, record_steps=[0])
    bur = res["burning"][0]
    assert bur[31, 31] == 1.0  # C2015


def test_seeds_deterministic():
    layers = load_core_layers()
    ws = np.array([5.0]*6)
    wd = np.array([90.0]*6)
    r1 = run_simulation(n_runs=4, max_step=3, wind_speed=ws, wind_dir=wd, layers=layers, K=4, seed=7, record_steps=[3])
    r2 = run_simulation(n_runs=4, max_step=3, wind_speed=ws, wind_dir=wd, layers=layers, K=4, seed=7, record_steps=[3])
    assert np.allclose(r1["affected"][3], r2["affected"][3])


def test_affected_monotone():
    layers = load_core_layers()
    ws = np.array([5.0]*10)
    wd = np.array([90.0]*10)
    res = run_simulation(n_runs=4, max_step=9, wind_speed=ws, wind_dir=wd, layers=layers, K=4, seed=3, record_steps=list(range(10)))
    prev = None
    for s in range(10):
        cur = res["affected"][s].sum()
        if prev is not None:
            assert cur >= prev - 1e-9
        prev = cur


def test_orientation_north_best():
    import json
    data = json.load(open("docs/orientation_check.json"))
    best = max(data.items(), key=lambda kv: kv[1]["mean_auc"])[0]
    assert "+row north" in best
