"""Tests for the tuned wind setting (wind_speed_ref=4) on the windy window."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim.config import apply_scenario, load_config  # noqa: E402
from sim.engine import simulate  # noqa: E402
from sim.state import BURNING, BURNT, make_state  # noqa: E402
from sim.strategy import NoOpStrategy  # noqa: E402


@pytest.fixture(scope="module")
def base_cfg():
    from sim import coredata

    if not coredata.resolve_core_reference_file("resources.csv").exists():
        pytest.skip(coredata.MISSING_CORE_DATA_MSG)
    return load_config(ROOT / "config.yaml")


def _windy_cfg(base_cfg):
    cfg = apply_scenario(base_cfg, "windy_shift")
    # This test pins the legacy public-window wind and legacy spread formula.
    cfg["repo_data"]["source"] = "legacy_public"
    cfg["spread"]["model"] = "legacy"
    # This fixture pins the old 144-step scenario length and dispatch at step 0.
    cfg["max_steps"] = 144
    cfg.setdefault("units_options", {})["dispatch_after_step"] = 0
    return cfg


def test_wind_setting_and_determinism(base_cfg):
    cfg = _windy_cfg(base_cfg)
    assert float(cfg["spread"]["wind_speed_ref"]) == 4.0
    state = make_state(cfg, seed=0)
    r1 = simulate(state, NoOpStrategy(), seed=0, cfg=cfg)
    r2 = simulate(state, NoOpStrategy(), seed=0, cfg=cfg)
    assert np.array_equal(r1["fire_history"], r2["fire_history"])
    assert r1["burned_area_cells"] == r2["burned_area_cells"]
    assert r1["weather_history"] == r2["weather_history"]
    assert r1["burned_area_cells"] > 0


def test_windy_window_downwind_elongation_over_1_2(base_cfg):
    """Downwind reach from ignition divided by upwind reach, 20 seeds.

    The across-the-axis bounding-box ratio saturates near 1.1 because the
    windy window swings 63-167 degrees and the burn scar hits the grid edge;
    the downwind/upwind reach ratio shows the downwind push (about 1.35).
    """
    cfg = _windy_cfg(base_cfg)
    seeds = 20
    ratios, fracs = [], []
    for seed in range(seeds):
        state = make_state(cfg, seed=seed)
        n_burnable = int((state["vegetation"] != 0).sum())
        res = simulate(state, NoOpStrategy(), seed=seed, cfg=cfg)
        fracs.append(res["burned_area_cells"] / float(n_burnable))
        final = res["fire_history"][-1]
        burned = (final == BURNT) | (final == BURNING)
        rows, cols = np.nonzero(burned)
        assert rows.size > 0, f"seed {seed}: fire did not burn"
        ww = res["weather_history"]
        wd = np.radians(np.array([x["wind_dir_deg"] for x in ww]) + 180.0)
        ar, ac = float(np.mean(-np.cos(wd))), float(np.mean(np.sin(wd)))
        norm = math.hypot(ar, ac)
        ar, ac = ar / norm, ac / norm
        ir, ic = cfg["ignition"][0]
        reach = (rows - ir) * ar + (cols - ic) * ac
        ratios.append(float(reach.max() / max(1e-9, -reach.min())))
    mean_ratio = float(np.mean(ratios))
    mean_frac = float(np.mean(fracs))
    assert mean_ratio > 1.2, f"windy downwind elongation {mean_ratio:.3f} <= 1.2"
    assert 0.20 <= mean_frac <= 0.45, f"windy burnable fraction {mean_frac:.3f} out of range"
