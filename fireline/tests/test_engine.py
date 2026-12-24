"""Tests for the THE FIRELINE simulation engine."""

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
from sim.state import (  # noqa: E402
    BURNING,
    BURNT,
    SUPPRESSED,
    UNBURNT,
    copy_state,
    make_state,
)
from sim.strategy import BaseStrategy, NoOpStrategy  # noqa: E402


@pytest.fixture()
def cfg():
    from sim import coredata

    if not coredata.resolve_core_reference_file("resources.csv").exists():
        pytest.skip(coredata.MISSING_CORE_DATA_MSG)
    return load_config(ROOT / "config.yaml")


@pytest.fixture()
def state(cfg):
    return make_state(cfg, seed=7)


class RingFirebreakStrategy(BaseStrategy):
    """Cut a firebreak ring around the ignition cells on step 0."""

    def act(self, state, t):
        if t != 0:
            return {"suppress": [], "firebreaks": [], "units": []}
        cells = [
            (r, c)
            for r in range(20, 41)
            for c in range(20, 41)
            if r in (20, 40) or c in (20, 40)
        ]
        return {"suppress": [], "firebreaks": cells, "units": []}


def _short_cfg(cfg, steps=25):
    c = copy.deepcopy(cfg)
    c["max_steps"] = steps
    # These engine tests pin orders at step 0 (before dispatch_after_step=12).
    c.setdefault("units_options", {})["dispatch_after_step"] = 0
    return c


def test_determinism(cfg, state):
    short = _short_cfg(cfg)
    r1 = simulate(state, NoOpStrategy(), seed=123, cfg=short)
    r2 = simulate(state, NoOpStrategy(), seed=123, cfg=short)
    assert np.array_equal(r1["fire_history"], r2["fire_history"])
    assert r1["burning_cells_per_step"] == r2["burning_cells_per_step"]
    assert r1["burned_area_cells"] == r2["burned_area_cells"]

    # Also deterministic with a strategy that acts.
    r3 = simulate(state, RingFirebreakStrategy(), seed=5, cfg=short)
    r4 = simulate(state, RingFirebreakStrategy(), seed=5, cfg=short)
    assert np.array_equal(r3["fire_history"], r4["fire_history"])


def test_input_state_not_mutated(cfg, state):
    before = {k: np.array(v, copy=True) for k, v in state.items()}
    simulate(state, NoOpStrategy(), seed=1, cfg=_short_cfg(cfg))
    simulate(state, RingFirebreakStrategy(), seed=1, cfg=_short_cfg(cfg))
    assert set(state.keys()) == set(before.keys())
    for key, arr in before.items():
        assert np.array_equal(state[key], arr), f"state[{key!r}] was mutated"


def test_spread_only_unburnt_and_no_reignition(cfg, state):
    short = _short_cfg(cfg, steps=30)
    st = copy_state(state)
    # Pre-mark some burnt and suppressed cells near (but not on) the ignition (32, 32).
    st["fire_state"][24:27, 24:27] = BURNT
    st["fire_state"][25:28, 30:33] = SUPPRESSED

    result = simulate(st, RingFirebreakStrategy(), seed=3, cfg=short)
    history = result["fire_history"]
    veg = st["vegetation"]

    # The fire must actually burn cells for this test to be meaningful.
    assert max(result["burning_cells_per_step"]) > 0

    # No bare cell (fuel class 0) is ever burning.
    assert not np.any((history == BURNING) & (veg == 0)[None, :, :])

    # Burnt/suppressed cells never become burning again, and burnt never returns to unburnt.
    burning_ever = np.zeros_like(st["fire_state"], dtype=bool)
    for snap in history:
        assert not np.any((snap == BURNING) & burning_ever), "a burnt/firebreak cell reignited"
        assert not np.any((snap == UNBURNT) & burning_ever), "a burnt cell became unburnt again"
        burning_ever |= (snap == BURNT) | (snap == SUPPRESSED)

    # Initial firebreak ring cells stay suppressed in snapshots where the strategy was applied
    assert np.all(history[0, 20, 20:41] == SUPPRESSED)


def test_history_shape_and_dtype(cfg, state):
    short = _short_cfg(cfg, steps=12)
    result = simulate(state, NoOpStrategy(), seed=0, cfg=short)
    hist = result["fire_history"]
    assert hist.shape == (12, 64, 64)
    assert hist.dtype == np.int8
    assert len(result["burning_cells_per_step"]) == 12
    assert len(result["actions_log"]) == 12
    assert 0.0 <= result["burned_fraction"] <= 1.0
    assert result["containment_step"] is None or isinstance(result["containment_step"], int)


@pytest.mark.slow
def test_higher_risk_increases_burned_area(cfg, state):
    short = _short_cfg(cfg, steps=40)
    assert short["spread"]["risk_weight_alpha"] > 0

    base_state = copy_state(state)
    base_state["risk_map"] = np.zeros_like(base_state["risk_map"])
    high_state = copy_state(state)

    base_total = 0
    high_total = 0
    for s in range(30):
        r0 = simulate(base_state, NoOpStrategy(), seed=1000 + s, cfg=short)
        r1 = simulate(high_state, NoOpStrategy(), seed=1000 + s, cfg=short)
        base_total += r0["burned_area_cells"]
        high_total += r1["burned_area_cells"]

    assert high_total > 0, "fire never burned anything in the risk test"
    assert high_total >= base_total, f"risk total {high_total} < baseline total {base_total}"
