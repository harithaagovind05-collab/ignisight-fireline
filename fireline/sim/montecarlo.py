"""Monte Carlo burn probability map (offline, seeded)."""

from __future__ import annotations

import numpy as np

from .engine import simulate
from .state import BURNING, BURNT
from .strategy import NoOpStrategy


def burn_probability(state: dict, cfg: dict, n_runs: int,
                     horizon_steps: int, seed: int) -> np.ndarray:
    """Probability (fraction of runs) that each cell burns.

    Runs ``n_runs`` NoOpStrategy simulations from ``state`` over
    ``horizon_steps`` steps. Start step is taken from
    ``state["weather"]["t"]`` (0 for a fresh state), so a mid-fire state can
    be resumed. Seeds are ``seed + i`` for run ``i``.

    Args:
        state: Starting state dict (not modified).
        cfg: Config dict.
        n_runs: Number of Monte Carlo runs.
        horizon_steps: Steps per run.
        seed: Base RNG seed.

    Returns:
        float64 array (N, N) in 0..1: fraction of runs where the cell was
        burning or burnt at any recorded step.
    """
    n = int(cfg["grid_size"])
    counts = np.zeros((n, n), dtype=np.float64)
    if n_runs <= 0:
        return counts
    start_t = int((state.get("weather") or {}).get("t", 0))
    for i in range(n_runs):
        res = simulate(
            state,
            NoOpStrategy(),
            seed=seed + i,
            cfg=cfg,
            start_t=start_t,
            max_steps=horizon_steps,
        )
        hist = res["fire_history"]
        if hist.shape[0] == 0:
            continue
        burned = np.any((hist == BURNING) | (hist == BURNT), axis=0)
        counts += burned
    return counts / float(n_runs)
