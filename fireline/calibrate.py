"""Print burned_fraction and containment stats over 30 seeds for re-tuning.

Usage: python calibrate.py [config.yaml]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from sim.config import load_config
from sim.engine import simulate
from sim.state import make_state
from sim.strategy import NearestBurningStrategy, NoOpStrategy

SEEDS = 30


def main() -> None:
    root = Path(__file__).resolve().parent
    cfg_path = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "config.yaml"
    cfg = load_config(cfg_path)

    fractions = []
    containment = []
    nb_burned = []
    for s in range(SEEDS):
        state = make_state(cfg, seed=s)
        result = simulate(state, NoOpStrategy(), seed=s, cfg=cfg)
        fractions.append(result["burned_fraction"])
        containment.append(
            int(result["containment_step"])
            if result["containment_step"] is not None
            else int(cfg["max_steps"])
        )
        nb = simulate(state, NearestBurningStrategy(), seed=s, cfg=cfg)
        nb_burned.append(nb["burned_area_cells"])

    f = np.asarray(fractions)
    early = sum(1 for c in containment if c <= 20)
    print(f"seeds                      : {SEEDS}")
    print(f"NoOp burned_fraction mean  : {f.mean():.4f}")
    print(f"NoOp burned_fraction min   : {f.min():.4f}")
    print(f"NoOp burned_fraction max   : {f.max():.4f}")
    print(f"NoOp containment_step mean : {np.mean(containment):.1f}")
    print(f"NoOp contained within 20   : {early}/{SEEDS}")
    print(f"NearestBurning mean cells  : {np.mean(nb_burned):.1f}")


if __name__ == "__main__":
    main()
