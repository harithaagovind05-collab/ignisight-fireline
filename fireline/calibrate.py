"""Print burned_fraction and containment stats over 30 seeds for re-tuning.

Reports burned_fraction as a fraction of the whole grid AND as a fraction of
burnable cells (vegetation != 0).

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

    fractions_grid = []
    fractions_burnable = []
    containment = []
    nb_burned = []
    nb_burnable = []
    for s in range(SEEDS):
        state = make_state(cfg, seed=s)
        veg = np.asarray(state["vegetation"])
        n_grid = int(veg.size)
        n_burnable = int((veg != 0).sum())
        result = simulate(state, NoOpStrategy(), seed=s, cfg=cfg)
        burned = int(result["burned_area_cells"])
        fractions_grid.append(burned / float(n_grid) if n_grid else 0.0)
        fractions_burnable.append(
            burned / float(n_burnable) if n_burnable else 0.0
        )
        containment.append(
            int(result["containment_step"])
            if result["containment_step"] is not None
            else int(cfg["max_steps"])
        )
        nb = simulate(state, NearestBurningStrategy(), seed=s, cfg=cfg)
        nb_cells = int(nb["burned_area_cells"])
        nb_burned.append(nb_cells)
        nb_burnable.append(nb_cells / float(n_burnable) if n_burnable else 0.0)

    fg = np.asarray(fractions_grid)
    fb = np.asarray(fractions_burnable)
    nb_fb = np.asarray(nb_burnable)
    early = sum(1 for c in containment if c <= 20)
    print(f"seeds                      : {SEEDS}")
    print("NoOp burned_fraction (burnable cells):")
    print(f"  mean                     : {fb.mean():.4f}")
    print(f"  min                      : {fb.min():.4f}")
    print(f"  max                      : {fb.max():.4f}")
    print("NoOp burned_fraction (whole grid):")
    print(f"  mean                     : {fg.mean():.4f}")
    print(f"  min                      : {fg.min():.4f}")
    print(f"  max                      : {fg.max():.4f}")
    print(f"NoOp containment_step mean : {np.mean(containment):.1f}")
    print(f"NoOp contained within 20   : {early}/{SEEDS}")
    print(f"NearestBurning mean cells  : {np.mean(nb_burned):.1f}")
    print(f"NearestBurning frac burn.  : {nb_fb.mean():.4f}")


if __name__ == "__main__":
    main()
