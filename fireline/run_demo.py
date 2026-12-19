"""Run one demo simulation and print burned_fraction and containment_step."""

from __future__ import annotations

from pathlib import Path

from sim.config import load_config
from sim.engine import simulate
from sim.state import make_state
from sim.strategy import NoOpStrategy


def main() -> None:
    root = Path(__file__).resolve().parent
    cfg = load_config(root / "config.yaml")
    state = make_state(cfg, seed=42)
    result = simulate(state, NoOpStrategy(), seed=cfg["rng_default_seed"], cfg=cfg)
    print(f"burned_area_cells : {result['burned_area_cells']}")
    print(f"burned_fraction   : {result['burned_fraction']:.4f}")
    print(f"containment_step  : {result['containment_step']}")
    print(f"peak burning cells: {max(result['burning_cells_per_step'])}")


if __name__ == "__main__":
    main()
