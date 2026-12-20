"""Visual sanity check: save PNGs of final fire_state for 3 scenarios.

Scenarios: no wind, wind from the west, uphill toward the north.
matplotlib is optional. If it is missing, this script prints a message and
exits without error.

Usage: python plot_check.py
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np

from sim.config import load_config
from sim.engine import simulate
from sim.state import make_controlled_state
from sim.strategy import NoOpStrategy

OUT_DIR = Path(__file__).resolve().parent / "plots"


def _cfg_for(base_cfg, wind_speed, wind_dir):
    cfg = copy.deepcopy(base_cfg)
    n = int(cfg["grid_size"])
    cfg["ignition"] = [[n // 2, n // 2]]
    cfg["max_steps"] = 80
    cfg["weather"]["wind_speed_base"] = float(wind_speed)
    cfg["weather"]["wind_dir_base_deg"] = float(wind_dir)
    cfg["weather"]["wind_shifts"] = []
    cfg["spread"]["risk_weight_alpha"] = 0.0
    return cfg


def main() -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skipping plot_check.")
        return

    base_cfg = load_config(Path(__file__).resolve().parent / "config.yaml")
    n = int(base_cfg["grid_size"])
    rows = np.arange(n, dtype=np.float32)[:, None]
    uphill = np.broadcast_to((n - 1 - rows) * 60.0, (n, n))

    scenarios = {
        "no_wind": (_cfg_for(base_cfg, 0.0, 270.0), None),
        "west_wind": (_cfg_for(base_cfg, 8.0, 270.0), None),
        "uphill": (_cfg_for(base_cfg, 0.0, 270.0), uphill),
    }

    OUT_DIR.mkdir(exist_ok=True)
    for name, (cfg, elevation) in scenarios.items():
        state = make_controlled_state(cfg, elevation=elevation, fuel=1, moisture=0.35)
        result = simulate(state, NoOpStrategy(), seed=2000, cfg=cfg)
        final = result["fire_history"][-1]
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.imshow(final, cmap="inferno", vmin=0, vmax=3)
        ax.set_title(
            f"{name}: burned_fraction={result['burned_fraction']:.3f}, "
            f"containment={result['containment_step']}"
        )
        path = OUT_DIR / f"{name}.png"
        fig.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
