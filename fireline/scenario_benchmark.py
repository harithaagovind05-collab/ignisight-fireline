"""30-seed NoOp / NearestBurning comparison on the platform scenario files.

Uses weather.source='scenario_npz' (calm_baseline, wind_shift, windy_dry) and
the matching risk_map / vulnerability_map / spread_prior layers. Writes
outputs/scenario_alignment.json and prints a table.

Usage: python scenario_benchmark.py [--n 30]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from sim.config import apply_scenario, load_config
from sim.engine import simulate
from sim.state import make_state
from sim.strategy import NearestBurningStrategy, NoOpStrategy

ROOT = Path(__file__).resolve().parent
SCENARIOS = ("calm_baseline", "wind_shift", "windy_dry")
STRATEGIES = (("none", NoOpStrategy), ("nearest", NearestBurningStrategy))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    args = ap.parse_args()
    cfg = load_config(ROOT / "config.yaml")
    cfg["weather"]["source"] = "scenario_npz"
    out = {}
    print(f"{'scenario':<14} {'strategy':<9} {'mean_burnable':>13} "
          f"{'std':>7} {'% not contained':>16}")
    for name in SCENARIOS:
        run_cfg = apply_scenario(cfg, name)
        out[name] = {}
        for label, cls in STRATEGIES:
            fracs = []
            not_contained = 0
            for seed in range(args.n):
                state = make_state(run_cfg, seed=seed)
                res = simulate(state, cls(), seed=seed, cfg=run_cfg)
                veg = np.asarray(state["vegetation"])
                n_burnable = int((veg != 0).sum())
                fracs.append(int(res["burned_area_cells"]) / float(n_burnable))
                if res["containment_step"] is None:
                    not_contained += 1
            arr = np.asarray(fracs, dtype=np.float64)
            rec = {
                "mean_burnable_fraction": float(arr.mean()),
                "std_burnable_fraction": float(arr.std(ddof=0)),
                "not_contained_pct": 100.0 * not_contained / float(args.n),
                "n_seeds": int(args.n),
            }
            out[name][label] = rec
            print(f"{name:<14} {label:<9} {rec['mean_burnable_fraction']:>13.3f} "
                  f"{rec['std_burnable_fraction']:>7.3f} "
                  f"{rec['not_contained_pct']:>15.1f}%")
    path = ROOT / "outputs" / "scenario_alignment.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
