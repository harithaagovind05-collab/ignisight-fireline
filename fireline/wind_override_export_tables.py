"""Export small CSV tables from the wind-shift override runs.

Reads the local npz files in ``fireline/outputs/wind_override/`` and writes
(tracked via .gitignore whitelist):

    burned_over_time.csv  strategy, seed, step 0..144, burned cells (state 2),
                          burning cells (state 1), replanned 0/1 at that step
    wind_schedule.csv     step, speed_kmh, direction_toward_deg,
                          shift_step, shift_deg

``priority`` is a duplicate of ``risk``; it is dropped from the CSVs and
listed as an alias in runs_meta.json.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

OUT_DIR = Path(__file__).resolve().parent / "outputs" / "wind_override"
STRATEGIES = ("none", "nearest", "risk", "priority_replanning")
SEEDS = [7, 13, 21, 42, 99] + list(range(100, 125))
SHIFT_STEP = 72
SHIFT_DEG = 90.0


def main() -> None:
    rows = []
    for strategy in STRATEGIES:
        for seed in SEEDS:
            path = OUT_DIR / f"{strategy}_{seed}.npz"
            with np.load(path, allow_pickle=True) as z:
                fs = z["fire_state"]
                events = [tuple(ev) for ev in z["replan_events"]]
            replanned = {int(ev[0]) for ev in events}
            for t in range(fs.shape[0]):
                rows.append({
                    "strategy": strategy,
                    "seed": seed,
                    "step": t,
                    "burned_cells": int((fs[t] == 2).sum()),
                    "burning_cells": int((fs[t] == 1).sum()),
                    "replanned": int(t in replanned),
                })
    with open(OUT_DIR / "burned_over_time.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["strategy", "seed", "step", "burned_cells",
                        "burning_cells", "replanned"],
        )
        w.writeheader()
        w.writerows(rows)

    with np.load(OUT_DIR / "risk_7.npz", allow_pickle=True) as z:
        wind = z["wind_schedule"]
    with open(OUT_DIR / "wind_schedule.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["step", "speed_kmh", "direction_toward_deg",
                    "shift_step", "shift_deg"])
        for step in range(wind.shape[0]):
            w.writerow([step, f"{float(wind[step, 0]):.6f}",
                        f"{float(wind[step, 1]):.6f}", SHIFT_STEP, SHIFT_DEG])

    meta_path = OUT_DIR / "runs_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["strategies"] = list(STRATEGIES)
    meta["aliases"] = {"priority": "risk"}
    meta["summary"] = [r for r in meta["summary"] if r["strategy"] in STRATEGIES]
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"burned_over_time rows={len(rows)}; wind rows={wind.shape[0]}")


if __name__ == "__main__":
    main()
