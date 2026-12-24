"""Run platform/check_contract.py check_run on the wind override files.

Copies the run files to a temporary folder in the results layout (never
touches platform/results/) and checks shapes, unit speeds, cooldowns and that
no burnt cell reverts. Uses the override wind schedule as the dashboard wind
for the temp folder, so the checker also confirms every run recorded that
same wind.
"""
from __future__ import annotations

import importlib.util
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO_ROOT / "fireline" / "outputs" / "wind_override"
PLATFORM_DIR = REPO_ROOT / "platform"

spec = importlib.util.spec_from_file_location(
    "check_contract", PLATFORM_DIR / "check_contract.py"
)
cc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cc)

cfg = yaml.safe_load((PLATFORM_DIR / "config.yaml").read_text(encoding="utf-8"))
cfg = dict(cfg)
cfg["data_profile"] = "real"
n_steps = int(cfg["time"]["n_steps"])
size = int(cfg["grid"]["size"])
n_units = int(cfg["units"]["n_units"])

files = sorted(RUNS_DIR.glob("*.npz"))
if not files:
    print("no run files found")
    sys.exit(2)

tmp = Path(tempfile.mkdtemp(prefix="wind_override_check_"))
try:
    results = tmp / "results"
    proc = tmp / "data" / "processed"
    results.mkdir(parents=True)
    proc.mkdir(parents=True)
    for f in files:
        shutil.copy2(f, results / f.name)
    # Dashboard wind for the temp root = the override wind recorded in runs.
    with np.load(files[0], allow_pickle=True) as z:
        wind = z["wind_schedule"]
    np.save(proc / "wind_schedule.npy", wind)
    units_json = PLATFORM_DIR / "data_real" / "units.json"
    if units_json.is_file():
        (tmp / "data_real").mkdir(parents=True, exist_ok=True)
        shutil.copy2(units_json, tmp / "data_real" / "units.json")

    fails = 0
    for f in files:
        stem = f.stem
        strategy, seed = stem.rsplit("_", 1)
        fn = cc.check_run(
            results, strategy, int(seed), n_steps, size, n_units, cfg,
            base_rel="results", proc=proc, proc_rel="data/processed",
        )
        try:
            detail = fn()
            print(f"PASS {stem}: {detail}")
        except Exception as exc:  # noqa: BLE001
            fails += 1
            print(f"FAIL {stem}: {exc}")

    # Wind sanity: shift at 72, speed unchanged, +90 deg on the TOWARD bearing.
    base_wind = np.load(PLATFORM_DIR / "data" / "processed" / "wind_schedule.npy")
    same_speed = bool(np.allclose(wind[:, 0], base_wind[:, 0], atol=1e-4))
    before_same = bool(np.allclose(wind[:72], base_wind[:72], atol=1e-4))
    after_diff = float(
        np.mean(
            np.abs(((wind[72:, 1] - base_wind[72:, 1] + 180.0) % 360.0) - 180.0)
        )
    )
    print(f"wind: speed same as final export={same_speed}; "
          f"rows 0..71 same={before_same}; "
          f"mean direction change rows 72..143={after_diff:.2f} deg")
    print(f"TOTAL: {len(files) - fails} passed, {fails} failed")
    # Record the check result in runs_meta.json.
    import datetime as dt
    import json
    import subprocess

    meta_path = RUNS_DIR / "runs_meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        try:
            head = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
            ).strip()
        except Exception:
            head = "unknown"
        meta["check_contract"] = {
            "passed": len(files) - fails,
            "failed": fails,
            "date": dt.datetime.now(dt.timezone.utc).date().isoformat(),
            "commit": head,
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    sys.exit(1 if fails else 0)
finally:
    shutil.rmtree(tmp, ignore_errors=True)
