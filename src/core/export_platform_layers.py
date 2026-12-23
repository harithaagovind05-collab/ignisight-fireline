"""Export every file in platform/data/processed from raw and core data.

Inputs:
    data/raw/core_reference/weather.csv
    data/raw/core_reference/historical_transitions.csv
    data/processed/core/*.npy (dataset orientation: row 0 = south)
    models/spread_model.joblib, models/fire_sim_params.json

Outputs under platform/data/processed/ (engine orientation: row 0 = north):
    elevation.npy, slope.npy, vegetation.npy, moisture.npy
    risk_map.npy, risk_map_c2015.npy, arrival_time_c2015.npy
    model_metrics.json

Run from the repository root:
    python -m src.core.export_platform_layers
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CORE_DIR = ROOT / "data" / "processed" / "core"
OUT_DIR = ROOT / "platform" / "data" / "processed"

# platform layer name -> core layer name. Core files use row 0 = south.
BASE_LAYERS = {
    "elevation": "elevation",
    "slope": "slope",
    "vegetation": "fuel_density",
    "moisture": "fuel_moisture",
}


def export_base_layers() -> None:
    """Flip the four core base layers to engine orientation and save them."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for target, source in BASE_LAYERS.items():
        src_path = CORE_DIR / f"{source}.npy"
        if not src_path.exists():
            raise FileNotFoundError(f"missing core layer: {src_path}")
        arr = np.load(src_path, allow_pickle=False)
        if arr.shape != (64, 64):
            raise ValueError(f"{src_path} shape {arr.shape} != (64, 64)")
        if not np.isfinite(arr).all():
            raise ValueError(f"{src_path} contains NaN or inf")
        engine = np.flipud(np.asarray(arr, dtype=np.float32)).astype(np.float32, copy=False)
        out_path = OUT_DIR / f"{target}.npy"
        np.save(out_path, engine)
        print(
            f"wrote {out_path.relative_to(ROOT)}: shape={engine.shape} "
            f"range=[{float(engine.min()):.4g}, {float(engine.max()):.4g}]"
        )


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-only",
        action="store_true",
        help="rebuild only the four base layers and skip the risk maps and metrics",
    )
    args = parser.parse_args(argv)
    t0 = time.time()
    print("exporting base layers from data/processed/core (flipped to engine orientation) ...")
    export_base_layers()
    if not args.base_only:
        from src.core.build_risk_map import build as build_risk_map
        from src.core.export_model_metrics import OUT_PATH as METRICS_PATH
        from src.core.export_model_metrics import build_record

        print("\nbuilding risk maps from data/raw/core_reference/weather.csv ...")
        build_risk_map()
        print("\nexporting corrected model_metrics.json ...")
        record = build_record()
        for req_key in ("pr_auc", "brier", "base_rate"):
            val = record.get(req_key)
            if val is None or not np.isfinite(float(val)):
                raise ValueError(f"missing or non-finite {req_key} from spread_cv_results.json")
        METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
        METRICS_PATH.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {METRICS_PATH.relative_to(ROOT)}")
    print(f"\nexport complete in {time.time() - t0:.1f}s -> {OUT_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
