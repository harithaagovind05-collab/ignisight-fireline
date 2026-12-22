"""Build the platform risk maps from the calibrated fire simulator.

Reads the simulator parameters from ``models/fire_sim_params.json`` (never
hard-coded), builds the wind from ``data/raw/core_reference/weather.csv`` with
``hour = step // 6``, and runs the Monte Carlo simulation.

Outputs (engine orientation, row 0 = north, float32, rock = 0):
    platform/data/processed/risk_map.npy
    platform/data/processed/risk_map_c2015.npy
    platform/data/processed/arrival_time_c2015.npy

Run with:
    python -m src.core.build_risk_map
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
import warnings

warnings.filterwarnings("ignore")
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.fire_sim import (  # noqa: E402
    build_wind_from_weather,
    load_core_layers,
    precompute_logits,
    run_simulation,
)

PARAMS_PATH = ROOT / "models" / "fire_sim_params.json"
WEATHER_PATH = ROOT / "data" / "raw" / "core_reference" / "weather.csv"
CORE_DIR = ROOT / "data" / "processed" / "core"
OUT_DIR = ROOT / "platform" / "data" / "processed"

MAX_STEP = 144
HORIZONS = (18, 36, 72)
N_IGNITIONS = 200
N_SEEDS_RANDOM = 20
N_SEEDS_C2015 = 100
IGNITION_SEED = 42
C2015_SEED = 2015
RECORD_STEPS = [6, 18, 36, 72, 144]

_LAYERS = None
_WIND = None
_LOGITS = None
_PARAMS = None


def _to_engine(arr: np.ndarray) -> np.ndarray:
    return np.flipud(np.asarray(arr))


def _init_worker(logits_path: str) -> None:
    global _LAYERS, _WIND, _LOGITS, _PARAMS
    _PARAMS = json.loads(PARAMS_PATH.read_text(encoding="utf-8"))
    _LAYERS = load_core_layers()
    wdf = pd.read_csv(WEATHER_PATH)
    _WIND = build_wind_from_weather(wdf, MAX_STEP + 1)
    arr = np.load(logits_path, mmap_mode="r")
    _LOGITS = [[arr[t, d] for d in range(arr.shape[1])] for t in range(arr.shape[0])]


def _process_chunk(cells: list[tuple[int, int, int]]):
    acc = {h: np.zeros((64, 64), dtype=np.float64) for h in HORIZONS + (MAX_STEP,)}
    fractions = []
    died = 0
    total_runs = 0
    for idx, r, c in cells:
        res = run_simulation(
            n_runs=N_SEEDS_RANDOM,
            max_step=MAX_STEP,
            wind_speed=_WIND[0],
            wind_dir=_WIND[1],
            layers=_LAYERS,
            K=int(_PARAMS["K"]),
            logit_offset=float(_PARAMS["logit_offset"]),
            wind_scale=float(_PARAMS["wind_scale"]),
            ignition=[(int(r), int(c))],
            seed=IGNITION_SEED + int(idx),
            record_steps=RECORD_STEPS,
            logits=_LOGITS,
        )
        for h in HORIZONS + (MAX_STEP,):
            acc[h] += np.asarray(res["affected"][h], dtype=np.float64) * N_SEEDS_RANDOM
        counts = np.asarray(res["affected_count_runs"][MAX_STEP], dtype=np.float64)
        fractions.extend((counts / (64.0 * 64.0)).tolist())
        died += int(np.sum(np.asarray(res["burning_count_runs"][6]) == 0))
        total_runs += N_SEEDS_RANDOM
    return acc, fractions, died, total_runs


def _sample_ignitions() -> list[tuple[int, int, int]]:
    burnable = np.load(CORE_DIR / "burnable.npy").astype(bool)
    flat = np.flatnonzero(burnable.ravel())
    rng = np.random.default_rng(IGNITION_SEED)
    chosen = rng.choice(flat, size=N_IGNITIONS, replace=False)
    return [(int(idx), int(idx // 64), int(idx % 64)) for idx in chosen]


def _stats(m: np.ndarray) -> dict:
    return {
        "mean": float(np.mean(m)),
        "std": float(np.std(m)),
        "p10": float(np.percentile(m, 10)),
        "p90": float(np.percentile(m, 90)),
    }


def build():
    t0 = time.time()
    params = json.loads(PARAMS_PATH.read_text(encoding="utf-8"))
    print(f"params from {PARAMS_PATH.relative_to(ROOT)}: {params}")
    layers = load_core_layers()
    wdf = pd.read_csv(WEATHER_PATH)
    wind_speed, wind_dir = build_wind_from_weather(wdf, MAX_STEP + 1)
    burnable = np.asarray(layers["burnable"]).astype(bool)
    rock_engine = ~_to_engine(burnable).astype(bool)

    print("precomputing logits ...")
    logits = precompute_logits(
        wind_speed, wind_dir, layers, wind_scale=float(params["wind_scale"])
    )
    logit_arr = np.asarray(logits)
    tmp = tempfile.NamedTemporaryFile(suffix=".npy", delete=False)
    tmp_path = tmp.name
    tmp.close()
    np.save(tmp_path, logit_arr)
    print(f"logits shape {logit_arr.shape}, saved temp cache ({time.time() - t0:.1f}s)")

    cells = _sample_ignitions()
    workers = min(os.cpu_count() or 1, 10, len(cells))
    chunk_size = int(np.ceil(len(cells) / workers))
    chunks = [cells[i:i + chunk_size] for i in range(0, len(cells), chunk_size)]
    print(f"running {len(cells)} ignitions x {N_SEEDS_RANDOM} runs with {workers} workers ...")

    total_acc = {h: np.zeros((64, 64), dtype=np.float64) for h in HORIZONS + (MAX_STEP,)}
    all_fractions = []
    total_died = 0
    total_runs = 0
    try:
        with ProcessPoolExecutor(
            max_workers=workers, initializer=_init_worker, initargs=(tmp_path,)
        ) as ex:
            futs = [ex.submit(_process_chunk, chunk) for chunk in chunks]
            done = 0
            for fut in as_completed(futs):
                acc, fractions, died, runs = fut.result()
                for h in acc:
                    total_acc[h] += acc[h]
                all_fractions.extend(fractions)
                total_died += died
                total_runs += runs
                done += 1
                print(f"  chunk {done}/{len(chunks)} done ({time.time() - t0:.1f}s)")
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass

    # Correct normalisation: (runs in which the cell burned) / (total runs).
    maps = {h: total_acc[h] / float(total_runs) for h in HORIZONS + (MAX_STEP,)}
    for h in maps:
        maps[h][rock_engine] = 0.0

    print("\nRandom ignition final burned fraction per run (step 144, /4096 cells):")
    frac = np.asarray(all_fractions, dtype=float)
    p = np.percentile(frac, [0, 10, 50, 90, 100])
    print(
        f"  min={p[0]:.4f} p10={p[1]:.4f} p50={p[2]:.4f} p90={p[3]:.4f} max={p[4]:.4f} "
        f"mean={frac.mean():.4f}"
    )
    print(f"  died out within 6 steps: {total_died}/{total_runs} = {total_died / total_runs:.4f}")
    print(f"  normalisation: {total_runs} runs = {len(cells)} ignitions x {N_SEEDS_RANDOM} runs")

    print("\nHorizon maps (all 64x64 cells, rock = 0):")
    for h in HORIZONS:
        s = _stats(maps[h])
        print(f"  H={h:3d}: mean={s['mean']:.4f} std={s['std']:.4f} p10={s['p10']:.4f} p90={s['p90']:.4f}")
    s144 = _stats(maps[MAX_STEP])
    print(f"  H=144: mean={s144['mean']:.4f} std={s144['std']:.4f} p10={s144['p10']:.4f} p90={s144['p90']:.4f}")

    eligible = [h for h in HORIZONS if 0.10 <= _stats(maps[h])["mean"] <= 0.60]
    if not eligible:
        raise RuntimeError("No horizon has mean in [0.10, 0.60]")
    chosen_h = max(eligible, key=lambda h: _stats(maps[h])["std"])
    print(f"\nchosen horizon H={chosen_h} (largest std with mean in [0.10, 0.60])")
    out_risk = maps[chosen_h].astype(np.float32)

    # C2015 runs: centre ignition with the same wind, K, params and steps.
    print(f"\nrunning C2015 with {N_SEEDS_C2015} seeds ...")
    res_c = run_simulation(
        n_runs=N_SEEDS_C2015,
        max_step=MAX_STEP,
        wind_speed=wind_speed,
        wind_dir=wind_dir,
        layers=layers,
        K=int(params["K"]),
        logit_offset=float(params["logit_offset"]),
        wind_scale=float(params["wind_scale"]),
        ignition=[2015],
        seed=C2015_SEED,
        record_steps=RECORD_STEPS,
        logits=logits,
    )
    c_frac = np.asarray(res_c["affected_count_runs"][MAX_STEP], dtype=np.float64) / (64.0 * 64.0)
    pc = np.percentile(c_frac, [0, 10, 50, 90, 100])
    c_died = int(np.sum(np.asarray(res_c["burning_count_runs"][6]) == 0))
    print("C2015 final burned fraction per run (step 144, /4096 cells):")
    print(
        f"  min={pc[0]:.4f} p10={pc[1]:.4f} p50={pc[2]:.4f} p90={pc[3]:.4f} max={pc[4]:.4f} "
        f"mean={c_frac.mean():.4f}"
    )
    print(f"  died out within 6 steps: {c_died}/{N_SEEDS_C2015} = {c_died / N_SEEDS_C2015:.4f}")

    c_map = np.asarray(res_c["affected"][MAX_STEP], dtype=np.float64).copy()
    c_map[~_to_engine(burnable).astype(bool)] = 0.0
    print(
        f"C2015 24h map: mean={c_map.mean():.4f} std={c_map.std():.4f} "
        f"min={c_map.min():.4f} max={c_map.max():.4f}"
    )

    # Arrival time: mean steps until each cell burns from centre ignition.
    hist = np.stack([np.asarray(a, dtype=bool) for a in res_c["affected_history"]], axis=0)
    ever = hist.any(axis=0)
    first = np.argmax(hist, axis=0).astype(np.float64)
    first[~ever] = np.nan
    with np.errstate(invalid="ignore"):
        arrival = np.nanmean(first, axis=0)
    never = ~ever.any(axis=0)
    arrival[never] = 144.0
    arrival_engine = _to_engine(arrival).astype(np.float32)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUT_DIR / "risk_map.npy", np.clip(out_risk, 0.0, 1.0).astype(np.float32))
    np.save(OUT_DIR / "risk_map_c2015.npy", np.clip(_to_engine(c_map), 0.0, 1.0).astype(np.float32))
    np.save(OUT_DIR / "arrival_time_c2015.npy", arrival_engine)
    print(f"\nsaved risk_map.npy (H={chosen_h}), risk_map_c2015.npy, arrival_time_c2015.npy to {OUT_DIR}")
    print(
        f"final risk_map: mean={out_risk.mean():.4f} std={out_risk.std():.4f} "
        f"min={out_risk.min():.4f} max={out_risk.max():.4f} horizon={chosen_h}"
    )
    print(f"total time {time.time() - t0:.1f}s")
    return {"chosen_h": chosen_h, "risk_map": _stats(out_risk)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    build()


if __name__ == "__main__":
    main()
