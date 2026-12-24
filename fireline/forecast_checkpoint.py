"""Checkpoint forecast output for CORE scenarios.

Interface
---------
``forecast(scenario_id, cutoff_step, start_state=None, n_runs=200, seed=0)``

Who provides the start state:
  * CAL01: if ``start_state`` is None, the function loads the CAL01 truth
    state at ``cutoff_step`` from ``data/core/calibration_truth.csv``.
  * BLIND01 / BLIND02 (or any other scenario): the caller must pass
    ``start_state``. The function does not estimate the state; the caller
    (the data pipeline / analyst who has observations, thermal packets or a
    previous forecast) supplies the estimated burning / burnt cells at the
    cutoff.

``start_state`` format (CORE orientation, row 0 = south, like the truth CSV):
  * dict with ``burning_now`` and ``affected_now`` 64x64 arrays (0/1), or
  * dict with ``fire_state`` 64x64 array (0=unburnt, 1=burning, 2=burnt),
    optionally ``burn_timer`` 64x64 array.

Weather rule: only weather packets with ``available_step <= cutoff_step``
are visible. No packet that arrives after the cutoff is used, including for
the future forecast steps (the last visible wind is persisted).

Output probabilities are returned as 64x64 arrays in CORE orientation:
  p_burning_now  probability the cell is burning at the cutoff
  p_affected_now probability the cell is burning or burnt at the cutoff
  p_new_3        probability the cell becomes newly affected within 3 steps
  p_new_6        probability the cell becomes newly affected within 6 steps
They are also written to CSV with columns:
  cell_id,p_burning_now,p_affected_now,p_new_3,p_new_6
The real required output format is still unknown; these names match
``calibration_truth.csv``.
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent  # fireline/
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim import coredata  # noqa: E402
from sim.config import load_config  # noqa: E402
from sim.engine import fitted_burn_steps_at, simulate  # noqa: E402
from sim.state import (  # noqa: E402
    BURNING,
    BURNT,
    UNBURNT,
    copy_state,
    make_units,
)
from sim.strategy import NoOpStrategy  # noqa: E402
from sim.weather import weather_at  # noqa: E402

DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "forecasts"
MAX_HORIZON = 6


def _build_forecast_cfg(scenario_id: str, cutoff_step: int,
                        core_dir=None) -> dict:
    cfg = load_config(ROOT / "config.yaml")
    cfg["repo_data"]["enabled"] = False
    cfg["layers"] = {}
    cfg["ignition"] = []
    cfg["max_steps"] = MAX_HORIZON
    cfg["spread"]["model"] = "fitted"
    w = cfg["weather"]
    w["source"] = "core_packets"
    w["scenario_id"] = str(scenario_id)
    w["core_dir"] = str(coredata.resolve_core_dir(core_dir).resolve())
    w["wind_shifts_enabled"] = False
    w["moisture_daily_amplitude"] = 0.0
    w["gust_std"] = 0.0
    w["available_step_cutoff"] = int(cutoff_step)
    cfg["units"] = []
    return cfg


def _base_state(cfg: dict, cutoff_step: int, core_dir=None) -> dict:
    layers, _ = coredata.load_terrain(core_dir)
    flip = coredata.to_engine_orientation
    n = int(cfg["grid_size"])
    ws, wd, ms = weather_at(int(cutoff_step), cfg)
    return {
        "elevation": flip(layers["elevation"]).astype(np.float32),
        "slope": flip(layers["slope_deg"]).astype(np.float32),
        "aspect": np.zeros((n, n), dtype=np.float32),
        "vegetation": flip(layers["fuel_class"]).astype(np.int32),
        "fuel_density": flip(layers["fuel_density"]).astype(np.float32),
        "moisture": flip(layers["moisture"]).astype(np.float32),
        "risk_map": np.zeros((n, n), dtype=np.float32),
        "vulnerability_map": np.zeros((n, n), dtype=np.float32),
        "spread_prior": np.zeros((n, n), dtype=np.float32),
        "fire_state": np.zeros((n, n), dtype=np.int8),
        "burn_timer": np.zeros((n, n), dtype=np.int32),
        "units": make_units(cfg),
        "weather": {
            "t": int(cutoff_step),
            "wind_speed": float(ws),
            "wind_dir_deg": float(wd),
            "moisture_scale": float(ms),
        },
    }


def _extract_start_masks(start_state, scenario_id: str, cutoff_step: int,
                         core_dir=None) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, str]:
    shape = (coredata.GRID_SIZE, coredata.GRID_SIZE)
    if start_state is None:
        if str(scenario_id).upper() != "CAL01":
            raise ValueError(
                f"start_state is required for scenario {scenario_id!r}: the "
                "caller must pass the estimated burning/affected cells at the "
                "cutoff (CORE orientation). Only CAL01 has truth states."
            )
        truth = coredata.load_truth(core_dir=core_dir, scenario="CAL01",
                                    cutoff=int(cutoff_step))
        burning = np.asarray(truth["burning_now"], dtype=bool)
        affected = np.asarray(truth["affected_now"], dtype=bool)
        return burning, affected, None, "CAL01 truth state"
    if not isinstance(start_state, dict):
        raise TypeError("start_state must be a dict or None")
    if "burning_now" in start_state and "affected_now" in start_state:
        burning = np.asarray(start_state["burning_now"]).astype(bool)
        affected = np.asarray(start_state["affected_now"]).astype(bool) | burning
        timer = start_state.get("burn_timer")
        if timer is not None:
            timer = np.asarray(timer, dtype=np.int32)
    elif "fire_state" in start_state:
        fs = np.asarray(start_state["fire_state"], dtype=np.int8)
        burning = fs == BURNING
        affected = burning | (fs == BURNT)
        timer = start_state.get("burn_timer")
        if timer is not None:
            timer = np.asarray(timer, dtype=np.int32)
    else:
        raise ValueError(
            "start_state needs 'burning_now' + 'affected_now' or 'fire_state'"
        )
    for name, arr in (("burning", burning), ("affected", affected)):
        if arr.shape != shape:
            raise ValueError(f"start_state[{name}] has shape {arr.shape}, expected {shape}")
    if timer is not None and timer.shape != shape:
        raise ValueError(f"start_state['burn_timer'] has shape {timer.shape}, expected {shape}")
    return burning, affected, timer, "caller-provided state"


def _write_csv(path: Path, probs: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["cell_id", "p_burning_now", "p_affected_now", "p_new_3", "p_new_6"])
        for idx in range(coredata.GRID_SIZE * coredata.GRID_SIZE):
            r, c = divmod(idx, coredata.GRID_SIZE)
            writer.writerow([
                f"C{idx:04d}",
                f"{probs['p_burning_now'][r, c]:.6f}",
                f"{probs['p_affected_now'][r, c]:.6f}",
                f"{probs['p_new_3'][r, c]:.6f}",
                f"{probs['p_new_6'][r, c]:.6f}",
            ])


def forecast(scenario_id: str, cutoff_step: int, start_state=None,
             n_runs: int = 200, seed: int = 0, core_dir=None,
             output_dir=None) -> dict:
    """Run a checkpoint forecast from a given fire state.

    The start state is in CORE orientation (see the module docstring). For
    CAL01 pass ``start_state=None`` to use the truth state at ``cutoff_step``.
    For BLIND scenarios the caller must pass the estimated state.

    Returns a dict with:
      p_burning_now, p_affected_now, p_new_3, p_new_6: (64, 64) float64 arrays
      csv_path: path of the written CSV
      runtime_seconds, n_runs, seed, scenario_id, cutoff_step, ...
    """
    t0 = time.perf_counter()
    cutoff_step = int(cutoff_step)
    n_runs = int(n_runs)
    if n_runs <= 0:
        raise ValueError("n_runs must be positive")
    if cutoff_step < 0:
        raise ValueError("cutoff_step must be >= 0")

    cfg = _build_forecast_cfg(scenario_id, cutoff_step, core_dir=core_dir)
    burning_core, affected_core, timer_core, source = _extract_start_masks(
        start_state, scenario_id, cutoff_step, core_dir=core_dir
    )

    # Flip the caller's CORE-orientation state into engine orientation once.
    flip = coredata.to_engine_orientation
    state = _base_state(cfg, cutoff_step, core_dir=core_dir)
    burning_eng = flip(burning_core).astype(bool)
    affected_eng = flip(affected_core).astype(bool) | burning_eng
    fire = np.zeros((64, 64), dtype=np.int8)
    fire[burning_eng] = BURNING
    fire[affected_eng & ~burning_eng] = BURNT
    timer = np.zeros((64, 64), dtype=np.int32)
    if timer_core is not None:
        timer[burning_eng] = np.maximum(1, flip(timer_core).astype(np.int32)[burning_eng])
    else:
        duration = fitted_burn_steps_at(cfg, cutoff_step)
        if duration is None:
            duration = int((cfg.get("spread", {}).get("fitted") or {}).get("burn_steps", 4))
        timer[burning_eng] = int(duration)
    state["fire_state"] = fire
    state["burn_timer"] = timer

    new3_counts = np.zeros((64, 64), dtype=np.float64)
    new6_counts = np.zeros((64, 64), dtype=np.float64)
    start_affected = affected_eng

    def _affected_at(hist: np.ndarray, horizon: int) -> np.ndarray:
        if hist.shape[0] == 0:
            return start_affected.copy()
        idx = min(horizon - 1, hist.shape[0] - 1)
        snap = hist[idx]
        return (snap == BURNING) | (snap == BURNT)

    for i in range(n_runs):
        res = simulate(
            state, NoOpStrategy(), seed=int(seed) + i, cfg=cfg,
            start_t=cutoff_step, max_steps=MAX_HORIZON,
        )
        hist = res["fire_history"]
        new3_counts += _affected_at(hist, 3) & ~start_affected
        new6_counts += _affected_at(hist, 6) & ~start_affected

    p_burning_eng = burning_eng.astype(np.float64)
    p_affected_eng = start_affected.astype(np.float64)
    p_new3_eng = new3_counts / float(n_runs)
    p_new6_eng = new6_counts / float(n_runs)

    # Return CORE orientation (row 0 = south), matching cell_id Cnnnn.
    probs = {
        "p_burning_now": np.flipud(p_burning_eng).copy(),
        "p_affected_now": np.flipud(p_affected_eng).copy(),
        "p_new_3": np.flipud(p_new3_eng).copy(),
        "p_new_6": np.flipud(p_new6_eng).copy(),
    }
    out_dir = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_DIR
    csv_path = out_dir / f"forecast_{scenario_id}_cutoff_{cutoff_step:02d}.csv"
    _write_csv(csv_path, probs)
    runtime = time.perf_counter() - t0
    return {
        "scenario_id": str(scenario_id),
        "cutoff_step": cutoff_step,
        "n_runs": n_runs,
        "seed": int(seed),
        "start_state_source": source,
        "weather_max_available_step": cutoff_step,
        "csv_path": str(csv_path),
        "runtime_seconds": float(runtime),
        **probs,
    }
