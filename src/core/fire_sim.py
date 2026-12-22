"""Vectorised stochastic cellular-automaton fire spread simulator.

The simulator works in the CORE dataset orientation: row 0 is the south
edge, ``+row`` points north and ``+col`` points east. Nothing is flipped
inside this module.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit

CORE_DIR = Path("data/processed/core")
MODEL_PATH = Path("models/spread_model.joblib")

# 8 neighbour offsets expressed as (dcol, drow) from SOURCE to TARGET.
DIRS: List[Tuple[int, int]] = [
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1),
]


def _load_model():
    model = joblib.load(MODEL_PATH)
    scaler = model.named_steps["scaler"]
    lr = model.named_steps["model"]
    return scaler, lr


_SCALER, _LR = _load_model()
_MEAN = np.asarray(_SCALER.mean_, dtype=float)
_SCALE = np.asarray(_SCALER.scale_, dtype=float)
_COEF = np.asarray(_LR.coef_, dtype=float).ravel()
_INTERCEPT = float(np.asarray(_LR.intercept_).ravel()[0])


def wind_components(speed: Union[float, np.ndarray],
                    direction_deg: Union[float, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Return (u, v) with u east and v north. Direction is FROM (deg clockwise from north)."""
    rad = np.deg2rad(direction_deg)
    speed = np.asarray(speed, dtype=float)
    u = -speed * np.sin(rad)
    v = -speed * np.cos(rad)
    return u, v


def load_core_layers() -> Dict[str, np.ndarray]:
    elev = np.load(CORE_DIR / "elevation.npy")
    burnable = np.load(CORE_DIR / "burnable.npy")
    fuel_density = np.load(CORE_DIR / "fuel_density.npy")
    moisture = np.load(CORE_DIR / "fuel_moisture.npy")
    return {
        "elevation": np.asarray(elev, dtype=float),
        "burnable": np.asarray(burnable).astype(int),
        "fuel_density": np.asarray(fuel_density, dtype=float),
        "moisture": np.asarray(moisture, dtype=float),
    }


def _circular_mean_deg(values: np.ndarray) -> float:
    rad = np.deg2rad(values)
    return float(np.rad2deg(np.arctan2(np.nanmean(np.sin(rad)), np.nanmean(np.cos(rad)))) % 360.0)


def build_wind_from_table(table: pd.DataFrame, n_steps: int) -> Tuple[np.ndarray, np.ndarray]:
    """Build (speed, direction) arrays from a per-step table."""
    df = table.copy()
    # normalise column names
    if "wind_speed_ms" in df.columns and "wind_speed" not in df.columns:
        df["wind_speed"] = df["wind_speed_ms"]
    if "wind_from_deg" in df.columns and "wind_dir" not in df.columns:
        df["wind_dir"] = df["wind_from_deg"]
    if "step" not in df.columns:
        df["step"] = np.arange(len(df))
    speed = np.full(n_steps, np.nan, dtype=float)
    direction = np.full(n_steps, np.nan, dtype=float)
    for _, row in df.iterrows():
        s = int(row["step"])
        if 0 <= s < n_steps:
            speed[s] = float(row["wind_speed"])
            direction[s] = float(row["wind_dir"])
    # interpolate gaps
    idx = np.arange(n_steps)
    mask = ~np.isnan(speed)
    if mask.any():
        speed = np.interp(idx, idx[mask], speed[mask])
    # circular interp for direction
    if (~np.isnan(direction)).any():
        m = ~np.isnan(direction)
        si = np.interp(idx, idx[m], np.sin(np.deg2rad(direction[m])))
        ci = np.interp(idx, idx[m], np.cos(np.deg2rad(direction[m])))
        direction = np.rad2deg(np.arctan2(si, ci)) % 360.0
    return speed, direction


def build_wind_from_weather(weather_df: pd.DataFrame, n_steps: int) -> Tuple[np.ndarray, np.ndarray]:
    """Build (speed, direction) arrays from core weather.csv (hourly, domain mean)."""
    df = weather_df.copy()
    # clean minimal
    if "wind_speed" in df.columns and "speed_unit" in df.columns:
        km = df["speed_unit"].astype(str).str.strip().str.lower().eq("km/h")
        df.loc[km, "wind_speed"] = df.loc[km, "wind_speed"].astype(float) / 3.6
    # domain mean per hour
    if "hour" not in df.columns:
        df["hour"] = 0
    grouped = df.groupby("hour", dropna=True)
    hours = np.arange(24)
    speed_h = np.full(24, np.nan)
    dir_h = np.full(24, np.nan)
    for h, g in grouped:
        h = int(h)
        if 0 <= h < 24:
            speed_h[h] = pd.to_numeric(g["wind_speed"], errors="coerce").mean()
            vals = pd.to_numeric(g["wind_from_deg"] if "wind_from_deg" in g.columns else g.get("wind_dir", pd.Series(dtype=float)), errors="coerce").dropna().to_numpy()
            if len(vals):
                dir_h[h] = _circular_mean_deg(vals)
    # step // 6 = hour (10-min steps -> 6 per hour)
    speed = np.array([speed_h[min(23, s // 6)] for s in range(n_steps)], dtype=float)
    direction = np.array([dir_h[min(23, s // 6)] for s in range(n_steps)], dtype=float)
    # fill gaps
    idx = np.arange(n_steps)
    mask = ~np.isnan(speed)
    if mask.any():
        speed = np.interp(idx, idx[mask], speed[mask])
    m = ~np.isnan(direction)
    if m.any():
        si = np.interp(idx, idx[m], np.sin(np.deg2rad(direction[m])))
        ci = np.interp(idx, idx[m], np.cos(np.deg2rad(direction[m])))
        direction = np.rad2deg(np.arctan2(si, ci)) % 360.0
    return speed, direction


def _cell_index_to_rc(idx: int) -> Tuple[int, int]:
    return idx // 64, idx % 64


def _normalise_ignition(ignition: Any) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    if ignition is None:
        ignition = [2015]
    for item in ignition:
        if isinstance(item, (tuple, list)):
            out.append((int(item[0]), int(item[1])))
        elif isinstance(item, str):
            idx = int(item.strip().upper().lstrip("C"))
            out.append(_cell_index_to_rc(idx))
        else:
            # int cell index
            try:
                idx = int(item)
                if idx >= 64:  # treat as cell index
                    out.append(_cell_index_to_rc(idx))
                else:
                    out.append((0, idx))
            except (TypeError, ValueError):
                out.append(_cell_index_to_rc(int(str(item).lstrip("C"))))
    return out


def precompute_logits(wind_speed: np.ndarray,
                      wind_dir: np.ndarray,
                      layers: Dict[str, np.ndarray],
                      wind_scale: float = 1.0,
                      flip_col: bool = False,
                      flip_row: bool = False) -> List[List[np.ndarray]]:
    """Return list over steps of 8 (H,W) logit arrays."""
    elev = layers["elevation"]
    fuel_density = layers["fuel_density"]
    moisture = layers["moisture"]
    H, W = elev.shape
    out: List[List[np.ndarray]] = []
    for t in range(len(wind_speed)):
        u, v = wind_components(float(wind_speed[t]), float(wind_dir[t]))
        u = float(np.asarray(u).ravel()[0])
        v = float(np.asarray(v).ravel()[0])
        step_logits: List[np.ndarray] = []
        for dcol, drow in DIRS:
            sc = -1 if flip_col else 1
            sr = -1 if flip_row else 1
            dcol_o = sc * dcol
            drow_o = sr * drow
            dist_norm = float(np.hypot(dcol, drow))
            dist_m = 100.0 * dist_norm
            # source aligned to target (unchanged by orientation)
            src = np.roll(elev, (drow, dcol), axis=(0, 1))
            slope_sign = -1.0 if (flip_col or flip_row) else 1.0
            slope = slope_sign * np.degrees(np.arctan2(elev - src, dist_m))
            wind_toward = (u * dcol_o + v * drow_o) / dist_norm
            wind_arr = np.full((H, W), wind_toward * wind_scale, dtype=float)
            dist_arr = np.full((H, W), dist_m, dtype=float)
            # predict_spread_prob is vectorised; use it as required
            from src.core.spread_model import predict_spread_prob
            p = predict_spread_prob(
                fuel_density.ravel(),
                moisture.ravel(),
                slope.ravel(),
                wind_arr.ravel(),
                dist_arr.ravel(),
            ).reshape(H, W)
            p = np.clip(p, 1e-9, 1.0 - 1e-9)
            logit = np.log(p / (1.0 - p))
            step_logits.append(np.asarray(logit, dtype=float))
        out.append(step_logits)
    return out


def run_simulation(n_runs: int,
                   max_step: int,
                   wind_speed: np.ndarray,
                   wind_dir: np.ndarray,
                   layers: Dict[str, np.ndarray],
                   K: int = 6,
                   logit_offset: float = 0.0,
                   wind_scale: float = 1.0,
                   ignition: Any = None,
                   seed: int = 0,
                   record_steps: Optional[Sequence[int]] = None,
                   logits: Optional[List[List[np.ndarray]]] = None,
                   flip_col: bool = False,
                   flip_row: bool = False) -> Dict[str, Any]:
    """Run N Monte Carlo seeds. Return per-cell probabilities and per-run affected history."""
    rng = np.random.default_rng(seed)
    elev = layers["elevation"]
    burnable = layers["burnable"]
    H, W = elev.shape
    burnable_mask = burnable.astype(bool)

    if record_steps is None:
        record_steps = list(range(max_step + 1))
    record_set = sorted(set(int(x) for x in record_steps))

    ws = np.asarray(wind_speed, dtype=float)
    wd = np.asarray(wind_dir, dtype=float)
    if len(ws) < max_step + 1:
        pad = max_step + 1 - len(ws)
        ws = np.concatenate([ws, np.repeat(ws[-1], pad)])
        wd = np.concatenate([wd, np.repeat(wd[-1], pad)])

    if logits is None:
        logits = precompute_logits(ws[:max_step + 1], wd[:max_step + 1], layers, wind_scale, flip_col=flip_col, flip_row=flip_row)

    state = np.zeros((n_runs, H, W), dtype=np.int8)
    age = np.zeros((n_runs, H, W), dtype=np.int8)
    for r, c in _normalise_ignition(ignition):
        state[:, r, c] = 1
        age[:, r, c] = 1
    state[:, ~burnable_mask] = 0
    age[:, ~burnable_mask] = 0

    affected_history: List[np.ndarray] = []

    burning_acc = {s: np.zeros((H, W), dtype=np.float64) for s in record_set}
    affected_acc = {s: np.zeros((H, W), dtype=np.float64) for s in record_set}
    burning_count_runs = {s: np.zeros(n_runs, dtype=np.float64) for s in record_set}
    affected_count_runs = {s: np.zeros(n_runs, dtype=np.float64) for s in record_set}

    if 0 in record_set:
        burning_acc[0] += (state == 1).mean(axis=0)
        affected_acc[0] += ((state == 1) | (state == 2)).mean(axis=0)
        burning_count_runs[0] = (state == 1).reshape(n_runs, -1).sum(axis=1)
        affected_count_runs[0] = ((state == 1) | (state == 2)).reshape(n_runs, -1).sum(axis=1)
    affected_history.append(((state == 1) | (state == 2)).copy())

    for t in range(0, max_step):
        prod = np.ones((n_runs, H, W), dtype=np.float64)
        for di, (dcol, drow) in enumerate(DIRS):
            logit_dir = logits[t][di]
            p_cal = expit(logit_dir + logit_offset)
            nbr_state = np.roll(state, (drow, dcol), axis=(1, 2))
            burning_nbr = nbr_state == 1
            factor = np.where(burning_nbr, 1.0 - p_cal[None, :, :], 1.0)
            prod = prod * factor
        p_cell = 1.0 - prod
        unburned = state == 0
        ignite_prob = np.where(unburned & burnable_mask[None, :, :], p_cell, 0.0)
        draw = rng.random((n_runs, H, W)) < ignite_prob

        new_state = state.copy()
        existing = state == 1
        inc = age.astype(np.int16) + 1
        burnout = existing & (inc >= K)
        remain = existing & (inc < K)
        new_state[existing & burnout] = 2
        new_state[existing & remain] = 1
        new_state[draw & (state == 0)] = 1
        new_state[state == 2] = 2
        new_state[:, ~burnable_mask] = 0

        new_age = np.zeros((n_runs, H, W), dtype=np.int8)
        new_age[remain] = inc[remain].astype(np.int8)
        new_age[draw & (state == 0)] = 1

        state = new_state.astype(np.int8)
        age = new_age

        step_idx = t + 1
        if step_idx <= max_step:
            aff_mask = ((state == 1) | (state == 2)).copy()
            affected_history.append(aff_mask)
            if step_idx in record_set:
                burning_acc[step_idx] += (state == 1).mean(axis=0)
                affected_acc[step_idx] += aff_mask.mean(axis=0)
                burning_count_runs[step_idx] = (state == 1).reshape(n_runs, -1).sum(axis=1)
                affected_count_runs[step_idx] = aff_mask.reshape(n_runs, -1).sum(axis=1)

    burning_prob = {s: burning_acc[s] for s in record_set}
    affected_prob = {s: affected_acc[s] for s in record_set}

    new3_prob = {}
    new6_prob = {}
    max_hist = len(affected_history) - 1
    for s in record_set:
        if s + 3 <= max_hist:
            new3 = affected_history[s + 3] & (~affected_history[s])
            new3_prob[s] = new3.mean(axis=0)
        if s + 6 <= max_hist:
            new6 = affected_history[s + 6] & (~affected_history[s])
            new6_prob[s] = new6.mean(axis=0)

    return {
        "burning": burning_prob,
        "affected": affected_prob,
        "new_affected_3": new3_prob,
        "new_affected_6": new6_prob,
        "affected_history": affected_history,
        "burning_count_runs": burning_count_runs,
        "affected_count_runs": affected_count_runs,
        "K": K,
    }


def ignition_cell_index() -> int:
    return 2015
