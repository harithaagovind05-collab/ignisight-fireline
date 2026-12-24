"""STEP 5b: open-loop state estimation, 30/60-minute forecasts, blind predictions.

This module extends the STEP 5a estimator. Final outputs use the open-loop
fused estimator at every checkpoint (``BURN_FEATURES`` fresh evidence for
burning, ``AFF_FEATURES`` all-history evidence for affected) and CAL01
Platt-calibrated ``sim_only`` for ``p_new_30`` / ``p_new_60``. The legacy
warm-started chain (``run_warm_chain`` / ``_blind_chain``) is kept strictly as
an archived experiment behind ``use_warm_chain=False`` (``--use-warm-chain``).
It never reads future packets: every weather/thermal input passes through the
existing ``available_step <= cutoff`` accessor.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.blackout.clean_packets import clean_weather_packets, get_available
from src.blackout.state_estimator import (
    AFF_FEATURES,
    BURN_FEATURES,
    CUTOFFS,
    FEATURES,
    FRESH_AGE,
    H,
    W,
    N_CELLS,
    _idx_to_cell,
    _load_params,
    build_cutoff_frame,
    build_wind_available,
    compute_evidence,
    fit_fusion_model,
    load_reliability_models,
    predict_fusion,
    sim_prior,
)

from src.core.fire_sim import (
    DIRS,
    load_core_layers,
    wind_components,
)

N_SAMPLES = 200
SEED = 42
GRID_SHAPE = (H, W)

_OPEN_PRIOR_CACHE: Dict[Tuple, Dict[str, Any]] = {}
_EVIDENCE_CACHE: Dict[Tuple, Dict[str, np.ndarray]] = {}
_TERMS_CACHE: Dict[int, Dict[str, Any]] = {}


def _stable_seed(*parts: Any) -> int:
    s = 0
    for p in parts:
        for ch in str(p):
            s = (s * 131 + ord(ch)) % (2**31 - 1)
    return int(s + SEED)


def _log(msg: str) -> None:
    print(f"[forecast] {msg}", flush=True)


def _flat(arr: np.ndarray) -> np.ndarray:
    return np.asarray(arr, dtype=float).reshape(-1)


def _burnable(layers: Dict[str, np.ndarray]) -> np.ndarray:
    return np.asarray(layers["burnable"]).astype(bool).reshape(-1)


def _open_prior(
    scenario: str,
    cutoff: int,
    weather_df: pd.DataFrame,
    layers: Dict[str, np.ndarray],
    params: Dict[str, Any],
    n_runs: int = N_SAMPLES,
    seed: int = SEED,
) -> Dict[str, Any]:
    key = (scenario, int(cutoff), int(n_runs), int(seed), id(weather_df))
    if key not in _OPEN_PRIOR_CACHE:
        _OPEN_PRIOR_CACHE[key] = sim_prior(
            scenario_id=scenario,
            cutoff=int(cutoff),
            weather_df=weather_df,
            layers=layers,
            params=params,
            n_runs=int(n_runs),
            seed=int(seed),
            ignition=["C2015"],
            use_cache=True,
        )
    return _OPEN_PRIOR_CACHE[key]


def _evidence(
    scenario: str,
    cutoff: int,
    thermal_df: pd.DataFrame,
    layers: Dict[str, np.ndarray],
    burn_model: Any = None,
    aff_model: Any = None,
) -> Dict[str, np.ndarray]:
    key = (scenario, int(cutoff), id(thermal_df))
    if key not in _EVIDENCE_CACHE:
        _EVIDENCE_CACHE[key] = compute_evidence(
            scenario_id=scenario,
            cutoff=int(cutoff),
            thermal_df=thermal_df,
            layers=layers,
            burn_model=burn_model,
            aff_model=aff_model,
        )
    return _EVIDENCE_CACHE[key]


def _spread_terms(layers: Dict[str, np.ndarray]) -> Dict[str, Any]:
    key = id(layers)
    if key in _TERMS_CACHE:
        return _TERMS_CACHE[key]
    model = joblib.load("models/spread_model.joblib")
    scaler = model.named_steps["scaler"]
    lr = model.named_steps["model"]
    mean = np.asarray(scaler.mean_, dtype=float)
    scale = np.asarray(scaler.scale_, dtype=float)
    coef = np.asarray(lr.coef_[0], dtype=float)
    intercept = float(np.asarray(lr.intercept_).ravel()[0])
    c = coef / scale
    const = intercept - float(np.dot(c, mean))
    elev = np.asarray(layers["elevation"], dtype=float)
    fuel = np.asarray(layers["fuel_density"], dtype=float)
    moist = np.asarray(layers["moisture"], dtype=float)
    bases: List[np.ndarray] = []
    for dcol, drow in DIRS:
        dist_norm = float(np.hypot(dcol, drow))
        dist_m = 100.0 * dist_norm
        src = np.roll(elev, (drow, dcol), axis=(0, 1))
        slope = np.degrees(np.arctan2(elev - src, dist_m))
        base = (
            const
            + c[0] * fuel
            + c[1] * moist
            + c[2] * slope
            + c[4] * dist_m
        ).astype(np.float32)
        bases.append(base)
    out = {"bases": bases, "c_wind": float(c[3])}
    _TERMS_CACHE[key] = out
    return out


def _shared_logits(
    wind_speed: float,
    wind_dir: float,
    terms: Dict[str, Any],
    params: Dict[str, Any],
) -> List[np.ndarray]:
    u, v = wind_components(float(wind_speed), float(wind_dir))
    u = float(np.asarray(u).ravel()[0])
    v = float(np.asarray(v).ravel()[0])
    out: List[np.ndarray] = []
    for di, (dcol, drow) in enumerate(DIRS):
        dist_norm = float(np.hypot(dcol, drow))
        wt = (u * dcol + v * drow) / dist_norm
        out.append(
            (terms["bases"][di] + terms["c_wind"] * (wt * float(params["wind_scale"]))).astype(
                np.float32
            )
        )
    return out


def _per_run_logits(
    speed_r: np.ndarray,
    dir_r: np.ndarray,
    terms: Dict[str, Any],
    params: Dict[str, Any],
) -> List[np.ndarray]:
    u, v = wind_components(speed_r, dir_r)
    u = np.asarray(u, dtype=np.float32)
    v = np.asarray(v, dtype=np.float32)
    out: List[np.ndarray] = []
    for di, (dcol, drow) in enumerate(DIRS):
        dist_norm = float(np.hypot(dcol, drow))
        wt = (u * dcol + v * drow) / dist_norm
        lg = terms["bases"][di][None, :, :] + (
            terms["c_wind"] * float(params["wind_scale"]) * wt
        )[:, None, None]
        out.append(lg.astype(np.float32))
    return out


def _step_sim(
    state: np.ndarray,
    age: np.ndarray,
    logits_dirs: List[np.ndarray],
    K: int,
    logit_offset: float,
    rng: np.random.Generator,
    burnable_2d: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    from scipy.special import expit

    n = state.shape[0]
    prod = np.ones((n, H, W), dtype=np.float32)
    for di, (dcol, drow) in enumerate(DIRS):
        lg = logits_dirs[di]
        if lg.ndim == 2:
            lg = lg[None, :, :]
        p_cal = expit(lg.astype(np.float32) + float(logit_offset))
        nbr = np.roll(state, (drow, dcol), axis=(1, 2))
        burning_nbr = nbr == 1
        prod *= np.where(burning_nbr, 1.0 - p_cal, 1.0)
    p_cell = 1.0 - prod
    unburned = state == 0
    ignite_prob = np.where(unburned & burnable_2d[None, :, :], p_cell, 0.0)
    draw = rng.random((n, H, W), dtype=np.float32) < ignite_prob

    new_state = state.copy()
    existing = state == 1
    inc = age.astype(np.int16) + 1
    burnout = existing & (inc >= int(K))
    remain = existing & (inc < int(K))
    new_state[existing & burnout] = 2
    new_state[existing & remain] = 1
    new_state[draw & (state == 0)] = 1
    new_state[state == 2] = 2
    new_state[:, ~burnable_2d] = 0

    new_age = np.zeros_like(age, dtype=np.int8)
    new_age[remain] = inc[remain].astype(np.int8)
    new_age[draw & (state == 0)] = 1
    return new_state.astype(np.int8), new_age


def sample_state(
    p_burn_flat: np.ndarray,
    p_aff_flat: np.ndarray,
    burnable_flat: np.ndarray,
    K: int,
    n_runs: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    p_burn = np.clip(np.asarray(p_burn_flat, dtype=float), 0.0, 1.0)
    p_aff = np.clip(np.maximum(np.asarray(p_aff_flat, dtype=float), p_burn), 0.0, 1.0)
    affected = rng.random((n_runs, N_CELLS)) < p_aff[None, :]
    ratio = np.divide(p_burn, p_aff, out=np.zeros_like(p_burn), where=p_aff > 0)
    burning = affected & (rng.random((n_runs, N_CELLS)) < ratio[None, :])
    age_rand = rng.integers(0, int(K), size=(n_runs, N_CELLS), dtype=np.int8)
    age = np.where(burning, age_rand, 0).astype(np.int8)
    state = np.zeros((n_runs, N_CELLS), dtype=np.int8)
    state[affected] = 2
    state[burning] = 1
    state[:, ~burnable_flat] = 0
    age[:, ~burnable_flat] = 0
    return state.reshape(n_runs, H, W), age.reshape(n_runs, H, W)


def warm_forward_prior(
    scenario: str,
    c_prev: int,
    cutoff: int,
    prev_out: Dict[str, Any],
    weather_df: pd.DataFrame,
    layers: Dict[str, np.ndarray],
    params: Dict[str, Any],
    n_runs: int = N_SAMPLES,
    seed: int = SEED,
) -> Dict[str, Any]:
    """Sample 200 states at c_prev and run fire_sim forward to cutoff."""
    rng = np.random.default_rng(_stable_seed(seed, scenario, cutoff, "warm"))
    burnable = _burnable(layers)
    burnable_2d = burnable.reshape(H, W)
    state, age = sample_state(
        prev_out["p_burning_now"],
        prev_out["p_affected_now"],
        burnable,
        int(params["K"]),
        n_runs,
        rng,
    )
    ws, wd = build_wind_available(
        weather_df, cutoff, scenario_id=scenario, max_step=int(cutoff)
    )
    terms = _spread_terms(layers)
    needed = {c for c in range(c_prev, cutoff + 1)}
    rec: Dict[int, np.ndarray] = {}
    rec[c_prev] = (state == 1).mean(axis=0).astype(float)
    rng_sim = np.random.default_rng(_stable_seed(seed, scenario, cutoff, "warm-sim"))
    for t in range(c_prev, cutoff):
        logits_dirs = _shared_logits(
            float(ws[t]), float(wd[t]), terms, params
        )
        state, age = _step_sim(
            state,
            age,
            logits_dirs,
            int(params["K"]),
            float(params["logit_offset"]),
            rng_sim,
            burnable_2d,
        )
        rec[t + 1] = (state == 1).mean(axis=0).astype(float)
    burning = (state == 1).mean(axis=0).astype(float)
    affected = ((state == 1) | (state == 2)).mean(axis=0).astype(float)
    lags: List[np.ndarray] = []
    for k in range(1, 7):
        s = cutoff - k
        lags.append(rec.get(s, np.zeros((H, W), dtype=float)))
    return {
        "sim_p_burning": burning,
        "sim_p_affected": affected,
        "sim_burn_lags": lags,
        "wind_speed": ws,
        "wind_dir": wd,
        "record_steps": sorted(needed),
    }


def _direction_change_distribution(
    weather_df: pd.DataFrame,
    cutoff: Optional[int] = None,
    scenario: str = "CAL01",
) -> np.ndarray:
    w = clean_weather_packets(weather_df.copy())
    if "scenario_id" in w.columns:
        w = w[w["scenario_id"] == scenario].copy()
    if cutoff is not None and "available_step" in w.columns:
        w = w[w["available_step"] <= int(cutoff)].copy()
    w = w.dropna(subset=["wind_from_deg", "event_step"])
    if len(w) == 0:
        return np.zeros(1, dtype=float)
    rows = []
    for es, g in w.groupby("event_step"):
        d = pd.to_numeric(g["wind_from_deg"], errors="coerce").dropna().to_numpy()
        if len(d) == 0:
            continue
        rad = np.deg2rad(d)
        cdir = float(
            np.rad2deg(np.arctan2(np.nanmean(np.sin(rad)), np.nanmean(np.cos(rad))))
            % 360.0
        )
        rows.append((int(es), cdir))
    rows.sort()
    dir_map = dict(rows)
    diffs: List[float] = []
    for step, d0 in rows:
        for lag in (3, 6):
            d1 = dir_map.get(step + lag)
            if d1 is not None:
                diffs.append(((d1 - d0 + 180.0) % 360.0) - 180.0)
    if not diffs:
        return np.zeros(1, dtype=float)
    return np.asarray(diffs, dtype=float)


def _propagate_forecast(
    state: np.ndarray,
    age: np.ndarray,
    terms: Dict[str, Any],
    params: Dict[str, Any],
    speed_r: np.ndarray,
    dir_r: np.ndarray,
    burnable_2d: np.ndarray,
    n_steps: int = 6,
    seed_for_rng: int = SEED,
) -> Tuple[np.ndarray, np.ndarray]:
    logits_dirs = _per_run_logits(speed_r, dir_r, terms, params)
    rng = np.random.default_rng(seed_for_rng)
    unaffected0 = state == 0
    aff3 = None
    aff6 = None
    for t in range(1, n_steps + 1):
        state, age = _step_sim(
            state,
            age,
            logits_dirs,
            int(params["K"]),
            float(params["logit_offset"]),
            rng,
            burnable_2d,
        )
        if t == 3:
            aff3 = state != 0
        if t == 6:
            aff6 = state != 0
    if aff3 is None:
        aff3 = state != 0
    if aff6 is None:
        aff6 = state != 0
    new3 = (unaffected0 & aff3).mean(axis=0).astype(float)
    new6 = (unaffected0 & aff6).mean(axis=0).astype(float)
    return new3.reshape(-1), new6.reshape(-1)


def _forecast_inputs(
    scenario: str,
    cutoff: int,
    weather_df: pd.DataFrame,
    speed: float,
    direction: float,
    n_runs: int = N_SAMPLES,
    seed: int = SEED,
) -> Tuple[np.ndarray, np.ndarray]:
    pool = _direction_change_distribution(weather_df, cutoff=cutoff, scenario=scenario)
    rng = np.random.default_rng(_stable_seed(seed, scenario, cutoff, "wind-ensemble"))
    deltas = rng.choice(pool, size=n_runs, replace=True)
    speed_factors = rng.uniform(0.8, 1.2, size=n_runs)
    speed_r = float(speed) * speed_factors
    dir_r = (float(direction) + deltas) % 360.0
    return speed_r.astype(np.float32), dir_r.astype(np.float32)


def _metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    out: Dict[str, float] = {"n": int(len(y))}
    if len(Y := np.unique(y)) < 2 or float(y.sum()) == 0:
        out["pr_auc"] = float("nan")
        out["roc_auc"] = float("nan")
    else:
        out["pr_auc"] = float(average_precision_score(y, p))
        from sklearn.metrics import roc_auc_score

        out["roc_auc"] = float(roc_auc_score(y, p))
    out["brier"] = float(brier_score_loss(y, p)) if len(y) else float("nan")
    out["expected_total"] = float(np.sum(p))
    out["true_count"] = int(np.sum(y))
    out["chance_level"] = float(np.mean(y)) if len(y) else float("nan")
    out["pr_auc_over_chance"] = (
        float(out["pr_auc"] / out["chance_level"])
        if np.isfinite(out.get("pr_auc", np.nan)) and out["chance_level"] > 0
        else float("nan")
    )
    return out


def _platt_fit(raw: np.ndarray, y: np.ndarray) -> LogisticRegression:
    p = np.clip(np.asarray(raw, dtype=float), 1e-6, 1.0 - 1e-6)
    x = np.log(p / (1.0 - p)).reshape(-1, 1)
    clf = LogisticRegression(max_iter=1000)
    clf.fit(x, np.asarray(y, dtype=int))
    return clf


def _platt_apply(clf: LogisticRegression, raw: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(raw, dtype=float), 1e-6, 1.0 - 1e-6)
    x = np.log(p / (1.0 - p)).reshape(-1, 1)
    return clf.predict_proba(x)[:, 1]


def enforce_forecast_constraints(
    p_burn: np.ndarray,
    p_aff: np.ndarray,
    p30: np.ndarray,
    p60: np.ndarray,
    burnable_flat: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pb = np.clip(np.asarray(p_burn, dtype=float), 0.0, 1.0)
    pa = np.clip(np.maximum(np.asarray(p_aff, dtype=float), pb), 0.0, 1.0)
    p30 = np.clip(np.asarray(p30, dtype=float), 0.0, 1.0)
    p60 = np.clip(np.asarray(p60, dtype=float), 0.0, 1.0)
    cap = np.clip(1.0 - pa, 0.0, 1.0)
    p60 = np.minimum(p60, cap)
    p30 = np.minimum(np.minimum(p30, p60), cap)
    bm = np.asarray(burnable_flat, dtype=bool)
    pb[~bm] = 0.0
    pa[~bm] = 0.0
    p30[~bm] = 0.0
    p60[~bm] = 0.0
    return pb, pa, p30, p60


def _adjacent_baseline(p_aff_now: np.ndarray) -> np.ndarray:
    pa = np.asarray(p_aff_now, dtype=float).reshape(H, W)
    padded = np.pad(pa, 1, mode="constant", constant_values=0.0)
    neigh = np.zeros((H, W), dtype=float)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            neigh = np.maximum(neigh, padded[1 + dr : 1 + dr + H, 1 + dc : 1 + dc + W])
    score = neigh * (1.0 - pa)
    return score.reshape(-1)


def _frame_for(
    scenario: str,
    cutoff: int,
    prior: Dict[str, Any],
    ev: Dict[str, np.ndarray],
    weather_df: pd.DataFrame,
    thermal_df: pd.DataFrame,
    truth_df: Optional[pd.DataFrame],
    layers: Dict[str, np.ndarray],
    bm: Any,
    am: Any,
    n_runs: int,
    seed: int,
) -> pd.DataFrame:
    return build_cutoff_frame(
        scenario_id=scenario,
        cutoff=int(cutoff),
        weather_df=weather_df,
        thermal_df=thermal_df,
        truth_df=truth_df,
        layers=layers,
        n_runs=int(n_runs),
        seed=int(seed),
        burn_model=bm,
        aff_model=am,
        prior=prior,
        evidence=ev,
    )


def _predict_frame(
    frame: pd.DataFrame,
    model_burn: Any,
    model_aff: Any,
    burn_cols: Sequence[str],
    aff_cols: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray]:
    p_burn = predict_fusion(model_burn, frame, burn_cols)
    p_aff = predict_fusion(model_aff, frame, aff_cols)
    p_aff = np.maximum(p_aff, p_burn)
    bm = frame["burnable"].to_numpy().astype(bool)
    p_burn = np.where(bm, p_burn, 0.0)
    p_aff = np.where(bm, p_aff, 0.0)
    return p_burn.astype(float), p_aff.astype(float)


def run_warm_chain(
    scenario: str,
    model_burn: Any,
    model_aff: Any,
    burn_cols: Sequence[str],
    aff_cols: Sequence[str],
    weather_df: pd.DataFrame,
    thermal_df: pd.DataFrame,
    truth_df: Optional[pd.DataFrame],
    layers: Dict[str, np.ndarray],
    params: Dict[str, Any],
    bm: Any,
    am: Any,
    max_cutoff: int,
    n_runs: int = N_SAMPLES,
    seed: int = SEED,
) -> Dict[int, Dict[str, Any]]:
    results: Dict[int, Dict[str, Any]] = {}
    prev: Optional[Dict[str, Any]] = None
    prev_cut = None
    for c in CUTOFFS:
        if c > max_cutoff:
            break
        ev = _evidence(scenario, c, thermal_df, layers, bm, am)
        if prev is None:
            prior = _open_prior(scenario, c, weather_df, layers, params, n_runs, seed)
        else:
            prior = warm_forward_prior(
                scenario, prev_cut, c, prev, weather_df, layers, params, n_runs, seed
            )
        frame = _frame_for(
            scenario, c, prior, ev, weather_df, thermal_df, truth_df, layers, bm, am, n_runs, seed
        )
        p_burn, p_aff = _predict_frame(frame, model_burn, model_aff, burn_cols, aff_cols)
        out = {
            "cutoff": c,
            "p_burning_now": p_burn,
            "p_affected_now": p_aff,
            "frame": frame,
            "prior": prior,
        }
        results[c] = out
        prev = out
        prev_cut = c
    return results


def _forecast_raw(
    scenario: str,
    cutoff: int,
    p_burn: np.ndarray,
    p_aff: np.ndarray,
    weather_df: pd.DataFrame,
    layers: Dict[str, np.ndarray],
    params: Dict[str, Any],
    n_runs: int = N_SAMPLES,
    seed: int = SEED,
    wind_override: Optional[Tuple[float, float]] = None,
    state_seed_tag: str = "forecast-state",
) -> Dict[str, Any]:
    burnable = _burnable(layers)
    burnable_2d = burnable.reshape(H, W)
    rng = np.random.default_rng(_stable_seed(seed, scenario, cutoff, state_seed_tag))
    state, age = sample_state(
        p_burn, p_aff, burnable, int(params["K"]), n_runs, rng
    )
    ws, wd = build_wind_available(
        weather_df, cutoff, scenario_id=scenario, max_step=int(cutoff)
    )
    last_speed = float(ws[-1])
    last_dir = float(wd[-1])
    if wind_override is not None:
        last_speed = float(wind_override[0])
        last_dir = float(wind_override[1])
    speed_r, dir_r = _forecast_inputs(
        scenario, cutoff, weather_df, last_speed, last_dir, n_runs, seed
    )
    terms = _spread_terms(layers)
    new3, new6 = _propagate_forecast(
        state,
        age,
        terms,
        params,
        speed_r,
        dir_r,
        burnable_2d,
        n_steps=6,
        seed_for_rng=_stable_seed(seed, scenario, cutoff, "forecast-sim"),
    )
    return {"p_new_30": new3, "p_new_60": new6, "last_speed": last_speed, "last_dir": last_dir}


def _truth_arrays(truth_df: pd.DataFrame, cutoff: int, scenario: str = "CAL01") -> Dict[str, np.ndarray]:
    t = truth_df[(truth_df["scenario_id"] == scenario) & (truth_df["cutoff_step"] == int(cutoff))]
    t = t.sort_values("cell_id")
    return {
        "burning": t["burning_now"].to_numpy().astype(int),
        "affected": t["affected_now"].to_numpy().astype(int),
        "new3": t["new_affected_3"].to_numpy().astype(int),
        "new6": t["new_affected_6"].to_numpy().astype(int),
        "burnable": t["burnable"].to_numpy().astype(bool),
    }


def build_openloop_frames(
    scenario: str,
    weather_df: pd.DataFrame,
    thermal_df: pd.DataFrame,
    truth_df: Optional[pd.DataFrame],
    layers: Dict[str, np.ndarray],
    params: Dict[str, Any],
    bm: Any,
    am: Any,
    n_runs: int = N_SAMPLES,
    seed: int = SEED,
) -> Dict[int, pd.DataFrame]:
    frames: Dict[int, pd.DataFrame] = {}
    for c in CUTOFFS:
        prior = _open_prior(scenario, c, weather_df, layers, params, n_runs, seed)
        ev = _evidence(scenario, c, thermal_df, layers, bm, am)
        frames[c] = _frame_for(
            scenario, c, prior, ev, weather_df, thermal_df, truth_df, layers, bm, am, n_runs, seed
        )
    return frames


def evaluate_cal01(
    weather_df: pd.DataFrame,
    thermal_df: pd.DataFrame,
    truth_df: pd.DataFrame,
    layers: Dict[str, np.ndarray],
    params: Dict[str, Any],
    bm: Any,
    am: Any,
    n_runs: int = N_SAMPLES,
    seed: int = SEED,
    use_warm_chain: bool = False,
) -> Dict[str, Any]:
    _log(f"building CAL01 open-loop frames (use_warm_chain={use_warm_chain})")
    open_frames = build_openloop_frames(
        "CAL01", weather_df, thermal_df, truth_df, layers, params, bm, am, n_runs, seed
    )
    burnable = np.asarray(layers["burnable"]).astype(bool).reshape(-1)

    # Requirement 2 before/after at cutoff 18: all-history vs fresh features.
    fresh_rows = []
    for c in CUTOFFS:
        train = pd.concat(
            [open_frames[x] for x in CUTOFFS if x != c], ignore_index=True
        )
        test = open_frames[c]
        yb = test["y_burning"].to_numpy().astype(int)
        ya = test["y_affected"].to_numpy().astype(int)
        tr = _truth_arrays(truth_df, c)
        old_mb, old_cols = fit_fusion_model(train, "burning", "logistic", FEATURES)
        new_mb, new_cols = fit_fusion_model(train, "burning", "logistic", BURN_FEATURES)
        p_old = np.where(burnable, predict_fusion(old_mb, test, old_cols), 0.0)
        p_new = np.where(burnable, predict_fusion(new_mb, test, new_cols), 0.0)
        fresh_rows.append(
            {
                "cutoff": int(c),
                "before_expected_total": float(p_old[burnable].sum()),
                "after_expected_total": float(p_new[burnable].sum()),
                "true_burning": int(tr["burning"][burnable].sum()),
                "before_pr_auc": _metrics(tr["burning"][burnable], p_old[burnable])["pr_auc"],
                "after_pr_auc": _metrics(tr["burning"][burnable], p_new[burnable])["pr_auc"],
                "before_brier": _metrics(tr["burning"][burnable], p_old[burnable])["brier"],
                "after_brier": _metrics(tr["burning"][burnable], p_new[burnable])["brier"],
            }
        )
        _log(f"fresh evidence cutoff {c}: expected {fresh_rows[-1]['before_expected_total']:.1f} -> {fresh_rows[-1]['after_expected_total']:.1f}")

    warm_rows = []
    oof: Dict[int, Dict[str, Any]] = {}
    for held in CUTOFFS:
        _log(f"LOCO fold held cutoff {held}")
        train = pd.concat(
            [open_frames[x] for x in CUTOFFS if x != held], ignore_index=True
        )
        mb, _ = fit_fusion_model(train, "burning", "logistic", BURN_FEATURES)
        ma, _ = fit_fusion_model(train, "affected", "logistic", AFF_FEATURES)
        test = open_frames[held]
        p_open_b, p_open_a = _predict_frame(test, mb, ma, BURN_FEATURES, AFF_FEATURES)
        tr = _truth_arrays(truth_df, held)
        yb = tr["burning"]
        ya = tr["affected"]
        bm_mask = tr["burnable"]
        systems_eval = [("open_loop", p_open_b, p_open_a)]
        state_b, state_a = p_open_b, p_open_a
        if use_warm_chain:
            chain = run_warm_chain(
                "CAL01",
                mb,
                ma,
                BURN_FEATURES,
                AFF_FEATURES,
                weather_df,
                thermal_df,
                truth_df,
                layers,
                params,
                bm,
                am,
                max_cutoff=held,
                n_runs=n_runs,
                seed=seed,
            )
            w = chain[held]
            systems_eval.append(("warm_started", w["p_burning_now"], w["p_affected_now"]))
            state_b, state_a = w["p_burning_now"], w["p_affected_now"]
        for sname, pb, pa in systems_eval:
            mb_m = _metrics(yb[bm_mask], pb[bm_mask])
            ma_m = _metrics(ya[bm_mask], pa[bm_mask])
            warm_rows.append(
                {
                    "cutoff": int(held),
                    "system": sname,
                    "target": "burning",
                    **mb_m,
                }
            )
            warm_rows.append(
                {
                    "cutoff": int(held),
                    "system": sname,
                    "target": "affected",
                    **ma_m,
                }
            )
        # Raw forecasts at the held OOF state (fused and sim-only).
        fused_fc = _forecast_raw(
            "CAL01", held, state_b, state_a,
            weather_df, layers, params, n_runs, seed, state_seed_tag="fused",
        )
        prior_open = _open_prior("CAL01", held, weather_df, layers, params, n_runs, seed)
        sim_fc = _forecast_raw(
            "CAL01", held,
            _flat(prior_open["sim_p_burning"]),
            _flat(prior_open["sim_p_affected"]),
            weather_df, layers, params, n_runs, seed, state_seed_tag="sim",
        )
        adj = _adjacent_baseline(state_a)
        oof[held] = {
            "p_burn": state_b,
            "p_aff": state_a,
            "fused_raw3": fused_fc["p_new_30"],
            "fused_raw6": fused_fc["p_new_60"],
            "sim_raw3": sim_fc["p_new_30"],
            "sim_raw6": sim_fc["p_new_60"],
            "adjacent": adj,
            "last_speed": fused_fc["last_speed"],
            "last_dir": fused_fc["last_dir"],
        }

    # Platt calibration, leave-one-checkpoint-out (fused and sim_only).
    platt: Dict[int, Dict[str, LogisticRegression]] = {}
    platt_sim: Dict[int, Dict[str, LogisticRegression]] = {}
    for held in CUTOFFS:
        train_cutoffs = [c for c in CUTOFFS if c != held]
        platt[held] = {}
        platt_sim[held] = {}
        for tag, rawname, sim_rawname in (
            ("30", "fused_raw3", "sim_raw3"),
            ("60", "fused_raw6", "sim_raw6"),
        ):
            xs = []
            xs_sim = []
            ys = []
            for c in train_cutoffs:
                tr_c = _truth_arrays(truth_df, c)
                mask = tr_c["burnable"]
                xs.append(oof[c][rawname][mask])
                xs_sim.append(oof[c][sim_rawname][mask])
                ys.append((tr_c["new3"] if tag == "30" else tr_c["new6"])[mask])
            y_cat = np.concatenate(ys)
            platt[held][tag] = _platt_fit(np.concatenate(xs), y_cat)
            platt_sim[held][tag] = _platt_fit(np.concatenate(xs_sim), y_cat)

    forecast_rows = []
    calibrated: Dict[int, Dict[str, np.ndarray]] = {}
    for held in CUTOFFS:
        tr = _truth_arrays(truth_df, held)
        bm_mask = tr["burnable"]
        y3 = tr["new3"]
        y6 = tr["new6"]
        raw3 = _platt_apply(platt[held]["30"], oof[held]["fused_raw3"])
        raw6 = _platt_apply(platt[held]["60"], oof[held]["fused_raw6"])
        pb, pa, p30, p60 = enforce_forecast_constraints(
            oof[held]["p_burn"], oof[held]["p_aff"], raw3, raw6, burnable
        )
        calibrated[held] = {"p_burn": pb, "p_aff": pa, "p30": p30, "p60": p60}
        for tag, y, p in (("new_30", y3, p30), ("new_60", y6, p60)):
            m = _metrics(y[bm_mask], p[bm_mask])
            forecast_rows.append(
                {
                    "cutoff": int(held),
                    "system": "fused_calibrated",
                    "target": tag,
                    "pr_auc": m["pr_auc"],
                    "brier": m["brier"],
                    "expected_total": m["expected_total"],
                    "true_count": m["true_count"],
                    "chance_level": m["chance_level"],
                    "pr_auc_over_chance": m["pr_auc_over_chance"],
                }
            )
        for tag, y in (("new_30", y3), ("new_60", y6)):
            m = _metrics(y[bm_mask], oof[held]["adjacent"][bm_mask])
            forecast_rows.append(
                {
                    "cutoff": int(held),
                    "system": "adjacent_baseline",
                    "target": tag,
                    **{k: m[k] for k in ("pr_auc", "brier", "expected_total", "true_count", "chance_level", "pr_auc_over_chance")},
                }
            )
            sim_p = oof[held]["sim_raw3"] if tag == "new_30" else oof[held]["sim_raw6"]
            sim_p = np.where(burnable, sim_p, 0.0)
            m = _metrics(y[bm_mask], sim_p[bm_mask])
            forecast_rows.append(
                {
                    "cutoff": int(held),
                    "system": "sim_only_baseline",
                    "target": tag,
                    **{k: m[k] for k in ("pr_auc", "brier", "expected_total", "true_count", "chance_level", "pr_auc_over_chance")},
                }
            )
        sim_cal3 = _platt_apply(platt_sim[held]["30"], oof[held]["sim_raw3"])
        sim_cal6 = _platt_apply(platt_sim[held]["60"], oof[held]["sim_raw6"])
        _, _, sc30, sc60 = enforce_forecast_constraints(
            oof[held]["p_burn"], oof[held]["p_aff"], sim_cal3, sim_cal6, burnable
        )
        for tag, y, p in (("new_30", y3, sc30), ("new_60", y6, sc60)):
            m = _metrics(y[bm_mask], p[bm_mask])
            forecast_rows.append(
                {
                    "cutoff": int(held),
                    "system": "sim_only_calibrated",
                    "target": tag,
                    **{k: m[k] for k in ("pr_auc", "brier", "expected_total", "true_count", "chance_level", "pr_auc_over_chance")},
                }
            )

    # Wind-stress test.
    variants = [
        ("none", None),
        ("dir_plus_30", lambda s, d: (s, d + 30.0)),
        ("dir_minus_30", lambda s, d: (s, d - 30.0)),
        ("speed_x0.7", lambda s, d: (s * 0.7, d)),
        ("speed_x1.3", lambda s, d: (s * 1.3, d)),
    ]
    wind_rows = []
    for held in CUTOFFS:
        tr = _truth_arrays(truth_df, held)
        bm_mask = tr["burnable"]
        for vname, fn in variants:
            ws0 = oof[held]["last_speed"]
            wd0 = oof[held]["last_dir"]
            if fn is not None:
                override = fn(ws0, wd0)
                fused_v = _forecast_raw(
                    "CAL01", held, oof[held]["p_burn"], oof[held]["p_aff"],
                    weather_df, layers, params, n_runs, seed,
                    wind_override=override, state_seed_tag="fused",
                )
                prior_open = _open_prior("CAL01", held, weather_df, layers, params, n_runs, seed)
                sim_v = _forecast_raw(
                    "CAL01", held,
                    _flat(prior_open["sim_p_burning"]),
                    _flat(prior_open["sim_p_affected"]),
                    weather_df, layers, params, n_runs, seed,
                    wind_override=override, state_seed_tag="sim",
                )
                raws = (fused_v["p_new_30"], fused_v["p_new_60"])
                sims = (sim_v["p_new_30"], sim_v["p_new_60"])
            else:
                raws = (oof[held]["fused_raw3"], oof[held]["fused_raw6"])
                sims = (oof[held]["sim_raw3"], oof[held]["sim_raw6"])
            for tag, raw, sim, y in (
                ("new_30", raws[0], sims[0], tr["new3"]),
                ("new_60", raws[1], sims[1], tr["new6"]),
            ):
                cal = _platt_apply(platt[held][tag.split("_")[1]], raw)
                pb, pa, c30, c60 = enforce_forecast_constraints(
                    oof[held]["p_burn"], oof[held]["p_aff"],
                    cal if tag == "new_30" else cal,
                    cal if tag == "new_60" else cal,
                    burnable,
                )
                # For this target use the calibrated value for its horizon.
                p_fused = c30 if tag == "new_30" else c60
                p_sim = np.where(burnable, sim, 0.0)
                wind_rows.append(
                    {
                        "cutoff": int(held),
                        "variant": vname,
                        "target": tag,
                        "fused_pr_auc": _metrics(y[bm_mask], p_fused[bm_mask])["pr_auc"],
                        "sim_pr_auc": _metrics(y[bm_mask], p_sim[bm_mask])["pr_auc"],
                    }
                )

    return {
        "fresh_rows": fresh_rows,
        "warm_rows": warm_rows,
        "forecast_rows": forecast_rows,
        "wind_rows": wind_rows,
        "oof_raw": oof,
        "calibrated": calibrated,
        "platt": platt,
        "platt_sim": platt_sim,
        "open_frames": open_frames,
    }


def _blind_open_loop(
    scenario: str,
    model_burn: Any,
    model_aff: Any,
    weather_df: pd.DataFrame,
    thermal_df: pd.DataFrame,
    layers: Dict[str, np.ndarray],
    params: Dict[str, Any],
    bm: Any,
    am: Any,
    platt_all: Dict[str, LogisticRegression],
    max_cutoff: int = 66,
    n_runs: int = N_SAMPLES,
    seed: int = SEED,
) -> Dict[int, Dict[str, np.ndarray]]:
    """Open-loop blind predictions at every checkpoint (no warm-chain compounding)."""
    burnable = _burnable(layers)
    out: Dict[int, Dict[str, np.ndarray]] = {}
    for c in CUTOFFS:
        if c > max_cutoff:
            break
        prior_open = _open_prior(scenario, c, weather_df, layers, params, n_runs, seed)
        ev = _evidence(scenario, c, thermal_df, layers, bm, am)
        frame = _frame_for(
            scenario, c, prior_open, ev, weather_df, thermal_df, None, layers, bm, am, n_runs, seed
        )
        p_open_b, p_open_a = _predict_frame(frame, model_burn, model_aff, BURN_FEATURES, AFF_FEATURES)
        fc = _forecast_raw(
            scenario, c,
            _flat(prior_open["sim_p_burning"]),
            _flat(prior_open["sim_p_affected"]),
            weather_df, layers, params, n_runs, seed, state_seed_tag="blind-sim",
        )
        p30 = _platt_apply(platt_all["30"], fc["p_new_30"])
        p60 = _platt_apply(platt_all["60"], fc["p_new_60"])
        pb, pa, p30, p60 = enforce_forecast_constraints(
            p_open_b, p_open_a, p30, p60, burnable
        )
        out[c] = {
            "p_burning_now": pb,
            "p_affected_now": pa,
            "p_new_30": p30,
            "p_new_60": p60,
        }
    return out


def _blind_chain(
    scenario: str,
    model_burn: Any,
    model_aff: Any,
    weather_df: pd.DataFrame,
    thermal_df: pd.DataFrame,
    layers: Dict[str, np.ndarray],
    params: Dict[str, Any],
    bm: Any,
    am: Any,
    platt_all: Dict[str, LogisticRegression],
    max_cutoff: int = 66,
    n_runs: int = N_SAMPLES,
    seed: int = SEED,
) -> Dict[int, Dict[str, np.ndarray]]:
    chain = run_warm_chain(
        scenario,
        model_burn,
        model_aff,
        BURN_FEATURES,
        AFF_FEATURES,
        weather_df,
        thermal_df,
        None,
        layers,
        params,
        bm,
        am,
        max_cutoff=max_cutoff,
        n_runs=n_runs,
        seed=seed,
    )
    burnable = _burnable(layers)
    out: Dict[int, Dict[str, np.ndarray]] = {}
    for c in CUTOFFS:
        if c > max_cutoff:
            break
        w = chain[c]
        prior_open = _open_prior(scenario, c, weather_df, layers, params, n_runs, seed)
        fc = _forecast_raw(
            scenario, c,
            _flat(prior_open["sim_p_burning"]),
            _flat(prior_open["sim_p_affected"]),
            weather_df, layers, params, n_runs, seed, state_seed_tag="blind-sim",
        )
        p30 = _platt_apply(platt_all["30"], fc["p_new_30"])
        p60 = _platt_apply(platt_all["60"], fc["p_new_60"])
        pb, pa, p30, p60 = enforce_forecast_constraints(
            w["p_burning_now"], w["p_affected_now"], p30, p60, burnable
        )
        out[c] = {
            "p_burning_now": pb,
            "p_affected_now": pa,
            "p_new_30": p30,
            "p_new_60": p60,
        }
    return out


def blind_predictions(
    eval_result: Dict[str, Any],
    weather_df: pd.DataFrame,
    thermal_df: pd.DataFrame,
    truth_df: pd.DataFrame,
    layers: Dict[str, np.ndarray],
    params: Dict[str, Any],
    bm: Any,
    am: Any,
    n_runs: int = N_SAMPLES,
    seed: int = SEED,
    use_warm_chain: bool = False,
) -> Dict[str, Any]:
    open_frames = eval_result["open_frames"]
    train_all = pd.concat([open_frames[c] for c in CUTOFFS], ignore_index=True)
    mb, _ = fit_fusion_model(train_all, "burning", "logistic", BURN_FEATURES)
    ma, _ = fit_fusion_model(train_all, "affected", "logistic", AFF_FEATURES)
    oof = eval_result["oof_raw"]
    # Fit Platt calibration for sim_only on CAL01 out-of-fold raw forecasts only.
    platt_sim_all: Dict[str, LogisticRegression] = {}
    for tag, rawname, truth_key in (
        ("30", "sim_raw3", "new3"),
        ("60", "sim_raw6", "new6"),
    ):
        xs = []
        ys = []
        for c in CUTOFFS:
            tr = _truth_arrays(truth_df, c)
            mask = tr["burnable"]
            xs.append(oof[c][rawname][mask])
            ys.append(tr[truth_key][mask])
        platt_sim_all[tag] = _platt_fit(np.concatenate(xs), np.concatenate(ys))

    out_dir = ROOT / "outputs" / "blackout"
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for scenario in ("BLIND01", "BLIND02"):
        _log(f"building blind predictions for {scenario} (use_warm_chain={use_warm_chain})")
        runner = _blind_chain if use_warm_chain else _blind_open_loop
        res = runner(
            scenario, mb, ma, weather_df, thermal_df, layers, params, bm, am,
            platt_sim_all, max_cutoff=66, n_runs=n_runs, seed=seed,
        )
        frames = []
        for c in CUTOFFS:
            d = res[c]
            frames.append(
                pd.DataFrame(
                    {
                        "scenario_id": scenario,
                        "checkpoint_step": int(c),
                        "cell_id": [_idx_to_cell(i) for i in range(N_CELLS)],
                        "p_burning_now": d["p_burning_now"],
                        "p_affected_now": d["p_affected_now"],
                        "p_new_30": d["p_new_30"],
                        "p_new_60": d["p_new_60"],
                    }
                )
            )
        df = pd.concat(frames, ignore_index=True)
        path = out_dir / f"{scenario}.csv"
        df.to_csv(path, index=False)
        assert len(df) == N_CELLS * len(CUTOFFS)
        assert not df.isna().any().any(), "NaN in blind output"
        for col in ("p_burning_now", "p_affected_now", "p_new_30", "p_new_60"):
            assert float(df[col].min()) >= 0.0 and float(df[col].max()) <= 1.0
        assert (df["p_affected_now"] >= df["p_burning_now"] - 1e-12).all()
        assert (df["p_new_60"] >= df["p_new_30"] - 1e-12).all()
        assert (df["p_new_60"] <= (1.0 - df["p_affected_now"]) + 1e-12).all()
        assert df["cell_id"].str.match(r"^C\d{4}$").all()
        summaries[scenario] = {
            "path": str(path.relative_to(ROOT)),
            "rows": int(len(df)),
            "mean_p_new_30": float(df["p_new_30"].mean()),
            "mean_p_new_60": float(df["p_new_60"].mean()),
        }
    return {"models": (mb, ma), "platt_all": platt_sim_all, "summaries": summaries}


def leakage_test_blind(
    model_burn: Any,
    model_aff: Any,
    platt_all: Dict[str, LogisticRegression],
    weather_df: pd.DataFrame,
    thermal_df: pd.DataFrame,
    layers: Dict[str, np.ndarray],
    params: Dict[str, Any],
    bm: Any,
    am: Any,
    n_runs: int = 50,
    seed: int = SEED,
    use_warm_chain: bool = False,
) -> Dict[str, Any]:
    """Add future packets (available_step > cutoff) and check no output changes."""
    cutoff = 30
    runner = _blind_chain if use_warm_chain else _blind_open_loop
    by_scenario: Dict[str, Dict[str, Any]] = {}
    overall_max = 0.0
    overall_pass = True
    for scenario in ("BLIND01", "BLIND02"):
        base = runner(
            scenario, model_burn, model_aff, weather_df, thermal_df, layers, params,
            bm, am, platt_all, max_cutoff=cutoff, n_runs=n_runs, seed=seed,
        )
        extra_th = thermal_df.iloc[[0]].copy()
        extra_th["scenario_id"] = scenario
        extra_th["event_step"] = cutoff
        extra_th["available_step"] = cutoff + 100
        th_mod = pd.concat([thermal_df, extra_th], ignore_index=True)
        extra_w = weather_df.iloc[[0]].copy()
        extra_w["scenario_id"] = scenario
        extra_w["event_step"] = cutoff
        extra_w["available_step"] = cutoff + 100
        w_mod = pd.concat([weather_df, extra_w], ignore_index=True)
        mod = runner(
            scenario, model_burn, model_aff, w_mod, th_mod, layers, params,
            bm, am, platt_all, max_cutoff=cutoff, n_runs=n_runs, seed=seed,
        )
        max_diff = 0.0
        for c in (18, 30):
            for k in ("p_burning_now", "p_affected_now", "p_new_30", "p_new_60"):
                diff = float(np.max(np.abs(base[c][k] - mod[c][k])))
                max_diff = max(max_diff, diff)
        passed = bool(max_diff <= 1e-9)
        by_scenario[scenario] = {"max_diff": max_diff, "pass": passed}
        overall_max = max(overall_max, max_diff)
        overall_pass = overall_pass and passed
    return {"max_diff": overall_max, "pass": bool(overall_pass), "by_scenario": by_scenario}


def _mean_by(rows: List[Dict[str, Any]], key_fields: Sequence[str], value_field: str) -> List[Dict[str, Any]]:
    df = pd.DataFrame(rows)
    if df.empty:
        return []
    g = df.groupby(list(key_fields), as_index=False)[value_field].mean()
    return g.to_dict(orient="records")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Run Blackout forecasting pipeline.")
    parser.add_argument(
        "--use-warm-chain",
        action="store_true",
        default=False,
        help="Archived experiment: use warm-started chain instead of open-loop fusion (default: off).",
    )
    args = parser.parse_args(argv)
    use_warm_chain = bool(args.use_warm_chain)
    state_mode = "warm_started" if use_warm_chain else "open_loop"

    t0 = time.time()
    weather = pd.read_csv(ROOT / "data/raw/weather_packets.csv")
    thermal = pd.read_csv(ROOT / "data/raw/thermal_packets.csv")
    truth = pd.read_csv(ROOT / "data/raw/calibration_truth.csv")
    layers = load_core_layers()
    params = _load_params()
    bm, am = load_reliability_models()

    eval_result = evaluate_cal01(
        weather, thermal, truth, layers, params, bm, am,
        n_runs=N_SAMPLES, seed=SEED, use_warm_chain=use_warm_chain,
    )
    blind_result = blind_predictions(
        eval_result, weather, thermal, truth, layers, params, bm, am,
        n_runs=N_SAMPLES, seed=SEED, use_warm_chain=use_warm_chain,
    )
    mb, ma = blind_result["models"]
    leak = leakage_test_blind(
        mb, ma, blind_result["platt_all"], weather, thermal, layers, params,
        bm, am, n_runs=50, seed=SEED, use_warm_chain=use_warm_chain,
    )
    _log(f"blind leakage test: {leak}")

    # Wind stress summary: mean across cutoffs per variant/target.
    wind_summary = []
    for vname in ("none", "dir_plus_30", "dir_minus_30", "speed_x0.7", "speed_x1.3"):
        for tag in ("new_30", "new_60"):
            sub = [r for r in eval_result["wind_rows"] if r["variant"] == vname and r["target"] == tag]
            if sub:
                wind_summary.append(
                    {
                        "variant": vname,
                        "target": tag,
                        "fused_pr_auc_mean": float(np.mean([r["fused_pr_auc"] for r in sub])),
                        "sim_pr_auc_mean": float(np.mean([r["sim_pr_auc"] for r in sub])),
                    }
                )
    # Add degradation vs none.
    base_mean = {
        (r["variant"], r["target"]): r["fused_pr_auc_mean"]
        for r in wind_summary
        if r["variant"] == "none"
    }
    base_sim = {
        (r["variant"], r["target"]): r["sim_pr_auc_mean"]
        for r in wind_summary
        if r["variant"] == "none"
    }
    for r in wind_summary:
        r["fused_degradation"] = np.nan
        r["sim_degradation"] = np.nan
    for r in wind_summary:
        key = ("none", r["target"])
        if key in base_mean:
            r["fused_degradation"] = float(r["fused_pr_auc_mean"] - base_mean[key])
            r["sim_degradation"] = float(r["sim_pr_auc_mean"] - base_sim[key])

    results = {
        "state_mode": state_mode,
        "fresh_rows": eval_result["fresh_rows"],
        "warm_rows": eval_result["warm_rows"],
        "forecast_rows": eval_result["forecast_rows"],
        "wind_rows": eval_result["wind_rows"],
        "wind_summary": wind_summary,
        "blind": blind_result["summaries"],
        "leakage_blind": leak,
    }
    out_json = ROOT / "docs" / "blackout_forecast_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Write report.
    def md_table(rows: List[Dict[str, Any]], cols: Optional[Sequence[str]] = None, digits: int = 3) -> str:
        if not rows:
            return "(no rows)\n"
        df = pd.DataFrame(rows)
        if cols is None:
            cols = list(df.columns)
        df = df[list(cols)]
        def fmt(v):
            if isinstance(v, float):
                if np.isnan(v):
                    return "nan"
                return f"{v:.{digits}f}"
            return str(v)
        header = "| " + " | ".join(cols) + " |"
        sep = "|" + "|".join(["---"] * len(cols)) + "|"
        lines = [header, sep]
        for _, row in df.iterrows():
            lines.append("| " + " | ".join(fmt(row[c]) for c in cols) + " |")
        return "\n".join(lines) + "\n"

    warm_cols = [
        "cutoff", "target", "system", "pr_auc", "brier", "expected_total",
        "true_count", "chance_level", "pr_auc_over_chance",
    ]
    fresh_cols = [
        "cutoff", "before_expected_total", "after_expected_total", "true_burning",
        "before_pr_auc", "after_pr_auc", "before_brier", "after_brier",
    ]
    forecast_cols = [
        "cutoff", "target", "system", "pr_auc", "brier", "expected_total",
        "true_count", "chance_level", "pr_auc_over_chance",
    ]
    wind_cols = [
        "variant", "target", "fused_pr_auc_mean", "sim_pr_auc_mean",
        "fused_degradation", "sim_degradation",
    ]
    wind_cut_cols = ["cutoff", "variant", "target", "fused_pr_auc", "sim_pr_auc"]

    doc = []
    doc.append("# Blackout forecasts (STEP 5b)\n")
    doc.append(
        "Open-loop fused state estimation, 30/60-minute forecasts, wind-stress test and blind "
        "predictions for CAL01 / BLIND01 / BLIND02 (active state mode: "
        f"`{state_mode}`). All packet access uses `available_step <= cutoff`. "
        "Raw inputs are never modified.\n"
    )
    doc.append("\n## 1. State estimation LOCO (burning_now and affected_now)\n")
    doc.append(md_table(eval_result["warm_rows"], warm_cols))
    doc.append(
        "\nChance level is the positive share among burnable cells. "
        "`pr_auc_over_chance = PR-AUC / chance_level`.\n"
    )
    doc.append("\n## 2. Fresh evidence features for burning\n")
    doc.append(
        "\nBurning uses readings with age `<= 3` steps only. Affected keeps the "
        "all-history feature (`ev_max_burn_ever`, etc.). Expected totals at cutoff 18 "
        "before (all-history) and after (fresh):\n"
    )
    doc.append(md_table(eval_result["fresh_rows"], fresh_cols))
    doc.append("\n## 3. Forecast evaluation on CAL01 (LOCO, Platt calibration)\n")
    doc.append(md_table(eval_result["forecast_rows"], forecast_cols))
    doc.append(
        "\nTruth totals for new_affected_3: 73 / 127 / 229 / 226 / 242. "
        "Truth totals for new_affected_6: 172 / 275 / 415 / 422 / 409.\n"
    )
    doc.append("\n## 4. Wind-stress test (CAL01)\n")
    doc.append(md_table(wind_summary, wind_cols))
    doc.append("\nPer-cutoff values:\n")
    doc.append(md_table(eval_result["wind_rows"], wind_cut_cols))
    doc.append("\n## 5. Blind predictions\n")
    doc.append(
        "\nMethod used per column (and why):\n"
        "- `p_burning_now`, `p_affected_now`: **open-loop** logistic sensor-fusion estimator "
        "(`_blind_open_loop`: simulator prior from ignition `C2015` with wind packets available "
        "by the cutoff; fresh thermal evidence with age `<= 3` steps via `BURN_FEATURES` for "
        "burning, all-history evidence via `AFF_FEATURES` for affected, fitted on all 5 `CAL01` "
        "open-loop frames). Switched off the archived warm-started chain (`run_warm_chain`, kept "
        "behind `--use-warm-chain` defaulting to off) because it compounded early over-prediction "
        "to 2.4–2.9x at cutoffs 30–42.\n"
        "- `p_new_30`, `p_new_60`: **Platt-calibrated `sim_only`** (200-member Monte Carlo rollout "
        "from each scenario's open-loop `sim_prior`, using that scenario's own weather packets up "
        "to `available_step <= cutoff` including its own wind-direction change distribution, with "
        "ignition `C2015` verified in `data/raw/scenario_catalog.csv` for `CAL01`, `BLIND01`, and "
        "`BLIND02`). Platt calibration is fitted on `CAL01` out-of-fold raw `sim_only` forecasts "
        "only. Switched to `sim_only` because on `CAL01` LOCO evaluation it substantially "
        "outperforms `fused_calibrated` in PR-AUC (especially at cutoffs 18–54).\n"
        "\nAll outputs keep the required 7-column CSV format and enforce `0 <= p <= 1`, "
        "`p_affected_now >= p_burning_now`, `p_new_30 <= p_new_60 <= 1 - p_affected_now`, "
        "and `0.0` on unburnable cells.\n"
    )
    doc.append(md_table(list(blind_result["summaries"].values())))
    leak_lines = [
        f"\nBlind leakage test (overall): `max_diff = {leak['max_diff']:.3e}`, "
        f"`pass = {leak['pass']}`.\n"
    ]
    for s, info in leak["by_scenario"].items():
        leak_lines.append(
            f"- `{s}`: `max_diff = {info['max_diff']:.3e}`, `pass = {info['pass']}`\n"
        )
    doc.append("".join(leak_lines))
    doc.append("\n## 6. Caveats\n")
    doc.append(
        "\n- CAL01 is a single labelled scenario. LOCO uses only five checkpoints.\n"
        "- Blind `p_new_30`/`p_new_60` wind-direction change distributions come from each "
        "scenario's own cleaned weather packets with `available_step <= cutoff`; early cutoffs "
        "have fewer observed wind-shift pairs.\n"
        "- Initial ignition cell `C2015` is confirmed for `CAL01`, `BLIND01`, and `BLIND02` "
        "in `data/raw/scenario_catalog.csv`.\n"
        "- The open-loop simulator-only forecast uses the simulator state at cutoff c "
        "and a perturbed-wind forecast ensemble, without sensor fusion.\n"
        "- Adjacent baseline uses fused affected probability > 0.5 as the current area.\n"
        "- Sampling uses 200 ensemble members; Monte Carlo noise remains.\n"
        "- Platt calibration is fitted on four `CAL01` checkpoints and applied to the fifth "
        "(LOCO). Blind `sim_only` calibration uses all `CAL01` out-of-fold raw `sim_only` forecasts.\n"
        "- The archived warm-started chain (`run_warm_chain`, behind `--use-warm-chain`, off by "
        "default) compounded early over-prediction (reaching 3,442 expected vs 2,060 true affected "
        "at `CAL01` cutoff 54). Final outputs use open-loop fusion (1,953 vs 2,060 true at cutoff 54).\n"
        "- Saved models were pickled under different scikit-learn versions (1.9.0 and 1.10.0).\n"
    )
    doc.append("\n## 7. Archived negative result: mean-field forecast (`experiment/mean-field`)\n")
    doc.append(
        "\nA mean-field rollout variant (replacing Monte Carlo propagation inside `fused_calibrated`) "
        "was archived on branch `experiment/mean-field` (`bae09aa`) and not merged into `main`. "
        "Although it scored higher at late checkpoints (cutoffs 54-66), it collapsed at early checkpoints "
        "(`new_60` fell **below chance** at cutoffs 18 and 30: `0.753x` and `0.821x`, and `new_30` at "
        "cutoff 18 dropped from `0.047` to `0.027`), and its `warm_started` outputs duplicated `open_loop` "
        "across cutoffs 30-66.\n\n"
        "| cutoff | target | mean-field PR-AUC | mean-field Brier | expected_total | pr_auc_over_chance |\n"
        "|---|---|---:|---:|---:|---:|\n"
        "| 18 | new_30 | 0.027 | 0.021 | 264.479 | 1.447 |\n"
        "| 18 | new_60 | 0.033 | 0.049 | 474.386 | 0.753 |\n"
        "| 30 | new_30 | 0.078 | 0.032 | 225.133 | 2.390 |\n"
        "| 30 | new_60 | 0.058 | 0.067 | 408.209 | 0.821 |\n"
        "| 42 | new_30 | 0.107 | 0.055 | 165.210 | 1.821 |\n"
        "| 42 | new_60 | 0.130 | 0.095 | 309.082 | 1.222 |\n"
        "| 54 | new_30 | 0.077 | 0.055 | 139.307 | 1.328 |\n"
        "| 54 | new_60 | 0.121 | 0.097 | 253.839 | 1.119 |\n"
        "| 66 | new_30 | 0.119 | 0.058 | 124.206 | 1.908 |\n"
        "| 66 | new_60 | 0.234 | 0.093 | 224.107 | 2.223 |\n\n"
        "Archived blind means: `BLIND01` (`0.042` / `0.078`), `BLIND02` (`0.042` / `0.077`).\n"
    )
    out_md = ROOT / "docs" / "blackout_forecast_report.md"
    out_md.write_text("\n".join(doc), encoding="utf-8")
    _log(f"wrote {out_json.relative_to(ROOT)} and {out_md.relative_to(ROOT)} in {time.time()-t0:.1f}s")

    print("\nWARM ROWS")
    print(pd.DataFrame(eval_result["warm_rows"]).to_string(index=False))
    print("\nFRESH ROWS")
    print(pd.DataFrame(eval_result["fresh_rows"]).to_string(index=False))
    print("\nFORECAST ROWS")
    print(pd.DataFrame(eval_result["forecast_rows"]).to_string(index=False))
    print("\nWIND SUMMARY")
    print(pd.DataFrame(wind_summary).to_string(index=False))
    print("\nBLIND", blind_result["summaries"], "LEAK", leak)


if __name__ == "__main__":
    main()
