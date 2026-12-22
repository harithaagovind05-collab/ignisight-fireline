"""Fit the data-driven spread model on CORE data and calibrate it on CAL01.

Stages (``python calibrate_core.py --stage {fit,calibrate,all}``):
  fit       fit logistic regression in numpy on historical_transitions.csv
  calibrate run CAL01 calibration, comparisons, official units and the
            forecast-hook check; write outputs/core_calibration.json/.md

Only numpy and the standard library are needed for the fitted model. The
existing fire_sim comparison imports ``src.core.fire_sim`` when its
dependencies (pandas, scipy, scikit-learn, joblib) are available.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent  # fireline/
REPO_ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim import coredata  # noqa: E402
from sim.config import load_config  # noqa: E402
from sim.engine import fitted_burn_steps_at, simulate  # noqa: E402
from sim.montecarlo import burn_probability  # noqa: E402
from sim.state import BURNING, BURNT, copy_state, make_units  # noqa: E402
from sim.strategy import NearestBurningStrategy, NoOpStrategy  # noqa: E402
from sim.weather import weather_at  # noqa: E402

OUTPUTS = ROOT / "outputs"
CUTOFFS = [18, 30, 42, 54, 66]
FEATURES = [
    "fuel_density",
    "moisture",
    "slope_deg",
    "wind_toward_target_ms",
    "distance_m",
]
CAL01_IGNITION_CORE = coredata.cell_id_to_row_col("C2015")  # (31, 31)
INITIAL_IGNITION_SEED = 42


# ---------------------------------------------------------------------------
# Metrics (numpy only)
# ---------------------------------------------------------------------------
def roc_auc(y_true, y_score) -> float:
    """ROC-AUC via the Mann-Whitney rank formula with tie handling."""
    y = np.asarray(y_true, dtype=float).ravel()
    s = np.asarray(y_score, dtype=float).ravel()
    pos = y == 1
    n_pos = int(pos.sum())
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    ranks = np.empty(s.size, dtype=float)
    i = 0
    while i < s.size:
        j = i
        while j + 1 < s.size and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j + 1)
        ranks[order[i:j + 1]] = avg_rank
        i = j + 1
    sum_pos = float(ranks[pos].sum())
    return (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def log_loss(y_true, p) -> float:
    y = np.asarray(y_true, dtype=float).ravel()
    prob = np.clip(np.asarray(p, dtype=float).ravel(), 1e-12, 1.0 - 1e-12)
    return float(-np.mean(y * np.log(prob) + (1.0 - y) * np.log(1.0 - prob)))


def brier_score(y_true, p) -> float:
    y = np.asarray(y_true, dtype=float).ravel()
    prob = np.asarray(p, dtype=float).ravel()
    return float(np.mean((prob - y) ** 2))


def calibration_table(y_true, p, n_bins: int = 10) -> list[dict]:
    """Reliability table in 10 quantile probability bins."""
    y = np.asarray(y_true, dtype=float).ravel()
    prob = np.asarray(p, dtype=float).ravel()
    order = np.argsort(prob, kind="mergesort")
    rows = []
    for i, idx in enumerate(np.array_split(order, n_bins)):
        if idx.size == 0:
            continue
        rows.append({
            "bin": i + 1,
            "count": int(idx.size),
            "pred_mean": float(prob[idx].mean()),
            "actual_rate": float(y[idx].mean()),
            "gap": float(y[idx].mean() - prob[idx].mean()),
            "p_min": float(prob[idx].min()),
            "p_max": float(prob[idx].max()),
        })
    return rows


def sigmoid(z):
    z = np.clip(np.asarray(z, dtype=float), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


# ---------------------------------------------------------------------------
# Step 3: logistic fit on historical transitions
# ---------------------------------------------------------------------------
def _read_transitions(core_dir=None) -> dict:
    root = coredata.resolve_core_dir(core_dir)
    with open(root / "core_reference" / "historical_transitions.csv", "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    seen = set()
    unique = []
    for row in rows:
        key = tuple(sorted(row.items()))
        if key in seen:
            continue
        seen.add(key)
        unique.append(row)
    missing = 0
    for row in unique:
        if row["moisture"].strip() == "" or row["moisture"].lower() == "nan":
            missing += 1
    report = {
        "rows_raw": len(rows),
        "exact_duplicates_dropped": len(rows) - len(unique),
        "rows_clean": len(unique),
        "missing_moisture_raw": sum(
            1 for r in rows if r["moisture"].strip() == "" or r["moisture"].lower() == "nan"
        ),
        "missing_moisture_after_dedup": missing,
        "scenarios": len({row["scenario_id"] for row in unique}),
    }
    return {"rows": unique, "report": report}


def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1e-6,
                 max_iter: int = 100, tol: float = 1e-8) -> tuple[np.ndarray, float]:
    """Logistic regression by Newton-Raphson; returns raw-scale coef and intercept."""
    n, d = X.shape
    mean = X.mean(axis=0)
    scale = X.std(axis=0)
    scale[scale == 0.0] = 1.0
    Z = np.column_stack([np.ones(n), (X - mean) / scale])
    w = np.zeros(d + 1, dtype=float)
    reg = np.eye(d + 1) * l2
    reg[0, 0] = 0.0
    for _ in range(max_iter):
        p = sigmoid(Z @ w)
        grad = Z.T @ (p - y) / n + reg @ w
        weights = p * (1.0 - p)
        hess = (Z.T * weights) @ Z / n + reg
        step = np.linalg.solve(hess, grad)
        w_new = w - step
        if np.max(np.abs(w_new - w)) < tol:
            w = w_new
            break
        w = w_new
    coef_std = w[1:]
    coef_raw = coef_std / scale
    intercept_raw = float(w[0] - np.sum(coef_std * mean / scale))
    return coef_raw, intercept_raw


def fit_on_transitions(core_dir=None, test_fraction: float = 0.2,
                       seed: int = INITIAL_IGNITION_SEED) -> dict:
    data = _read_transitions(core_dir)
    rows = data["rows"]
    n = len(rows)
    X = np.array(
        [[float(r[f]) if not (r[f].strip() == "" or r[f].lower() == "nan") else np.nan
          for f in FEATURES] for r in rows],
        dtype=float,
    )
    y = np.array([int(float(r["ignited_next_step"])) for r in rows], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_test = int(round(test_fraction * n))
    test_idx = np.sort(idx[:n_test])
    train_idx = np.sort(idx[n_test:])
    train_mask = np.zeros(n, dtype=bool)
    train_mask[train_idx] = True

    # Impute missing moisture (303 raw, 300 after dedup) with the TRAIN median.
    moist_col = FEATURES.index("moisture")
    train_moist = X[train_idx, moist_col]
    train_moist = train_moist[np.isfinite(train_moist)]
    moisture_fill = float(np.median(train_moist))
    for col in range(X.shape[1]):
        missing_rows = ~np.isfinite(X[:, col])
        if missing_rows.any():
            if col == moist_col:
                X[missing_rows, col] = moisture_fill
                data["report"]["moisture_imputed_with_train_median"] = int(missing_rows.sum())
                data["report"]["rows_with_missing_moisture_dropped"] = 0
            else:
                X[missing_rows, col] = np.median(X[train_idx, col][np.isfinite(X[train_idx, col])])

    coef_raw, intercept_raw = fit_logistic(X[train_idx], y[train_idx])
    p_test = sigmoid(intercept_raw + X[test_idx] @ coef_raw)
    p_train = sigmoid(intercept_raw + X[train_idx] @ coef_raw)
    coefs = {name: float(c) for name, c in zip(FEATURES, coef_raw)}
    signs_ok = {
        "slope_deg_positive": coefs["slope_deg"] > 0,
        "wind_toward_target_ms_positive": coefs["wind_toward_target_ms"] > 0,
        "moisture_negative": coefs["moisture"] < 0,
        "fuel_density_positive": coefs["fuel_density"] > 0,
        "distance_m_negative": coefs["distance_m"] < 0,
    }
    return {
        "features": FEATURES,
        "intercept": float(intercept_raw),
        "coefficients": coefs,
        "moisture_fill_train_median": moisture_fill,
        "split": {
            "seed": seed,
            "test_fraction": test_fraction,
            "n_train": int(train_idx.size),
            "n_test": int(test_idx.size),
            "base_rate_train": float(y[train_idx].mean()),
            "base_rate_test": float(y[test_idx].mean()),
        },
        "holdout": {
            "roc_auc": float(roc_auc(y[test_idx], p_test)),
            "log_loss": float(log_loss(y[test_idx], p_test)),
            "brier": float(brier_score(y[test_idx], p_test)),
            "train_log_loss": float(log_loss(y[train_idx], p_train)),
            "calibration_bins": calibration_table(y[test_idx], p_test, 10),
        },
        "signs_ok": signs_ok,
        "data": data["report"],
    }


# ---------------------------------------------------------------------------
# CAL01 engine setup (engine orientation: rows flipped once)
# ---------------------------------------------------------------------------
def build_cal01_cfg(base_cfg: dict, model: str = "fitted",
                    burn_steps: int | None = None, logit_offset: float | None = None,
                    wind_speed_scale: float | None = None,
                    burn_steps_slope: float | None = None,
                    units: list[dict] | None = None,
                    max_steps: int = 72) -> dict:
    cfg = copy.deepcopy(base_cfg)
    cfg["repo_data"]["enabled"] = False
    cfg["layers"] = {}
    cfg["max_steps"] = int(max_steps)
    ign_r, ign_c = CAL01_IGNITION_CORE
    cfg["ignition"] = [[63 - ign_r, ign_c]]  # engine orientation
    cfg["weather"]["source"] = "core_packets"
    cfg["weather"]["scenario_id"] = "CAL01"
    cfg["weather"]["core_dir"] = "../data/core"
    cfg["weather"]["wind_shifts_enabled"] = False
    cfg["weather"]["moisture_daily_amplitude"] = 0.0
    cfg["weather"]["gust_std"] = 0.0
    cfg["spread"]["model"] = model
    if model == "fitted":
        f = cfg["spread"].setdefault("fitted", {})
        if burn_steps is not None:
            f["burn_steps"] = int(burn_steps)
        if logit_offset is not None:
            f["logit_offset"] = float(logit_offset)
        if wind_speed_scale is not None:
            f["wind_speed_scale"] = float(wind_speed_scale)
        if burn_steps_slope is not None:
            f["burn_steps_slope"] = float(burn_steps_slope)
    else:
        if burn_steps is not None:
            for row in cfg["fuel_table"].values():
                row["burn_steps"] = int(burn_steps)
    if units is not None:
        cfg["units"] = copy.deepcopy(units)
    return cfg


def cal01_state(cfg: dict, core_dir=None) -> dict:
    layers, _report = coredata.load_terrain(core_dir)
    flip = coredata.to_engine_orientation
    n = int(cfg["grid_size"])
    state = {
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
    }
    ws, wd, ms = weather_at(0, cfg)
    state["weather"] = {
        "t": 0,
        "wind_speed": float(ws),
        "wind_dir_deg": float(wd),
        "moisture_scale": float(ms),
    }
    return state


def truth_engine(cutoff: int, core_dir=None) -> dict:
    """Truth arrays at one cutoff in engine orientation."""
    tr = coredata.load_truth(core_dir=core_dir, cutoff=cutoff)
    return {k: coredata.to_engine_orientation(v).astype(int) for k, v in tr.items()}


def burnable_engine(core_dir=None) -> np.ndarray:
    layers, _ = coredata.load_terrain(core_dir)
    return coredata.to_engine_orientation(layers["burnable"]).astype(bool)


def ensemble_frames(cfg: dict, strategy_cls, seeds, max_steps: int = 72,
                    core_dir=None, state: dict | None = None) -> tuple[np.ndarray, list[dict]]:
    """Run one simulation per seed; return padded frames (n, steps+1, 64, 64)."""
    n = int(cfg["grid_size"])
    st = cal01_state(cfg, core_dir) if state is None else state
    frames = np.empty((len(seeds), max_steps + 1, n, n), dtype=np.int8)
    results = []
    for i, seed in enumerate(seeds):
        res = simulate(st, strategy_cls(), seed=int(seed), cfg=cfg)
        results.append(res)
        hist = res["fire_history"]
        frames[i, 0] = res["initial_fire_state"]
        if hist.shape[0]:
            t_hist = min(hist.shape[0], max_steps)
            frames[i, 1:t_hist + 1] = hist[:t_hist]
            if t_hist < max_steps:
                frames[i, t_hist + 1:] = hist[t_hist - 1]
        else:
            frames[i, 1:] = frames[i, 0]
    return frames, results


def ensemble_stats(frames: np.ndarray, cutoffs=CUTOFFS) -> dict:
    out = {}
    for c in cutoffs:
        burning = (frames[:, c] == BURNING)
        affected = burning | (frames[:, c] == BURNT)
        burning_prob = burning.mean(axis=0)
        affected_prob = affected.mean(axis=0)
        new3_prob = None
        new6_prob = None
        if c + 3 <= frames.shape[1] - 1:
            aff3 = (frames[:, c + 3] == BURNING) | (frames[:, c + 3] == BURNT)
            new3_prob = (aff3 & ~affected).mean(axis=0)
        if c + 6 <= frames.shape[1] - 1:
            aff6 = (frames[:, c + 6] == BURNING) | (frames[:, c + 6] == BURNT)
            new6_prob = (aff6 & ~affected).mean(axis=0)
        out[c] = {
            "burning_prob": burning_prob,
            "affected_prob": affected_prob,
            "new3_prob": new3_prob,
            "new6_prob": new6_prob,
            "burning_count": float(burning_prob.sum()),
            "affected_count": float(affected_prob.sum()),
            "new3_count": float(new3_prob.sum()) if new3_prob is not None else float("nan"),
            "new6_count": float(new6_prob.sum()) if new6_prob is not None else float("nan"),
        }
    return out


def evaluate_stats(stats: dict, burnable: np.ndarray, truth_fn) -> dict:
    """Compare ensemble stats against truth_fn(cutoff) in the same orientation."""
    rows = {}
    for c, s in stats.items():
        tr = truth_fn(c)
        bm = burnable.astype(bool)
        row = {
            "sim_burning_count": s["burning_count"],
            "truth_burning_count": float(tr["burning_now"].sum()),
            "sim_affected_count": s["affected_count"],
            "truth_affected_count": float(tr["affected_now"].sum()),
            "sim_new3_count": s["new3_count"],
            "truth_new3_count": float(tr["new_affected_3"].sum()),
            "sim_new6_count": s["new6_count"],
            "truth_new6_count": float(tr["new_affected_6"].sum()),
            "auc_burning": roc_auc(tr["burning_now"][bm], s["burning_prob"][bm]),
            "auc_affected": roc_auc(tr["affected_now"][bm], s["affected_prob"][bm]),
            "brier_affected": brier_score(tr["affected_now"][bm], s["affected_prob"][bm]),
        }
        if s["new3_prob"] is not None:
            row["auc_new3"] = roc_auc(tr["new_affected_3"][bm], s["new3_prob"][bm])
            row["brier_new3"] = brier_score(tr["new_affected_3"][bm], s["new3_prob"][bm])
        if s["new6_prob"] is not None:
            row["auc_new6"] = roc_auc(tr["new_affected_6"][bm], s["new6_prob"][bm])
            row["brier_new6"] = brier_score(tr["new_affected_6"][bm], s["new6_prob"][bm])
        rows[c] = row
    return rows


def tune_burn_and_offset(base_cfg: dict, core_dir=None, n_seeds: int = 12) -> dict:
    """Tune only burn_steps (K) and one global logit offset on CAL01."""
    burnable = burnable_engine(core_dir)
    truth = {c: truth_engine(c, core_dir) for c in (18, 30, 42)}
    train_seeds = list(range(n_seeds))

    def loss_for(k: int, offset: float) -> float:
        cfg = build_cal01_cfg(base_cfg, model="fitted", burn_steps=int(k),
                              logit_offset=float(offset), max_steps=42)
        frames, _ = ensemble_frames(cfg, NoOpStrategy, train_seeds, max_steps=42,
                                    core_dir=core_dir)
        stats = ensemble_stats(frames, cutoffs=(18, 30, 42))
        loss = 0.0
        for c in (18, 30, 42):
            s = stats[c]
            tr = truth[c]
            true_count = max(float(tr["affected_now"].sum()), 1.0)
            sim_count = max(float(s["affected_count"]), 1e-6)
            loss += float(np.log(sim_count / true_count) ** 2)
            bm = burnable
            loss += float(np.mean((s["affected_prob"][bm] - tr["affected_now"][bm]) ** 2))
        return loss

    best = None
    trials = []
    for k in (3, 4, 5, 6, 7, 8, 10):
        for offset in (-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5):
            loss = loss_for(k, offset)
            trials.append({"burn_steps": int(k), "logit_offset": float(offset), "loss": loss})
            if best is None or loss < best["loss"]:
                best = {"burn_steps": int(k), "logit_offset": float(offset), "loss": loss}
    # Refine the offset around the best K.
    k_best = best["burn_steps"]
    centre = best["logit_offset"]
    for delta in (-0.25, 0.25):
        offset = round(centre + delta, 2)
        loss = loss_for(k_best, offset)
        trials.append({"burn_steps": int(k_best), "logit_offset": float(offset), "loss": loss})
        if loss < best["loss"]:
            best = {"burn_steps": int(k_best), "logit_offset": float(offset), "loss": loss}
    return {"best": best, "n_train_seeds": n_seeds, "loss": "sum log-count-ratio^2 + sum Brier(affected)", "trials": trials}


def tune_fitted_extra(base_cfg: dict, cutoffs, core_dir=None, n_seeds: int = 12,
                      wind_scales=(0.85, 0.90, 0.95, 1.0),
                      burn_slopes=(0.0, 0.01, 0.015, 0.02, 0.025, 0.03)) -> dict:
    """Tune the two extra fitted parameters on the given CAL01 cutoffs.

    burn_steps=4 and logit_offset=0.0 are kept from the earlier tuning.
    The two extra parameters are wind_speed_scale (multiplier on wind speed)
    and burn_steps_slope (K(t) = round(4 + slope * t)).
    """
    cutoffs = list(cutoffs)
    burnable = burnable_engine(core_dir)
    truth = {c: truth_engine(c, core_dir) for c in cutoffs}
    seeds = list(range(n_seeds))
    max_steps = max(cutoffs)

    def loss_for(ws_scale: float, b_slope: float) -> float:
        cfg = build_cal01_cfg(
            base_cfg, model="fitted", burn_steps=4, logit_offset=0.0,
            wind_speed_scale=float(ws_scale), burn_steps_slope=float(b_slope),
            max_steps=max_steps,
        )
        frames, _ = ensemble_frames(cfg, NoOpStrategy, seeds, max_steps=max_steps,
                                    core_dir=core_dir)
        stats = ensemble_stats(frames, cutoffs=tuple(cutoffs))
        loss = 0.0
        for c in cutoffs:
            s = stats[c]
            tr = truth[c]
            true_count = max(float(tr["affected_now"].sum()), 1.0)
            sim_count = max(float(s["affected_count"]), 1e-6)
            loss += float(np.log(sim_count / true_count) ** 2)
            loss += float(np.mean(
                (s["affected_prob"][burnable] - tr["affected_now"][burnable]) ** 2
            ))
        return loss

    trials = []
    best = None
    for ws_scale in wind_scales:
        for b_slope in burn_slopes:
            loss = loss_for(ws_scale, b_slope)
            trial = {
                "burn_steps": 4,
                "logit_offset": 0.0,
                "wind_speed_scale": float(ws_scale),
                "burn_steps_slope": float(b_slope),
                "loss": float(loss),
            }
            trials.append(trial)
            if best is None or loss < best["loss"]:
                best = dict(trial)
    return {
        "best": best,
        "cutoffs": cutoffs,
        "n_train_seeds": n_seeds,
        "loss": "sum log-count-ratio^2 + sum Brier(affected)",
        "grid": {
            "wind_speed_scale": [float(v) for v in wind_scales],
            "burn_steps_slope": [float(v) for v in burn_slopes],
        },
        "trials": trials,
    }


def rescale_to_total(p: np.ndarray, target: float, mask: np.ndarray) -> np.ndarray:
    """Rescale probabilities by one monotone factor so the total matches target.

    Uses p_hybrid = min(1, s * p) and finds s by bisection. Outside ``mask``
    the result is zero. Ranking is kept where probabilities are below 1.
    """
    p = np.asarray(p, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    out = np.zeros_like(p)
    vals = np.clip(p[mask], 0.0, 1.0)
    target = float(max(0.0, target))
    if vals.size == 0 or target <= 0.0:
        return out
    if vals.max() <= 0.0:
        return out
    if target >= vals.size:
        out[mask] = 1.0
        return out
    lo, hi = 0.0, 1.0
    while float(np.clip(hi * vals, 0.0, 1.0).sum()) < target and hi < 1e9:
        hi *= 2.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        total = float(np.clip(mid * vals, 0.0, 1.0).sum())
        if total < target:
            lo = mid
        else:
            hi = mid
    out[mask] = np.clip(0.5 * (lo + hi) * vals, 0.0, 1.0)
    return out


def hybrid_evaluation(tuned_stats: dict, rows_by_model: dict,
                      truth: dict, burnable: np.ndarray,
                      cutoffs=CUTOFFS) -> list[dict]:
    """Tuned fitted ranking rescaled to fire_sim's expected count per target.

    All probability maps and truth here are in the engine orientation. The
    target total is fire_sim's stored expected count for the same cutoff and
    target, so orientation does not affect the scalar target.
    """
    specs = (
        ("affected_now", "affected_prob", "sim_affected_count", "auc_affected", "brier_affected"),
        ("new_affected_3", "new3_prob", "sim_new3_count", "auc_new3", "brier_new3"),
        ("new_affected_6", "new6_prob", "sim_new6_count", "auc_new6", "brier_new6"),
    )
    out = []
    for c in cutoffs:
        tr = truth[c]
        for truth_key, prob_key, count_key, auc_key, brier_key in specs:
            y = np.asarray(tr[truth_key]).astype(int)[burnable]
            truth_count = float(y.sum())
            fs_row = rows_by_model["fire_sim"][str(c)]
            target = float(fs_row[count_key])
            for model_name in ("fitted", "fire_sim", "tuned_fitted"):
                rows = rows_by_model[model_name]
                r = rows[str(c)] if str(c) in rows else rows[c]
                pred_count = float(r[count_key])
                out.append({
                    "cutoff": c,
                    "target": truth_key,
                    "model": model_name,
                    "truth_count": truth_count,
                    "pred_count": pred_count,
                    "count_error_pct": 100.0 * (pred_count - truth_count) / truth_count if truth_count else float("nan"),
                    "auc": float(r.get(auc_key, float("nan"))),
                    "brier": float(r.get(brier_key, float("nan"))),
                })
            tuned_prob = tuned_stats[c][prob_key]
            if tuned_prob is None:
                continue
            p_hyb = rescale_to_total(np.asarray(tuned_prob), target, burnable)
            pred_count = float(p_hyb[burnable].sum())
            out.append({
                "cutoff": c,
                "target": truth_key,
                "model": "hybrid",
                "truth_count": truth_count,
                "pred_count": pred_count,
                "count_error_pct": 100.0 * (pred_count - truth_count) / truth_count if truth_count else float("nan"),
                "auc": roc_auc(y, p_hyb[burnable]),
                "brier": brier_score(y, p_hyb[burnable]),
            })
    return out


def diagnose_late_undershoot(base_cfg: dict, baseline_eval: dict,
                             baseline_rows: dict, fs_eval: dict,
                             core_dir=None) -> dict:
    """Numbers for diagnosis items (a)-(e) of the late undershoot."""
    stats = baseline_eval["stats"]
    frames = baseline_eval["frames"]
    results = baseline_eval["results"]
    ws, wd, wrep = coredata.load_weather_packets(
        core_dir=core_dir, scenario="CAL01", n_steps=73
    )
    cfg = build_cal01_cfg(base_cfg, model="fitted", burn_steps=4, logit_offset=0.0,
                          wind_speed_scale=1.0, burn_steps_slope=0.0, max_steps=72)
    engine_ws = []
    engine_wd = []
    for t in range(73):
        sws, swd, _ = weather_at(t, cfg)
        engine_ws.append(float(sws))
        engine_wd.append(float(swd))
    sim_used = results[0].get("weather_used", []) if results else []
    sim_diff_s = max((abs(u["wind_speed"] - ws[u["t"]]) for u in sim_used), default=0.0)
    sim_diff_d = max(
        (abs(((u["wind_dir_from_deg"] - wd[u["t"]] + 180.0) % 360.0) - 180.0) for u in sim_used),
        default=0.0,
    )
    steps = []
    for t in range(73):
        steps.append({
            "t": t,
            "clean_speed_ms": float(ws[t]),
            "clean_dir_from_deg": float(wd[t]),
            "engine_speed_ms": engine_ws[t],
            "engine_dir_from_deg": engine_wd[t],
        })
    shifts = []
    for t in range(1, 73):
        d = abs(((wd[t] - wd[t - 1] + 180.0) % 360.0) - 180.0)
        if d >= 30.0:
            shifts.append({
                "from_step": t - 1,
                "to_step": t,
                "speed_from_ms": float(ws[t - 1]),
                "speed_to_ms": float(ws[t]),
                "dir_from_deg": float(wd[t - 1]),
                "dir_to_deg": float(wd[t]),
                "dir_change_deg": float(d),
            })
    blocks = {
        "0_41": (0, 42), "42_53": (42, 54), "54_65": (54, 66), "66_72": (66, 73)
    }
    mean_speed = {k: float(ws[a:b].mean()) for k, (a, b) in blocks.items()}
    mean_dir = {k: float(wd[a:b].mean()) for k, (a, b) in blocks.items()}

    truth = {c: truth_engine(c, core_dir) for c in CUTOFFS}
    growth = {
        "truth_affected": {str(c): float(truth[c]["affected_now"].sum()) for c in CUTOFFS},
        "sim_affected": {str(c): float(stats[c]["affected_count"]) for c in CUTOFFS},
        "intervals": [],
        "sim_per_step_affected": {},
    }
    for i in range(1, len(CUTOFFS)):
        c0, c1 = CUTOFFS[i - 1], CUTOFFS[i]
        t0 = growth["truth_affected"][str(c0)]
        t1 = growth["truth_affected"][str(c1)]
        s0 = growth["sim_affected"][str(c0)]
        s1 = growth["sim_affected"][str(c1)]
        growth["intervals"].append({
            "from": c0, "to": c1,
            "truth_growth_cells": t1 - t0,
            "truth_per_step": (t1 - t0) / (c1 - c0),
            "sim_growth_cells": s1 - s0,
            "sim_per_step": (s1 - s0) / (c1 - c0),
        })
    for t in range(73):
        aff = (frames[:, t] == BURNING) | (frames[:, t] == BURNT)
        growth["sim_per_step_affected"][str(t)] = float(aff.sum(axis=(1, 2)).mean())

    burning = {}
    for c in CUTOFFS:
        tb = int(truth[c]["burning_now"].sum())
        ta = int(truth[c]["affected_now"].sum())
        sb = float(stats[c]["burning_count"])
        sa = float(stats[c]["affected_count"])
        fs_r = fs_eval.get("rows", {}).get(str(c)) if fs_eval else None
        burning[str(c)] = {
            "truth_burning": tb,
            "sim_burning": sb,
            "sim_to_truth_ratio": sb / tb if tb else float("nan"),
            "truth_affected": ta,
            "sim_affected": sa,
            "truth_burning_over_affected": tb / ta if ta else float("nan"),
            "sim_burning_over_affected": sb / sa if sa else float("nan"),
            "fire_sim_burning": float(fs_r["sim_burning_count"]) if fs_r else None,
        }

    # (d) imputation and moisture: recompute raw missing masks from terrain.csv.
    layers, trep = coredata.load_terrain(core_dir)
    flip = coredata.to_engine_orientation
    burnable = flip(layers["burnable"]).astype(bool)
    fd = flip(layers["fuel_density"]).astype(float)
    mo = flip(layers["moisture"]).astype(float)
    rows_raw = coredata._read_csv(coredata.resolve_core_dir(core_dir) / "core_reference" / "terrain.csv")
    seen = set()
    uniq = []
    for row in rows_raw:
        key = tuple(sorted(row.items()))
        if key in seen:
            continue
        seen.add(key)
        uniq.append(row)
    imp_fuel = np.zeros((64, 64), dtype=bool)
    imp_moist = np.zeros((64, 64), dtype=bool)
    for row in uniq:
        rr, cc = coredata.cell_id_to_row_col(row["cell_id"])
        er, ec = 63 - rr, cc
        if coredata._to_float(row["fuel_density"]) == -999.0:
            imp_fuel[er, ec] = True
        if not np.isfinite(coredata._to_float(row.get("fuel_moisture"))):
            imp_moist[er, ec] = True
    imputation = {
        "imputed_fuel_density": int(trep["imputed_fuel_density"]),
        "imputed_moisture": int(trep["imputed_moisture"]),
        "fuel_imputed_burnable": int((imp_fuel & burnable).sum()),
        "moisture_imputed_burnable": int((imp_moist & burnable).sum()),
        "land_cover_medians": trep["land_cover_medians"],
        "terrain_fuel_mean": float(fd[burnable].mean()),
        "terrain_moisture_mean": float(mo[burnable].mean()),
        "imputation_groups": {},
    }
    fit = fit_on_transitions(core_dir)
    trans = _read_transitions(core_dir)["rows"]
    tmo = np.array([float(r["moisture"]) for r in trans if r["moisture"].strip() not in ("", "nan")])
    tfd = np.array([float(r["fuel_density"]) for r in trans if r["fuel_density"].strip() not in ("", "nan")])
    imputation["transition_moisture_mean"] = float(tmo.mean())
    imputation["transition_moisture_median"] = float(np.median(tmo))
    imputation["transition_fuel_mean"] = float(tfd.mean())
    imputation["transition_fuel_median"] = float(np.median(tfd))
    for c in (54, 66):
        tr = truth[c]
        s_aff = stats[c]["affected_prob"]
        groups = {}
        for name, mask in (
            ("fuel_imputed", imp_fuel & burnable),
            ("moisture_imputed", imp_moist & burnable),
            ("other", ~(imp_fuel | imp_moist) & burnable),
        ):
            if mask.any():
                groups[name] = {
                    "n_cells": int(mask.sum()),
                    "truth_affected_rate": float(tr["affected_now"][mask].mean()),
                    "sim_mean_probability": float(s_aff[mask].mean()),
                }
        imputation["imputation_groups"][str(c)] = groups

    fs_coefs = fs_eval.get("model_raw_coefficients") if fs_eval else None
    fire_sim_diff = {
        "fitted_coefficients": fit["coefficients"],
        "fitted_intercept": fit["intercept"],
        "fire_sim_raw_coefficients": fs_coefs,
        "fire_sim_raw_intercept": fs_eval.get("model_raw_intercept") if fs_eval else None,
        "fire_sim_params": fs_eval.get("params") if fs_eval else None,
        "fitted_baseline_params": {
            "burn_steps": 4, "logit_offset": 0.0,
            "wind_speed_scale": 1.0, "burn_steps_slope": 0.0,
        },
    }
    return {
        "weather": {
            "steps": steps,
            "shifts": shifts,
            "mean_speed_by_block": mean_speed,
            "mean_dir_by_block": mean_dir,
            "max_abs_speed_diff_engine_vs_clean": max(abs(engine_ws[t] - ws[t]) for t in range(73)),
            "max_abs_dir_diff_engine_vs_clean": max(abs(((engine_wd[t] - wd[t] + 180.0) % 360.0) - 180.0) for t in range(73)),
            "sim_weather_used_max_speed_diff": float(sim_diff_s),
            "sim_weather_used_max_dir_diff": float(sim_diff_d),
            "event_steps_present": wrep["event_steps_present"],
            "steps_forward_filled": wrep["steps_forward_filled"],
            "steps_leading_filled": wrep["steps_leading_filled"],
            "packet_delay_steps_max": wrep["packet_delay_steps_max"],
            "packets_with_delay_gt0": wrep["packets_with_delay_gt0"],
        },
        "growth": growth,
        "burning": burning,
        "imputation": imputation,
        "fire_sim_differences": fire_sim_diff,
    }


def forecast_checkpoint_eval(n_runs: int = 200, seed: int = 0,
                             core_dir=None, output_dir=None) -> dict:
    """Run forecast_checkpoint.forecast for each CAL01 cutoff and score it."""
    from forecast_checkpoint import forecast  # noqa: PLC0415

    out_dir = Path(output_dir) if output_dir is not None else (OUTPUTS / "forecasts")
    layers, _ = coredata.load_terrain(core_dir)
    burnable_core = np.asarray(layers["burnable"]).astype(bool)
    rows = {}
    for c in CUTOFFS:
        res = forecast("CAL01", int(c), start_state=None, n_runs=n_runs,
                       seed=seed, core_dir=core_dir, output_dir=out_dir)
        tr = coredata.load_truth(core_dir=core_dir, scenario="CAL01", cutoff=int(c))
        mask = burnable_core & ~tr["affected_now"].astype(bool)
        row = {
            "runtime_seconds": float(res["runtime_seconds"]),
            "n_runs": int(n_runs),
            "csv_path": str(res["csv_path"]),
            "shape": list(res["p_new_3"].shape),
            "eval_cells": int(mask.sum()),
            "start_state_matches_truth_burning": bool(np.array_equal(
                res["p_burning_now"].astype(bool), tr["burning_now"].astype(bool))),
            "start_state_matches_truth_affected": bool(np.array_equal(
                res["p_affected_now"].astype(bool), tr["affected_now"].astype(bool))),
        }
        for horizon, truth_key, prob_key in (
            (3, "new_affected_3", "p_new_3"),
            (6, "new_affected_6", "p_new_6"),
        ):
            y = np.asarray(tr[truth_key]).astype(int)[mask]
            p = np.asarray(res[prob_key])[mask]
            row[f"horizon_{horizon}"] = {
                "truth_new_count": int(y.sum()),
                "sum_prob": float(p.sum()),
                "auc": roc_auc(y, p),
                "brier": brier_score(y, p),
            }
        rows[str(c)] = row
    return {"n_runs": int(n_runs), "seed": int(seed), "rows": rows}


def fire_sim_comparison(core_dir=None, n_seeds: int = 30, max_steps: int = 72,
                        cutoffs=CUTOFFS) -> dict | None:
    """Run the existing src/core/fire_sim.py simulator with its saved params."""
    old_cwd = os.getcwd()
    try:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        # The saved joblib model was pickled with numpy 2 (module numpy._core).
        # On numpy 1.x, alias numpy._core to numpy.core so it can load.
        if int(np.__version__.split(".")[0]) < 2:
            import numpy.core as _core  # noqa: PLC0415
            import numpy.core.multiarray as _ma  # noqa: PLC0415
            import numpy.core.numeric as _num  # noqa: PLC0415
            import numpy.core._multiarray_umath as _um  # noqa: PLC0415
            sys.modules.setdefault("numpy._core", _core)
            sys.modules.setdefault("numpy._core.multiarray", _ma)
            sys.modules.setdefault("numpy._core.numeric", _num)
            sys.modules.setdefault("numpy._core._multiarray_umath", _um)
        os.chdir(str(REPO_ROOT))
        import warnings  # noqa: PLC0415
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Trying to unpickle")
            from src.core import fire_sim as fs  # noqa: PLC0415
        # sklearn 1.5 removed LogisticRegression.multi_class; older pickles
        # need it for predict_proba. "ovr" matches the old binary default.
        # Patch both the fire_sim cached model and the spread_model cache.
        if not hasattr(fs._LR, "multi_class"):
            fs._LR.multi_class = "ovr"
        from src.core import spread_model as sm  # noqa: PLC0415
        cached_model = sm.load_model()
        cached_lr = cached_model.named_steps["model"]
        if not hasattr(cached_lr, "multi_class"):
            cached_lr.multi_class = "ovr"
        fs_coef = np.asarray(fs._LR.coef_, dtype=float).ravel()
        fs_scale = np.asarray(fs._SCALER.scale_, dtype=float)
        fs_mean = np.asarray(fs._SCALER.mean_, dtype=float)
        fs_raw_coefs = {name: float(c) for name, c in zip(FEATURES, fs_coef / fs_scale)}
        fs_raw_intercept = float(
            float(np.asarray(fs._LR.intercept_).ravel()[0])
            - float(np.sum(fs_coef * fs_mean / fs_scale))
        )
        warnings.filterwarnings("ignore", message="X does not have valid feature names")
        warnings.filterwarnings("ignore", message="Trying to unpickle")
        params_path = REPO_ROOT / "models" / "fire_sim_params.json"
        params = json.loads(params_path.read_text(encoding="utf-8"))
        layers, _ = coredata.load_terrain(core_dir)
        fs_layers = {
            "elevation": np.asarray(layers["elevation"], dtype=float),
            "burnable": np.asarray(layers["burnable"]).astype(int),
            "fuel_density": np.asarray(layers["fuel_density"], dtype=float),
            "moisture": np.asarray(layers["moisture"], dtype=float),
        }
        ws, wd, _rep = coredata.load_weather_packets(
            core_dir=core_dir, scenario="CAL01", n_steps=max_steps + 1
        )
        t0 = time.perf_counter()
        logits = fs.precompute_logits(
            ws[:max_steps + 1], wd[:max_steps + 1], fs_layers,
            wind_scale=float(params["wind_scale"]),
        )
        t1 = time.perf_counter()
        res = fs.run_simulation(
            n_runs=n_seeds, max_step=max_steps, wind_speed=ws, wind_dir=wd,
            layers=fs_layers, K=int(params["K"]),
            logit_offset=float(params["logit_offset"]),
            wind_scale=float(params["wind_scale"]),
            seed=INITIAL_IGNITION_SEED, record_steps=list(cutoffs), logits=logits,
        )
        t2 = time.perf_counter()
    except Exception as exc:  # noqa: BLE001 - missing optional deps or model
        return {"error": f"{type(exc).__name__}: {exc}"}
    finally:
        os.chdir(old_cwd)

    # Build stats-like dict and compare in CORE orientation (fire_sim is core).
    stats = {}
    for c in cutoffs:
        stats[c] = {
            "burning_prob": np.asarray(res["burning"].get(c), dtype=float),
            "affected_prob": np.asarray(res["affected"].get(c), dtype=float),
            "new3_prob": np.asarray(res["new_affected_3"].get(c), dtype=float)
            if c in res["new_affected_3"] else None,
            "new6_prob": np.asarray(res["new_affected_6"].get(c), dtype=float)
            if c in res["new_affected_6"] else None,
        }
        stats[c]["burning_count"] = float(stats[c]["burning_prob"].sum())
        stats[c]["affected_count"] = float(stats[c]["affected_prob"].sum())
        stats[c]["new3_count"] = float(stats[c]["new3_prob"].sum()) if stats[c]["new3_prob"] is not None else float("nan")
        stats[c]["new6_count"] = float(stats[c]["new6_prob"].sum()) if stats[c]["new6_prob"] is not None else float("nan")
    burnable_core = np.asarray(layers["burnable"]).astype(bool)
    truth_core_fn = lambda c: coredata.load_truth(core_dir=core_dir, cutoff=c)  # noqa: E731
    # evaluate_stats expects truth in the same orientation; use core truth and core burnable.
    rows = evaluate_stats(stats, burnable_core, truth_core_fn)
    return {
        "params": params,
        "model_raw_coefficients": fs_raw_coefs,
        "model_raw_intercept": fs_raw_intercept,
        "n_seeds": n_seeds,
        "max_step": max_steps,
        "runtime_seconds_precompute_logits": t1 - t0,
        "runtime_seconds_run_simulation": t2 - t1,
        "runtime_seconds_total": t2 - t0,
        "rows": {str(k): v for k, v in rows.items()},
        "stats": stats,
    }


def engine_model_stats(base_cfg: dict, model: str, burn_steps: int | None,
                       logit_offset: float | None, strategy_cls, seeds,
                       max_steps: int = 72, core_dir=None,
                       units: list[dict] | None = None,
                       wind_speed_scale: float | None = None,
                       burn_steps_slope: float | None = None) -> dict:
    t0 = time.perf_counter()
    cfg = build_cal01_cfg(base_cfg, model=model, burn_steps=burn_steps,
                          logit_offset=logit_offset, max_steps=max_steps, units=units,
                          wind_speed_scale=wind_speed_scale,
                          burn_steps_slope=burn_steps_slope)
    frames, results = ensemble_frames(cfg, strategy_cls, seeds, max_steps=max_steps,
                                      core_dir=core_dir)
    elapsed = time.perf_counter() - t0
    stats = ensemble_stats(frames, cutoffs=CUTOFFS)
    burnable = burnable_engine(core_dir)
    rows = evaluate_stats(stats, burnable, lambda c: truth_engine(c, core_dir))
    return {
        "rows": rows,
        "runtime_seconds": elapsed,
        "results": results,
        "stats": stats,
        "frames": frames,
        "frames_shape": list(frames.shape),
    }


def truth_grid_arrays(core_dir=None) -> dict:
    """Engine-orientation truth arrays for every cutoff."""
    return {c: truth_engine(c, core_dir) for c in CUTOFFS}


def unit_run_summary(base_cfg: dict, model: str, burn_steps: int, logit_offset: float,
                     unit_source: str, core_dir=None, seeds=range(30),
                     wind_speed_scale: float | None = None,
                     burn_steps_slope: float | None = None) -> dict:
    """NoOp and NearestBurning on CAL01 with the official (or default) units."""
    if unit_source == "resources_csv":
        path = REPO_ROOT / "data" / "core" / "core_reference" / "resources.csv"
        units = coredata.units_from_resources(
            path,
            time_step_minutes=float(base_cfg.get("time_step_minutes", 10)),
            cell_size_m=float(base_cfg.get("cell_size_m", 100)),
            orientation="engine",
        )
    else:
        units = copy.deepcopy(base_cfg["units"])
    out = {"unit_source": unit_source, "units": units, "strategies": {}}
    for name, cls in (("none", NoOpStrategy), ("nearest", NearestBurningStrategy)):
        cfg = build_cal01_cfg(base_cfg, model=model, burn_steps=burn_steps,
                              logit_offset=logit_offset, units=units, max_steps=72,
                              wind_speed_scale=wind_speed_scale,
                              burn_steps_slope=burn_steps_slope)
        t0 = time.perf_counter()
        frames, results = ensemble_frames(cfg, cls, list(seeds), max_steps=72,
                                          core_dir=core_dir)
        elapsed = time.perf_counter() - t0
        burned = np.array([float(r["burned_area_cells"]) for r in results])
        affected_final = np.array([float(((r["fire_history"][-1] == BURNING) | (r["fire_history"][-1] == BURNT)).sum()) if r["fire_history"].size else 0.0 for r in results])
        containment = [r["containment_step"] for r in results]
        contained = [int(c) for c in containment if c is not None]
        resources = np.array([float(r["resources_used_total"]) for r in results])
        distance = np.array([float(r["distance_travelled_total"]) for r in results])
        units_used = []
        for r in results:
            used = {u for u, v in (r["resources_used_per_unit"] or {}).items() if int(v) > 0}
            units_used.append(len(used))
        out["strategies"][name] = {
            "n_seeds": len(results),
            "burned_area_cells_mean": float(burned.mean()),
            "burned_area_cells_std": float(burned.std(ddof=1)) if burned.size > 1 else 0.0,
            "final_affected_cells_mean": float(affected_final.mean()),
            "containment_step_mean": float(np.mean(contained)) if contained else -1.0,
            "contained_runs": int(len(contained)),
            "containment_steps": containment,
            "resources_used_mean": float(resources.mean()),
            "resources_used_std": float(resources.std(ddof=1)) if resources.size > 1 else 0.0,
            "distance_travelled_mean": float(distance.mean()),
            "units_used_mean": float(np.mean(units_used)),
            "runtime_seconds": elapsed,
        }
    return out


def forecast_hook_check(base_cfg: dict, burn_steps: int, logit_offset: float,
                        n_runs: int = 30, core_dir=None,
                        wind_speed_scale: float | None = None,
                        burn_steps_slope: float | None = None) -> dict:
    """Mid-fire burn_probability from the truth state at each cutoff."""
    cfg = build_cal01_cfg(base_cfg, model="fitted", burn_steps=burn_steps,
                          logit_offset=logit_offset, max_steps=72,
                          wind_speed_scale=wind_speed_scale,
                          burn_steps_slope=burn_steps_slope)
    base_state = cal01_state(cfg, core_dir)
    burnable = burnable_engine(core_dir)
    rows = {}
    for c in CUTOFFS:
        tr = truth_engine(c, core_dir)
        state = copy_state(base_state)
        fs = np.zeros((64, 64), dtype=np.int8)
        burning = tr["burning_now"].astype(bool)
        affected = tr["affected_now"].astype(bool)
        fs[burning] = BURNING
        fs[affected & ~burning] = BURNT
        bt = np.zeros((64, 64), dtype=np.int32)
        dur = fitted_burn_steps_at(cfg, int(c))
        bt[burning] = int(dur if dur is not None else burn_steps)
        state["fire_state"] = fs
        state["burn_timer"] = bt
        ws, wd, ms = weather_at(c, cfg)
        state["weather"] = {
            "t": int(c),
            "wind_speed": float(ws),
            "wind_dir_deg": float(wd),
            "moisture_scale": float(ms),
        }
        mask = burnable & ~affected  # cells that can be newly affected
        row = {"start_t": int(c), "n_runs": int(n_runs)}
        for horizon, truth_key in ((3, "new_affected_3"), (6, "new_affected_6")):
            t0 = time.perf_counter()
            prob = burn_probability(state, cfg, n_runs=n_runs,
                                    horizon_steps=horizon, seed=5000)
            row[f"runtime_{horizon}"] = time.perf_counter() - t0
            y = tr[truth_key].astype(int)[mask]
            p = prob[mask]
            row[f"horizon_{horizon}"] = {
                "shape": list(prob.shape),
                "min": float(prob.min()),
                "max": float(prob.max()),
                "sum_prob": float(prob.sum()),
                "n_eval_cells": int(mask.sum()),
                "truth_new_count": int(y.sum()),
                "auc": roc_auc(y, p),
                "brier": brier_score(y, p),
            }
        rows[str(c)] = row
    return {"n_runs": n_runs, "rows": rows}


# ---------------------------------------------------------------------------
# Report writing
# ---------------------------------------------------------------------------
def _fmt(value, digits=3):
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "n/a"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return f"{float(value):.{digits}f}"


def write_report(results: dict, path: Path = OUTPUTS / "core_calibration.md") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fit = results["fit"]
    dq = results["data_quality"]
    cal = results["calibration"]
    compare = results["comparison"]
    units = results["official_units"]
    hook = results["forecast_hook"]
    lines: list[str] = []
    add = lines.append

    add("# CORE calibration report: fitted spread model on CAL01")
    add("")
    add("Generated by `fireline/calibrate_core.py`. Values are saved in")
    add("`fireline/outputs/core_calibration.json`.")
    add("")
    add("## 1. Existing fire_sim (commits 10f3ceb, f98ff83)")
    add("")
    add("- Spread function: `src/core/fire_sim.py::run_simulation` (vectorised")
    add("  stochastic cellular automaton). For each burning neighbour it uses")
    add("  `src/core/spread_model.py::predict_spread_prob`, which loads")
    add("  `models/spread_model.joblib` (scikit-learn Pipeline: StandardScaler +")
    add("  LogisticRegression trained on `historical_transitions.csv`).")
    add("- Inputs per neighbour: fuel_density, moisture, slope_deg (uphill ")
    add("  positive), wind_toward_target_ms (wind projected on the source->target ")
    add("  direction) and distance_m (100 or 141.42).")
    add("- Parameters: `models/fire_sim_params.json`: K (burn duration) = 5,")
    add("  logit_offset = 0.0, wind_scale = 0.5. Other model coefficients come")
    add("  from the joblib pipeline.")
    add("- Calibration: `src/core/calibrate_cal01.py` searched K 4..12, logit")
    add("  offset -2..2 and wind_scale 0.5..2.0 on CAL01 cutoffs 18/30/42, 40")
    add("  seeds per trial, loss = sum of squared log count ratios + Brier")
    add("  (affected_now). Hold-out cutoffs 54/66 with 200 seeds. It ignores")
    add("  `available_step` (offline calibration wind only).")
    fs = results.get("fire_sim")
    if fs and "error" not in fs:
        add(f"- Measured runtime here ({fs['n_seeds']} seeds, {fs['max_step']} steps, 64x64):")
        add(f"  precompute logits {fs['runtime_seconds_precompute_logits']:.2f} s,")
        add(f"  run_simulation {fs['runtime_seconds_run_simulation']:.2f} s,")
        add(f"  total {fs['runtime_seconds_total']:.2f} s.")
    elif fs:
        add(f"- Measured runtime: could not run fire_sim here: {fs['error']}.")
    add("- Reuse: the new fitted backend reuses the same five features and the")
    add("  same neighbour offsets / noisy-or combination, but replaces the")
    add("  sklearn pipeline with numpy coefficients saved in `config.yaml`.")
    add("")

    add("## 2. Data quality report (`sim/coredata.py`)")
    add("")
    add("### Terrain")
    add("")
    add("| Item | Count / value |")
    add("|---|---|")
    for key, value in dq["terrain"].items():
        add(f"| {key} | {value} |")
    add("")
    add("Cell mapping verified: `cell_id Cnnnn = row*64+col`, `x_m = col*100`,")
    add("`y_m = row*100` (0 mismatches). Layers are built in CORE orientation")
    add("(row 0 = south, +row north). The engine uses row 0 = north, so the")
    add("calibration flips rows once with `to_engine_orientation` (np.flipud).")
    add("")
    add("### Weather packets (CAL01)")
    add("")
    add("| Item | Count / value |")
    add("|---|---|")
    for key, value in dq["weather"].items():
        if key == "event_steps_present":
            value = f"{len(value)} steps: {value}"
        add(f"| {key} | {value} |")
    add("")
    add("Weather rule: keep the scenario rows, drop duplicate packet_ids, convert")
    add("km/h -> m/s, reject speed < 0 or > 30 m/s and direction outside 0..360,")
    add("take the circular median across stations per event step, use only packets")
    add("with `available_step <= current step`, and forward-fill gaps.")
    add(f"If out-of-range directions were wrapped (mod 360) instead of dropped,")
    add(f"the direction changes on {dq['weather'].get('wrap_steps_direction_changed_gt_1deg', 0)}")
    add(f"steps (max {_fmt(dq['weather'].get('wrap_max_abs_direction_diff_deg'), 2)} deg,")
    add(f"mean {_fmt(dq['weather'].get('wrap_mean_abs_direction_diff_deg'), 2)} deg).")
    add("")

    add("## 3. Fitted ignition model (numpy logistic regression)")
    add("")
    add("| Item | Value |")
    add("|---|---|")
    add(f"| Rows raw / clean | {fit['data']['rows_raw']} / {fit['data']['rows_clean']} |")
    add(f"| Exact duplicates dropped | {fit['data']['exact_duplicates_dropped']} |")
    add(f"| Missing moisture (raw / after dedup) | {fit['data']['missing_moisture_raw']} / {fit['data']['missing_moisture_after_dedup']} |")
    add(f"| Moisture handling | imputed with train median {_fmt(fit['moisture_fill_train_median'], 4)} (not dropped) |")
    add(f"| Split (seed {fit['split']['seed']}) | {fit['split']['n_train']} train / {fit['split']['n_test']} test (20%) |")
    add(f"| Base rate train / test | {_fmt(fit['split']['base_rate_train'], 4)} / {_fmt(fit['split']['base_rate_test'], 4)} |")
    add(f"| Hold-out ROC-AUC | {_fmt(fit['holdout']['roc_auc'], 4)} |")
    add(f"| Hold-out log-loss | {_fmt(fit['holdout']['log_loss'], 4)} |")
    add(f"| Hold-out Brier | {_fmt(fit['holdout']['brier'], 4)} |")
    add("")
    add("Coefficients (raw feature units):")
    add("")
    add("| Feature | Coefficient | Sign check |")
    add("|---|---|---|")
    add(f"| intercept | {fit['intercept']:.6f} | - |")
    sign_map = {
        "fuel_density": "fuel_density_positive",
        "moisture": "moisture_negative",
        "slope_deg": "slope_deg_positive",
        "wind_toward_target_ms": "wind_toward_target_ms_positive",
        "distance_m": "distance_m_negative",
    }
    for name in FEATURES:
        ok = fit["signs_ok"].get(sign_map[name])
        add(f"| {name} | {fit['coefficients'][name]:.6f} | {'PASS' if ok else 'FAIL'} |")
    add("")
    add("Calibration on the 20% hold-out (10 quantile probability bins):")
    add("")
    add("| Bin | Count | Pred mean | Actual rate | Gap | p range |")
    add("|---|---|---|---|---|---|")
    for row in fit["holdout"]["calibration_bins"]:
        add(f"| {row['bin']} | {row['count']} | {row['pred_mean']:.4f} | {row['actual_rate']:.4f} | {row['gap']:+.4f} | {row['p_min']:.4f}-{row['p_max']:.4f} |")
    add("")

    add("## 4. CAL01 calibration (fitted, final refit on all cutoffs)")
    add("")
    tbest = cal["tuning"]["best"]
    add(f"- Final tuned values: burn_steps={tbest['burn_steps']}, "
        f"logit_offset={tbest['logit_offset']}, "
        f"wind_speed_scale={tbest.get('wind_speed_scale')}, "
        f"burn_steps_slope={tbest.get('burn_steps_slope')} "
        f"(loss {tbest['loss']:.4f}, {cal['tuning']['n_train_seeds']} seeds, "
        f"cutoffs {cal['tuning']['cutoffs']}).")
    add("- burn_steps=4 and logit_offset=0.0 were kept from the earlier tuning; "
        "the two extra parameters were tuned here. Coefficients were fixed.")
    add("- Final evaluation: 30 seeds, 72 steps, CAL01 weather, ignition C2015")
    add("  (core row 31, col 31 -> engine row 32, col 31), NoOp strategy.")
    add("")
    add("| Cutoff | Sim burning | Truth burning | Sim affected | Truth affected | Sim new3 | Truth new3 | Sim new6 | Truth new6 | AUC new3 | AUC new6 | Brier new3 | Brier new6 |")
    add("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for c in CUTOFFS:
        r = cal["rows"][str(c)] if str(c) in cal["rows"] else cal["rows"][c]
        add(f"| {c} | {_fmt(r['sim_burning_count'], 1)} | {_fmt(r['truth_burning_count'], 0)} | "
            f"{_fmt(r['sim_affected_count'], 1)} | {_fmt(r['truth_affected_count'], 0)} | "
            f"{_fmt(r['sim_new3_count'], 1)} | {_fmt(r['truth_new3_count'], 0)} | "
            f"{_fmt(r['sim_new6_count'], 1)} | {_fmt(r['truth_new6_count'], 0)} | "
            f"{_fmt(r['auc_new3'], 3)} | {_fmt(r['auc_new6'], 3)} | "
            f"{_fmt(r.get('brier_new3'), 4)} | {_fmt(r.get('brier_new6'), 4)} |")
    add("")

    add("## 5. Model comparison on CAL01")
    add("")
    add("All models use the same 30 seeds, 72 steps and cleaned CAL01 weather.")
    add("`fire_sim` uses its saved params (K=5, offset=0, wind_scale=0.5).")
    add("Its params were calibrated on CAL01 cutoffs 18/30/42, so this table is a")
    add("fit comparison on CAL01, not a blind test.")
    add("`fitted` is the baseline numpy logistic model (burn_steps=4, "
        "logit_offset=0, wind_speed_scale=1, burn_steps_slope=0).")
    add("`tuned_fitted` is the same model with the two extra parameters refit on all "
        "cutoffs (wind_speed_scale and burn_steps_slope; see section 9).")
    add("`legacy` is the previous fireline formula (`spread.model=legacy`) with "
        "burn_steps=4.")
    add("fire_sim was run through numpy/sklearn compatibility shims for the saved")
    add("joblib model (pickled with numpy 2 / sklearn 1.10, loaded here with numpy")
    add("1.26 / sklearn 1.5).")
    add("")
    for model_name in ("fire_sim", "fitted", "tuned_fitted", "legacy"):
        block = compare.get(model_name)
        if block is None:
            continue
        if "error" in block:
            add(f"### {model_name}: error: {block['error']}")
            add("")
            continue
        if model_name == "fire_sim":
            rows = block["rows"]
            add(f"### fire_sim (runtime {block['runtime_seconds_total']:.2f} s)")
        else:
            rows = block["rows"]
            add(f"### {model_name} (runtime {block['runtime_seconds']:.2f} s)")
        add("")
        add("| Cutoff | Sim burning | Truth burning | Sim affected | Truth affected | Sim new3 | Truth new3 | Sim new6 | Truth new6 | AUC new3 | AUC new6 | Brier new3 | Brier new6 |")
        add("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for c in CUTOFFS:
            r = rows[str(c)] if str(c) in rows else rows[c]
            add(f"| {c} | {_fmt(r['sim_burning_count'], 1)} | {_fmt(r['truth_burning_count'], 0)} | "
                f"{_fmt(r['sim_affected_count'], 1)} | {_fmt(r['truth_affected_count'], 0)} | "
                f"{_fmt(r['sim_new3_count'], 1)} | {_fmt(r['truth_new3_count'], 0)} | "
                f"{_fmt(r['sim_new6_count'], 1)} | {_fmt(r['truth_new6_count'], 0)} | "
                f"{_fmt(r['auc_new3'], 3)} | {_fmt(r['auc_new6'], 3)} | "
                f"{_fmt(r.get('brier_new3'), 4)} | {_fmt(r.get('brier_new6'), 4)} |")
        add("")

    add("## 6. Official units (`units.source: resources_csv`)")
    add("")
    add("The CSV has 6 units. Speed m/min -> cells/step at 100 m / 10 min")
    add("(x 10 / 100); cooldown min -> steps (round up); start_cell -> row/col")
    add("(rows flipped to engine orientation). Units are not retuned.")
    add("")
    add("| Unit | Start (engine) | Speed cells/step | Capacity | Cooldown steps |")
    add("|---|---|---|---|---|")
    for u in units["units"]:
        add(f"| {u['id']} | ({u['start'][0]}, {u['start'][1]}) | {u['speed_cells_per_step']:.2f} | {u['capacity_cells']} | {u['cooldown_steps']} |")
    add("")
    add("| Strategy | Burned area cells (mean +/- std) | Final affected cells | Containment step mean | Contained runs | Resources used mean | Distance mean (m) | Units used |")
    add("|---|---|---|---|---|---|---|---|")
    for name in ("none", "nearest"):
        s = units["strategies"][name]
        add(f"| {name} | {s['burned_area_cells_mean']:.1f} +/- {s['burned_area_cells_std']:.1f} | "
            f"{s['final_affected_cells_mean']:.1f} | {s['containment_step_mean']:.2f} | "
            f"{s['contained_runs']}/{s['n_seeds']} | {s['resources_used_mean']:.1f} | "
            f"{s['distance_travelled_mean']:.0f} | {s['units_used_mean']:.2f} |")
    add("")

    add("## 7. Forecast hook: mid-fire `burn_probability`")
    add("")
    add("Starting state: the CAL01 truth state at each cutoff (burning=1, burnt=2;")
    add("burning cells get K(cutoff) as remaining timer). `state['weather']['t']` is")
    add("set to the cutoff so the engine starts at that step and does not re-ignite")
    add("the scenario ignition. Probabilities are checked on burnable cells that are")
    add("not affected at the cutoff (the cells where new_affected_3/6 can be 1).")
    add("")
    add("| Cutoff | Horizon | Shape | Min | Max | Eval cells | Truth new | AUC | Brier |")
    add("|---|---|---|---|---|---|---|---|---|")
    for c in CUTOFFS:
        r = hook["rows"][str(c)]
        for horizon in (3, 6):
            h = r[f"horizon_{horizon}"]
            add(f"| {c} | {horizon} | {h['shape']} | {h['min']:.3f} | {h['max']:.3f} | "
                f"{h['n_eval_cells']} | {h['truth_new_count']} | {h['auc']:.3f} | {h['brier']:.4f} |")
    add("")

    # ------------------------------------------------------------------
    # Late-undershoot diagnosis and the two-parameter fix (new sections)
    # ------------------------------------------------------------------
    diag = results.get("diagnosis")
    if diag:
        add("## 8. Late-undershoot diagnosis (baseline fitted vs CAL01 truth)")
        add("")
        wdiag = diag["weather"]
        add("### (a) Wind speed and direction: cleaned packets vs engine")
        add("")
        add(f"- Engine weather vs cleaned packets over steps 0..72: max |speed diff| "
            f"= {_fmt(wdiag['max_abs_speed_diff_engine_vs_clean'], 4)} m/s, max |dir diff| "
            f"= {_fmt(wdiag['max_abs_dir_diff_engine_vs_clean'], 4)} deg.")
        add(f"- Simulation `weather_used` vs cleaned packets: max |speed diff| "
            f"= {_fmt(wdiag['sim_weather_used_max_speed_diff'], 4)} m/s, max |dir diff| "
            f"= {_fmt(wdiag['sim_weather_used_max_dir_diff'], 4)} deg.")
        add(f"- Packets present at {len(wdiag['event_steps_present'])} event steps; "
            f"{wdiag['steps_forward_filled']} steps forward-filled, "
            f"{wdiag['steps_leading_filled']} leading-filled; packet delay max "
            f"{wdiag['packet_delay_steps_max']} steps ({wdiag['packets_with_delay_gt0']} delayed packets).")
        for sh in wdiag["shifts"]:
            add(f"- Wind direction change >=30 deg at {sh['from_step']}->{sh['to_step']}: "
                f"{sh['dir_from_deg']:.2f} -> {sh['dir_to_deg']:.2f} deg "
                f"(change {sh['dir_change_deg']:.2f} deg), speed "
                f"{sh['speed_from_ms']:.2f} -> {sh['speed_to_ms']:.2f} m/s.")
        add("- Main shifts: 23->24 (from ~E/SE to SW) and 47->48 (from ~SW to NE). "
            "They are in the cleaned series and the engine applies them exactly "
            "(diffs above are 0).")
        add("")
        add("Mean wind by step block (cleaned = engine):")
        add("")
        add("| Steps | Mean speed m/s | Mean FROM deg |")
        add("|---|---|---|")
        for block in ("0_41", "42_53", "54_65", "66_72"):
            add(f"| {block.replace('_', '-')} | {_fmt(wdiag['mean_speed_by_block'][block], 2)} | "
                f"{_fmt(wdiag['mean_dir_by_block'][block], 2)} |")
        add("")
        add("Per-step series (cleaned packet series and the value the engine reads):")
        add("")
        add("| Step | Clean speed | Clean FROM deg | Engine speed | Engine FROM deg |")
        add("|---|---|---|---|---|")
        for st in wdiag["steps"]:
            add(f"| {st['t']} | {_fmt(st['clean_speed_ms'], 2)} | {_fmt(st['clean_dir_from_deg'], 2)} | "
                f"{_fmt(st['engine_speed_ms'], 2)} | {_fmt(st['engine_dir_from_deg'], 2)} |")
        add("")
        add("### (b) Affected-cell growth: truth vs baseline fitted")
        add("")
        add("Truth has labels only at the five cutoffs. Growth per step is shown for "
            "each 12-step interval; the simulated per-step curve is from the 30-seed "
            "baseline ensemble.")
        add("")
        add("| Interval | Truth growth cells | Truth cells/step | Sim growth cells | Sim cells/step |")
        add("|---|---|---|---|---|")
        for iv in diag["growth"]["intervals"]:
            add(f"| {iv['from']}-{iv['to']} | {_fmt(iv['truth_growth_cells'], 0)} | "
                f"{_fmt(iv['truth_per_step'], 2)} | {_fmt(iv['sim_growth_cells'], 1)} | "
                f"{_fmt(iv['sim_per_step'], 2)} |")
        add("")
        add("Baseline simulated affected cells per step (every 6 steps plus late steps):")
        add("")
        add("| Step | Sim affected | Sim new per step |")
        add("|---|---|---|")
        spa = diag["growth"]["sim_per_step_affected"]
        for t in sorted(set(list(range(0, 73, 6)) + [54, 60, 66, 72])):
            cur = float(spa[str(t)])
            prev = float(spa[str(t - 1)]) if t > 0 else 0.0
            add(f"| {t} | {_fmt(cur, 1)} | {_fmt(cur - prev, 2)} |")
        add("")
        add("### (c) burning_now truth vs baseline fitted")
        add("")
        add("| Cutoff | Truth burning | Sim burning | Sim/truth | Truth affected | Sim affected | Truth burn/affected | Sim burn/affected | fire_sim burning |")
        add("|---|---|---|---|---|---|---|---|---|")
        for c in CUTOFFS:
            b = diag["burning"][str(c)]
            add(f"| {c} | {b['truth_burning']} | {_fmt(b['sim_burning'], 1)} | "
                f"{_fmt(b['sim_to_truth_ratio'], 2)} | {b['truth_affected']} | "
                f"{_fmt(b['sim_affected'], 1)} | {_fmt(b['truth_burning_over_affected'], 3)} | "
                f"{_fmt(b['sim_burning_over_affected'], 3)} | "
                f"{_fmt(b.get('fire_sim_burning'), 1)} |")
        add("")
        add("### (d) Missing-fuel imputation and moisture handling")
        add("")
        imp = diag["imputation"]
        add(f"- Terrain: {imp['imputed_fuel_density']} fuel_density rows (-999) and "
            f"{imp['imputed_moisture']} moisture rows imputed with the land-cover median; "
            f"land-cover medians: {imp['land_cover_medians']}.")
        add(f"- Burnable cells: {imp['fuel_imputed_burnable']} fuel-imputed, "
            f"{imp['moisture_imputed_burnable']} moisture-imputed.")
        add(f"- Terrain burnable mean fuel_density {_fmt(imp['terrain_fuel_mean'], 4)}, "
            f"mean moisture {_fmt(imp['terrain_moisture_mean'], 4)}. Training transitions: "
            f"fuel mean/median {_fmt(imp['transition_fuel_mean'], 4)} / "
            f"{_fmt(imp['transition_fuel_median'], 4)}, moisture mean/median "
            f"{_fmt(imp['transition_moisture_mean'], 4)} / "
            f"{_fmt(imp['transition_moisture_median'], 4)}.")
        add("")
        add("| Cutoff | Group | Cells | Truth affected rate | Sim mean probability |")
        add("|---|---|---|---|---|")
        for c in (54, 66):
            for group, g in imp["imputation_groups"].get(str(c), {}).items():
                add(f"| {c} | {group} | {g['n_cells']} | "
                    f"{_fmt(g['truth_affected_rate'], 3)} | "
                    f"{_fmt(g['sim_mean_probability'], 3)} |")
        add("")
        add("The imputed cells are not a late-growth sink: their truth rates sit close "
            "to the other burnable cells. Terrain is slightly drier and has slightly "
            "more fuel than the transition table, which would raise, not lower, "
            "probabilities.")
        add("")
        add("### (e) What fire_sim does differently")
        add("")
        fsd = diag["fire_sim_differences"]
        add("| Item | fitted (baseline) | fire_sim (joblib) |")
        add("|---|---|---|")
        fc = fsd["fitted_coefficients"]
        gc = fsd.get("fire_sim_raw_coefficients") or {}
        add(f"| intercept | {_fmt(fsd['fitted_intercept'], 6)} | {_fmt(fsd.get('fire_sim_raw_intercept'), 6)} |")
        for name in FEATURES:
            add(f"| {name} | {_fmt(fc.get(name), 6)} | {_fmt(gc.get(name), 6)} |")
        fp = fsd.get("fire_sim_params") or {}
        add(f"| burn duration K | 4 | {fp.get('K')} |")
        add(f"| wind multiplier | 1.0 | wind_scale={fp.get('wind_scale')} |")
        add(f"| logit offset | 0.0 | {fp.get('logit_offset')} |")
        add("")
        add("Both use the same five features, 8-neighbour noisy-or and the same "
            "cleaned CAL01 weather in this comparison. Differences: fire_sim uses "
            "K=5 and halves the wind term (wind_scale=0.5, effective wind coefficient "
            "about 0.061 vs 0.123); it is vectorised across runs; its saved model "
            "coefficients are close to the numpy fit. The original offline "
            "`calibrate_cal01.py` wind builder ignores `available_step`; here both "
            "models receive the availability-respecting cleaned series.")
        add("")

    fix = results.get("fix")
    if fix:
        add("## 9. Two-parameter fix and held-out check")
        add("")
        add("Allowed extra parameters: `wind_speed_scale` (multiplier on wind speed) "
            "and `burn_steps_slope` (K(t) = round(burn_steps + burn_steps_slope * t)). "
            "burn_steps=4 and logit_offset=0.0 were kept from the earlier tuning.")
        add("")
        tt = fix["tuning_train"]["best"]
        ta = fix["tuning_all"]["best"]
        add(f"- Fit on cutoffs {fix['train_cutoffs']} only ({fix['tuning_train']['n_train_seeds']} seeds): "
            f"wind_speed_scale={tt['wind_speed_scale']}, burn_steps_slope={tt['burn_steps_slope']}, "
            f"train loss={tt['loss']:.5f}.")
        add(f"- Refit on all cutoffs {CUTOFFS} ({fix['tuning_all']['n_train_seeds']} seeds): "
            f"wind_speed_scale={ta['wind_speed_scale']}, burn_steps_slope={ta['burn_steps_slope']}, "
            f"loss={ta['loss']:.5f} (final config values).")
        add("")
        add("Held-out error at cutoffs 54 and 66 (30 seeds). Count error = "
            "100*(sim-truth)/truth; log ratio = ln(sim/truth).")
        add("")
        add("| Cutoff | Model | Sim affected | Truth affected | Count error % | Log ratio | Brier affected | AUC new6 | Brier new6 |")
        add("|---|---|---|---|---|---|---|---|---|")
        for c in fix["heldout_cutoffs"]:
            for label, rows_key in (
                ("before (baseline K=4)", "baseline_rows"),
                ("after (fit on 18/30/42)", "train_only_rows"),
                ("final (refit on all cutoffs)", "final_rows"),
            ):
                r = fix[rows_key][str(c)]
                truth_c = float(r["truth_affected_count"])
                sim_c = float(r["sim_affected_count"])
                add(f"| {c} | {label} | {_fmt(sim_c, 1)} | {_fmt(truth_c, 0)} | "
                    f"{_fmt(100.0 * (sim_c - truth_c) / truth_c, 2)} | "
                    f"{_fmt(math.log(sim_c / truth_c), 4)} | "
                    f"{_fmt(r['brier_affected'], 4)} | {_fmt(r.get('auc_new6'), 3)} | "
                    f"{_fmt(r.get('brier_new6'), 4)} |")
        add("")

    hyb = results.get("hybrid")
    if hyb:
        add("## 10. Hybrid: tuned fitted ranking with fire_sim total count")
        add("")
        if not hyb.get("available"):
            add(f"Hybrid not available: fire_sim error: {results.get('fire_sim', {}).get('error')}.")
        else:
            add("Hybrid = tuned_fitted probability map scaled by one monotone factor "
                "(bisection, clipped at 1) so its total over burnable cells equals "
                "fire_sim's expected count for the same target. Ranking is preserved "
                "below 1. The hybrid count error in the table is therefore the same "
                "as fire_sim's count error, not zero relative to truth.")
            add("")
            add("| Cutoff | Target | Model | Truth count | Pred count | Count error % | AUC | Brier |")
            add("|---|---|---|---|---|---|---|---|")
            for r in hyb["rows"]:
                add(f"| {r['cutoff']} | {r['target']} | {r['model']} | "
                    f"{_fmt(r['truth_count'], 0)} | {_fmt(r['pred_count'], 1)} | "
                    f"{_fmt(r['count_error_pct'], 2)} | {_fmt(r['auc'], 3)} | "
                    f"{_fmt(r['brier'], 4)} |")
        add("")

    fc = results.get("forecast_checkpoint")
    if fc:
        add("## 11. Forecast checkpoint output (`forecast_checkpoint.py`)")
        add("")
        add("`forecast(scenario_id, cutoff_step, start_state=None, n_runs=200, seed=0)` "
            "returns 64x64 CORE-orientation arrays `p_burning_now`, "
            "`p_affected_now`, `p_new_3`, `p_new_6` and writes a CSV with columns "
            "`cell_id,p_burning_now,p_affected_now,p_new_3,p_new_6`.")
        add("- CAL01: `start_state=None` uses the CAL01 truth state at the cutoff. "
            "BLIND01/BLIND02: the caller supplies the estimated state at the cutoff "
            "(the function does not estimate it).")
        add("- Weather uses only packets with `available_step <= cutoff_step`; later "
            "steps persist the last visible wind.")
        add("")
        add("| Cutoff | n_runs | Runtime s | Start matches truth (burn/aff) | Horizon | Truth new | Sum prob | AUC | Brier |")
        add("|---|---|---|---|---|---|---|---|---|")
        for c in CUTOFFS:
            r = fc["rows"][str(c)]
            for h in (3, 6):
                hh = r[f"horizon_{h}"]
                add(f"| {c} | {r['n_runs']} | {_fmt(r['runtime_seconds'], 2)} | "
                    f"{r['start_state_matches_truth_burning']}/{r['start_state_matches_truth_affected']} | "
                    f"{h} | {hh['truth_new_count']} | {_fmt(hh['sum_prob'], 1)} | "
                    f"{_fmt(hh['auc'], 3)} | {_fmt(hh['brier'], 4)} |")
        add("")

    add("## 12. Assumptions and recommendation")
    add("")
    add("Assumptions:")
    add("- CORE grid orientation: row 0 = south, +row north, +col east (verified by")
    add("  x_m/y_m in terrain.csv). The engine orientation is one vertical flip.")
    add("- `wind_from_deg` is meteorological FROM. Wind outside 0..360 is invalid")
    add("  (not wrapped). Negative and >30 m/s speeds are invalid. Packets are used")
    add("  only when `available_step <= current step`; weather is the station median")
    add("  per event step with forward fill.")
    add("- Missing moisture in transitions is imputed with the training median, not")
    add("  dropped. Missing fuel_density/moisture in terrain is imputed with the same")
    add("  land-cover median.")
    add("- The fitted backend uses `state['fuel_density']` and `state['moisture']`")
    add("  directly (no weather moisture scaling). Burn duration is "
        "`round(burn_steps + burn_steps_slope * t)`; `wind_speed_scale` multiplies "
        "wind speed before projection on each neighbour direction.")
    add("- Checkpoint forecasts use only packets with `available_step <= cutoff_step`; "
        "the last visible wind is persisted over the 6-step horizon.")
    add("- `fire_sim` comparison uses the existing joblib spread model and its saved")
    add("  parameters, with the same cleaned weather and layers.")
    add("- One labelled scenario (CAL01) only.")
    add("")
    add("Recommendation:")
    rec = cal["recommendation"]
    add(rec)
    add("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Fit and calibrate the CORE spread model.")
    ap.add_argument("--stage", choices=["fit", "calibrate", "all"], default="all")
    ap.add_argument("--seeds", type=int, default=12, help="seeds for tuning")
    ap.add_argument("--eval-seeds", type=int, default=30, help="seeds for final evaluation")
    ap.add_argument("--forecast-runs", type=int, default=200, help="runs per forecast checkpoint")
    args = ap.parse_args(argv)

    fit = fit_on_transitions()
    if args.stage in ("fit", "all"):
        print(json.dumps(fit, indent=2))
    if args.stage == "fit":
        return 0

    base_cfg = load_config(ROOT / "config.yaml")
    fitted = base_cfg["spread"]["fitted"]
    if not fitted or "intercept" not in fitted:
        raise SystemExit("config.yaml spread.fitted coefficients are missing; run --stage fit first")

    print("data quality report...", flush=True)
    dq = coredata.data_quality_report()
    print("tuning two extra fitted params on cutoffs 18/30/42...", flush=True)
    tuning_train = tune_fitted_extra(base_cfg, (18, 30, 42), n_seeds=args.seeds)
    print("train-only best:", tuning_train["best"], flush=True)
    print("refitting two extra fitted params on all cutoffs...", flush=True)
    tuning_all = tune_fitted_extra(base_cfg, CUTOFFS, n_seeds=args.seeds)
    print("all-cutoff best:", tuning_all["best"], flush=True)
    best_train = tuning_train["best"]
    best_all = tuning_all["best"]
    best_k = int(best_all["burn_steps"])
    best_offset = float(best_all["logit_offset"])
    best_ws = float(best_all["wind_speed_scale"])
    best_slope = float(best_all["burn_steps_slope"])

    seeds = list(range(args.eval_seeds))
    print("evaluating baseline fitted model on 30 seeds...", flush=True)
    baseline_eval = engine_model_stats(
        base_cfg, "fitted", 4, 0.0, NoOpStrategy, seeds,
        wind_speed_scale=1.0, burn_steps_slope=0.0,
    )
    print("evaluating train-only fix on 30 seeds...", flush=True)
    train_only_eval = engine_model_stats(
        base_cfg, "fitted", int(best_train["burn_steps"]), float(best_train["logit_offset"]),
        NoOpStrategy, seeds,
        wind_speed_scale=float(best_train["wind_speed_scale"]),
        burn_steps_slope=float(best_train["burn_steps_slope"]),
    )
    print("evaluating final tuned fitted model on 30 seeds...", flush=True)
    tuned_eval = engine_model_stats(
        base_cfg, "fitted", best_k, best_offset, NoOpStrategy, seeds,
        wind_speed_scale=best_ws, burn_steps_slope=best_slope,
    )
    print("evaluating old legacy model...", flush=True)
    legacy_eval = engine_model_stats(base_cfg, "legacy", best_k, None,
                                     NoOpStrategy, seeds)
    print("running fire_sim comparison...", flush=True)
    fs_eval = fire_sim_comparison(n_seeds=args.eval_seeds)
    fs_stats = fs_eval.pop("stats", None) if isinstance(fs_eval, dict) else None
    print("running official units...", flush=True)
    units_run = unit_run_summary(
        base_cfg, "fitted", best_k, best_offset, "resources_csv", seeds=seeds,
        wind_speed_scale=best_ws, burn_steps_slope=best_slope,
    )
    print("running forecast hook check...", flush=True)
    hook = forecast_hook_check(
        base_cfg, best_k, best_offset, n_runs=args.eval_seeds,
        wind_speed_scale=best_ws, burn_steps_slope=best_slope,
    )
    print("running late-undershoot diagnosis...", flush=True)
    diagnosis = diagnose_late_undershoot(
        base_cfg, baseline_eval, baseline_eval["rows"], fs_eval,
    )
    print("evaluating hybrid (fitted ranking + fire_sim total)...", flush=True)
    truth_all = {c: truth_engine(c) for c in CUTOFFS}
    burnable_all = burnable_engine()
    hybrid_rows = []
    if fs_stats is not None:
        hybrid_rows = hybrid_evaluation(
            tuned_eval["stats"],
            {
                "fitted": baseline_eval["rows"],
                "fire_sim": fs_eval["rows"],
                "tuned_fitted": tuned_eval["rows"],
            },
            truth_all, burnable_all,
        )
    print("running forecast_checkpoint on CAL01 checkpoints...", flush=True)
    forecast_eval = forecast_checkpoint_eval(n_runs=args.forecast_runs, seed=0)

    compare = {
        "fire_sim": fs_eval,
        "fitted": {
            "rows": baseline_eval["rows"],
            "runtime_seconds": baseline_eval["runtime_seconds"],
        },
        "tuned_fitted": {
            "rows": tuned_eval["rows"],
            "runtime_seconds": tuned_eval["runtime_seconds"],
        },
        "legacy": {
            "rows": legacy_eval["rows"],
            "runtime_seconds": legacy_eval["runtime_seconds"],
        },
    }
    cal_rows = {str(k): v for k, v in tuned_eval["rows"].items()}

    # Recommendation based on the table numbers.
    rec = (
        f"Make `spread.model: fitted` the default for CORE / blackout runs, with "
        f"burn_steps={best_k}, logit_offset={best_offset}, "
        f"wind_speed_scale={best_ws}, burn_steps_slope={best_slope}. The two extra "
        "parameters fix the late undershoot: fitted still has AUC of new_affected_6 "
        "above the old model at every cutoff and its late affected counts are much "
        "closer to CAL01 truth. The hybrid (fitted ranking, fire_sim total count) is "
        "an option when a total count from fire_sim is available, but it is not the "
        "default because it needs both models. Keep `spread.model: legacy` as the "
        "config default for the existing Nilgiris demo and its tests, because those "
        "synthetic states have no fuel_density layer and the fitted model needs it. "
        "Keep fire_sim as a reference: it needs pandas/scipy/scikit-learn/joblib and "
        "compatibility shims for the saved joblib model. The fit uses one labelled "
        "scenario (CAL01), so re-check it on BLIND truth when labels exist. "
        "`forecast_checkpoint.py` gives per-cell probabilities from a caller-supplied "
        "state and respects available_step <= cutoff for weather. Official resource "
        "units are loaded from resources.csv without retuning."
    )
    results = {
        "fire_sim": fs_eval,
        "fit": fit,
        "data_quality": dq,
        "calibration": {
            "tuning": tuning_all,
            "rows": cal_rows,
            "runtime_seconds": tuned_eval["runtime_seconds"],
            "seeds": seeds,
            "recommendation": rec,
        },
        "comparison": compare,
        "fix": {
            "baseline_params": {
                "burn_steps": 4, "logit_offset": 0.0,
                "wind_speed_scale": 1.0, "burn_steps_slope": 0.0,
            },
            "train_cutoffs": [18, 30, 42],
            "heldout_cutoffs": [54, 66],
            "tuning_train": tuning_train,
            "tuning_all": tuning_all,
            "baseline_rows": {str(k): v for k, v in baseline_eval["rows"].items()},
            "train_only_rows": {str(k): v for k, v in train_only_eval["rows"].items()},
            "final_rows": {str(k): v for k, v in tuned_eval["rows"].items()},
        },
        "diagnosis": diagnosis,
        "hybrid": {"available": fs_stats is not None, "rows": hybrid_rows},
        "official_units": units_run,
        "forecast_hook": hook,
        "forecast_checkpoint": forecast_eval,
    }
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    (OUTPUTS / "core_calibration.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    write_report(results)
    print("wrote", OUTPUTS / "core_calibration.md")
    print("wrote", OUTPUTS / "core_calibration.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
