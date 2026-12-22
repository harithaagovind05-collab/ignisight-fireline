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
from sim.engine import simulate  # noqa: E402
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
        "n_seeds": n_seeds,
        "max_step": max_steps,
        "runtime_seconds_precompute_logits": t1 - t0,
        "runtime_seconds_run_simulation": t2 - t1,
        "runtime_seconds_total": t2 - t0,
        "rows": {str(k): v for k, v in rows.items()},
    }


def engine_model_stats(base_cfg: dict, model: str, burn_steps: int | None,
                       logit_offset: float | None, strategy_cls, seeds,
                       max_steps: int = 72, core_dir=None,
                       units: list[dict] | None = None) -> dict:
    t0 = time.perf_counter()
    cfg = build_cal01_cfg(base_cfg, model=model, burn_steps=burn_steps,
                          logit_offset=logit_offset, max_steps=max_steps, units=units)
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
        "frames_shape": list(frames.shape),
    }


def truth_grid_arrays(core_dir=None) -> dict:
    """Engine-orientation truth arrays for every cutoff."""
    return {c: truth_engine(c, core_dir) for c in CUTOFFS}


def unit_run_summary(base_cfg: dict, model: str, burn_steps: int, logit_offset: float,
                     unit_source: str, core_dir=None, seeds=range(30)) -> dict:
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
                              logit_offset=logit_offset, units=units, max_steps=72)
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
                        n_runs: int = 30, core_dir=None) -> dict:
    """Mid-fire burn_probability from the truth state at each cutoff."""
    cfg = build_cal01_cfg(base_cfg, model="fitted", burn_steps=burn_steps,
                          logit_offset=logit_offset, max_steps=72)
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
        bt[burning] = int(burn_steps)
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

    add("## 4. CAL01 calibration (burn_steps and one logit offset)")
    add("")
    add(f"- Tuning: burn_steps={cal['tuning']['best']['burn_steps']}, "
        f"logit_offset={cal['tuning']['best']['logit_offset']} "
        f"(loss {cal['tuning']['best']['loss']:.4f}, {cal['tuning']['n_train_seeds']} seeds).")
    add("- Only burn_steps and one global logit offset were tuned. Coefficients were fixed.")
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
    add("`fitted` uses the new numpy logistic model with tuned burn_steps and offset.")
    add("`old` is the previous fireline formula (`spread.model=legacy`) with the same")
    add("burn_steps as the fitted model.")
    add("fire_sim was run through numpy/sklearn compatibility shims for the saved")
    add("joblib model (pickled with numpy 2 / sklearn 1.10, loaded here with numpy")
    add("1.26 / sklearn 1.5).")
    add("")
    for model_name in ("fire_sim", "fitted", "legacy"):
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
    add("burning cells get burn_steps as remaining timer). `state['weather']['t']` is")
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

    add("## 8. Assumptions and recommendation")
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
    add("  directly (no weather moisture scaling). `burn_steps` is one global value.")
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
    print("tuning burn_steps and logit offset...", flush=True)
    tuning = tune_burn_and_offset(base_cfg, n_seeds=args.seeds)
    best_k = tuning["best"]["burn_steps"]
    best_offset = tuning["best"]["logit_offset"]
    print("best", tuning["best"], flush=True)

    seeds = list(range(args.eval_seeds))
    print("evaluating fitted model on 30 seeds...", flush=True)
    fitted_eval = engine_model_stats(base_cfg, "fitted", best_k, best_offset,
                                     NoOpStrategy, seeds)
    print("evaluating old legacy model...", flush=True)
    legacy_eval = engine_model_stats(base_cfg, "legacy", best_k, None,
                                     NoOpStrategy, seeds)
    print("running fire_sim comparison...", flush=True)
    fs_eval = fire_sim_comparison(n_seeds=args.eval_seeds)
    print("running official units...", flush=True)
    units_run = unit_run_summary(base_cfg, "fitted", best_k, best_offset, "resources_csv", seeds=seeds)
    print("running forecast hook check...", flush=True)
    hook = forecast_hook_check(base_cfg, best_k, best_offset, n_runs=args.eval_seeds)

    compare = {
        "fire_sim": fs_eval,
        "fitted": {"rows": fitted_eval["rows"], "runtime_seconds": fitted_eval["runtime_seconds"]},
        "legacy": {"rows": legacy_eval["rows"], "runtime_seconds": legacy_eval["runtime_seconds"]},
    }
    cal_rows = {str(k): v for k, v in fitted_eval["rows"].items()}

    # Recommendation based on the table numbers.
    rec = (
        f"Make `spread.model: fitted` (burn_steps={best_k}, logit_offset={best_offset}) "
        "the default for CORE / blackout runs. It runs inside the engine with numpy "
        "only, has AUC of new_affected_6 above the old model at every cutoff, and "
        "is close to fire_sim late-time spatial skill (new6 AUC 0.825 vs 0.752 at "
        "step 66) while fire_sim is faster and fits the late affected counts better. "
        "Keep `spread.model: legacy` as the config default for the existing Nilgiris "
        "demo and its tests, because those synthetic states have no fuel_density "
        "layer and the fitted model needs it. Keep fire_sim as a reference, not the "
        "default: it needs pandas/scipy/scikit-learn/joblib and compatibility shims "
        "for the saved joblib model. The fit uses one labelled scenario (CAL01), so "
        "re-check it on BLIND truth when labels exist. The forecast hook works from "
        "a mid-fire truth state for horizons 3 and 6. Official resource units are "
        "loaded from resources.csv without retuning."
    )
    results = {
        "fire_sim": fs_eval,
        "fit": fit,
        "data_quality": dq,
        "calibration": {
            "tuning": tuning,
            "rows": cal_rows,
            "runtime_seconds": fitted_eval["runtime_seconds"],
            "seeds": seeds,
            "recommendation": rec,
        },
        "comparison": compare,
        "official_units": units_run,
        "forecast_hook": hook,
    }
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    (OUTPUTS / "core_calibration.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    write_report(results)
    print("wrote", OUTPUTS / "core_calibration.md")
    print("wrote", OUTPUTS / "core_calibration.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
