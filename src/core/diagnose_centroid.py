"""Diagnose CAL01 centroid bias. Time-boxed probes; no model param changes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.core.calibrate_cal01 import (
    load_truth,
    truth_arrays,
    build_cal01_wind,
    centroid_of_mask,
)
from src.core.fire_sim import load_core_layers, run_simulation, precompute_logits

CUTOFFS = [18, 30, 42, 54, 66]
TRUTH_COUNTS = {18: 170, 30: 569, 42: 1211, 54: 2060, 66: 2920}


def lag_wind(ws, wd, lag):
    n = len(ws)
    out_s = np.empty(n, dtype=float)
    out_d = np.empty(n, dtype=float)
    for t in range(n):
        src = max(0, t - lag)
        out_s[t] = ws[src]
        out_d[t] = wd[src]
    return out_s, out_d


def extent_truth(mask):
    idx = np.where(mask.ravel() == 1)[0]
    if len(idx) == 0:
        return None
    r = idx // 64
    c = idx % 64
    return (int(r.min()), int(r.max()), int(c.min()), int(c.max()))


def extent_sim(prob, thr=0.5):
    idx = np.where(prob.ravel() > thr)[0]
    if len(idx) == 0:
        return None
    r = idx // 64
    c = idx % 64
    return (int(r.min()), int(r.max()), int(c.min()), int(c.max()))


def weighted_centroid(prob, burnable):
    bm = burnable.astype(bool)
    w = prob[bm]
    cells = np.where(bm)[0]
    if w.sum() <= 0:
        return (float("nan"), float("nan"))
    rr = cells // 64
    cc = cells % 64
    return (float(np.sum(w * rr) / np.sum(w)), float(np.sum(w * cc) / np.sum(w)))


def run_one(K, offset, scale, lag=0, n_runs=100, seed=42):
    layers = load_core_layers()
    truth = load_truth()
    ws, wd = build_cal01_wind(72)
    ws, wd = lag_wind(ws, wd, lag)
    logits = precompute_logits(ws, wd, layers, scale)
    res = run_simulation(
        n_runs=n_runs, max_step=72, wind_speed=ws, wind_dir=wd, layers=layers,
        K=K, logit_offset=offset, wind_scale=scale, seed=seed,
        record_steps=CUTOFFS, logits=logits,
    )
    out = {}
    for c in CUTOFFS:
        aff_prob = res["affected"][c].ravel()
        tr = truth_arrays(truth, c)
        y_aff = tr["affected"]
        burnable = tr["burnable"]
        bm = burnable.astype(bool)
        truth_cent = centroid_of_mask(y_aff)
        sim_cent = weighted_centroid(aff_prob, burnable)
        err_row = sim_cent[0] - truth_cent[0]  # + = north
        err_col = sim_cent[1] - truth_cent[1]  # + = east
        sim_count = float(aff_prob[bm].sum())
        truth_count = float(TRUTH_COUNTS[c])
        area_ratio = sim_count / truth_count if truth_count else float("nan")
        from sklearn.metrics import roc_auc_score
        try:
            auc = float(roc_auc_score(y_aff[bm], aff_prob[bm]))
        except Exception:
            auc = float("nan")
        out[c] = {
            "area_ratio": area_ratio,
            "auc_affected": auc,
            "centroid_err_row_ns": err_row,
            "centroid_err_col_ew": err_col,
            "truth_centroid": [float(truth_cent[0]), float(truth_cent[1])],
            "sim_centroid": [float(sim_cent[0]), float(sim_cent[1])],
            "truth_extent_rc": extent_truth(y_aff.reshape(64, 64) if False else y_aff),
            "sim_extent_rc": extent_sim(aff_prob),
        }
    return out


def main():
    results = {}
    # baseline calibrated
    results["baseline_calibrated"] = run_one(K=5, offset=0.0, scale=0.5, lag=0, n_runs=100, seed=42)

    # a) wind scale
    results["wind_scale"] = {}
    for sc in [0.5, 0.75, 1.0, 1.25]:
        results["wind_scale"][str(sc)] = run_one(K=5, offset=0.0, scale=sc, lag=0, n_runs=100, seed=42)

    # b) wind lag
    results["wind_lag"] = {}
    for lag in [0, 1, 2, 3]:
        results["wind_lag"][str(lag)] = run_one(K=5, offset=0.0, scale=0.5, lag=lag, n_runs=100, seed=42)

    # c) K at wind scale 1.0
    results["K_at_scale1"] = {}
    for K in [4, 5, 6, 8]:
        results["K_at_scale1"][str(K)] = run_one(K=K, offset=0.0, scale=1.0, lag=0, n_runs=100, seed=42)

    Path("docs/centroid_bias_probe.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
