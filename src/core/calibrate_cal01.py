"""Offline calibration of the fire simulator on CAL01.

Builds the CAL01 wind from weather_packets.csv (CAL01 rows) using event_step
and ignores available_step. This is the offline calibration wind only; the
forecast pipeline must respect available_step.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

from src.core.fire_sim import (
    load_core_layers,
    run_simulation,
    build_wind_from_table,
)

RAW = Path("data/raw")
TRUTH_PATH = RAW / "calibration_truth.csv"
PACKETS_PATH = RAW / "weather_packets.csv"
PARAMS_PATH = Path("models/fire_sim_params.json")
CUTOFFS_TRAIN = [18, 30, 42]
CUTOFFS_HOLD = [54, 66]
ALL_CUTOFFS = [18, 30, 42, 54, 66]
TRUTH_COUNTS = {18: 170, 30: 569, 42: 1211, 54: 2060, 66: 2920}
TRUTH_BURNING = {18: 94, 30: 209, 42: 338, 54: 404, 66: 398}


def clean_packets(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df["scenario_id"] == "CAL01"].drop_duplicates().copy()
    # convert km/h to m/s
    km = df["speed_unit"].astype(str).str.strip().str.lower().eq("km/h")
    df.loc[km, "wind_speed"] = df.loc[km, "wind_speed"].astype(float) / 3.6
    df.loc[km, "speed_unit"] = "m/s"
    # invalids -> NaN
    dirv = pd.to_numeric(df["wind_from_deg"], errors="coerce")
    df.loc[(dirv < 0) | (dirv > 360), "wind_from_deg"] = np.nan
    hum = pd.to_numeric(df["humidity_pct"], errors="coerce")
    df.loc[(hum < 0) | (hum > 100), "humidity_pct"] = np.nan
    temp = pd.to_numeric(df["temp_c"], errors="coerce")
    df.loc[temp == -999, "temp_c"] = np.nan
    spd = pd.to_numeric(df["wind_speed"], errors="coerce")
    df.loc[spd > 30, "wind_speed"] = np.nan
    return df


def build_cal01_wind(max_step: int = 72) -> tuple[np.ndarray, np.ndarray]:
    df = clean_packets(pd.read_csv(PACKETS_PATH))
    # circular mean direction and mean speed per 6-step window (domain mean)
    df["window"] = (df["event_step"] // 6).astype(int)
    rows = []
    for w, g in df.groupby("window"):
        spd = pd.to_numeric(g["wind_speed"], errors="coerce")
        d = pd.to_numeric(g["wind_from_deg"], errors="coerce")
        rad = np.deg2rad(d.dropna().to_numpy())
        if len(rad):
            cdir = float(np.rad2deg(np.arctan2(np.nanmean(np.sin(rad)), np.nanmean(np.cos(rad)))) % 360.0)
        else:
            cdir = np.nan
        rows.append({"window": int(w), "wind_speed": float(spd.mean()), "wind_from_deg": cdir})
    wdf = pd.DataFrame(rows)
    # map window -> center step
    wdf["step"] = wdf["window"] * 6 + 3
    table = pd.DataFrame({"step": wdf["step"], "wind_speed": wdf["wind_speed"], "wind_from_deg": wdf["wind_from_deg"]})
    speed, direction = build_wind_from_table(table, max_step + 1)
    return speed, direction


def orientation_check() -> dict:
    import json as _json
    layers = load_core_layers()
    truth = load_truth()
    wind_speed, wind_dir = build_cal01_wind(72)
    params = _json.loads(Path("models/fire_sim_params.json").read_text())
    layouts = {
        "(+col east, +row north)": (False, False),
        "(+col west, +row north)": (True, False),
        "(+col east, +row south)": (False, True),
        "(+col west, +row south)": (True, True),
    }
    out = {}
    for name, (fc, fr) in layouts.items():
        res = run_simulation(n_runs=100, max_step=72, wind_speed=wind_speed, wind_dir=wind_dir,
                            layers=layers, K=params["K"], logit_offset=params["logit_offset"],
                            wind_scale=params["wind_scale"], seed=42, record_steps=[30, 42, 54, 66],
                            flip_col=fc, flip_row=fr)
        aucs = {}
        shifts = {}
        for c in [30, 42, 54, 66]:
            aff_prob = res["affected"][c].ravel()
            tr = truth_arrays(truth, c)
            bm = tr["burnable"].astype(bool)
            try:
                auc = roc_auc_score(tr["affected"][bm], aff_prob[bm])
            except Exception:
                auc = float("nan")
            aucs[c] = float(auc)
            # centroid shift
            w = aff_prob[bm]
            cells = np.where(bm)[0]
            if w.sum() > 0:
                rr = cells // 64
                cc = cells % 64
                sim_r = float(np.sum(w * rr) / np.sum(w))
                sim_c = float(np.sum(w * cc) / np.sum(w))
            else:
                sim_r, sim_c = (np.nan, np.nan)
            tr_r, tr_c = truth_centroid_of(tr["affected"]) if False else (None, None)
            tcm = centroid_of_mask(tr["affected"])
            shift = float(np.hypot(sim_r - tcm[0], sim_c - tcm[1]))
            shifts[c] = shift
        mean_auc = float(np.nanmean(list(aucs.values())))
        out[name] = {"auc": aucs, "centroid_shift_cells": shifts, "mean_auc": mean_auc}
    return out


def load_truth() -> pd.DataFrame:
    return pd.read_csv(TRUTH_PATH)


def truth_arrays(truth: pd.DataFrame, cutoff: int) -> dict:
    sub = truth[truth["cutoff_step"] == cutoff].sort_values("cell_id")
    affected = sub["affected_now"].to_numpy().astype(int)
    burning = sub["burning_now"].to_numpy().astype(int)
    new3 = sub["new_affected_3"].to_numpy().astype(int)
    new6 = sub["new_affected_6"].to_numpy().astype(int)
    burnable = sub["burnable"].to_numpy().astype(int)
    return {"affected": affected, "burning": burning, "new3": new3, "new6": new6, "burnable": burnable, "cell_id": sub["cell_id"].to_numpy()}


def centroid_of_mask(mask: np.ndarray) -> tuple[float, float]:
    idx = np.where(mask.ravel() == 1)[0]
    if len(idx) == 0:
        return (np.nan, np.nan)
    rows = idx // 64
    cols = idx % 64
    return (float(rows.mean()), float(cols.mean()))


def evaluate_params(K, offset, scale, wind_speed, wind_dir, layers, n_seeds, cutoffs, logits=None):
    max_step = max(cutoffs) + 6
    res = run_simulation(n_runs=n_seeds, max_step=max_step, wind_speed=wind_speed, wind_dir=wind_dir,
                        layers=layers, K=K, logit_offset=offset, wind_scale=scale, seed=42, record_steps=cutoffs, logits=logits)
    out = {}
    for c in cutoffs:
        aff_prob = res["affected"][c].ravel()
        bur_prob = res["burning"][c].ravel()
        tr = truth_arrays(load_truth(), c)
        y_aff = tr["affected"]
        y_bur = tr["burning"]
        y_new3 = tr["new3"]
        y_new6 = tr["new6"]
        burnable = tr["burnable"]
        # metrics on burnable cells only
        bm = burnable.astype(bool)
        # ROC-AUC affected
        try:
            auc_aff = roc_auc_score(y_aff[bm], aff_prob[bm])
        except Exception:
            auc_aff = float("nan")
        # Brier affected
        brier_aff = brier_score_loss(y_aff[bm], aff_prob[bm])
        # PR-AUC burning
        try:
            pr_bur = average_precision_score(y_bur[bm], bur_prob[bm])
        except Exception:
            pr_bur = float("nan")
        # new affected
        n3p = res["new_affected_3"].get(c)
        n6p = res["new_affected_6"].get(c)
        pr_n3 = average_precision_score(y_new3[bm], n3p.ravel()[bm]) if n3p is not None else float("nan")
        pr_n6 = average_precision_score(y_new6[bm], n6p.ravel()[bm]) if n6p is not None else float("nan")
        sim_count = float(aff_prob[bm].sum())
        sim_burn_count = float(bur_prob[bm].sum())
        truth_centroid = centroid_of_mask(y_aff)
        sim_centroid = centroid_of_mask((aff_prob > 0.5).astype(int))  # binary sim? use weighted
        # weighted sim centroid
        w = aff_prob[bm]
        cells = np.where(bm)[0]
        if w.sum() > 0:
            rr = cells // 64
            cc = cells % 64
            sim_cr = float(np.sum(w * rr) / np.sum(w))
            sim_cc = float(np.sum(w * cc) / np.sum(w))
        else:
            sim_cr, sim_cc = (np.nan, np.nan)
        out[c] = {
            "sim_affected_count": sim_count,
            "sim_burning_count": sim_burn_count,
            "truth_affected_count": int(y_aff.sum()),
            "truth_burning_count": int(y_bur.sum()),
            "roc_auc_affected": float(auc_aff),
            "brier_affected": float(brier_aff),
            "pr_auc_burning": float(pr_bur),
            "pr_auc_new3": float(pr_n3),
            "pr_auc_new6": float(pr_n6),
            "truth_centroid": truth_centroid,
            "sim_centroid": (sim_cr, sim_cc),
        }
    return out


def loss_for_params(K, offset, scale, wind_speed, wind_dir, layers, truth, logits=None):
    max_step = 42
    res = run_simulation(n_runs=40, max_step=max_step, wind_speed=wind_speed, wind_dir=wind_dir,
                        layers=layers, K=K, logit_offset=offset, wind_scale=scale, seed=123, record_steps=CUTOFFS_TRAIN, logits=logits)
    # squared log-ratio of counts
    loss = 0.0
    brier_sum = 0.0
    for c in CUTOFFS_TRAIN:
        aff_prob = res["affected"][c].ravel()
        tr = truth_arrays(truth, c)
        y = tr["affected"]
        bm = tr["burnable"].astype(bool)
        sim_count = float(aff_prob[bm].sum())
        true_count = float(tr["affected"].sum())  # all burnable truth count = TRUTH_COUNTS
        true_count = float(TRUTH_COUNTS[c])
        if sim_count <= 0:
            sim_count = 1e-6
        lratio = np.log(sim_count / true_count)
        loss += float(lratio * lratio)
        # Brier on affected_now
        brier_sum += brier_score_loss(y[bm], aff_prob[bm])
    loss += brier_sum
    return loss


def main():
    layers = load_core_layers()
    truth = load_truth()
    wind_speed, wind_dir = build_cal01_wind(72)

    scales = [0.5, 1.0, 1.5, 2.0]
    logits_by_scale = {sc: __import__("src.core.fire_sim", fromlist=["precompute_logits"]).precompute_logits(wind_speed, wind_dir, layers, sc) for sc in scales}
    # coarse grid
    best = None
    for K in range(4, 13):
        for offset in [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]:
            for scale in scales:
                l = loss_for_params(K, offset, scale, wind_speed, wind_dir, layers, truth, logits=logits_by_scale[scale])
                if best is None or l < best[0]:
                    best = (l, K, offset, scale)
                print(f"K={K} offset={offset} scale={scale} loss={l:.4f}", flush=True)
    _, K, offset, scale = best
    print("BEST", K, offset, scale)

    params = {"K": int(K), "logit_offset": float(offset), "wind_scale": float(scale)}
    PARAMS_PATH.write_text(json.dumps(params, indent=2))

    print("saved", PARAMS_PATH)

    unc_logits = logits_by_scale[1.0]
    cal_logits = logits_by_scale[scale] if scale in logits_by_scale else logits_by_scale[1.0]
    if 1.0 not in logits_by_scale:
        logits_by_scale[1.0] = __import__("src.core.fire_sim", fromlist=["precompute_logits"]).precompute_logits(wind_speed, wind_dir, layers, 1.0)
        unc_logits = logits_by_scale[1.0]
    unc = evaluate_params(6, 0.0, 1.0, wind_speed, wind_dir, layers, 200, ALL_CUTOFFS, logits=unc_logits)
    cal = evaluate_params(K, offset, scale, wind_speed, wind_dir, layers, 200, ALL_CUTOFFS, logits=cal_logits)

    summary = {"uncalibrated": unc, "calibrated": cal, "params": params}
    Path("docs/fire_sim_eval.json").write_text(json.dumps(summary, indent=2))
    oc = orientation_check()
    Path("docs/orientation_check.json").write_text(json.dumps(oc, indent=2))
    for name, ev in [("uncalibrated", unc), ("calibrated", cal)]:
        print("\n===", name, "===")
        for c in ALL_CUTOFFS:
            e = ev[c]
            print(c, "sim_aff=%.1f" % e["sim_affected_count"], "truth_aff=%d" % e["truth_affected_count"],
                  "sim_burn=%.1f" % e["sim_burning_count"], "truth_burn=%d" % e["truth_burning_count"],
                  "AUC=%.3f" % e["roc_auc_affected"], "Brier=%.3f" % e["brier_affected"],
                  "PRburn=%.3f" % e["pr_auc_burning"], "PRn3=%.3f" % e["pr_auc_new3"], "PRn6=%.3f" % e["pr_auc_new6"],
                  "truth_centroid=(%.2f,%.2f)" % e["truth_centroid"], "sim_centroid=(%.2f,%.2f)" % e["sim_centroid"])


if __name__ == "__main__":
    main()
