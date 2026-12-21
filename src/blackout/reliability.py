"""Reliability model for cleaned thermal sensor packets."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.blackout.clean_packets import get_available

CUTOFFS = [18, 30, 42, 54, 66]
FEATURES = ["thermal_value", "source_id", "age", "quality_hint"]


def _truth_for_cutoff(truth_df: pd.DataFrame, cutoff: int) -> pd.DataFrame:
    sub = truth_df[truth_df["cutoff_step"] == cutoff][["cell_id", "burning_now"]].copy()
    sub = sub.rename(columns={"burning_now": "label"})
    return sub


def build_reliability_dataset(
    thermal_df: pd.DataFrame, truth_df: pd.DataFrame, cutoffs=CUTOFFS
) -> pd.DataFrame:
    """Build a labelled dataset for reliability modelling (CAL01 only)."""
    frames = []
    for cutoff in cutoffs:
        avail = get_available(thermal_df, cutoff)
        avail = avail[avail["event_step"] <= cutoff].copy()
        avail["age"] = cutoff - avail["event_step"]
        avail["cutoff_step"] = cutoff
        truth = _truth_for_cutoff(truth_df, cutoff)
        merged = avail.merge(truth, on="cell_id", how="left")
        merged = merged[merged["label"].notna()].copy()
        merged["label"] = merged["label"].astype(int)
        frames.append(merged)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def age_bin(age: int) -> str:
    if age == 0:
        return "0"
    if 1 <= age <= 2:
        return "1-2"
    if 3 <= age <= 5:
        return "3-5"
    if 6 <= age <= 12:
        return "6-12"
    return "13+"


def _make_pipeline(with_quality: bool = True) -> Pipeline:
    numeric = ["thermal_value", "age"]
    if with_quality:
        numeric = numeric + ["quality_hint"]
    categorical = ["source_id"]
    pre = ColumnTransformer(
        [
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )
    clf = LogisticRegression(max_iter=1000)
    return Pipeline([("pre", pre), ("clf", clf)])


def _safe_metrics(y_true, y_prob) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    out = {"n": int(len(y_true))}
    if len(np.unique(y_true)) < 2:
        out["roc_auc"] = float("nan")
        out["pr_auc"] = float("nan")
    else:
        out["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        out["pr_auc"] = float(average_precision_score(y_true, y_prob))
    out["brier"] = float(brier_score_loss(y_true, y_prob))
    return out


def loco_evaluation(dataset: pd.DataFrame) -> pd.DataFrame:
    """Leave-one-cutoff-out evaluation. Returns per-source metrics."""
    preds = []
    for test_cutoff in sorted(dataset["cutoff_step"].unique()):
        train = dataset[dataset["cutoff_step"] != test_cutoff]
        test = dataset[dataset["cutoff_step"] == test_cutoff].copy()
        model = _make_pipeline(with_quality=True)
        model.fit(train[FEATURES], train["label"])
        prob = model.predict_proba(test[FEATURES])[:, 1]
        test = test.copy()
        test["prob"] = prob
        test["test_cutoff"] = test_cutoff
        preds.append(test)
    pred_df = pd.concat(preds, ignore_index=True)

    rows = []
    for source, g in pred_df.groupby("source_id"):
        m = _safe_metrics(g["label"], g["prob"])
        rows.append({"source_id": source, **m})

    # Age decay per source and age bin.
    age_rows = []
    pred_df["age_bin"] = pred_df["age"].map(age_bin)
    for source, g in pred_df.groupby("source_id"):
        for b in ["0", "1-2", "3-5", "6-12", "13+"]:
            sub = g[g["age_bin"] == b]
            if len(sub) == 0:
                continue
            m = _safe_metrics(sub["label"], sub["prob"])
            age_rows.append({"source_id": source, "age_bin": b, **m})
    age_df = pd.DataFrame(age_rows)

    # Return combined as attrs? We'll return source metrics and store age_df globally not ideal.
    # Instead attach age_df to the returned DataFrame attrs.
    result = pd.DataFrame(rows)
    result.attrs["age_decay"] = age_df
    result.attrs["predictions"] = pred_df
    return result


def quality_hint_ablation(dataset: pd.DataFrame) -> pd.DataFrame:
    """Compare LOCO performance with and without quality_hint."""
    rows = []
    for with_q in [True, False]:
        preds = []
        for test_cutoff in sorted(dataset["cutoff_step"].unique()):
            train = dataset[dataset["cutoff_step"] != test_cutoff]
            test = dataset[dataset["cutoff_step"] == test_cutoff].copy()
            model = _make_pipeline(with_quality=with_q)
            model.fit(train[["thermal_value", "source_id", "age"] + (["quality_hint"] if with_q else [])], train["label"])
            cols = ["thermal_value", "source_id", "age"] + (["quality_hint"] if with_q else [])
            prob = model.predict_proba(test[cols])[:, 1]
            test = test.copy()
            test["prob"] = prob
            preds.append(test)
        pred_df = pd.concat(preds, ignore_index=True)
        m = _safe_metrics(pred_df["label"], pred_df["prob"])
        rows.append({"quality_hint": with_q, **m})
    return pd.DataFrame(rows)


def conflict_accuracy(thermal_df: pd.DataFrame, truth_df: pd.DataFrame, cutoffs=CUTOFFS) -> pd.DataFrame:
    """How often each source is right in conflicting readings."""
    records = []
    for cutoff in cutoffs:
        avail = get_available(thermal_df, cutoff)
        avail = avail[(avail["event_step"] <= cutoff)].copy()
        truth = _truth_for_cutoff(truth_df, cutoff)
        merged = avail.merge(truth, on="cell_id", how="left")
        merged = merged[merged["label"].notna()].copy()
        merged["label"] = merged["label"].astype(int)

        grouped = merged.groupby(["cell_id", "event_step"])
        for _, g in grouped:
            if g["source_id"].nunique() < 2:
                continue
            if g["thermal_value"].max() - g["thermal_value"].min() <= 0.3:
                continue
            # conflict: evaluate each source reading
            truth_label = int(g["label"].iloc[0])
            for _, r in g.iterrows():
                reading_right = int((r["thermal_value"] >= 0.5) == bool(truth_label))
                records.append({"source_id": r["source_id"], "right": reading_right})

    if not records:
        return pd.DataFrame(columns=["source_id", "n_conflicts", "accuracy"])
    rdf = pd.DataFrame(records)
    out = rdf.groupby("source_id").agg(n_conflicts=("right", "size"), n_right=("right", "sum")).reset_index()
    out["accuracy"] = out["n_right"] / out["n_conflicts"]
    return out[["source_id", "n_conflicts", "accuracy"]]


def fit_final_model(dataset: pd.DataFrame) -> Pipeline:
    model = _make_pipeline(with_quality=True)
    model.fit(dataset[FEATURES], dataset["label"])
    return model


def main():
    raw_thermal = pd.read_csv("data/raw/thermal_packets.csv")
    raw_weather = pd.read_csv("data/raw/weather_packets.csv")
    from src.blackout.clean_packets import clean_thermal_packets, clean_weather_packets

    thermal = clean_thermal_packets(raw_thermal)
    # CAL01 only
    thermal = thermal[thermal["scenario_id"] == "CAL01"].copy()
    truth = pd.read_csv("data/raw/calibration_truth.csv")
    truth = truth[truth["scenario_id"] == "CAL01"].copy()

    dataset = build_reliability_dataset(thermal, truth)
    print("Reliability dataset rows:", len(dataset))

    source_metrics = loco_evaluation(dataset)
    print("\nPer-source LOCO metrics:")
    print(source_metrics.to_string(index=False))

    age_decay = source_metrics.attrs["age_decay"]
    print("\nAge decay:")
    print(age_decay.to_string(index=False))

    conflicts = conflict_accuracy(thermal, truth)
    print("\nConflict accuracy:")
    print(conflicts.to_string(index=False))

    ablation
    rdf = pd.DataFrame(records)
    out = rdf.groupby("source_id").agg(n_conflicts=("right", "size"), n_right=("right", "sum")).reset_index()
    out["accuracy"] = out["n_right"] / out["n_conflicts"]
    return out[["source_id", "n_conflicts", "accuracy"]]


def fit_final_model(dataset: pd.DataFrame) -> Pipeline:
    model = _make_pipeline(with_quality=True)
    model.fit(dataset[FEATURES], dataset["label"])
    return model


def main():
    raw_thermal = pd.read_csv("data/raw/thermal_packets.csv")
    from src.blackout.clean_packets import clean_thermal_packets

    thermal = clean_thermal_packets(raw_thermal)
    thermal = thermal[thermal["scenario_id"] == "CAL01"].copy()
    truth = pd.read_csv("data/raw/calibration_truth.csv")
    truth = truth[truth["scenario_id"] == "CAL01"].copy()

    dataset = build_reliability_dataset(thermal, truth)
    print("Reliability dataset rows:", len(dataset))

    source_metrics = loco_evaluation(dataset)
    print("\nPer-source LOCO metrics:")
    print(source_metrics.to_string(index=False))

    age_decay = source_metrics.attrs["age_decay"]
    print("\nAge decay:")
    print(age_decay.to_string(index=False))

    conflicts = conflict_accuracy(thermal, truth)
    print("\nConflict accuracy:")
    print(conflicts.to_string(index=False))

    ablation = quality_hint_ablation(dataset)
    print("\nQuality hint ablation:")
    print(ablation.to_string(index=False))

    model = fit_final_model(dataset)
    Path("models").mkdir(exist_ok=True)
    joblib.dump(model, "models/sensor_reliability.joblib")
    print("\nSaved models/sensor_reliability.joblib")

    best = source_metrics.sort_values("roc_auc", ascending=False).iloc[0]
    print("\nFINDING: most trusted source:", best["source_id"], "ROC-AUC=%.3f" % best["roc_auc"])
    if ablation.loc[ablation.quality_hint, "roc_auc"].iloc[0] > ablation.loc[~ablation.quality_hint, "roc_auc"].iloc[0]:
        print("FINDING: quality_hint helps")
    else:
        print("FINDING: quality_hint does not help")
    ad = age_decay[age_decay["source_id"] == best["source_id"]]
    if "0" in set(ad["age_bin"]) and "6-12" in set(ad["age_bin"]):
        a0 = ad[ad["age_bin"] == "0"]["roc_auc"].iloc[0]
        a6 = ad[ad["age_bin"] == "6-12"]["roc_auc"].iloc[0]
        print("FINDING: AUC decays from %.3f (age 0) to %.3f (age 6-12)" % (a0, a6))

    report = {
        "source_metrics": source_metrics.to_dict(orient="records"),
        "age_decay": age_decay.to_dict(orient="records"),
        "conflicts": conflicts.to_dict(orient="records"),
        "quality_ablation": ablation.to_dict(orient="records"),
    }
    Path("docs").mkdir(exist_ok=True)
    Path("docs/blackout_reliability.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
