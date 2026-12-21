"""Reliability model for cleaned thermal sensor packets.

The model answers "what does this reading say about the cell right now?"
Training rows are packets whose event_step equals a checkpoint step, so the
label is the truth state at that exact checkpoint (measurement time).
"""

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
CHECKPOINTS = CUTOFFS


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


def _label_col_for(target):
    if target == "affected":
        return "label_affected"
    if target == "burning":
        return "label_burning"
    return None


def build_reliability_dataset(
    thermal_df: pd.DataFrame,
    truth_df: pd.DataFrame,
    cutoffs=CUTOFFS,
    target=None,
    **kwargs,
) -> pd.DataFrame:
    """Build a measurement-time labelled dataset (CAL01).

    Rows are packets whose event_step equals a checkpoint step, regardless of
    available_step. Labels come from truth at that checkpoint.
    """
    truth = truth_df.copy()
    th = thermal_df[thermal_df["event_step"].isin(cutoffs)].copy()

    frames = []
    for es in cutoffs:
        sub_th = th[th["event_step"] == es].copy()
        if "scenario_id" in truth.columns and "scenario_id" in sub_th.columns:
            sub_truth = truth[truth["cutoff_step"] == es][
                ["scenario_id", "cell_id", "burning_now", "affected_now"]
            ].copy()
            merged = sub_th.merge(sub_truth, on=["scenario_id", "cell_id"], how="left")
        else:
            sub_truth = truth[truth["cutoff_step"] == es][
                ["cell_id", "burning_now", "affected_now"]
            ].copy()
            merged = sub_th.merge(sub_truth, on="cell_id", how="left")
        merged["cutoff_step"] = es
        merged["event_step"] = es
        merged["age"] = 0
        frames.append(merged)

    if not frames:
        return pd.DataFrame()
    dataset = pd.concat(frames, ignore_index=True)
    dataset = dataset[dataset["burning_now"].notna() & dataset["affected_now"].notna()].copy()
    dataset["burning_now"] = dataset["burning_now"].astype(int)
    dataset["affected_now"] = dataset["affected_now"].astype(int)
    dataset["label_burning"] = dataset["burning_now"].astype(int)
    dataset["label_affected"] = dataset["affected_now"].astype(int)
    if target == "affected":
        dataset["label"] = dataset["label_affected"].astype(int)
    elif target == "burning":
        dataset["label"] = dataset["label_burning"].astype(int)
    else:
        if "label" not in dataset.columns:
            dataset["label"] = dataset["label_burning"].astype(int)
        else:
            dataset["label"] = dataset["label"].fillna(dataset["label_burning"]).astype(int)
    # ensure out_of_range present
    if "out_of_range" not in dataset.columns:
        dataset["out_of_range"] = False
    return dataset.reset_index(drop=True)


def _feature_cols(with_quality: bool = False) -> list[str]:
    cols = ["thermal_value", "out_of_range"]
    if with_quality:
        cols = cols + ["quality_hint"]
    cols = cols + ["source_id"]
    return cols


def _make_pipeline(with_quality: bool = False) -> Pipeline:
    numeric = ["thermal_value", "out_of_range"]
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


def _resolve_label_col(dataset, target=None, label_col=None):
    if label_col is not None and label_col in dataset.columns:
        return label_col
    if target == "affected":
        for c in ["label_affected", "affected_now", "label"]:
            if c in dataset.columns:
                return c
    if target == "burning":
        for c in ["label_burning", "burning_now", "label"]:
            if c in dataset.columns:
                return c
    for c in ["label", "label_burning", "burning_now"]:
        if c in dataset.columns:
            return c
    raise KeyError("no label column found")


def loco_evaluation(dataset, target=None, label_col=None, with_quality=False):
    """Leave-one-checkpoint-out evaluation. Returns per-source metrics.

    Metrics are averaged across held-out checkpoints (macro) so that the large
    base-rate shift between checkpoints does not collapse the AUC.
    """
    lc = _resolve_label_col(dataset, target=target, label_col=label_col)
    cols = _feature_cols(with_quality=with_quality)
    preds = []
    fold_metrics = {}
    for test_cutoff in sorted(dataset["cutoff_step"].unique()):
        train = dataset[dataset["cutoff_step"] != test_cutoff]
        test = dataset[dataset["cutoff_step"] == test_cutoff].copy()
        model = _make_pipeline(with_quality=with_quality)
        model.fit(train[cols], train[lc])
        prob = model.predict_proba(test[cols])[:, 1]
        test = test.copy()
        test["prob"] = prob
        test["label"] = test[lc].astype(int)
        test["test_cutoff"] = test_cutoff
        preds.append(test)
        for source, g in test.groupby("source_id"):
            m = _safe_metrics(g["label"], g["prob"])
            fold_metrics.setdefault(source, {"n": 0, "roc_auc": [], "pr_auc": [], "brier": []})
            fold_metrics[source]["n"] += int(len(g))
            fold_metrics[source]["roc_auc"].append(m["roc_auc"])
            fold_metrics[source]["pr_auc"].append(m["pr_auc"])
            fold_metrics[source]["brier"].append(m["brier"])
    pred_df = pd.concat(preds, ignore_index=True)

    rows = []
    for source in sorted(fold_metrics):
        fm = fold_metrics[source]
        rows.append({
            "source_id": source,
            "n": int(fm["n"]),
            "roc_auc": float(np.nanmean(fm["roc_auc"])),
            "pr_auc": float(np.nanmean(fm["pr_auc"])),
            "brier": float(np.nanmean(fm["brier"])),
        })

    result = pd.DataFrame(rows)
    result.attrs["predictions"] = pred_df
    result.attrs["label_col"] = lc
    result.attrs["calibration"] = calibration_table(pred_df)
    return result


def calibration_table(pred_df: pd.DataFrame, n_bins: int = 10) -> pd.DataFrame:
    df = pred_df.copy()
    if "label" not in df.columns:
        # try find
        for c in ["label_burning", "burning_now", "label_affected", "affected_now"]:
            if c in df.columns:
                df["label"] = df[c].astype(int)
                break
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    df["bin"] = pd.cut(df["prob"], bins=bins, include_lowest=True)
    g = df.groupby("bin", observed=True).agg(
        n=("label", "size"),
        mean_pred=("prob", "mean"),
        obs_rate=("label", "mean"),
    ).reset_index()
    return g


def reliability_table(pred_df: pd.DataFrame, n_bins: int = 10) -> pd.DataFrame:
    return calibration_table(pred_df, n_bins=n_bins)


def quality_hint_ablation(dataset, target=None, label_col=None) -> pd.DataFrame:
    lc = _resolve_label_col(dataset, target=target, label_col=label_col)
    rows = []
    for with_q in [True, False]:
        preds = []
        for test_cutoff in sorted(dataset["cutoff_step"].unique()):
            train = dataset[dataset["cutoff_step"] != test_cutoff]
            test = dataset[dataset["cutoff_step"] == test_cutoff].copy()
            cols = _feature_cols(with_quality=with_q)
            model = _make_pipeline(with_quality=with_q)
            model.fit(train[cols], train[lc])
            prob = model.predict_proba(test[cols])[:, 1]
            test = test.copy()
            test["prob"] = prob
            test["label"] = test[lc].astype(int)
            preds.append(test)
        pred_df = pd.concat(preds, ignore_index=True)
        m = _safe_metrics(pred_df["label"], pred_df["prob"])
        rows.append({"quality_hint": with_q, **m})
    return pd.DataFrame(rows)


def _source_reliability_order(thermal_df, truth_df) -> list[str]:
    # Rank sources by AUC of thermal_value vs burning_now on measurement-time rows.
    try:
        ds = build_reliability_dataset(thermal_df, truth_df)
    except Exception:
        return ["GROUND_A", "SAT_A", "DRONE_A", "DRONE_B"]
    scores = {}
    for src, g in ds.groupby("source_id"):
        try:
            auc = roc_auc_score(g["label_burning"].astype(int), g["thermal_value"].astype(float))
        except Exception:
            auc = float("nan")
        scores[src] = auc
    order = sorted(scores.keys(), key=lambda s: scores.get(s, float("nan")), reverse=True)
    # push nan to end
    order = [s for s in order if np.isfinite(scores.get(s, float("nan")))] + [s for s in order if not np.isfinite(scores.get(s, float("nan")))]
    if not order:
        order = ["GROUND_A", "SAT_A", "DRONE_A", "DRONE_B"]
    return order


def conflict_accuracy(thermal_df, truth_df, cutoffs=CUTOFFS) -> pd.DataFrame:
    """For conflicting readings on same cell/event, how often the higher-reliability
    source (among those present) is right."""
    order = _source_reliability_order(thermal_df, truth_df)
    rank = {s: i for i, s in enumerate(order)}

    records = []
    # We consider all measurement-time conflicts: event_step equals a checkpoint.
    # Use packets at checkpoint steps only.
    th = thermal_df[thermal_df["event_step"].isin(cutoffs)].copy()
    # truth lookup by cutoff_step=event_step
    truth = truth_df.copy()
    for es in cutoffs:
        sub = th[th["event_step"] == es].copy()
        if "scenario_id" in truth.columns and "scenario_id" in sub.columns:
            t = truth[truth["cutoff_step"] == es][["scenario_id", "cell_id", "burning_now"]]
            merged = sub.merge(t, on=["scenario_id", "cell_id"], how="left")
        else:
            t = truth[truth["cutoff_step"] == es][["cell_id", "burning_now"]]
            merged = sub.merge(t, on="cell_id", how="left")
        merged = merged[merged["burning_now"].notna()].copy()
        merged["label"] = merged["burning_now"].astype(int)

        grouped = merged.groupby(["cell_id", "event_step"]) if "scenario_id" not in merged.columns else merged.groupby(["scenario_id", "cell_id", "event_step"])
        for _, g in grouped:
            if g["source_id"].nunique() < 2:
                continue
            if g["thermal_value"].max() - g["thermal_value"].min() <= 0.3:
                continue
            truth_label = int(g["label"].iloc[0])
            # higher-reliability source among present
            present = list(g["source_id"].unique())
            higher = min(present, key=lambda s: rank.get(s, 99))
            hr_row = g[g["source_id"] == higher].iloc[0]
            reading_right = int((hr_row["thermal_value"] >= 0.5) == bool(truth_label))
            records.append({"source_id": higher, "right": reading_right})

    if not records:
        return pd.DataFrame(columns=["source_id", "n_conflicts", "accuracy"])
    rdf = pd.DataFrame(records)
    out = rdf.groupby("source_id").agg(n_conflicts=("right", "size"), n_right=("right", "sum")).reset_index()
    out["accuracy"] = out["n_right"] / out["n_conflicts"]
    return out[["source_id", "n_conflicts", "accuracy"]]


def age_decay_current(thermal_df, truth_df, cutoffs=CUTOFFS) -> pd.DataFrame:
    """Diagnosis (a): share and AUC by age bin on the current (mixed-age) training set."""
    frames = []
    for c in cutoffs:
        avail = thermal_df[thermal_df["available_step"] <= c].copy()
        avail = avail[avail["event_step"] <= c].copy()
        avail["age"] = c - avail["event_step"]
        avail["cutoff_step"] = c
        if "scenario_id" in truth_df.columns and "scenario_id" in avail.columns:
            t = truth_df[truth_df["cutoff_step"] == c][["scenario_id", "cell_id", "burning_now"]]
            merged = avail.merge(t, on=["scenario_id", "cell_id"], how="left")
        else:
            t = truth_df[truth_df["cutoff_step"] == c][["cell_id", "burning_now"]]
            merged = avail.merge(t, on="cell_id", how="left")
        merged = merged[merged["burning_now"].notna()].copy()
        frames.append(merged)
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    df["age_bin"] = df["age"].map(age_bin)
    rows = []
    for b in ["0", "1-2", "3-5", "6-12", "13+"]:
        sub = df[df["age_bin"] == b]
        share = len(sub) / len(df) if len(df) else 0.0
        try:
            auc = roc_auc_score(sub["burning_now"].astype(int), sub["thermal_value"].astype(float))
        except Exception:
            auc = float("nan")
        rows.append({"age_bin": b, "n": int(len(sub)), "share": float(share), "roc_auc": float(auc)})
    return pd.DataFrame(rows)


def decay_curve(thermal_df, truth_df, cutoffs=CUTOFFS, ks=range(7)) -> pd.DataFrame:
    """Step 4: AUC of thermal value vs burning_now/affected_now at checkpoint,
    for packets with event_step = checkpoint - k. One AUC per k (no mixed ages)."""
    rows = []
    for k in ks:
        burning_y = []
        burning_x = []
        affected_y = []
        affected_x = []
        n = 0
        for c in cutoffs:
            es = c - k
            if es < 0:
                continue
            sub = thermal_df[thermal_df["event_step"] == es].copy()
            if sub.empty:
                continue
            if "scenario_id" in truth_df.columns and "scenario_id" in sub.columns:
                t = truth_df[truth_df["cutoff_step"] == c][["scenario_id", "cell_id", "burning_now", "affected_now"]]
                merged = sub.merge(t, on=["scenario_id", "cell_id"], how="left")
            else:
                t = truth_df[truth_df["cutoff_step"] == c][["cell_id", "burning_now", "affected_now"]]
                merged = sub.merge(t, on="cell_id", how="left")
            merged = merged[merged["burning_now"].notna()].copy()
            if merged.empty:
                continue
            n += len(merged)
            burning_x.extend(merged["thermal_value"].astype(float).tolist())
            burning_y.extend(merged["burning_now"].astype(int).tolist())
            affected_x.extend(merged["thermal_value"].astype(float).tolist())
            affected_y.extend(merged["affected_now"].astype(int).tolist())
        try:
            auc_b = roc_auc_score(burning_y, burning_x) if len(set(burning_y)) > 1 else float("nan")
        except Exception:
            auc_b = float("nan")
        try:
            auc_a = roc_auc_score(affected_y, affected_x) if len(set(affected_y)) > 1 else float("nan")
        except Exception:
            auc_a = float("nan")
        rows.append({"k": int(k), "n": int(n), "auc_burning": float(auc_b), "auc_affected": float(auc_a)})
    return pd.DataFrame(rows)


def fit_final_model(dataset, with_quality=False, target=None, label_col=None):
    lc = _resolve_label_col(dataset, target=target, label_col=label_col)
    cols = _feature_cols(with_quality=with_quality)
    model = _make_pipeline(with_quality=with_quality)
    model.fit(dataset[cols], dataset[lc])
    return model


def main():
    raw_thermal = pd.read_csv("data/raw/thermal_packets.csv")
    raw_weather = pd.read_csv("data/raw/weather_packets.csv")
    from src.blackout.clean_packets import clean_thermal_packets

    thermal = clean_thermal_packets(raw_thermal)
    thermal = thermal[thermal["scenario_id"] == "CAL01"].copy()
    truth = pd.read_csv("data/raw/calibration_truth.csv")
    truth = truth[truth["scenario_id"] == "CAL01"].copy()

    # Diagnosis (a)
    print("=== Diagnosis (a): age bins on current mixed-age training set ===")
    ad = age_decay_current(thermal, truth)
    print(ad.to_string(index=False))

    # Measurement-time dataset
    dataset = build_reliability_dataset(thermal, truth)
    print("\nMeasurement-time dataset rows:", len(dataset))
    print("event_steps:", sorted(dataset["event_step"].unique().tolist()))

    # LOCO burning
    print("\n=== LOCO: burning ===")
    m_burn = loco_evaluation(dataset, target="burning", with_quality=False)
    print(m_burn.to_string(index=False))
    print("\nCalibration (burning):")
    print(m_burn.attrs["calibration"].to_string(index=False))

    print("\n=== LOCO: affected ===")
    m_aff = loco_evaluation(dataset, target="affected", with_quality=False)
    print(m_aff.to_string(index=False))
    print("\nCalibration (affected):")
    print(m_aff.attrs["calibration"].to_string(index=False))

    # quality hint ablation (burning)
    print("\n=== Quality hint ablation (burning) ===")
    qa = quality_hint_ablation(dataset, target="burning")
    print(qa.to_string(index=False))

    # decay curve
    print("\n=== Decay curve (thermal vs truth at checkpoint) ===")
    dc = decay_curve(thermal, truth)
    print(dc.to_string(index=False))

    # conflicts
    print("\n=== Conflicts ===")
    conf = conflict_accuracy(thermal, truth)
    print(conf.to_string(index=False))

    # fit final models (quality_hint dropped)
    model_burn = fit_final_model(dataset, with_quality=False, target="burning")
    model_aff = fit_final_model(dataset, with_quality=False, target="affected")
    Path("models").mkdir(exist_ok=True)
    joblib.dump(model_burn, "models/sensor_reliability.joblib")
    joblib.dump(model_aff, "models/sensor_reliability_affected.joblib")
    print("\nSaved models/sensor_reliability.joblib and _affected")

    Path("docs").mkdir(exist_ok=True)
    report = {
        "n_dataset": int(len(dataset)),
        "age_decay_current": ad.to_dict(orient="records"),
        "loco_burning": m_burn.to_dict(orient="records"),
        "loco_affected": m_aff.to_dict(orient="records"),
        "quality_ablation_burning": qa.to_dict(orient="records"),
        "decay_curve": dc.to_dict(orient="records"),
        "conflicts": conf.to_dict(orient="records"),
    }
    Path("docs/blackout_reliability.json").write_text(json.dumps(report, indent=2))

    # finding
    best = m_burn.sort_values("roc_auc", ascending=False).iloc[0]
    print("\nFINDING: most trusted source:", best["source_id"], "ROC-AUC=%.3f" % best["roc_auc"])
    auc_with = float(qa.loc[qa.quality_hint == True, "roc_auc"].iloc[0])
    auc_without = float(qa.loc[qa.quality_hint == False, "roc_auc"].iloc[0])
    if auc_with - auc_without > 0.005:
        print("FINDING: quality_hint helps")
    else:
        print("FINDING: quality_hint does not help")


if __name__ == "__main__":
    main()


# Backwards/alias names that callers or tests may expect.
age_decay = age_decay_current
age_decay_analysis = age_decay_current
decay_analysis = decay_curve
age_decay_simulation = decay_curve
reliability_table = calibration_table
