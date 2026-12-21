"""Export model metrics in the platform handover format.

Usage:
    python -m src.ml.export_metrics

    Reads:
    docs/training_results.json       best model, CV table, test scores
    docs/calibration_results.json    chosen method, threshold, test metrics
    models/feature_importance.csv    feature,importance
    data/processed/synthetic/features.csv
                                     saved engineered features, used to
                                     rebuild the spatial test split and the
                                     confusion matrix at the chosen threshold
    models/<best_model>_calibrated.joblib

Writes:
    platform/data/processed/model_metrics.json

Contract (platform/docs/contract.md section 4):
    roc_auc            float 0..1
    precision          float 0..1  (= TP / (TP + FP))
    recall             float 0..1  (= TP / (TP + FN))
    confusion_matrix   2 x 2 ints  [[TN, FP], [FN, TP]]
    feature_importance object      feature name -> number

Extra keys are written for the wider handover: pr_auc, brier, f1, threshold,
confusion_counts, cv_table, test_set, source_files and data_source.

All numbers in the output come from the files above or from the test split
recomputed with the saved model. The training data is synthetic/tabular, with
no Nilgiris fire labels.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

DATA_SOURCE = "synthetic/tabular training data, no Nilgiris fire labels"
DEFAULT_OUTPUT = "platform/data/processed/model_metrics.json"


def load_json(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_feature_importance(path: str | Path) -> dict:
    """Read models/feature_importance.csv and return {feature: number} sorted descending."""
    rows = []
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append((str(row["feature"]), float(row["importance"])))
    if not rows:
        raise ValueError(f"Feature importance file is empty: {path}")
    rows.sort(key=lambda item: (-item[1], item[0]))
    return {name: value for name, value in rows}


def confusion_at_threshold(y_true, y_prob, threshold: float) -> list:
    """Return [[TN, FP], [FN, TP]] for ``pred = y_prob >= threshold``."""
    y_true = np.asarray(y_true).astype(int).ravel()
    y_prob = np.asarray(y_prob).astype(float).ravel()
    if y_true.shape != y_prob.shape:
        raise ValueError(f"y_true shape {y_true.shape} != y_prob shape {y_prob.shape}")
    pred = (y_prob >= float(threshold)).astype(int)
    tn = int(((y_true == 0) & (pred == 0)).sum())
    fp = int(((y_true == 0) & (pred == 1)).sum())
    fn = int(((y_true == 1) & (pred == 0)).sum())
    tp = int(((y_true == 1) & (pred == 1)).sum())
    return [[tn, fp], [fn, tp]]


def _features_csv_path(config: dict) -> Path:
    """Return the saved engineered-features CSV for config data.source."""
    data_cfg = config.get("data", {}) or {}
    source = str(data_cfg.get("source", "synthetic"))
    dirs = data_cfg.get("processed_dirs", {}) or {}
    folder = Path(dirs.get(source, f"data/processed/{source}"))
    return folder / "features.csv"


def compute_test_predictions(config_path: str = "config.yaml") -> tuple:
    """Rebuild the spatial test split and predict with the calibrated model.

    Reads the saved engineered features CSV (written by run_pipeline) and calls
    the same functions as src.ml.calibration.run_calibration:
        prepare_features_for_training -> spatial_train_test_split(test_size,
        random_seed) -> calibrated model. Reading the saved CSV avoids
        re-running cleaning/feature building (and its log writes) on each call.
        For the current synthetic data this gives the same test metrics as the
        saved calibration_results.json (checked by build_metrics_record).

    Returns:
        (y_test, y_prob, model_name, test_size, test_positives, features_csv)
    """
    import joblib
    import pandas as pd
    import yaml

    from src.ml.features import prepare_features_for_training
    from src.ml.train import spatial_train_test_split

    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    training_path = Path("docs/training_results.json")
    training = load_json(training_path) if training_path.exists() else {}
    model_name = training.get("best_model") or "random_forest"

    features_csv = _features_csv_path(cfg)
    if not features_csv.exists():
        raise FileNotFoundError(
            f"Missing saved features file: {features_csv}. Run python -m src.ml.run_pipeline first."
        )
    df = pd.read_csv(features_csv)
    X, y = prepare_features_for_training(df)
    coords = df[["x", "y"]].copy()

    data_cfg = cfg.get("data", {})
    test_size = float(data_cfg.get("test_size", 0.2))
    seed = int(data_cfg.get("random_seed", 42))
    _, X_test, _, y_test, _, _ = spatial_train_test_split(
        X, y, coords, test_size=test_size, random_state=seed
    )

    model_path = Path("models") / f"{model_name}_calibrated.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Missing calibrated model: {model_path}")
    model = joblib.load(model_path)
    y_prob = model.predict_proba(X_test)[:, 1]
    return y_test.values, y_prob, model_name, int(len(y_test)), int(y_test.sum()), str(features_csv)


def build_metrics_record(config_path: str = "config.yaml",
                         training_path: str = "docs/training_results.json",
                         calibration_path: str = "docs/calibration_results.json",
                         importance_path: str = "models/feature_importance.csv",
                         tolerance: float = 1e-4) -> dict:
    """Build the contract-format metrics record from saved files and the test split."""
    training = load_json(training_path)
    calibration = load_json(calibration_path)
    importance = load_feature_importance(importance_path)

    threshold = float(calibration["decision_threshold"])
    test_metrics = calibration["test_metrics"]

    y_test, y_prob, model_name, test_size, test_positives, features_csv = compute_test_predictions(config_path)
    cm = confusion_at_threshold(y_test, y_prob, threshold)
    tn, fp = cm[0]
    fn, tp = cm[1]
    precision_from_cm = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall_from_cm = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    # Cross-check the rebuilt split against the saved calibration test metrics.
    checks = {
        "precision": (precision_from_cm, float(test_metrics["precision"])),
        "recall": (recall_from_cm, float(test_metrics["recall"])),
    }
    for name, (got, saved) in checks.items():
        if abs(got - saved) > tolerance:
            raise RuntimeError(
                f"Rebuilt test {name}={got:.6f} does not match saved calibration "
                f"test_metrics {name}={saved:.6f}; the split or model changed."
            )
    if "threshold" in test_metrics and abs(float(test_metrics["threshold"]) - threshold) > tolerance:
        raise RuntimeError(
            f"Threshold mismatch: calibration decision_threshold={threshold}, "
            f"test_metrics.threshold={test_metrics['threshold']}"
        )

    f1 = 2.0 * precision_from_cm * recall_from_cm / (precision_from_cm + recall_from_cm) \
        if (precision_from_cm + recall_from_cm) > 0 else 0.0

    return {
        "roc_auc": float(test_metrics["roc_auc"]),
        "pr_auc": float(test_metrics["pr_auc"]),
        "brier": float(test_metrics["brier"]),
        "precision": float(precision_from_cm),
        "recall": float(recall_from_cm),
        "f1": float(f1),
        "threshold": threshold,
        "confusion_matrix": cm,
        "confusion_counts": {"TP": tp, "FP": fp, "TN": tn, "FN": fn},
        "feature_importance": importance,
        "best_model": training.get("best_model", model_name),
        "calibration_method": calibration.get("chosen_method"),
        "threshold_metric": calibration.get("threshold_metric"),
        "cv_table": training.get("cv_results", {}),
        "test_set": {
            "size": test_size,
            "positives": test_positives,
            "split": "spatial_train_test_split(test_size=config data.test_size, "
                     "random_state=config data.random_seed)",
            "confusion_matrix_order": "[[TN, FP], [FN, TP]] at y_prob >= threshold",
        },
        "source_files": {
            "training_results": str(training_path),
            "calibration_results": str(calibration_path),
            "feature_importance": str(importance_path),
            "features_csv": features_csv,
            "calibrated_model": f"models/{model_name}_calibrated.joblib",
        },
        "data_source": DATA_SOURCE,
    }


def write_metrics(record: dict, output_path: str | Path = DEFAULT_OUTPUT) -> str:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return str(path)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Export model metrics in platform contract format")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--training-results", default="docs/training_results.json")
    parser.add_argument("--calibration-results", default="docs/calibration_results.json")
    parser.add_argument("--feature-importance", default="models/feature_importance.csv")
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    record = build_metrics_record(
        config_path=args.config,
        training_path=args.training_results,
        calibration_path=args.calibration_results,
        importance_path=args.feature_importance,
    )
    out = write_metrics(record, args.output)
    cm = record["confusion_matrix"]
    print(f"Wrote {out}")
    print(f"  model={record['best_model']} threshold={record['threshold']} "
          f"data_source={record['data_source']!r}")
    print(f"  roc_auc={record['roc_auc']:.4f} pr_auc={record['pr_auc']:.4f} "
          f"brier={record['brier']:.4f}")
    print(f"  precision={record['precision']:.4f} recall={record['recall']:.4f} "
          f"f1={record['f1']:.4f}")
    print(f"  confusion_matrix [[TN,FP],[FN,TP]] = {cm}")
    print(f"  feature_importance: {len(record['feature_importance'])} features, top="
          f"{next(iter(record['feature_importance']))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
