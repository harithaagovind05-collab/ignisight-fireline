"""Export the spread-probability model metrics for the platform contract.

Fixes the feature-importance export:
  * feature_importance = |raw coef| x training feature std (single scaling)
  * adds permutation importance (5-fold GroupKFold by scenario_id, PR-AUC drop,
    20 repeats)
  * writes signed raw coefficients and training std for transparency

Usage:
    python -m src.core.export_model_metrics
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.spread_model import (  # noqa: E402
    FEATURE_NAMES,
    logistic_coefficients,
    make_models,
    permutation_importance_grouped_cv,
    prepare_training_data,
    standardised_importance,
    training_feature_std,
)
from src.ml.export_metrics import confusion_at_threshold  # noqa: E402

CV_PATH = ROOT / "docs" / "spread_cv_results.json"
OUT_PATH = ROOT / "platform" / "data" / "processed" / "model_metrics.json"
MODEL_PATH = ROOT / "models" / "spread_model.joblib"
DATA_SOURCE = "provided core historical_transitions.csv"
THRESHOLD_METRIC = "f1"


def _out_of_fold_predictions(X, y, groups, model):
    gkf = GroupKFold(n_splits=5)
    oof = np.zeros(len(y), dtype=float)
    for tr_idx, va_idx in gkf.split(X, y, groups):
        fitted = clone(model)
        fitted.fit(X.iloc[tr_idx], y[tr_idx])
        oof[va_idx] = fitted.predict_proba(X.iloc[va_idx])[:, 1]
    return oof


def _best_threshold(y, prob):
    candidates = np.linspace(0.01, 0.99, 99)
    scores = [f1_score(y, (prob >= t).astype(int)) for t in candidates]
    return float(candidates[int(np.argmax(scores))])


def build_record(n_repeats: int = 20, random_state: int = 42) -> dict:
    import joblib

    model = joblib.load(MODEL_PATH)
    cv = json.loads(CV_PATH.read_text(encoding="utf-8"))
    X, y, groups, _ = prepare_training_data()
    model_name = "logistic_regression"
    oof = _out_of_fold_predictions(X, y, groups, make_models(random_state=random_state)[model_name])
    threshold = _best_threshold(y, oof)
    cm = confusion_at_threshold(y, oof, threshold)
    tn, fp = cm[0]
    fn, tp = cm[1]
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    models_cv = cv.get("models", cv)
    lr_cv = models_cv[model_name]

    std_imp = standardised_importance(model)
    raw_coef = logistic_coefficients(model)
    std = training_feature_std(model)
    perm_imp = permutation_importance_grouped_cv(
        X, y, groups, model_name=model_name, n_splits=5,
        n_repeats=n_repeats, random_state=random_state,
    )

    record = {
        "roc_auc": float(lr_cv["roc_auc_mean"]),
        "pr_auc": float(lr_cv["pr_auc_mean"]),
        "brier": float(lr_cv["brier_mean"]),
        "base_rate": float(cv["base_rate"]),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "threshold": float(threshold),
        "confusion_matrix": cm,
        "confusion_counts": {"TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn)},
        "feature_importance": {name: float(std_imp[name]) for name in FEATURE_NAMES},
        "best_model": model_name,
        "calibration_method": "none (reliability adequate)",
        "threshold_metric": THRESHOLD_METRIC,
        "cv_table": models_cv,
        "test_set": {
            "size": int(len(y)),
            "positives": int(np.sum(y)),
            "split": "5-fold GroupKFold by scenario_id (out-of-fold)",
            "confusion_matrix_order": "[[TN, FP], [FN, TP]] at y_prob >= threshold",
        },
        "data_source": DATA_SOURCE,
        "feature_importance_standardised": {name: float(std_imp[name]) for name in FEATURE_NAMES},
        "feature_importance_raw_coefficients": {name: float(raw_coef[name]) for name in FEATURE_NAMES},
        "feature_importance_training_std": {name: float(std[name]) for name in FEATURE_NAMES},
        "feature_importance_permutation": {name: float(perm_imp[name]) for name in FEATURE_NAMES},
        "feature_importance_permutation_method": (
            f"5-fold GroupKFold by scenario_id, PR-AUC drop, {n_repeats} repeats"
        ),
    }
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-repeats", type=int, default=20)
    parser.add_argument("--output", default=str(OUT_PATH))
    args = parser.parse_args(argv)
    record = build_record(n_repeats=args.n_repeats)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out}")
    print("threshold", record["threshold"], "cm", record["confusion_matrix"])
    print("standardised importance", record["feature_importance_standardised"])
    print("raw coefficients", record["feature_importance_raw_coefficients"])
    print("training std", record["feature_importance_training_std"])
    print("permutation importance", record["feature_importance_permutation"])


if __name__ == "__main__":
    main()
