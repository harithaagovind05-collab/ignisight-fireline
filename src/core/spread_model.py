"""Spread-probability model for wildfire cell transitions."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.core.load_core import clean_transitions

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = ROOT / "data" / "raw" / "core_reference" / "historical_transitions.csv"
DEFAULT_MODEL_PATH = ROOT / "models" / "spread_model.joblib"
FEATURE_NAMES = [
    "fuel_density",
    "moisture",
    "slope_deg",
    "wind_toward_target_ms",
    "distance_m",
]

_MODEL_CACHE: Optional[Any] = None
MISSING_MOISTURE_VALUE: Optional[float] = None


def load_clean_transitions(path: Optional[str | Path] = None) -> pd.DataFrame:
    if path is None:
        path = DEFAULT_DATA_PATH
    return clean_transitions(path)


def prepare_training_data(df: Optional[pd.DataFrame] = None) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, float]:
    global MISSING_MOISTURE_VALUE
    if df is None:
        df = load_clean_transitions()
    moisture_median = float(df["moisture"].median())
    if not np.isfinite(moisture_median):
        moisture_median = 0.277
    moisture = df["moisture"].fillna(moisture_median).astype(float)
    X = pd.DataFrame(
        {
            "fuel_density": df["fuel_density"].astype(float),
            "moisture": moisture,
            "slope_deg": df["slope_deg"].astype(float),
            "wind_toward_target_ms": df["wind_toward_target_ms"].astype(float),
            "distance_m": df["distance_m"].astype(float),
        }
    )
    y = df["ignited_next_step"].astype(int).to_numpy()
    groups = df["scenario_id"].to_numpy()
    MISSING_MOISTURE_VALUE = moisture_median
    return X, y, groups, moisture_median


def make_models(random_state: int = 42) -> Dict[str, Any]:
    return {
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=1000,
                        C=1.0,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            random_state=random_state,
            max_iter=200,
            learning_rate=0.1,
        ),
    }


def _fold_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
    }


def cross_validate(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
    random_state: int = 42,
) -> Dict[str, Any]:
    gkf = GroupKFold(n_splits=n_splits)
    models = make_models(random_state=random_state)
    results: Dict[str, Any] = {
        "n_splits": n_splits,
        "n_rows": int(len(y)),
        "n_groups": int(len(np.unique(groups))),
        "base_rate": float(np.mean(y)),
        "models": {},
    }
    for name, model in models.items():
        fold_roc = []
        fold_pr = []
        fold_brier = []
        oof = np.zeros(len(y), dtype=float)
        for train_idx, test_idx in gkf.split(X, y, groups):
            X_train = X.iloc[train_idx]
            X_test = X.iloc[test_idx]
            y_train = y[train_idx]
            y_test = y[test_idx]
            fitted = clone(model)
            fitted.fit(X_train, y_train)
            prob = fitted.predict_proba(X_test)[:, 1]
            oof[test_idx] = prob
            m = _fold_metrics(y_test, prob)
            fold_roc.append(m["roc_auc"])
            fold_pr.append(m["pr_auc"])
            fold_brier.append(m["brier"])
        prob_true, prob_pred = calibration_curve(y, oof, n_bins=10, strategy="quantile")
        edges = np.quantile(oof, np.linspace(0.0, 1.0, 11))
        ranks = np.searchsorted(edges, oof, side="right")
        ranks = np.clip(ranks, 1, 10)
        counts = [int((ranks == i).sum()) for i in range(1, 11)]
        reliability = []
        for i in range(len(prob_true)):
            reliability.append(
                {
                    "bin": i + 1,
                    "pred_mean": float(prob_pred[i]),
                    "actual_rate": float(prob_true[i]),
                    "gap": float(prob_true[i] - prob_pred[i]),
                    "count": int(counts[i]) if i < len(counts) else 0,
                }
            )
        results["models"][name] = {
            "roc_auc_mean": float(np.mean(fold_roc)),
            "roc_auc_std": float(np.std(fold_roc, ddof=1)),
            "pr_auc_mean": float(np.mean(fold_pr)),
            "pr_auc_std": float(np.std(fold_pr, ddof=1)),
            "brier_mean": float(np.mean(fold_brier)),
            "brier_std": float(np.std(fold_brier, ddof=1)),
            "fold_roc_auc": [float(v) for v in fold_roc],
            "fold_pr_auc": [float(v) for v in fold_pr],
            "fold_brier": [float(v) for v in fold_brier],
            "reliability": reliability,
        }
    return results


def check_leakage(cv_results: Dict[str, Any], threshold: float = 0.95) -> None:
    for name, m in cv_results["models"].items():
        if m["roc_auc_mean"] > threshold:
            raise ValueError(
                "Possible leakage: %s ROC-AUC %.4f > %.2f"
                % (name, m["roc_auc_mean"], threshold)
            )


def choose_model(cv_results: Dict[str, Any]) -> str:
    lr = cv_results["models"]["logistic_regression"]
    hgb = cv_results["models"]["hist_gradient_boosting"]
    diff = lr["pr_auc_mean"] - hgb["pr_auc_mean"]
    noise = max(lr["pr_auc_std"], hgb["pr_auc_std"])
    if abs(diff) <= noise:
        return "logistic_regression"
    return "logistic_regression" if diff > 0 else "hist_gradient_boosting"


def fit_final_model(model_name: str, X: pd.DataFrame, y: np.ndarray) -> Any:
    model = make_models()[model_name]
    fitted = clone(model)
    fitted.fit(X, y)
    return fitted


def save_model(model: Any, path: Optional[str | Path] = None) -> str:
    global _MODEL_CACHE
    if path is None:
        path = DEFAULT_MODEL_PATH
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    _MODEL_CACHE = model
    return str(path)


def load_model(path: Optional[str | Path] = None) -> Any:
    global _MODEL_CACHE
    if path is None and _MODEL_CACHE is not None:
        return _MODEL_CACHE
    if path is None:
        path = DEFAULT_MODEL_PATH
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError("Spread model not found: %s" % path)
    model = joblib.load(path)
    if path == DEFAULT_MODEL_PATH:
        _MODEL_CACHE = model
    return model


def _as_array(x: Any, shape: Tuple[int, ...]) -> np.ndarray:
    if x is None:
        return np.full(shape, np.nan, dtype=float)
    arr = np.asarray(x, dtype=float)
    if arr.shape != shape:
        arr = np.broadcast_to(arr, shape).copy()
    return arr


def predict_spread_prob(
    fuel_density,
    moisture,
    slope_deg,
    wind_toward_target_ms,
    distance_m,
    model: Any = None,
) -> np.ndarray:
    global MISSING_MOISTURE_VALUE
    if MISSING_MOISTURE_VALUE is None:
        MISSING_MOISTURE_VALUE = 0.277
    moisture_median = float(MISSING_MOISTURE_VALUE)

    inputs = [fuel_density, moisture, slope_deg, wind_toward_target_ms, distance_m]
    shapes = [np.asarray(v).shape for v in inputs if v is not None]
    shape = np.broadcast_shapes(*shapes) if shapes else ()

    arrs = [
        _as_array(fuel_density, shape),
        _as_array(moisture, shape),
        _as_array(slope_deg, shape),
        _as_array(wind_toward_target_ms, shape),
        _as_array(distance_m, shape),
    ]

    moist = arrs[1].reshape(-1).copy()
    bad = ~np.isfinite(moist)
    moist[bad] = moisture_median

    X = np.column_stack(
        [
            arrs[0].reshape(-1),
            moist,
            arrs[2].reshape(-1),
            arrs[3].reshape(-1),
            arrs[4].reshape(-1),
        ]
    )
    fitted = load_model() if model is None else model
    proba = fitted.predict_proba(X)[:, 1].reshape(shape)

    all_scalar = all(
        not isinstance(v, (list, tuple, np.ndarray, pd.Series)) for v in inputs
    )
    if all_scalar and shape == ():
        return float(proba.reshape(-1)[0])
    return proba


def feature_importance_boosting(model: Any = None) -> Dict[str, float]:
    from sklearn.inspection import permutation_importance
    if model is None:
        X, y, groups, _ = prepare_training_data()
        model = make_models()["hist_gradient_boosting"]
        model.fit(X, y)
    else:
        X, y, groups, _ = prepare_training_data()
    result = permutation_importance(model, X, y, n_repeats=10, random_state=42, scoring="average_precision")
    importances = result.importances_mean
    return {name: float(v) for name, v in zip(FEATURE_NAMES, importances)}


def logistic_coefficients(model: Any = None) -> Dict[str, float]:
    if model is None:
        model = load_model()
    if hasattr(model, "named_steps"):
        lr = model.named_steps["model"]
        scaler = model.named_steps["scaler"]
    else:
        lr = model
        scaler = None
    coefs = lr.coef_[0]
    if scaler is not None:
        raw = coefs / scaler.scale_
    else:
        raw = coefs
    return {name: float(v) for name, v in zip(FEATURE_NAMES, raw)}


def odds_multipliers(model: Any = None) -> Dict[str, float]:
    coefs = logistic_coefficients(model)
    return {name: float(math.exp(v)) for name, v in coefs.items()}


def standardised_importance(model: Any = None) -> Dict[str, float]:
    """Return |raw coefficient| x training feature std for the logistic model.

    The model pipeline standardises features first (StandardScaler), so the
    scaler-space coefficient is already the standardised importance. Computing
    |scaled coef| x std again would double-scale. Here we use the single
    scaling: |raw coef| x feature std = |scaled coef|.
    """
    if model is None:
        model = load_model()
    if hasattr(model, "named_steps"):
        lr = model.named_steps["model"]
        scaler = model.named_steps["scaler"]
    else:
        lr = model
        scaler = None
    coefs = np.asarray(lr.coef_[0], dtype=float)
    if scaler is not None:
        std = np.asarray(scaler.scale_, dtype=float)
        raw = coefs / std
        values = np.abs(raw) * std
    else:
        raw = coefs
        values = np.abs(coefs)
    return {name: float(v) for name, v in zip(FEATURE_NAMES, values)}


def training_feature_std(model: Any = None) -> Dict[str, float]:
    if model is None:
        model = load_model()
    scaler = model.named_steps["scaler"]
    return {name: float(v) for name, v in zip(FEATURE_NAMES, np.asarray(scaler.scale_, dtype=float))}


def permutation_importance_grouped_cv(
    X: Optional[pd.DataFrame] = None,
    y: Optional[np.ndarray] = None,
    groups: Optional[np.ndarray] = None,
    model_name: str = "logistic_regression",
    n_splits: int = 5,
    n_repeats: int = 20,
    random_state: int = 42,
) -> Dict[str, float]:
    """Permutation importance with grouped CV by scenario_id.

    For each GroupKFold fold the model is fit on the train part and features
    are permuted on the validation part. The score is average precision
    (PR-AUC); importance is the mean PR-AUC drop over repeats and folds.
    """
    from sklearn.base import clone
    from sklearn.inspection import permutation_importance
    from sklearn.model_selection import GroupKFold

    if X is None or y is None or groups is None:
        X, y, groups, _ = prepare_training_data()
    model = make_models(random_state=random_state)[model_name]
    gkf = GroupKFold(n_splits=n_splits)
    fold_importances = []
    for tr_idx, va_idx in gkf.split(X, y, groups):
        fitted = clone(model)
        fitted.fit(X.iloc[tr_idx], y[tr_idx])
        result = permutation_importance(
            fitted,
            X.iloc[va_idx],
            y[va_idx],
            scoring="average_precision",
            n_repeats=n_repeats,
            random_state=random_state,
        )
        fold_importances.append(np.asarray(result.importances_mean, dtype=float))
    mean_importance = np.mean(fold_importances, axis=0)
    return {name: float(v) for name, v in zip(FEATURE_NAMES, mean_importance)}


if __name__ == "__main__":
    X, y, groups, med = prepare_training_data()
    cv = cross_validate(X, y, groups)
    check_leakage(cv)
    name = choose_model(cv)
    print("base_rate", cv["base_rate"])
    print("chosen", name)
    for mname, m in cv["models"].items():
        print(
            mname,
            m["roc_auc_mean"],
            m["roc_auc_std"],
            m["pr_auc_mean"],
            m["pr_auc_std"],
            m["brier_mean"],
            m["brier_std"],
        )
    model = fit_final_model(name, X, y)
    save_model(model)
    boost = make_models()["hist_gradient_boosting"]
    boost.fit(X, y)
    print("boost_importances", feature_importance_boosting(boost))
    print("coefs", logistic_coefficients(model))
    print("odds", odds_multipliers(model))
    out = ROOT / "docs" / "spread_cv_results.json"
    out.write_text(json.dumps(cv, indent=2), encoding="utf-8")
    print("saved", out)
