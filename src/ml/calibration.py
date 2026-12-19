"""Probability calibration module for wildfire risk model.

Calibration is done with a spatial validation split carved out of the training
data. The calibration method (sigmoid vs isotonic) and the decision threshold
are both chosen on the validation split. The test set is used once, at the end,
to report final metrics.
"""
import json
import numpy as np
import pandas as pd
import yaml
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (brier_score_loss, roc_auc_score, average_precision_score,
                             recall_score, precision_score, f1_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def save_config(config: dict, config_path: str = "config.yaml") -> None:
    """Save configuration to YAML file."""
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)


def calibrate_model(model, X_train: pd.DataFrame, y_train: pd.Series,
                    X_val: pd.DataFrame, y_val: pd.Series,
                    method: str = 'isotonic', cv: int = 3) -> tuple:
    """
    Calibrate a model using CalibratedClassifierCV.

    Args:
        model: Unfitted estimator (cloned internally)
        X_train: Calibration-train features
        y_train: Calibration-train targets
        X_val: Validation features (used only for evaluation)
        y_val: Validation targets
        method: 'isotonic' or 'sigmoid' (Platt scaling)
        cv: Cross-validation folds for calibration

    Returns:
        Tuple of (calibrated_model, calibration_results)
    """
    print(f"Calibrating model with {method} regression...")

    # Uncalibrated reference model, fitted on the calibration-train split only
    base = clone(model)
    base.fit(X_train, y_train)

    calibrated = CalibratedClassifierCV(clone(model), method=method, cv=cv, ensemble=True)
    calibrated.fit(X_train, y_train)

    # Evaluate on validation set
    y_prob_uncal = base.predict_proba(X_val)[:, 1]
    y_prob_cal = calibrated.predict_proba(X_val)[:, 1]

    # Brier scores
    brier_uncal = brier_score_loss(y_val, y_prob_uncal)
    brier_cal = brier_score_loss(y_val, y_prob_cal)

    # Reliability curve
    prob_true_uncal, prob_pred_uncal = calibration_curve(y_val, y_prob_uncal, n_bins=10)
    prob_true_cal, prob_pred_cal = calibration_curve(y_val, y_prob_cal, n_bins=10)

    # ECE (Expected Calibration Error)
    ece_uncal = np.mean(np.abs(prob_true_uncal - prob_pred_uncal))
    ece_cal = np.mean(np.abs(prob_true_cal - prob_pred_cal))

    results = {
        'method': method,
        'brier_score_uncalibrated': float(brier_uncal),
        'brier_score_calibrated': float(brier_cal),
        'ece_uncalibrated': float(ece_uncal),
        'ece_calibrated': float(ece_cal),
        'reliability_uncalibrated': {
            'prob_true': prob_true_uncal.tolist(),
            'prob_pred': prob_pred_uncal.tolist()
        },
        'reliability_calibrated': {
            'prob_true': prob_true_cal.tolist(),
            'prob_pred': prob_pred_cal.tolist()
        }
    }

    print(f"  Brier score (val): {brier_uncal:.4f} -> {brier_cal:.4f}")
    print(f"  ECE (val):         {ece_uncal:.4f} -> {ece_cal:.4f}")

    return calibrated, results


def find_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray,
                           metric: str = 'f1') -> tuple:
    """
    Find optimal decision threshold by maximizing a metric.

    Args:
        y_true: True labels
        y_prob: Predicted probabilities
        metric: Metric to optimize ('f1', 'recall', 'precision', 'youden')

    Returns:
        Tuple of (optimal_threshold, best_metric_value)
    """
    from sklearn.metrics import roc_curve

    thresholds = np.linspace(0.01, 0.99, 99)
    best_threshold = 0.5
    best_score = 0

    if metric in ('f1', 'recall', 'precision'):
        for t in thresholds:
            y_pred = (y_prob >= t).astype(int)
            if metric == 'f1':
                score = f1_score(y_true, y_pred, zero_division=0)
            elif metric == 'recall':
                score = recall_score(y_true, y_pred, zero_division=0)
            else:
                score = precision_score(y_true, y_pred, zero_division=0)
            if score > best_score:
                best_score = score
                best_threshold = t
    elif metric == 'youden':  # Youden's J statistic (sensitivity + specificity - 1)
        fpr, tpr, roc_thresholds = roc_curve(y_true, y_prob)
        youden = tpr - fpr
        idx = np.argmax(youden)
        best_threshold = roc_thresholds[idx]
        best_score = youden[idx]
    else:
        raise ValueError(f"Unknown threshold metric: {metric}")

    return float(best_threshold), float(best_score)


def plot_reliability_diagram(results: dict,
                             output_path: str = "docs/reliability_plot.png") -> None:
    """
    Plot reliability diagram (calibration curve) on validation data.

    Args:
        results: Calibration results dictionary
        output_path: Path to save plot
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Uncalibrated
    ax = axes[0]
    uncal = results['reliability_uncalibrated']
    ax.plot(uncal['prob_pred'], uncal['prob_true'], 'o-', label='Model', color='#A23B72', linewidth=2)
    ax.plot([0, 1], [0, 1], 'k--', label='Perfect calibration', alpha=0.5)
    ax.set_xlabel('Mean Predicted Probability', fontsize=11)
    ax.set_ylabel('Fraction of Positives', fontsize=11)
    ax.set_title(f"Uncalibrated (Brier={results['brier_score_uncalibrated']:.4f}, ECE={results['ece_uncalibrated']:.4f})",
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])

    # Calibrated
    ax = axes[1]
    cal = results['reliability_calibrated']
    ax.plot(cal['prob_pred'], cal['prob_true'], 'o-', label='Calibrated', color='#2E86AB', linewidth=2)
    ax.plot([0, 1], [0, 1], 'k--', label='Perfect calibration', alpha=0.5)
    ax.set_xlabel('Mean Predicted Probability', fontsize=11)
    ax.set_ylabel('Fraction of Positives', fontsize=11)
    ax.set_title(f"Calibrated ({results['method']}: Brier={results['brier_score_calibrated']:.4f}, ECE={results['ece_calibrated']:.4f})",
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])

    plt.suptitle('Reliability Diagram on Validation Split', fontsize=14, fontweight='bold')
    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"Reliability plot saved to {output_path}")


def plot_threshold_analysis(y_true: np.ndarray, y_prob: np.ndarray,
                            output_path: str = "docs/threshold_analysis.png") -> dict:
    """
    Plot metrics vs threshold to help choose decision threshold.

    Args:
        y_true: True labels (validation split)
        y_prob: Predicted probabilities (validation split)
        output_path: Path to save plot

    Returns:
        Dictionary with optimal thresholds for different metrics
    """
    from sklearn.metrics import roc_curve, auc

    thresholds = np.linspace(0.01, 0.99, 99)

    f1_scores = []
    recall_scores = []
    precision_scores = []

    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        f1_scores.append(f1_score(y_true, y_pred, zero_division=0))
        recall_scores.append(recall_score(y_true, y_pred, zero_division=0))
        precision_scores.append(precision_score(y_true, y_pred, zero_division=0))

    # Youden's J
    fpr, tpr, roc_thresholds = roc_curve(y_true, y_prob)
    youden = tpr - fpr

    # Find optimal thresholds
    opt_f1_idx = np.argmax(f1_scores)
    opt_recall_idx = np.argmax(recall_scores)
    opt_youden_idx = np.argmax(youden)

    opt_thresholds = {
        'f1': {'threshold': float(thresholds[opt_f1_idx]), 'score': float(f1_scores[opt_f1_idx])},
        'recall': {'threshold': float(thresholds[opt_recall_idx]), 'score': float(recall_scores[opt_recall_idx])},
        'youden': {'threshold': float(roc_thresholds[opt_youden_idx]), 'score': float(youden[opt_youden_idx])}
    }

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Metrics vs threshold
    ax = axes[0]
    ax.plot(thresholds, f1_scores, label='F1', color='#2E86AB', linewidth=2)
    ax.plot(thresholds, recall_scores, label='Recall', color='#A23B72', linewidth=2)
    ax.plot(thresholds, precision_scores, label='Precision', color='#F18F01', linewidth=2)
    ax.axvline(opt_thresholds['f1']['threshold'], color='#2E86AB', linestyle='--', alpha=0.5)
    ax.axvline(opt_thresholds['recall']['threshold'], color='#A23B72', linestyle='--', alpha=0.5)
    ax.set_xlabel('Decision Threshold', fontsize=11)
    ax.set_ylabel('Score', fontsize=11)
    ax.set_title('Metrics vs Decision Threshold (Validation)', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])

    # ROC with Youden
    ax = axes[1]
    ax.plot(fpr, tpr, label=f'ROC (AUC={auc(fpr, tpr):.3f})', color='#C73E1D', linewidth=2)
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    ax.scatter(fpr[opt_youden_idx], tpr[opt_youden_idx], color='red', s=100, zorder=5,
               label=f"Youden's J (t={opt_thresholds['youden']['threshold']:.2f})")
    ax.set_xlabel('False Positive Rate', fontsize=11)
    ax.set_ylabel('True Positive Rate', fontsize=11)
    ax.set_title('ROC Curve with Optimal Threshold (Validation)', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"Threshold analysis plot saved to {output_path}")
    print(f"Optimal thresholds (validation): {opt_thresholds}")

    return opt_thresholds


def _evaluate_with_threshold(y_true: np.ndarray, y_prob: np.ndarray,
                             threshold: float) -> dict:
    """Compute classification metrics using a fixed decision threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        'threshold': float(threshold),
        'roc_auc': float(roc_auc_score(y_true, y_prob)),
        'pr_auc': float(average_precision_score(y_true, y_prob)),
        'brier': float(brier_score_loss(y_true, y_prob)),
        'precision': float(precision_score(y_true, y_pred, zero_division=0)),
        'recall': float(recall_score(y_true, y_pred, zero_division=0)),
        'f1': float(f1_score(y_true, y_pred, zero_division=0)),
    }


def _build_base_estimator(model_name: str, config: dict):
    """Get an unfitted estimator, wrapping logistic regression with a scaler."""
    from src.ml.train import get_models
    models = get_models(config)
    if model_name not in models:
        raise ValueError(f"Unknown model: {model_name}")
    if model_name == 'logistic_regression':
        return Pipeline([
            ('scaler', StandardScaler()),
            ('clf', models[model_name]),
        ])
    return models[model_name]


def _resolve_model_name(config: dict, model_path: str, model_name: str = None) -> str:
    """Pick the model to calibrate: explicit arg, config, or best from training results."""
    if model_name:
        return model_name
    configured = config.get('prediction', {}).get('model_name')
    if configured:
        return configured
    results_file = Path("docs/training_results.json")
    if results_file.exists():
        with open(results_file) as f:
            data = json.load(f)
        if data.get('best_model'):
            return data['best_model']
        cv_results = data.get('cv_results', {})
        if cv_results:
            from src.ml.train import select_best_model_name
            sel = data.get('selection', {})
            return select_best_model_name(
                cv_results,
                primary=sel.get('primary', 'pr_auc_mean'),
                tiebreaker=sel.get('tiebreaker', 'roc_auc_mean'),
            )
    return 'random_forest'


def run_calibration(config_path: str = "config.yaml",
                    df: pd.DataFrame = None,
                    model_name: str = None) -> dict:
    """
    Run calibration with a spatial validation split.

    Steps:
      1. Spatial train/test split (test set is not touched until the end).
      2. Spatial calibration-train/validation split of the training data.
      3. Calibrate with each method in config, keep the one with the lowest
         Brier score on validation.
      4. Choose the decision threshold on validation.
      5. Evaluate once on the test set with that model and threshold.

    Args:
        config_path: Path to config.yaml
        df: Already built feature dataframe. If None, load and build features.
        model_name: Model to calibrate. If None, use config or training results.

    Returns:
        Calibration results dictionary
    """
    from src.ml.clean_data import load_and_clean
    from src.ml.features import build_features, prepare_features_for_training
    from src.ml.train import spatial_train_test_split

    config = load_config(config_path)
    data_config = config.get('data', {})
    cal_config = config.get('calibration', {})
    pred_config = config.get('prediction', {})

    methods = cal_config.get('methods', ['sigmoid', 'isotonic'])
    val_size = cal_config.get('val_size', 0.2)
    cv_folds = cal_config.get('cv', 3)
    threshold_metric = cal_config.get('threshold_metric', 'f1')
    cal_seed = cal_config.get('random_state', data_config.get('random_seed', 42))
    results_path = cal_config.get('results_path', 'docs/calibration_results.json')
    reliability_plot_path = cal_config.get('reliability_plot_path', 'docs/reliability_plot.png')
    threshold_plot_path = cal_config.get('threshold_plot_path', 'docs/threshold_analysis.png')
    model_path = pred_config.get('model_path', 'models/')

    # Load and prepare data
    if df is None:
        print("Loading data...")
        df = load_and_clean(config_path)
        df = build_features(df, config_path)
    X, y = prepare_features_for_training(df)
    coords = df[['x', 'y']].copy()

    model_name = _resolve_model_name(config, model_path, model_name)
    print(f"Model to calibrate: {model_name}")

    # 1. Spatial train/test split (test held out)
    X_train_all, X_test, y_train_all, y_test, train_mask, _ = spatial_train_test_split(
        X, y, coords,
        test_size=data_config.get('test_size', 0.2),
        random_state=data_config.get('random_seed', 42),
    )

    # 2. Spatial calibration-train / validation split of the training data
    coords_train = coords.loc[train_mask]
    X_cal, X_val, y_cal, y_val, _, _ = spatial_train_test_split(
        X_train_all, y_train_all, coords_train,
        test_size=val_size,
        random_state=cal_seed + 1,
    )
    print(f"Calibration split: train={X_cal.shape}, val={X_val.shape}, test={X_test.shape}")
    print(f"Val target dist: {y_val.value_counts().to_dict()}")

    # 3. Compare calibration methods on validation Brier score
    estimator = _build_base_estimator(model_name, config)
    method_results = {}
    calibrated_models = {}
    for method in methods:
        calibrated, res = calibrate_model(
            estimator, X_cal, y_cal, X_val, y_val, method=method, cv=cv_folds
        )
        method_results[method] = res
        calibrated_models[method] = calibrated

    best_method = min(
        method_results,
        key=lambda m: method_results[m]['brier_score_calibrated']
    )
    calibrated_model = calibrated_models[best_method]
    cal_results = method_results[best_method]
    print(f"\nSelected calibration method (lowest validation Brier): {best_method}")

    # 4. Choose the decision threshold on validation only
    y_prob_val = calibrated_model.predict_proba(X_val)[:, 1]
    print("\nFinding decision threshold on validation...")
    opt_thresholds = plot_threshold_analysis(
        y_val.values, y_prob_val, output_path=threshold_plot_path
    )
    chosen_threshold, threshold_score = find_optimal_threshold(
        y_val.values, y_prob_val, metric=threshold_metric
    )
    print(f"Chosen threshold ({threshold_metric} on validation): {chosen_threshold:.4f} "
          f"(score={threshold_score:.4f})")

    plot_reliability_diagram(cal_results, output_path=reliability_plot_path)

    val_metrics = _evaluate_with_threshold(y_val.values, y_prob_val, chosen_threshold)

    # 5. Final evaluation on the test set, once
    print("\nEvaluating final model on test set (once)...")
    y_prob_test = calibrated_model.predict_proba(X_test)[:, 1]
    test_metrics = _evaluate_with_threshold(y_test.values, y_prob_test, chosen_threshold)
    print(f"  Test ROC-AUC: {test_metrics['roc_auc']:.4f}")
    print(f"  Test PR-AUC:  {test_metrics['pr_auc']:.4f}")
    print(f"  Test Brier:   {test_metrics['brier']:.4f}")
    print(f"  Test Recall:  {test_metrics['recall']:.4f}")
    print(f"  Test F1:      {test_metrics['f1']:.4f}")
    print(f"  Test Precision: {test_metrics['precision']:.4f}")

    # Save calibrated model
    Path(model_path).mkdir(parents=True, exist_ok=True)
    calibrated_path = Path(model_path) / f"{model_name}_calibrated.joblib"
    joblib.dump(calibrated_model, calibrated_path)
    print(f"Saved calibrated model to {calibrated_path}")

    # Save calibration results
    all_results = {
        'model_name': model_name,
        'methods_compared': method_results,
        'chosen_method': best_method,
        'decision_threshold': chosen_threshold,
        'threshold_metric': threshold_metric,
        'validation_metrics': val_metrics,
        'test_metrics': test_metrics,
    }
    Path(results_path).parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"Calibration results saved to {results_path}")

    return {
        'model_name': model_name,
        'calibration_results': cal_results,
        'methods_compared': method_results,
        'chosen_method': best_method,
        'optimal_thresholds': opt_thresholds,
        'chosen_threshold': chosen_threshold,
        'validation_metrics': val_metrics,
        'test_metrics': test_metrics,
        'model_path': str(calibrated_path),
    }


if __name__ == "__main__":
    run_calibration()
