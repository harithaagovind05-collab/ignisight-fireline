"""Probability calibration module for wildfire risk model."""
import numpy as np
import pandas as pd
import yaml
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import train_test_split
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
    Calibrate a trained model using CalibratedClassifierCV.

    Args:
        model: Pre-trained model
        X_train: Training features
        y_train: Training targets
        X_val: Validation features (for evaluation)
        y_val: Validation targets
        method: 'isotonic' or 'sigmoid' (Platt scaling)
        cv: Cross-validation folds for calibration

    Returns:
        Tuple of (calibrated_model, calibration_results)
    """
    print(f"Calibrating model with {method} regression...")

    # Calibrate
    calibrated = CalibratedClassifierCV(model, method=method, cv=cv, ensemble=True)
    calibrated.fit(X_train, y_train)

    # Evaluate on validation set
    y_prob_uncal = model.predict_proba(X_val)[:, 1]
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

    print(f"  Brier score: {brier_uncal:.4f} -> {brier_cal:.4f}")
    print(f"  ECE:         {ece_uncal:.4f} -> {ece_cal:.4f}")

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
    from sklearn.metrics import precision_recall_curve, f1_score, recall_score, precision_score
    from sklearn.metrics import roc_curve

    thresholds = np.linspace(0.01, 0.99, 99)
    best_threshold = 0.5
    best_score = 0

    if metric == 'f1':
        for t in thresholds:
            y_pred = (y_prob >= t).astype(int)
            score = f1_score(y_true, y_pred, zero_division=0)
            if score > best_score:
                best_score = score
                best_threshold = t
    elif metric == 'recall':
        for t in thresholds:
            y_pred = (y_prob >= t).astype(int)
            score = recall_score(y_true, y_pred, zero_division=0)
            if score > best_score:
                best_score = score
                best_threshold = t
    elif metric == 'youden':  # Youden's J statistic (sensitivity + specificity - 1)
        fpr, tpr, roc_thresholds = roc_curve(y_true, y_prob)
        youden = tpr - fpr
        idx = np.argmax(youden)
        best_threshold = roc_thresholds[idx]
        best_score = youden[idx]

    return best_threshold, best_score


def plot_reliability_diagram(results: dict,
                             output_path: str = "docs/reliability_plot.png") -> None:
    """
    Plot reliability diagram (calibration curve).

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
    ax.set_title(f"Calibrated (Brier={results['brier_score_calibrated']:.4f}, ECE={results['ece_calibrated']:.4f})",
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])

    plt.suptitle('Reliability Diagram (Calibration Curve)', fontsize=14, fontweight='bold')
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
        y_true: True labels
        y_prob: Predicted probabilities
        output_path: Path to save plot

    Returns:
        Dictionary with optimal thresholds for different metrics
    """
    from sklearn.metrics import (precision_recall_curve, f1_score, recall_score,
                                 precision_score, roc_curve, auc)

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
    ax.set_title('Metrics vs Decision Threshold', fontsize=12, fontweight='bold')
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
    ax.set_title('ROC Curve with Optimal Threshold', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"Threshold analysis plot saved to {output_path}")
    print(f"Optimal thresholds: {opt_thresholds}")

    return opt_thresholds


def run_calibration(config_path: str = "config.yaml") -> dict:
    """
    Run full calibration pipeline and update config with threshold.

    Returns:
        Calibration results dictionary
    """
    from src.ml.clean_data import load_and_clean
    from src.ml.features import build_features, prepare_features_for_training
    from src.ml.train import get_models, spatial_train_test_split

    config = load_config(config_path)

    # Load and prepare data
    print("Loading data...")
    df = load_and_clean(config_path)
    df = build_features(df, config_path)
    X, y = prepare_features_for_training(df)

    # Split with spatial split
    data_config = config.get('data', {})
    coords = df[['x', 'y']].copy()
    X_train, X_test, y_train, y_test, _, _ = spatial_train_test_split(
        X, y, coords,
        test_size=data_config.get('test_size', 0.2),
        random_state=data_config.get('random_seed', 42)
    )

    # Further split train into train/val for calibration
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )

    # Get best model (Random Forest)
    models = get_models(config)
    best_model = models['random_forest']

    # Train on train set
    print("Training best model...")
    best_model.fit(X_train, y_train)

    # Calibrate
    print("Calibrating...")
    calibrated_model, cal_results = calibrate_model(
        best_model, X_train, y_train, X_val, y_val, method='isotonic'
    )

    # Evaluate on test set
    y_prob_test = calibrated_model.predict_proba(X_test)[:, 1]

    # Find optimal threshold
    print("\nFinding optimal threshold...")
    opt_thresholds = plot_threshold_analysis(y_test.values, y_prob_test)

    # Save reliability plot
    plot_reliability_diagram(cal_results)

    # Update config with chosen threshold (use F1-optimal by default)
    chosen_threshold = opt_thresholds['f1']['threshold']
    config.setdefault('prediction', {})['decision_threshold'] = chosen_threshold
    config['prediction']['calibration_method'] = 'isotonic'
    save_config(config)
    print(f"\nSaved decision_threshold={chosen_threshold:.4f} to config.yaml")

    # Save calibrated model
    model_path = config.get('prediction', {}).get('model_path', 'models/')
    Path(model_path).mkdir(parents=True, exist_ok=True)
    joblib.dump(calibrated_model, Path(model_path) / "random_forest_calibrated.joblib")
    print(f"Saved calibrated model to {model_path}/random_forest_calibrated.joblib")

    return {
        'calibration_results': cal_results,
        'optimal_thresholds': opt_thresholds,
        'chosen_threshold': chosen_threshold
    }


if __name__ == "__main__":
    run_calibration()