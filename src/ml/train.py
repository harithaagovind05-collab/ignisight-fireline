"""Model training module for wildfire risk model."""
import pandas as pd
import numpy as np
import yaml
import joblib
import json
from pathlib import Path
from typing import Dict, Tuple, Any, List
from sklearn.base import clone
from sklearn.model_selection import train_test_split, GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             recall_score, f1_score, classification_report,
                             confusion_matrix, brier_score_loss)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def spatial_train_test_split(X: pd.DataFrame, y: pd.Series,
                             coords: pd.DataFrame,
                             test_size: float = 0.2,
                             random_state: int = 42) -> Tuple:
    """
    Perform spatial train-test split to avoid spatial autocorrelation leakage.

    Args:
        X: Feature matrix
        y: Target vector
        coords: DataFrame with 'x' and 'y' columns
        test_size: Fraction of data for test set
        random_state: Random seed

    Returns:
        X_train, X_test, y_train, y_test, train_indices, test_indices
    """
    np.random.seed(random_state)

    # Create spatial blocks (grid-based)
    n_blocks = int(1 / test_size * 4)  # e.g., 20 blocks for 20% test
    x_bins = pd.qcut(coords['x'], q=n_blocks, duplicates='drop')
    y_bins = pd.qcut(coords['y'], q=n_blocks, duplicates='drop')

    # Assign block IDs
    block_ids = x_bins.astype(str) + '_' + y_bins.astype(str)
    unique_blocks = block_ids.unique()

    # Randomly select blocks for test set
    n_test_blocks = max(1, int(len(unique_blocks) * test_size))
    test_blocks = np.random.choice(unique_blocks, n_test_blocks, replace=False)

    test_mask = block_ids.isin(test_blocks)
    train_mask = ~test_mask

    return (X[train_mask], X[test_mask], y[train_mask], y[test_mask],
            train_mask, test_mask)


def get_models(config: dict) -> Dict[str, Any]:
    """Get model instances from config."""
    models_config = config.get('models', {})

    models = {}

    # Logistic Regression
    lr_config = models_config.get('logistic_regression', {})
    models['logistic_regression'] = LogisticRegression(
        max_iter=lr_config.get('max_iter', 1000),
        class_weight=lr_config.get('class_weight', 'balanced'),
        C=lr_config.get('C', 1.0),
        random_state=lr_config.get('random_state', 42)
    )

    # Random Forest
    rf_config = models_config.get('random_forest', {})
    models['random_forest'] = RandomForestClassifier(
        n_estimators=rf_config.get('n_estimators', 200),
        max_depth=rf_config.get('max_depth', 15),
        min_samples_split=rf_config.get('min_samples_split', 5),
        min_samples_leaf=rf_config.get('min_samples_leaf', 2),
        class_weight=rf_config.get('class_weight', 'balanced'),
        random_state=rf_config.get('random_state', 42),
        n_jobs=rf_config.get('n_jobs', -1)
    )

    # XGBoost
    xgb_config = models_config.get('xgboost', {})
    models['xgboost'] = xgb.XGBClassifier(
        n_estimators=xgb_config.get('n_estimators', 200),
        max_depth=xgb_config.get('max_depth', 6),
        learning_rate=xgb_config.get('learning_rate', 0.1),
        subsample=xgb_config.get('subsample', 0.8),
        colsample_bytree=xgb_config.get('colsample_bytree', 0.8),
        scale_pos_weight=xgb_config.get('scale_pos_weight', 10),
        random_state=xgb_config.get('random_state', 42),
        n_jobs=xgb_config.get('n_jobs', -1),
        eval_metric=xgb_config.get('eval_metric', 'logloss'),
        verbosity=0
    )

    return models


def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """Compute evaluation metrics."""
    metrics = {
        'roc_auc': roc_auc_score(y_true, y_prob),
        'pr_auc': average_precision_score(y_true, y_prob),
        'recall': recall_score(y_true, y_pred),
        'f1': f1_score(y_true, y_pred)
    }
    return metrics


def train_and_evaluate(X_train: pd.DataFrame, X_test: pd.DataFrame,
                       y_train: pd.Series, y_test: pd.Series,
                       models: Dict[str, Any],
                       feature_names: List[str]) -> Tuple[Dict, Dict]:
    """
    Train all models and evaluate on test set.

    Returns:
        Tuple of (results_dict, trained_models_dict)
    """
    results = {}
    trained_models = {}

    # Scale features for logistic regression
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    for name, model in models.items():
        print(f"\nTraining {name}...")

        # Use scaled features for logistic regression
        if name == 'logistic_regression':
            X_tr, X_te = X_train_scaled, X_test_scaled
        else:
            X_tr, X_te = X_train, X_test

        # Train
        model.fit(X_tr, y_train)
        trained_models[name] = model

        # Predict
        y_pred = model.predict(X_te)
        y_prob = model.predict_proba(X_te)[:, 1]

        # Evaluate
        metrics = evaluate_model(y_test.values, y_pred, y_prob)
        results[name] = metrics

        print(f"  ROC-AUC: {metrics['roc_auc']:.4f}")
        print(f"  PR-AUC:  {metrics['pr_auc']:.4f}")
        print(f"  Recall:  {metrics['recall']:.4f}")
        print(f"  F1:      {metrics['f1']:.4f}")

        # Classification report
        print(f"\n  Classification Report:")
        print(classification_report(y_test, y_pred, digits=4))

    return results, trained_models


def make_spatial_groups(coords: pd.DataFrame, n_blocks: int = 20,
                        random_state: int = 42) -> np.ndarray:
    """Assign each row to a spatial grid block (used for spatial CV folds)."""
    x_bins = pd.qcut(coords['x'], q=n_blocks, duplicates='drop')
    y_bins = pd.qcut(coords['y'], q=n_blocks, duplicates='drop')
    block_ids = (x_bins.astype(str) + '_' + y_bins.astype(str)).to_numpy()

    # Shuffle block ids with the seed so folds are reproducible but not ordered
    unique_blocks = np.unique(block_ids)
    rng = np.random.RandomState(random_state)
    perm = rng.permutation(len(unique_blocks))
    mapping = {block: int(perm[i]) for i, block in enumerate(unique_blocks)}
    return np.array([mapping[b] for b in block_ids])


def spatial_cross_validate(X: pd.DataFrame, y: pd.Series,
                           coords: pd.DataFrame,
                           models: Dict[str, Any],
                           cv_folds: int = 5,
                           random_state: int = 42,
                           n_blocks: int = 20) -> Dict[str, Dict[str, float]]:
    """
    Spatial K-fold cross-validation: whole spatial blocks are held out per fold.

    Returns mean and std per metric for each model, including PR-AUC and ROC-AUC.
    """
    groups = make_spatial_groups(coords, n_blocks=n_blocks, random_state=random_state)
    gkf = GroupKFold(n_splits=cv_folds)
    splits = list(gkf.split(X, y, groups))

    cv_results = {}
    for name, model in models.items():
        print(f"\nSpatial {cv_folds}-fold CV: {name}...")
        fold_metrics = []
        for fold_idx, (tr_idx, va_idx) in enumerate(splits, start=1):
            if name == 'logistic_regression':
                estimator = Pipeline([
                    ('scaler', StandardScaler()),
                    ('clf', clone(model)),
                ])
            else:
                estimator = clone(model)
            estimator.fit(X.iloc[tr_idx], y.iloc[tr_idx])
            prob = estimator.predict_proba(X.iloc[va_idx])[:, 1]
            pred = (prob >= 0.5).astype(int)
            fold_metrics.append({
                'roc_auc': roc_auc_score(y.iloc[va_idx], prob),
                'pr_auc': average_precision_score(y.iloc[va_idx], prob),
                'brier': brier_score_loss(y.iloc[va_idx], prob),
                'recall': recall_score(y.iloc[va_idx], pred, zero_division=0),
                'f1': f1_score(y.iloc[va_idx], pred, zero_division=0),
            })

        cv_metrics = {}
        for metric in ['pr_auc', 'roc_auc', 'brier', 'recall', 'f1']:
            vals = np.array([fm[metric] for fm in fold_metrics])
            cv_metrics[f'{metric}_mean'] = float(vals.mean())
            cv_metrics[f'{metric}_std'] = float(vals.std())
            print(f"  {metric}: {vals.mean():.4f} (+/- {vals.std():.4f})")

        cv_results[name] = cv_metrics

    return cv_results


def select_best_model_name(cv_results: Dict[str, Dict[str, float]],
                           primary: str = 'pr_auc_mean',
                           tiebreaker: str = 'roc_auc_mean') -> str:
    """Pick the best model by mean spatial-CV PR-AUC, with ROC-AUC as tiebreaker."""
    if not cv_results:
        raise ValueError("No cross-validation results to select a best model from")
    return max(
        cv_results,
        key=lambda name: (cv_results[name][primary], cv_results[name][tiebreaker])
    )


def get_feature_importance(model: Any, feature_names: List[str],
                           model_name: str) -> pd.DataFrame:
    """Extract feature importance from trained model."""
    if model_name == 'logistic_regression':
        importance = np.abs(model.coef_[0])
    elif model_name == 'random_forest':
        importance = model.feature_importances_
    elif model_name == 'xgboost':
        importance = model.feature_importances_
    else:
        importance = np.zeros(len(feature_names))

    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importance
    }).sort_values('importance', ascending=False)

    return importance_df


def save_models(models: Dict[str, Any], model_path: str, scaler: Any = None) -> None:
    """Save trained models to disk."""
    Path(model_path).mkdir(parents=True, exist_ok=True)

    for name, model in models.items():
        filepath = Path(model_path) / f"{name}.joblib"
        joblib.dump(model, filepath)
        print(f"Saved {name} to {filepath}")

    if scaler is not None:
        scaler_path = Path(model_path) / "scaler.joblib"
        joblib.dump(scaler, scaler_path)
        print(f"Saved scaler to {scaler_path}")


def save_results(results: Dict, cv_results: Dict, output_path: str = "docs/training_results.json",
                 best_model: str = None, selection: Dict = None) -> None:
    """Save training results to JSON."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # Convert numpy types to Python types for JSON serialization
    def convert(obj):
        if isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert(v) for v in obj]
        return obj

    output = {
        'best_model': best_model,
        'selection': selection,
        'cv_results': convert(cv_results),
        'test_results': convert(results)
    }

    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to {output_path}")


def main(config_path: str = "config.yaml", df: pd.DataFrame = None) -> Tuple[Dict, Dict, Any]:
    """
    Main training pipeline.

    Args:
        config_path: Path to config.yaml
        df: Already built feature dataframe. If None, load and build features.

    Returns:
        Tuple of (test_results, cv_results, best_model)
    """
    config = load_config(config_path)

    from src.ml.features import build_features, prepare_features_for_training

    if df is None:
        from src.ml.clean_data import load_and_clean
        print("Loading and cleaning data...")
        df = load_and_clean(config_path)

        print("Building features...")
        df = build_features(df, config_path)

    print("Preparing features for training...")
    X, y = prepare_features_for_training(df)

    print(f"\nFeature matrix shape: {X.shape}")
    print(f"Target distribution:\n{y.value_counts()}")
    print(f"Class imbalance ratio: {(y==0).sum() / (y==1).sum():.1f}:1")

    # Get coordinates for spatial split
    coords = df[['x', 'y']].copy()

    # Split data
    data_config = config.get('data', {})
    test_size = data_config.get('test_size', 0.2)
    random_seed = data_config.get('random_seed', 42)
    spatial_split = data_config.get('spatial_split', True)

    if spatial_split:
        print("\nUsing spatial train-test split...")
        X_train, X_test, y_train, y_test, _, _ = spatial_train_test_split(
            X, y, coords, test_size=test_size, random_state=random_seed)
    else:
        print("\nUsing random train-test split...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_seed, stratify=y)

    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")
    print(f"Train target dist: {y_train.value_counts().to_dict()}")
    print(f"Test target dist:  {y_test.value_counts().to_dict()}")

    # Get models
    models = get_models(config)

    # Train and evaluate
    print("\n" + "="*50)
    print("TRAINING MODELS")
    print("="*50)
    test_results, trained_models = train_and_evaluate(
        X_train, X_test, y_train, y_test, models, X.columns.tolist())

    # Spatial cross-validation. Model selection uses CV only, never the test set.
    training_config = config.get('training', {})
    print("\n" + "="*50)
    print("SPATIAL CROSS-VALIDATION (model selection)")
    print("="*50)
    cv_results = spatial_cross_validate(
        X, y, coords, models,
        cv_folds=training_config.get('cv_folds', 5),
        random_state=random_seed,
        n_blocks=training_config.get('spatial_blocks', 20))

    selection = {'primary': 'pr_auc_mean', 'tiebreaker': 'roc_auc_mean'}
    best_model_name = select_best_model_name(cv_results, **selection)
    print(f"\nBest model (by {training_config.get('cv_folds', 5)}-fold spatial CV mean PR-AUC, "
          f"ROC-AUC tiebreaker): {best_model_name}")
    print("Test scores below are for the final report only; they do not select the model.")

    # Save models
    model_path = config.get('prediction', {}).get('model_path', 'models/')
    scaler = StandardScaler()
    scaler.fit(X_train)
    save_models(trained_models, model_path, scaler)

    # Save results
    save_results(test_results, cv_results, best_model=best_model_name, selection=selection)

    importance_df = get_feature_importance(
        trained_models[best_model_name], X.columns.tolist(), best_model_name)

    print(f"\nTop 20 features ({best_model_name}):")
    print(importance_df.head(20).to_string(index=False))

    # Save feature importance
    importance_path = Path(model_path) / "feature_importance.csv"
    importance_df.to_csv(importance_path, index=False)
    print(f"Feature importance saved to {importance_path}")

    return test_results, cv_results, trained_models[best_model_name]


if __name__ == "__main__":
    main()