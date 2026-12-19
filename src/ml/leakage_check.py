"""Leakage detection module for wildfire risk model."""
import pandas as pd
import numpy as np
import yaml
from sklearn.metrics import roc_auc_score
import warnings
warnings.filterwarnings('ignore')


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path) as f:
        return yaml.safe_load(f)


# Features that are known to be derived from or leak target information
TARGET_DERIVED_FEATURES = {
    'burning_neighbors_frac',  # Uses fire labels of neighbors
    'fire',  # Target itself
    'burned',  # Alternative target name
    'target',  # Generic target name
}


# Features that might be suspicious (high correlation with target in training)
SUSPICIOUS_FEATURES = {
    'fire_history', 'previous_fire', 'fire_count', 'burned_area',
    'ignition_count', 'fire_frequency', 'recent_fire', 'past_fire'
}


def check_leakage(df: pd.DataFrame,
                  target_col: str = 'fire',
                  feature_names: list = None,
                  correlation_threshold: float = 0.95,
                  auc_threshold: float = 0.95) -> dict:
    """
    Check for potential target leakage in features.

    Args:
        df: DataFrame with features and target
        target_col: Name of target column
        feature_names: List of feature names to check (default: all numeric columns except target)
        correlation_threshold: Pearson correlation threshold to flag as suspicious
        auc_threshold: Single-feature ROC-AUC threshold to flag as suspicious

    Returns:
        Dictionary with leakage check results
    """
    if feature_names is None:
        feature_names = [c for c in df.select_dtypes(include=[np.number]).columns
                         if c != target_col]

    results = {
        'target_derived_features': [],
        'high_correlation_features': [],
        'high_auc_features': [],
        'constant_features': [],
        'suspected_leakage': False,
        'details': {}
    }

    # 1. Check for explicitly target-derived features
    for feat in TARGET_DERIVED_FEATURES:
        if feat in feature_names:
            results['target_derived_features'].append(feat)
            results['suspected_leakage'] = True

    # 2. Check for suspicious feature names
    for feat in feature_names:
        feat_lower = feat.lower()
        for suspicious in SUSPICIOUS_FEATURES:
            if suspicious in feat_lower:
                if feat not in results['target_derived_features']:
                    results['target_derived_features'].append(feat)
                results['suspected_leakage'] = True

    # 3. Check single-feature correlation and ROC-AUC against the target
    has_target = target_col in df.columns
    if has_target:
        y = df[target_col]
        has_both_classes = y.nunique() >= 2

        for feat in feature_names:
            if feat not in df.columns or feat == target_col:
                continue

            # Constant features carry no information
            if df[feat].nunique() <= 1:
                results['constant_features'].append(feat)
                continue

            if not has_both_classes:
                continue

            mask = df[feat].notna() & y.notna()
            x_vals = df.loc[mask, feat].to_numpy(dtype=float)
            y_vals = y.loc[mask].to_numpy()
            if len(np.unique(y_vals)) < 2:
                continue

            # Correlation check
            try:
                corr = df[feat].corr(y)
                if pd.notna(corr) and abs(corr) > correlation_threshold:
                    results['high_correlation_features'].append({
                        'feature': feat,
                        'correlation': float(corr)
                    })
                    results['suspected_leakage'] = True
            except Exception:
                pass

            # Single-feature ROC-AUC check (a feature can leak in either direction)
            try:
                auc = roc_auc_score(y_vals, x_vals)
                auc = max(float(auc), 1.0 - float(auc))
                if auc > auc_threshold:
                    results['high_auc_features'].append({
                        'feature': feat,
                        'roc_auc': auc
                    })
                    results['suspected_leakage'] = True
            except Exception:
                pass

    results['details'] = {
        'n_features_checked': len(feature_names),
        'n_target_derived': len(results['target_derived_features']),
        'n_high_corr': len(results['high_correlation_features']),
        'n_high_auc': len(results['high_auc_features']),
        'n_constant': len(results['constant_features']),
        'correlation_threshold': correlation_threshold,
        'auc_threshold': auc_threshold
    }

    return results


def print_leakage_report(results: dict) -> None:
    """Print a formatted leakage check report."""
    print("\n" + "="*60)
    print("LEAKAGE CHECK REPORT")
    print("="*60)

    if results['suspected_leakage']:
        print("\n⚠️  POTENTIAL LEAKAGE DETECTED!")
    else:
        print("\n✅ No obvious leakage detected")

    if results['target_derived_features']:
        print(f"\n🔴 Target-derived features ({len(results['target_derived_features'])}):")
        for feat in results['target_derived_features']:
            print(f"  - {feat}")

    if results['high_correlation_features']:
        print(f"\n🟡 High correlation with target ({len(results['high_correlation_features'])}):")
        for item in results['high_correlation_features']:
            print(f"  - {item['feature']}: r={item['correlation']:.4f}")

    if results['high_auc_features']:
        print(f"\n🟡 High single-feature ROC-AUC ({len(results['high_auc_features'])}):")
        for item in results['high_auc_features']:
            print(f"  - {item['feature']}: AUC={item['roc_auc']:.4f}")

    if results['constant_features']:
        print(f"\n⚪ Constant features ({len(results['constant_features'])}):")
        for feat in results['constant_features']:
            print(f"  - {feat}")

    print(f"\n📊 Summary: {results['details']}")


def run_leakage_check(config_path: str = "config.yaml",
                      df: pd.DataFrame = None,
                      target_col: str = 'fire') -> dict:
    """
    Run leakage check on the full pipeline data.

    Args:
        config_path: Path to config file
        df: Already built feature dataframe. If None, load and build features.
        target_col: Name of target column

    Returns:
        Leakage results dictionary
    """
    from src.ml.features import build_features, prepare_features_for_training

    config = load_config(config_path)
    leak_config = config.get('leakage', {})
    correlation_threshold = leak_config.get('correlation_threshold', 0.95)
    auc_threshold = leak_config.get('auc_threshold', 0.95)

    if df is None:
        from src.ml.clean_data import load_and_clean
        df = load_and_clean(config_path)
        df = build_features(df, config_path)

    X, _ = prepare_features_for_training(df, target_col=target_col)

    results = check_leakage(
        df,
        target_col=target_col,
        feature_names=X.columns.tolist(),
        correlation_threshold=correlation_threshold,
        auc_threshold=auc_threshold,
    )
    print_leakage_report(results)

    return results


if __name__ == "__main__":
    run_leakage_check()
