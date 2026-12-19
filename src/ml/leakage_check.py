"""Leakage detection module for wildfire risk model."""
import pandas as pd
import numpy as np
import yaml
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
                  correlation_threshold: float = 0.95) -> dict:
    """
    Check for potential target leakage in features.

    Args:
        df: DataFrame with features and target
        target_col: Name of target column
        feature_names: List of feature names to check (default: all numeric columns except target)
        correlation_threshold: Correlation threshold to flag as suspicious

    Returns:
        Dictionary with leakage check results
    """
    if feature_names is None:
        feature_names = [c for c in df.select_dtypes(include=[np.number]).columns
                         if c != target_col]

    results = {
        'target_derived_features': [],
        'high_correlation_features': [],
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
                results['target_derived_features'].append(feat)
                results['suspected_leakage'] = True

    # 3. Check correlation with target (if target available)
    if target_col in df.columns:
        y = df[target_col]
        for feat in feature_names:
            if feat in df.columns and feat != target_col:
                # Check for constant features
                if df[feat].nunique() <= 1:
                    results['constant_features'].append(feat)
                    continue

                # Compute correlation
                try:
                    corr = df[feat].corr(y)
                    if abs(corr) > correlation_threshold:
                        results['high_correlation_features'].append({
                            'feature': feat,
                            'correlation': float(corr)
                        })
                        results['suspected_leakage'] = True
                except Exception:
                    pass  # Skip if correlation can't be computed

    # 4. Check for features that perfectly predict target (infinite importance)
    if target_col in df.columns:
        for feat in feature_names:
            if feat in df.columns and feat != target_col:
                # Check if feature uniquely determines target
                try:
                    cross = pd.crosstab(df[feat], df[target_col])
                    # If any feature value maps to only one target class
                    if (cross.min(axis=1) == 0).any() and len(cross) > 1:
                        # Check purity
                        purity = cross.max(axis=1) / cross.sum(axis=1)
                        if (purity == 1.0).any():
                            results['high_correlation_features'].append({
                                'feature': feat,
                                'correlation': 1.0,
                                'note': 'Perfectly predicts target'
                            })
                            results['suspected_leakage'] = True
                except Exception:
                    pass

    results['details'] = {
        'n_features_checked': len(feature_names),
        'n_target_derived': len(results['target_derived_features']),
        'n_high_corr': len(results['high_correlation_features']),
        'n_constant': len(results['constant_features'])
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
            note = f" ({item.get('note', '')})" if 'note' in item else ""
            print(f"  - {item['feature']}: r={item['correlation']:.4f}{note}")

    if results['constant_features']:
        print(f"\n⚪ Constant features ({len(results['constant_features'])}):")
        for feat in results['constant_features']:
            print(f"  - {feat}")

    print(f"\n📊 Summary: {results['details']}")


def run_leakage_check(config_path: str = "config.yaml") -> dict:
    """Run leakage check on the full pipeline data."""
    from src.ml.clean_data import load_and_clean
    from src.ml.features import build_features, prepare_features_for_training

    df = load_and_clean(config_path)
    df = build_features(df, config_path)
    X, y = prepare_features_for_training(df)

    results = check_leakage(df, target_col='fire', feature_names=X.columns.tolist())
    print_leakage_report(results)

    return results


if __name__ == "__main__":
    run_leakage_check()