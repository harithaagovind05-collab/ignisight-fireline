"""Tests for src.ml.leakage_check."""
import numpy as np
import pandas as pd
import pytest
import yaml

from src.ml.leakage_check import check_leakage, run_leakage_check


@pytest.fixture
def base_df():
    rng = np.random.default_rng(0)
    n = 600
    target = (rng.random(n) < 0.2).astype(int)
    return pd.DataFrame({
        'target': target,
        'noise': rng.normal(size=n),
        'noise2': rng.uniform(0, 1, n),
    })


def test_clean_features_are_not_flagged(base_df):
    result = check_leakage(base_df, target_col='target')
    assert result['suspected_leakage'] is False
    assert result['target_derived_features'] == []
    assert result['high_correlation_features'] == []
    assert result['high_auc_features'] == []
    assert result['details']['n_features_checked'] == 2


def test_continuous_feature_not_false_positive_from_crosstab():
    # Many unique continuous values: the removed crosstab purity test flagged
    # these even when they carry no target information.
    rng = np.random.default_rng(1)
    n = 1000
    target = (rng.random(n) < 0.5).astype(int)
    df = pd.DataFrame({
        'target': target,
        'continuous': rng.normal(size=n),
    })
    result = check_leakage(df, target_col='target')
    assert result['high_auc_features'] == []
    assert result['high_correlation_features'] == []
    assert result['suspected_leakage'] is False


def test_single_feature_with_high_auc_is_flagged(base_df):
    rng = np.random.default_rng(2)
    base_df['almost_target'] = base_df['target'] * 5 + rng.normal(0, 0.1, len(base_df))
    result = check_leakage(base_df, target_col='target')
    flagged = {item['feature'] for item in result['high_auc_features']}
    assert 'almost_target' in flagged
    assert result['suspected_leakage'] is True
    assert all(item['roc_auc'] > 0.95 for item in result['high_auc_features'])


def test_high_correlation_feature_is_flagged(base_df):
    base_df['linear_copy'] = base_df['target'] * 10.0 + 100.0
    result = check_leakage(base_df, target_col='target')
    flagged = {item['feature'] for item in result['high_correlation_features']}
    assert 'linear_copy' in flagged
    assert result['suspected_leakage'] is True


def test_target_derived_feature_name_is_flagged(base_df):
    rng = np.random.default_rng(3)
    base_df['burning_neighbors_frac'] = rng.uniform(0, 1, len(base_df))
    result = check_leakage(base_df, target_col='target')
    assert 'burning_neighbors_frac' in result['target_derived_features']
    assert result['suspected_leakage'] is True


def test_constant_feature_is_listed_and_not_a_leak(base_df):
    base_df['const'] = 1.0
    result = check_leakage(base_df, target_col='target')
    assert result['constant_features'] == ['const']
    assert result['suspected_leakage'] is False


def test_thresholds_are_configurable(base_df):
    rng = np.random.default_rng(4)
    base_df['weak'] = base_df['target'] * 0.3 + rng.normal(0, 1, len(base_df))
    strict = check_leakage(base_df, target_col='target', auc_threshold=0.95)
    loose = check_leakage(base_df, target_col='target', auc_threshold=0.55)
    strict_names = {i['feature'] for i in strict['high_auc_features']}
    loose_names = {i['feature'] for i in loose['high_auc_features']}
    assert 'weak' not in strict_names
    assert 'weak' in loose_names


def test_run_leakage_check_uses_provided_df_and_config(tmp_path, base_df):
    rng = np.random.default_rng(5)
    base_df['almost_target'] = base_df['target'] * 5 + rng.normal(0, 0.1, len(base_df))
    cfg = tmp_path / 'config.yaml'
    with open(cfg, 'w') as f:
        yaml.safe_dump({'leakage': {'correlation_threshold': 0.95, 'auc_threshold': 0.95}}, f)

    # No 'fire' column -> use 'target' explicitly; df is passed, no data loading
    result = run_leakage_check(str(cfg), df=base_df, target_col='target')
    assert result['suspected_leakage'] is True
    assert any(i['feature'] == 'almost_target' for i in result['high_auc_features'])
    assert result['details']['auc_threshold'] == 0.95
