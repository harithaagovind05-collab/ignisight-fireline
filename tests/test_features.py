"""Tests for src.ml.features."""
import numpy as np
import pandas as pd
import pytest

from src.ml.features import (
    build_features,
    prepare_features_for_training,
    compute_wind_components,
    compute_temporal_features,
)


EXPECTED_NEW_COLUMNS = {
    'month_num', 'day_num', 'month_sin', 'month_cos', 'day_sin', 'day_cos',
    'fire_season', 'slope', 'wind_u', 'wind_v', 'dryness_index', 'veg_density',
    'temp_humidity_ratio', 'wind_dryness', 'elev_band',
}


def test_build_features_adds_columns_and_keeps_rows(small_config, raw_wildfire_df):
    out = build_features(raw_wildfire_df, small_config)

    assert len(out) == len(raw_wildfire_df)
    assert EXPECTED_NEW_COLUMNS <= set(out.columns)
    # Original columns are still there
    assert set(raw_wildfire_df.columns) <= set(out.columns)

    # All new features are finite. Slope can be NaN at a few edge points on a
    # tiny grid; prepare_features_for_training fills those with the median.
    non_slope = [c for c in EXPECTED_NEW_COLUMNS if c != 'slope']
    assert not out[non_slope].isnull().any().any()
    assert np.isfinite(out[non_slope].to_numpy(dtype=float)).all()
    assert out['slope'].notna().mean() > 0.9
    assert np.isfinite(out['slope'].dropna().to_numpy(dtype=float)).all()

    # Vegetation density is spatially smoothed but must still vary
    assert out['veg_density'].std() > 1e-3


def test_temporal_encodings(small_config, raw_wildfire_df):
    out = build_features(raw_wildfire_df, small_config)
    assert out['month_num'].between(1, 12).all()
    assert out['day_num'].between(0, 6).all()
    assert out['month_sin'].between(-1, 1).all()
    assert out['month_cos'].between(-1, 1).all()
    assert set(out['fire_season'].unique()) <= {0, 1}

    # June, July, August are fire season
    assert out.loc[out['month'].isin(['jun', 'jul', 'aug']), 'fire_season'].eq(1).all()
    assert out.loc[~out['month'].isin(['jun', 'jul', 'aug']), 'fire_season'].eq(0).all()


def test_wind_components_magnitude(raw_wildfire_df):
    u, v = compute_wind_components(
        raw_wildfire_df['wind_speed'].to_numpy(),
        raw_wildfire_df['wind_direction'].to_numpy(),
    )
    speed = raw_wildfire_df['wind_speed'].to_numpy()
    np.testing.assert_allclose(np.sqrt(u**2 + v**2), speed, rtol=1e-6)

    # 90 degrees = wind from east -> u = +1 (east), v = 0
    u90, v90 = compute_wind_components(np.array([1.0]), np.array([90.0]))
    assert u90[0] == pytest.approx(1.0)
    assert abs(v90[0]) < 1e-9

    # 0 degrees = wind from north -> u = 0, v = +1
    u0, v0 = compute_wind_components(np.array([1.0]), np.array([0.0]))
    assert abs(u0[0]) < 1e-9
    assert v0[0] == pytest.approx(1.0)


def test_compute_temporal_features_only_adds_temporal(raw_wildfire_df):
    out = compute_temporal_features(raw_wildfire_df)
    added = set(out.columns) - set(raw_wildfire_df.columns)
    assert added == {'month_num', 'day_num', 'month_sin', 'month_cos',
                     'day_sin', 'day_cos', 'fire_season'}


def test_burning_neighbors_flag_default_off(small_config, raw_wildfire_df):
    out = build_features(raw_wildfire_df, small_config)
    assert 'burning_neighbors_frac' not in out.columns


def test_burning_neighbors_flag_on(small_config, raw_wildfire_df):
    out = build_features(raw_wildfire_df, small_config, use_burning_neighbors=True)
    assert 'burning_neighbors_frac' in out.columns
    assert out['burning_neighbors_frac'].between(0, 1).all()


def test_prepare_features_for_training(small_config, raw_wildfire_df):
    built = build_features(raw_wildfire_df, small_config)
    X, y = prepare_features_for_training(built)

    assert len(X) == len(built)
    assert len(y) == len(built)
    assert 'fire' not in X.columns
    for col in ('month', 'day', 'x', 'y'):
        assert col not in X.columns
    assert not X.isnull().any().any()
    assert pd.api.types.is_numeric_dtype(X.to_numpy())
    pd.testing.assert_series_equal(y, built['fire'], check_names=False)
