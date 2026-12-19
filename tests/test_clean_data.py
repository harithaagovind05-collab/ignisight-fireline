"""Tests for src.ml.clean_data."""
import numpy as np
import pandas as pd
import pytest

from src.ml import clean_data as cd


@pytest.fixture
def no_log(monkeypatch):
    """Stop clean_data from writing to docs/data_issues_log.md during tests."""
    monkeypatch.setattr(cd, 'log_issue', lambda message: None)


@pytest.fixture
def dirty_df():
    return pd.DataFrame({
        'X': [1.0, 2.0, 3.0, 3.0],
        'Y': [4.0, 5.0, 6.0, 6.0],
        'Elevation': [100.0, 200.0, 300.0, 300.0],
        'Temperature': [20.0, 25.0, 100.0, 100.0],  # 100 looks like Fahrenheit
        'Humidity': [50.0, np.nan, 150.0, 150.0],   # missing and out of range
        'Wind Speed': [5.0, 10.0, 72.0, 72.0],      # 72 looks like km/h
        'vegetation': [0.2, 0.4, 0.6, 0.6],
        'month': ['jan', 'feb', 'mar', 'mar'],
        'day': ['mon', 'tue', 'wed', 'wed'],
        'fire': [0, 1, 2, 2],                       # non-binary target
    })


def test_dirty_data_is_cleaned(no_log, dirty_df):
    out = cd.clean_data(dirty_df)

    # Duplicate row removed and index reset
    assert len(out) == 3
    assert list(out.index) == [0, 1, 2]

    # Column names standardized
    assert 'wind_speed' in out.columns
    assert 'temperature' in out.columns
    assert 'elevation' in out.columns

    # Fahrenheit converted to Celsius (whole column because max > 60)
    assert out['temperature'].max() <= 60
    assert out['temperature'].iloc[2] == pytest.approx((100 - 32) * 5 / 9, rel=1e-6)

    # km/h converted to m/s (whole column because max > 50)
    assert out['wind_speed'].max() <= 50
    assert out['wind_speed'].iloc[2] == pytest.approx(72 / 3.6, rel=1e-6)

    # Missing values filled and humidity clipped to [0, 100]
    assert out.isnull().sum().sum() == 0
    assert out['humidity'].between(0, 100).all()

    # Target binarized
    assert set(out['fire'].unique()) <= {0, 1}


def test_infinite_values_replaced(no_log, dirty_df):
    dirty_df.loc[0, 'Elevation'] = np.inf
    out = cd.clean_data(dirty_df)
    assert np.isfinite(out.select_dtypes(include=[np.number]).to_numpy()).all()


def test_clean_data_does_not_modify_input(no_log, dirty_df):
    original = dirty_df.copy()
    cd.clean_data(dirty_df)
    pd.testing.assert_frame_equal(dirty_df, original)


def test_synthetic_data_generator_has_issues():
    df = cd.generate_synthetic_data({'n_samples': 200, 'random_seed': 42})
    assert {'fire', 'humidity', 'wind_speed', 'temperature'} <= set(df.columns)
    assert df['humidity'].isnull().any()
    assert df['fire'].nunique() == 2
    assert df.duplicated().any()
