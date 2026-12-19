"""Shared fixtures for ML pipeline tests."""
import numpy as np
import pandas as pd
import pytest
import yaml


@pytest.fixture
def small_config(tmp_path):
    """Tiny config file so tests do not depend on the project config."""
    cfg = {
        'data': {'source': 'synthetic', 'n_samples': 120, 'test_size': 0.2, 'random_seed': 42},
        'features': {
            'elevation_col': 'elevation',
            'wind_speed_col': 'wind_speed',
            'wind_dir_col': 'wind_direction',
            'temp_col': 'temperature',
            'humidity_col': 'humidity',
            'vegetation_col': 'vegetation',
            'slope_window': 3,
            'neighbor_radius': 1.0,
        },
        'leakage': {'correlation_threshold': 0.95, 'auc_threshold': 0.95},
    }
    path = tmp_path / 'config.yaml'
    with open(path, 'w') as f:
        yaml.safe_dump(cfg, f)
    return str(path)


@pytest.fixture
def raw_wildfire_df():
    """Small cleaned-style dataframe covering all raw columns build_features needs."""
    rng = np.random.default_rng(0)
    n = 120
    months = ['jan', 'feb', 'mar', 'apr', 'may', 'jun',
              'jul', 'aug', 'sep', 'oct', 'nov', 'dec']
    days = ['mon', 'tue', 'wed', 'thu', 'fri', 'sat', 'sun']
    df = pd.DataFrame({
        'x': rng.uniform(0, 10, n),
        'y': rng.uniform(0, 10, n),
        'elevation': rng.uniform(0, 2000, n),
        'temperature': rng.uniform(-5, 40, n),
        'humidity': rng.uniform(10, 100, n),
        'wind_speed': rng.uniform(0, 20, n),
        'wind_direction': rng.uniform(0, 360, n),
        'vegetation': rng.uniform(0, 1, n),
        'month': rng.choice(months, n),
        'day': rng.choice(days, n),
    })
    df['fire'] = (rng.random(n) < 0.2).astype(int)
    return df
