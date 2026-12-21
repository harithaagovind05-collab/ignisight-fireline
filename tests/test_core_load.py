"""Tests for src.core.load_core cleaning rules."""
import math

import numpy as np
import pandas as pd
import pytest

from src.core.load_core import (
    clean_terrain,
    clean_weather,
    clean_transitions,
    load_resources,
    to_engine_orientation,
)


def _terrain_df():
    return pd.DataFrame({
        'cell_id': ['C0000', 'C0001', 'C0001'],
        'x_m': [0, 100, 100],
        'y_m': [0, 0, 0],
        'elevation': [100.0, 200.0, 200.0],
        'elevation_unit': ['m', 'ft', 'ft'],
        'fuel_density': [-999.0, 0.5, 0.5],
        'fuel_moisture': [0.2, None, None],
        'land_cover': ['grass', 'rock', 'rock'],
    })


def test_clean_terrain_drops_duplicates_and_converts():
    out = clean_terrain(_terrain_df())
    assert len(out) == 2
    # ft -> m for the second row
    assert out.loc[out.cell_id == 'C0001', 'elevation'].iloc[0] == pytest.approx(200.0 * 0.3048)
    # -999 treated as missing then filled with land_cover median
    assert out['fuel_density'].isna().sum() == 0
    rock = out[out.land_cover == 'rock']
    assert bool(rock['burnable'].iloc[0]) is False
    grass = out[out.land_cover == 'grass']
    assert bool(grass['burnable'].iloc[0]) is True


def test_clean_terrain_fills_moisture_by_land_cover():
    df = pd.DataFrame({
        'cell_id': ['C0000', 'C0001'],
        'elevation': [10.0, 20.0],
        'elevation_unit': ['m', 'm'],
        'fuel_density': [0.1, 0.2],
        'fuel_moisture': [None, 0.4],
        'land_cover': ['grass', 'grass'],
    })
    out = clean_terrain(df)
    assert out['fuel_moisture'].isna().sum() == 0
    assert out.loc[out.cell_id == 'C0000', 'fuel_moisture'].iloc[0] == pytest.approx(0.4)


def test_clean_weather_converts_and_interpolates():
    df = pd.DataFrame({
        'station_id': ['S1', 'S1', 'S1'],
        'hour': [0, 1, 2],
        'x_m': [0, 0, 0],
        'y_m': [0, 0, 0],
        'wind_speed': [10.0, None, 36.0],
        'speed_unit': ['km/h', 'km/h', 'km/h'],
        'wind_from_deg': [0.0, 0.0, 0.0],
        'temp_c': [20.0, 20.0, 20.0],
        'humidity_pct': [50.0, 50.0, 50.0],
    })
    out = clean_weather(df.drop_duplicates())
    # km/h -> m/s then interpolate
    assert out.loc[out.hour == 0, 'wind_speed'].iloc[0] == pytest.approx(10.0 / 3.6)
    assert out.loc[out.hour == 1, 'wind_speed'].iloc[0] == pytest.approx((10.0 + 36.0) / 2.0 / 3.6)
    assert out.loc[out.hour == 2, 'wind_speed'].iloc[0] == pytest.approx(36.0 / 3.6)


def test_clean_weather_fallback_station_mean():
    df = pd.DataFrame({
        'station_id': ['S1', 'S1'],
        'hour': [0, 1],
        'wind_speed': [None, None],
        'speed_unit': ['m/s', 'm/s'],
    })
    out = clean_weather(df)
    assert out['wind_speed'].isna().sum() == 0


def test_clean_transitions_keeps_nan_and_imputed():
    df = pd.DataFrame({
        'scenario_id': [1, 2, 2],
        'fuel_density': [0.1, 0.2, 0.2],
        'moisture': [0.3, None, None],
        'slope_deg': [1.0, 2.0, 2.0],
        'wind_toward_target_ms': [0.0, 1.0, 1.0],
        'distance_m': [100.0, 100.0, 100.0],
        'ignited_next_step': [0, 1, 1],
    })
    out = clean_transitions(df)
    assert len(out) == 2
    assert out['moisture'].isna().sum() == 1
    assert out['moisture_imputed'].isna().sum() == 0
    assert out['moisture_imputed'].iloc[1] == pytest.approx(0.3)


def test_load_resources_conversions():
    df = pd.DataFrame({
        'unit_id': ['U1'],
        'start_cell': ['C0063'],
        'speed_m_per_min': [90],
        'capacity_cells': [8],
        'cooldown_min': [30],
    })
    out = load_resources(df)
    assert out['speed_cells_per_step'].iloc[0] == pytest.approx(9.0)
    assert out['cooldown_steps'].iloc[0] == 3
    assert (out['start_row'].iloc[0], out['start_col'].iloc[0]) == (0, 63)


def test_to_engine_orientation_flips_rows():
    arr = np.array([[1.0, 2.0], [3.0, 4.0]])
    out = to_engine_orientation(arr)
    assert np.array_equal(out, np.array([[3.0, 4.0], [1.0, 2.0]]))
    # orientation test: plane rising with +row -> highest in row 0 after flip
    plane = np.arange(12, dtype=float).reshape(3, 4)  # rises with row
    flipped = to_engine_orientation(plane)
    assert flipped[0, 0] > flipped[-1, 0]
    assert flipped[0].mean() > flipped[-1].mean()
