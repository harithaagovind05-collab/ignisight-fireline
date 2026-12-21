"""Tests for src.data.export_for_fireline (orientation, aspect, fuel classes)."""
import json
from pathlib import Path

import numpy as np
import pytest

from src.data.export_for_fireline import (
    compute_aspect,
    load_config,
    orient_to_row0_north,
    worldcover_to_fuel_class,
)
from src.ml.gridding import compute_slope_grid

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / 'data' / 'processed' / 'public'
INPUTS = PUBLIC / 'fireline_inputs'

FUEL_MAP = {
    10: 2,   # tree cover -> shola_forest
    20: 4,   # shrubland -> scrub
    30: 1,   # grassland -> grass
    40: 1,   # cropland -> grass (tea estates fall here)
    50: 0, 60: 0, 70: 0, 80: 0, 90: 0,
    95: 2,   # mangroves -> shola_forest
    100: 1,  # moss/lichen -> grass
}


def test_north_rising_plane_slope_and_aspect():
    # Hand-built plane rising towards the north: row 0 (north) is high, row 63 is low.
    plane = np.repeat(((63.0 - np.arange(64.0)) * 100.0)[:, None], 64, axis=1).astype(np.float32)
    slope = compute_slope_grid(plane, 100.0)
    assert float(slope.min()) > 0.0

    # Fireline convention: aspect = downslope direction, 0 = north clockwise.
    # A north-rising plane slopes down towards the south (180 degrees).
    aspect, flat = compute_aspect(plane, row0_north=True)
    assert np.allclose(aspect, 180.0, atol=1e-3)
    assert not flat.any()

    # East-rising plane slopes down towards the west (270 degrees).
    east_plane = np.tile(np.arange(64.0) * 100.0, (64, 1)).astype(np.float32)
    aspect_e, _ = compute_aspect(east_plane, row0_north=True)
    assert np.allclose(aspect_e, 270.0, atol=1e-3)

    # Flat cells are handled explicitly: aspect 0.0.
    flat_aspect, flat_mask = compute_aspect(np.full((64, 64), 2000.0, dtype=np.float32),
                                            row0_north=True)
    assert flat_mask.all()
    assert np.all(flat_aspect == 0.0)


def test_exported_files_are_row0_north():
    # Public layers and exported files are both row 0 = north, so no flip is applied.
    exported_elev = np.load(INPUTS / 'elevation.npy')
    public_elev = np.load(PUBLIC / 'elevation.npy')
    assert np.array_equal(exported_elev, public_elev)
    expected_aspect, _ = compute_aspect(exported_elev, row0_north=True)
    assert np.array_equal(np.load(INPUTS / 'aspect.npy'), expected_aspect)

    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    assert np.array_equal(orient_to_row0_north(a, 'north'), a)
    assert np.array_equal(orient_to_row0_north(a, 'south'), np.flipud(a))
    with pytest.raises(ValueError):
        orient_to_row0_north(a, 'east')


def test_fuel_class_mapping_tiny_fixture_raster(tmp_path):
    rasterio = pytest.importorskip('rasterio')
    from rasterio.transform import from_bounds
    from src.ml.gridding import grid_raster_to_grid

    codes = np.array([
        [10, 20, 30, 40],
        [50, 60, 70, 80],
        [90, 95, 100, 10],
        [20, 20, 40, 10],
    ], dtype=np.uint8)
    bounds = (76.0, 11.0, 76.01, 11.01)
    transform = from_bounds(*bounds, 4, 4)
    path = tmp_path / 'tiny_worldcover.tif'
    with rasterio.open(path, 'w', driver='GTiff', height=4, width=4, count=1,
                       dtype='uint8', crs='EPSG:4326', transform=transform) as dst:
        dst.write(codes, 1)
    with rasterio.open(path) as ds:
        band = ds.read(1)
        src_transform = ds.transform
        crs = ds.crs

    resampled = grid_raster_to_grid(
        band, src_transform, crs, bounds, 4, resampling='nearest', nodata=None
    )
    fuel = worldcover_to_fuel_class(np.rint(resampled).astype(int), FUEL_MAP, default=0)

    expected = np.vectorize(FUEL_MAP.get)(codes).astype(np.int8)
    assert fuel.shape == (4, 4)
    assert fuel.dtype == np.int8
    assert np.array_equal(fuel, expected)
    assert np.all(fuel[np.isin(codes, [50, 60, 70, 80, 90])] == 0)

    cfg = load_config(str(ROOT / 'config.yaml'))
    assert {int(k): int(v) for k, v in cfg['public_data']['fuel_class_map'].items()} == FUEL_MAP

    with pytest.raises(ValueError):
        worldcover_to_fuel_class(codes, {10: 5}, default=0)


def test_exported_layers_contract():
    assert INPUTS.is_dir(), 'Run python -m src.data.export_for_fireline first'

    expected_dtypes = {
        'elevation': np.float32,
        'slope': np.float32,
        'aspect': np.float32,
        'fuel_class': np.int8,
        'moisture': np.float32,
    }
    for name, dtype in expected_dtypes.items():
        arr = np.load(INPUTS / f'{name}.npy')
        assert arr.shape == (64, 64), name
        assert arr.dtype == dtype, name
        assert np.isfinite(arr).all(), name

    fuel = np.load(INPUTS / 'fuel_class.npy')
    assert set(np.unique(fuel).tolist()).issubset({0, 1, 2, 3, 4})
    assert int((fuel == 0).sum()) > 0
    moisture = np.load(INPUTS / 'moisture.npy')
    assert 0.0 <= float(moisture.min()) and float(moisture.max()) <= 1.0
    aspect = np.load(INPUTS / 'aspect.npy')
    assert 0.0 <= float(aspect.min()) and float(aspect.max()) < 360.0

    scenarios = sorted(p.name for p in INPUTS.iterdir() if p.is_dir())
    assert set(scenarios) == {'calm_baseline', 'wind_shift', 'windy_dry'}
    for scenario in scenarios:
        for key in ('risk_map', 'vulnerability_map'):
            arr = np.load(INPUTS / scenario / f'{key}.npy')
            assert arr.shape == (64, 64), f'{scenario}/{key}'
            assert arr.dtype == np.float32, f'{scenario}/{key}'
            assert np.isfinite(arr).all(), f'{scenario}/{key}'
            assert 0.0 <= float(arr.min()) and float(arr.max()) <= 1.0
            assert np.all(arr[fuel == 0] == 0.0), f'{scenario}/{key} non-burnable risk not zero'

    meta = json.loads((INPUTS / 'meta.json').read_text(encoding='utf-8'))
    assert meta['orientation']['row0'] == 'north'
    assert meta['orientation']['east'] == '+col'
    assert meta['layers']['fuel_class']['dtype'] == 'int8'
    assert meta['layers']['fuel_class']['unused_class'] == 3
    assert 'flat_cell_count' in meta['aspect_convention']
