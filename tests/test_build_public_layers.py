"""Tests for src.data.build_public_layers and src.ml.gridding using local fixtures."""
import json

import numpy as np
import pandas as pd
import pytest
import rasterio
import yaml
from rasterio.transform import from_bounds

from src.data.build_public_layers import build_public_layers
from src.ml.gridding import (
    box_bounds,
    grid_centres,
    sample_lat_lon,
    validate_grid,
    wind_from_meteorological,
)


def _make_inputs(tmp_path, elevation_source='copernicus_cog', elevation_resampling='average'):
    """Create tiny local fixtures: elevation COG/JSON, land cover GeoTIFF, weather JSON."""
    src = tmp_path / 'supp'
    src.mkdir()
    out = tmp_path / 'public_layers'
    lat, lon, box_km = 11.41, 76.70, 6.4
    bounds = box_bounds(lat, lon, box_km)
    west, south, east, north = bounds

    # Copernicus DEM window fixture (80x80, EPSG:4326): rises 50 m south -> north
    rows = cols = 80
    north_to_south = np.linspace(1050.0, 1000.0, rows, dtype=np.float32)[:, None]
    cog = np.repeat(north_to_south, cols, axis=1)
    with rasterio.open(
        src / 'elevation_copernicus.tif', 'w', driver='GTiff',
        height=rows, width=cols, count=1, dtype='float32', crs='EPSG:4326',
        transform=from_bounds(west, south, east, north, cols, rows),
    ) as dst:
        dst.write(cog, 1)

    # Open-Meteo fallback samples on a 4x4 grid: rises by 50 m south -> north
    lats, lons = sample_lat_lon(west, south, east, north, 4)
    elevation = []
    for la in lats:
        elevation.append(1000.0 + 50.0 * (la - south) / (north - south))
    (src / 'elevation_openmeteo_4x4.json').write_text(json.dumps({
        'lats': lats.tolist(), 'lons': lons.tolist(), 'elevation': elevation,
    }))

    # Land cover GeoTIFF (64x64, EPSG:4326): trees left, grass middle, water right
    classes = np.full((64, 64), 10, dtype=np.uint8)
    classes[:, 32:48] = 30
    classes[:, 48:] = 80
    with rasterio.open(
        src / 'landcover_worldcover.tif', 'w', driver='GTiff',
        height=64, width=64, count=1, dtype='uint8', crs='EPSG:4326',
        transform=from_bounds(west, south, east, north, 64, 64),
    ) as dst:
        dst.write(classes, 1)

    # Hourly weather: 7 hourly points, wind FROM the east (90 deg) at 10 m/s
    times = [f'2024-03-01T{h:02d}:00' for h in range(7)]
    n = len(times)
    (src / 'weather_openmeteo_2024-03-01_2024-03-07.json').write_text(json.dumps({
        'timezone': 'GMT',
        'utc_offset_seconds': 0,
        'hourly_units': {
            'time': 'iso8601',
            'temperature_2m': '°C',
            'relative_humidity_2m': '%',
            'precipitation': 'mm',
            'wind_speed_10m': 'm/s',
            'wind_direction_10m': '°',
        },
        'hourly': {
            'time': times,
            'temperature_2m': [30.0] * n,
            'relative_humidity_2m': [50.0] * n,
            'precipitation': [0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0],
            'wind_speed_10m': [10.0] * n,
            'wind_direction_10m': [90.0] * n,
        }
    }))

    config = {
        'data': {'source': 'public'},
        'prediction': {'grid_size': 64},
        'public_data': {
            'centre_lat': lat, 'centre_lon': lon, 'box_km': box_km,
            'output_dir': str(src),
            'layers_dir': str(out),
            'start_date': '2024-03-01',
            'end_date': '2024-03-07',
            'elevation_source': elevation_source,
            'elevation_resampling': elevation_resampling,
            'elevation_sample_size': 4,
            'weather_step_minutes': 10,
            'vegetation_default': 0.0,
            'vegetation_classes': {10: 1.0, 30: 0.6, 80: 0.0},
            'moisture_proxy': {
                'humidity_weight': 0.6,
                'temperature_weight': 0.25,
                'precipitation_weight': 0.15,
            },
        },
    }
    config_path = tmp_path / 'config.yaml'
    config_path.write_text(yaml.safe_dump(config))
    return str(config_path), out, bounds


def test_build_public_layers_writes_contract_layers(tmp_path):
    config_path, out, bounds = _make_inputs(tmp_path)
    result = build_public_layers(config_path)

    expected_files = ['elevation', 'slope', 'vegetation', 'moisture', 'wind_u', 'wind_v']
    for name in expected_files:
        path = out / f'{name}.npy'
        assert path.exists(), name
        layer = np.load(path)
        assert layer.shape == (64, 64)
        assert layer.dtype == np.float32
        assert np.isfinite(layer).all()

    elevation = np.load(out / 'elevation.npy')
    slope = np.load(out / 'slope.npy')
    vegetation = np.load(out / 'vegetation.npy')
    moisture = np.load(out / 'moisture.npy')
    wind_u = np.load(out / 'wind_u.npy')
    wind_v = np.load(out / 'wind_v.npy')

    assert elevation.min() >= 1000.0 and elevation.max() <= 1050.0
    assert slope.min() >= 0.0 and slope.max() <= 90.0
    # WorldCover mapping: trees 1.0, grass 0.6, water 0.0
    assert np.allclose(vegetation[:, :32], 1.0)
    assert np.allclose(vegetation[:, 32:48], 0.6)
    assert np.allclose(vegetation[:, 48:], 0.0)
    # Moisture proxy is in [0, 1] and constant over the uniform weather box
    assert moisture.min() >= 0.0 and moisture.max() <= 1.0
    assert np.allclose(moisture, moisture[0, 0])
    assert 0.30 < float(moisture.mean()) < 0.50

    # Wind FROM east (90 deg) blows toward the west: u negative, v ~ 0
    assert wind_u.mean() == pytest.approx(-10.0, abs=1e-4)
    assert abs(float(wind_v.mean())) < 1e-4

    # 10-minute weather time series
    weather_path = out / 'weather_10min.npz'
    assert weather_path.exists()
    series = np.load(weather_path, allow_pickle=False)
    times = series['time']
    assert len(times) == 37  # 6 hours at 10-minute steps -> 37 points
    assert str(times[0]) == '2024-03-01T00:00:00'
    assert str(times[-1]) == '2024-03-01T06:00:00'
    diffs = pd.to_datetime(pd.Series(times)).diff().dropna().unique()
    assert len(diffs) == 1 and diffs[0] == pd.Timedelta(minutes=10)
    assert series['temperature'].shape == (37,)
    assert np.allclose(series['temperature'], 30.0)
    assert np.allclose(series['wind_u'], -10.0, atol=1e-4)
    assert np.allclose(series['wind_v'], 0.0, atol=1e-4)

    meta = json.loads((out / 'layers_meta.json').read_text())
    assert meta['grid_size'] == 64
    assert meta['cell_size_m'] == pytest.approx(100.0)
    assert 'FROM' in meta['wind_convention']
    assert meta['weather_steps'] == 37
    assert meta['elevation_source'] == 'copernicus_cog'
    assert meta['elevation_file'] == 'elevation_copernicus.tif'
    assert meta['elevation_resampling'] == 'average'
    assert meta['bounds']['west'] == pytest.approx(bounds[0])


def test_build_public_layers_openmeteo_cubic_spline(tmp_path):
    config_path, out, _ = _make_inputs(tmp_path, elevation_source='openmeteo')
    build_public_layers(config_path)
    elevation = np.load(out / 'elevation.npy')
    assert elevation.shape == (64, 64)
    assert np.isfinite(elevation).all()
    assert elevation.min() >= 1000.0 - 1e-3 and elevation.max() <= 1050.0 + 1e-3
    # Linear north-south ramp: cubic spline should stay monotonic along y,
    # with row 0 = north (high latitude, higher elevation) first
    col = elevation[:, 32]
    assert np.all(np.diff(col) <= 1e-4)
    meta = json.loads((out / 'layers_meta.json').read_text())
    assert meta['elevation_source'] == 'openmeteo'
    assert meta['elevation_file'] == 'elevation_openmeteo_4x4.json'


def test_openmeteo_fallback_row0_is_north(tmp_path):
    """Open-Meteo API points ordered south to north must give row 0 = north."""
    config_path, out, bounds = _make_inputs(tmp_path, elevation_source='openmeteo')
    west, south, east, north = bounds
    payload = json.loads(
        (tmp_path / 'supp' / 'elevation_openmeteo_4x4.json').read_text()
    )
    lats = np.asarray(payload['lats'], dtype=float)
    # Fixture points run south -> north (ascending latitude, 4 rows of 4)
    assert lats[0] == pytest.approx(south, abs=1e-6)
    assert lats[-1] == pytest.approx(north, abs=1e-6)
    assert np.all(np.diff(lats[0::4]) > 0)
    # Elevation rises 50 m south -> north (1000 m south, 1050 m north)
    assert payload['elevation'][0] == pytest.approx(1000.0)
    assert payload['elevation'][-1] == pytest.approx(1050.0)

    build_public_layers(config_path)
    elevation = np.load(out / 'elevation.npy')
    assert elevation.shape == (64, 64)
    # Row 0 must be the northern (high-latitude) row: higher elevation
    top_row = float(elevation[0, :].mean())
    bottom_row = float(elevation[-1, :].mean())
    assert top_row > bottom_row
    assert top_row == pytest.approx(1050.0, abs=1.0)
    assert bottom_row == pytest.approx(1000.0, abs=1.0)


def test_build_public_layers_rejects_unknown_elevation_resampling(tmp_path):
    config_path, out, _ = _make_inputs(tmp_path, elevation_resampling='bilinear')
    with pytest.raises(ValueError, match='elevation_resampling'):
        build_public_layers(config_path)


def test_average_resampling_does_not_overshoot_sharp_spike(tmp_path):
    from rasterio.crs import CRS
    from rasterio.transform import from_bounds
    from src.ml.gridding import grid_raster_to_grid

    # 120x120 source at 5x the output resolution (grid_size=24 -> 24x24 output).
    # Flat 10 m terrain with one 100 m spike: area averaging must stay within
    # the local source range [10, 100] and must not overshoot above 100.
    rows = cols = 120
    raster = np.full((rows, cols), 10.0, dtype=np.float32)
    raster[60, 60] = 100.0
    bounds = (76.60, 11.40, 76.70, 11.50)
    transform = from_bounds(*bounds, cols, rows)

    averaged = grid_raster_to_grid(
        raster, transform, CRS.from_epsg(4326), bounds, grid_size=24,
        resampling='average',
    )
    cubic = grid_raster_to_grid(
        raster, transform, CRS.from_epsg(4326), bounds, grid_size=24,
        resampling='cubic',
    )
    assert np.isfinite(averaged).all()
    assert averaged.min() >= 10.0 - 1e-4
    assert averaged.max() <= 100.0 + 1e-4  # no overshoot beyond the local max
    assert averaged.mean() < 10.1  # single spike is mostly averaged away
    assert not np.allclose(averaged, cubic)  # resampling choice matters


def test_build_public_layers_uses_openmeteo_fallback_when_cog_missing(tmp_path):
    config_path, out, _ = _make_inputs(tmp_path, elevation_source='copernicus_cog')
    (tmp_path / 'supp' / 'elevation_copernicus.tif').unlink()
    build_public_layers(config_path)
    meta = json.loads((out / 'layers_meta.json').read_text())
    assert meta['elevation_source'] == 'openmeteo'
    assert meta['elevation_file'] == 'elevation_openmeteo_4x4.json'


def test_build_public_layers_missing_files_raises_clear_error(tmp_path):
    out = tmp_path / 'layers'
    config = {
        'prediction': {'grid_size': 64},
        'public_data': {
            'centre_lat': 11.41, 'centre_lon': 76.70, 'box_km': 6.4,
            'output_dir': str(tmp_path / 'empty'),
            'layers_dir': str(out),
        },
    }
    (tmp_path / 'empty').mkdir()
    cfg_path = tmp_path / 'config.yaml'
    cfg_path.write_text(yaml.safe_dump(config))

    with pytest.raises(FileNotFoundError) as excinfo:
        build_public_layers(str(cfg_path))
    assert 'python -m src.data.fetch_public' in str(excinfo.value)


def test_validate_grid_checks_shape_finiteness_and_range():
    ok = validate_grid(np.ones((64, 64)) * 0.5, 'veg', min_value=0, max_value=1)
    assert ok.dtype == np.float32
    assert ok.shape == (64, 64)

    with pytest.raises(ValueError, match='expected shape'):
        validate_grid(np.ones((32, 32)), 'veg')
    with pytest.raises(ValueError, match='NaN or infinite'):
        bad = np.ones((64, 64))
        bad[0, 0] = np.nan
        validate_grid(bad, 'veg')
    with pytest.raises(ValueError, match='maximum'):
        validate_grid(np.ones((64, 64)) * 2.0, 'veg', max_value=1.0)
    with pytest.raises(ValueError, match='minimum'):
        validate_grid(np.ones((64, 64)) * -1.0, 'veg', min_value=0.0)


def test_build_public_layers_rejects_non_ms_stored_wind_units(tmp_path):
    config_path, out, bounds = _make_inputs(tmp_path)
    path = tmp_path / 'supp' / 'weather_openmeteo_2024-03-01_2024-03-07.json'
    payload = json.loads(path.read_text())
    payload['hourly_units']['wind_speed_10m'] = 'km/h'
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match='m/s'):
        build_public_layers(config_path)


def test_build_public_layers_rejects_non_degree_stored_direction_units(tmp_path):
    config_path, out, bounds = _make_inputs(tmp_path)
    path = tmp_path / 'supp' / 'weather_openmeteo_2024-03-01_2024-03-07.json'
    payload = json.loads(path.read_text())
    payload['hourly_units']['wind_direction_10m'] = 'rad'
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match='degrees'):
        build_public_layers(config_path)


def test_wind_from_meteorological_convention():
    # From north (0 deg) blows south -> v negative
    u, v = wind_from_meteorological(10.0, 0.0)
    assert abs(float(u)) < 1e-9 and v == pytest.approx(-10.0)
    # From east (90 deg) blows west -> u negative
    u, v = wind_from_meteorological(10.0, 90.0)
    assert u == pytest.approx(-10.0) and abs(float(v)) < 1e-9
    # From west (270 deg) blows east -> u positive
    u, v = wind_from_meteorological(10.0, 270.0)
    assert u == pytest.approx(10.0) and abs(float(v)) < 1e-9


def test_grid_centres_inside_bounds():
    lons, lats = grid_centres(76.0, 11.0, 77.0, 12.0, 64)
    assert len(lons) == 64 and len(lats) == 64
    assert lons[0] > 76.0 and lons[-1] < 77.0
    assert lats[0] > 11.0 and lats[-1] < 12.0
    assert np.all(np.diff(lons) > 0)
