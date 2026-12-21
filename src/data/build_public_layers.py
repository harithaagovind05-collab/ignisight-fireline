"""Build the 64x64 public-data layers from downloaded supplementary datasets.

Usage:
    python -m src.data.build_public_layers [--config config.yaml]

Reads the cached files written by src/data/fetch_public.py from
`public_data.output_dir` (default data/supplementary/) and writes the data
contract layers to `public_data.layers_dir` (default data/processed/public/):

    elevation.npy     (64, 64) float32  elevation in metres
    slope.npy         (64, 64) float32  slope in degrees (from resampled elevation)
    vegetation.npy    (64, 64) float32  vegetation density in [0, 1]
    moisture.npy      (64, 64) float32  moisture proxy in [0, 1] (1 = wet)
    wind_u.npy        (64, 64) float32  eastward wind component (m/s)
    wind_v.npy        (64, 64) float32  northward wind component (m/s)
    weather_10min.npz                   time series with the same weather at 10-min spacing
    layers_meta.json                    bounds, grid size, conventions, source files

Wind convention: the Open-Meteo weather API gives meteorological wind
direction as the direction the wind comes FROM (0 = from north, 90 = from
east). This script converts it to "toward" vector components:
    u (east)  = -speed * sin(direction)
    v (north) = -speed * cos(direction)
So wind from the east (90 degrees) gives a negative u (wind blows west).

Every spatial layer is validated with src.ml.gridding.validate_grid before
saving.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from src.data.fetch_public import weather_cache_filename
from src.ml.gridding import (
    box_bounds,
    compute_slope_grid,
    grid_points_to_grid,
    grid_raster_to_grid,
    interpolate_to_10min,
    validate_grid,
    wind_from_meteorological,
)

DEFAULT_VEGETATION_CLASSES = {
    10: 1.0,    # tree cover
    20: 0.75,   # shrubland
    30: 0.6,    # grassland
    40: 0.45,   # cropland
    50: 0.05,   # built-up
    60: 0.05,   # bare / sparse vegetation
    70: 0.0,    # snow / ice
    80: 0.0,    # permanent water bodies
    90: 0.5,    # herbaceous wetland
    95: 0.8,    # mangroves
    100: 0.3,   # moss and lichen
}


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def _load_openmeteo_elevation(path: Path, bounds, grid_size: int, n: int) -> np.ndarray:
    """Load Open-Meteo elevation JSON samples and return a row-0 = north grid.

    The API points and the interpolated grid are ordered south to north, so the
    result is flipped vertically to match the public-layer convention
    (row 0 = north, high-latitude row first).
    """
    data = json.loads(path.read_text())
    lats = np.asarray(data['lats'], dtype=float)
    lons = np.asarray(data['lons'], dtype=float)
    values = np.asarray(data['elevation'], dtype=float)
    if len(values) != len(lats) or len(lats) == 0:
        raise ValueError(f"Elevation file has mismatched or empty samples: {path}")
    if len(lats) != n * n:
        raise ValueError(
            f"Elevation file has {len(lats)} samples; expected {n}x{n} = {n * n}: {path}"
        )
    south_to_north = grid_points_to_grid(
        lats, lons, values, bounds, grid_size, method='cubic'
    )
    # grid_points_to_grid returns row 0 = south; flip so row 0 = north.
    return np.flipud(south_to_north).astype(np.float32)


def _load_elevation(source_dir: Path, bounds, grid_size: int, config: dict):
    """Load elevation (native Copernicus COG window or Open-Meteo fallback) as 64x64.

    Both paths return row 0 = north (high-latitude row first). The Open-Meteo
    samples are ordered south to north; _load_openmeteo_elevation flips its
    interpolated grid vertically to match the COG path.

    Returns (elevation_array, used_source, used_filename).
    """
    cfg = config.get('public_data', {})
    source_name = str(cfg.get('elevation_source', 'copernicus_cog')).strip().lower()
    if source_name not in ('copernicus_cog', 'openmeteo'):
        raise ValueError(
            f"Unknown public_data.elevation_source {source_name!r}; use 'copernicus_cog' or 'openmeteo'"
        )
    n = int(cfg.get('elevation_sample_size', 32))
    cog_path = source_dir / 'elevation_copernicus.tif'
    json_path = source_dir / f'elevation_openmeteo_{n}x{n}.json'

    if source_name == 'copernicus_cog' and cog_path.exists():
        import rasterio

        resampling = str(cfg.get('elevation_resampling', 'average')).strip().lower()
        if resampling not in ('average', 'cubic'):
            raise ValueError(
                f"Unknown public_data.elevation_resampling {resampling!r}; "
                "use 'average' or 'cubic'"
            )
        with rasterio.open(cog_path) as src:
            band = src.read(1)
            transform = src.transform
            crs = src.crs
            nodata = src.nodata
        elevation = grid_raster_to_grid(
            band, transform, crs, bounds, grid_size, resampling=resampling, nodata=nodata
        )
        return elevation, 'copernicus_cog', cog_path.name

    if source_name == 'copernicus_cog':
        # fetch_public falls back to Open-Meteo when the AWS COG is unreachable.
        if json_path.exists():
            print(f"  [info] {cog_path.name} not found; using Open-Meteo fallback {json_path.name}")
            elevation = _load_openmeteo_elevation(json_path, bounds, grid_size, n)
            return elevation, 'openmeteo', json_path.name
        raise FileNotFoundError(
            f"Missing elevation files: {cog_path} and {json_path}. "
            "Run: python -m src.data.fetch_public"
        )

    if not json_path.exists():
        raise FileNotFoundError(
            f"Missing elevation file: {json_path}. Run: python -m src.data.fetch_public"
        )
    elevation = _load_openmeteo_elevation(json_path, bounds, grid_size, n)
    return elevation, 'openmeteo', json_path.name


def _load_vegetation(source_dir: Path, bounds, grid_size: int, config: dict) -> np.ndarray:
    import rasterio

    path = source_dir / 'landcover_worldcover.tif'
    if not path.exists():
        raise FileNotFoundError(
            f"Missing land cover file: {path}. Run: python -m src.data.fetch_public"
        )
    with rasterio.open(path) as src:
        band = src.read(1)
        transform = src.transform
        crs = src.crs
        nodata = src.nodata

    classes = grid_raster_to_grid(
        band, transform, crs, bounds, grid_size, resampling='nearest', nodata=nodata
    )
    cfg = config.get('public_data', {})
    mapping_raw = cfg.get('vegetation_classes', DEFAULT_VEGETATION_CLASSES) or DEFAULT_VEGETATION_CLASSES
    mapping = {int(k): float(v) for k, v in mapping_raw.items()}
    default = float(cfg.get('vegetation_default', 0.0))

    codes = np.rint(classes).astype(int)
    vegetation = np.full((grid_size, grid_size), default, dtype=np.float64)
    for code, value in mapping.items():
        vegetation[codes == code] = value
    return vegetation.astype(np.float32)


def _load_weather_series(source_dir: Path, config: dict) -> dict:
    cfg = config.get('public_data', {})
    if 'start_date' not in cfg or 'end_date' not in cfg:
        raise ValueError(
            "public_data.start_date and public_data.end_date are needed to find the weather cache file"
        )
    path = source_dir / weather_cache_filename(str(cfg['start_date']), str(cfg['end_date']))
    if not path.exists():
        raise FileNotFoundError(
            f"Missing weather file for {cfg['start_date']} to {cfg['end_date']}: {path}. "
            "Run: python -m src.data.fetch_public"
        )
    payload = json.loads(path.read_text())
    hourly = payload.get('hourly')
    if not isinstance(hourly, dict):
        raise ValueError(f"Weather file has no 'hourly' block: {path}")
    required = ['time', 'temperature_2m', 'relative_humidity_2m', 'precipitation',
                'wind_speed_10m', 'wind_direction_10m']
    missing = [key for key in required if key not in hourly]
    if missing:
        raise ValueError(f"Weather file is missing hourly variables {missing}: {path}")

    # Stored units check: wind speed must be m/s and wind direction degrees.
    units = payload.get('hourly_units')
    if not isinstance(units, dict):
        raise ValueError(f"Weather file has no 'hourly_units' block: {path}")
    if units.get('wind_speed_10m') != 'm/s':
        raise ValueError(
            f"Weather file wind_speed_10m unit is {units.get('wind_speed_10m')!r}; "
            f"expected 'm/s': {path}"
        )
    if units.get('wind_direction_10m') not in ('°', 'deg', 'degrees'):
        raise ValueError(
            f"Weather file wind_direction_10m unit is {units.get('wind_direction_10m')!r}; "
            f"expected degrees: {path}"
        )

    step = int(cfg.get('weather_step_minutes', 10))
    times = hourly['time']
    temperature = np.asarray(hourly['temperature_2m'], dtype=float)
    humidity = np.asarray(hourly['relative_humidity_2m'], dtype=float)
    precipitation = np.asarray(hourly['precipitation'], dtype=float)
    wind_speed = np.asarray(hourly['wind_speed_10m'], dtype=float)
    wind_direction = np.asarray(hourly['wind_direction_10m'], dtype=float)

    # Meteorological "from" direction -> eastward/northward "toward" components
    u_hourly, v_hourly = wind_from_meteorological(wind_speed, wind_direction)

    new_times, temperature_10 = interpolate_to_10min(times, temperature, step)
    _, humidity_10 = interpolate_to_10min(times, humidity, step)
    _, precipitation_10 = interpolate_to_10min(times, precipitation, step)
    _, wind_u_10 = interpolate_to_10min(times, u_hourly, step)
    _, wind_v_10 = interpolate_to_10min(times, v_hourly, step)

    wind_speed_10 = np.hypot(wind_u_10, wind_v_10)
    wind_direction_10 = (np.degrees(np.arctan2(-wind_u_10, -wind_v_10))) % 360.0

    return {
        'time': np.array([t.strftime('%Y-%m-%dT%H:%M:%S') for t in new_times]),
        'temperature': temperature_10.astype(np.float32),
        'relative_humidity': humidity_10.astype(np.float32),
        'precipitation': precipitation_10.astype(np.float32),
        'wind_speed': wind_speed_10.astype(np.float32),
        'wind_direction': wind_direction_10.astype(np.float32),
        'wind_u': wind_u_10.astype(np.float32),
        'wind_v': wind_v_10.astype(np.float32),
    }


def _moisture_proxy(series: dict, config: dict) -> np.ndarray:
    """Time-mean moisture proxy in [0, 1] (1 = wet)."""
    cfg = config.get('public_data', {}).get('moisture_proxy', {})
    w_hum = float(cfg.get('humidity_weight', 0.6))
    w_temp = float(cfg.get('temperature_weight', 0.25))
    w_precip = float(cfg.get('precipitation_weight', 0.15))

    humidity_term = np.clip(series['relative_humidity'] / 100.0, 0.0, 1.0)
    temperature_term = 1.0 - np.clip(series['temperature'] / 45.0, 0.0, 1.0)
    precipitation_term = (series['precipitation'] > 0).astype(float)
    moisture = (w_hum * humidity_term
                + w_temp * temperature_term
                + w_precip * precipitation_term)
    moisture = np.clip(moisture, 0.0, 1.0)
    return float(moisture.mean())


def build_public_layers(config_path: str = "config.yaml",
                        source_dir: str = None,
                        output_dir: str = None) -> dict:
    """
    Convert downloaded public data into 64x64 float32 layers and a 10-minute series.

    Returns a metadata dictionary with the saved file paths and layer stats.
    """
    config = load_config(config_path)
    cfg = config.get('public_data', {})
    pred_cfg = config.get('prediction', {})
    grid_size = int(pred_cfg.get('grid_size', 64))
    source = Path(source_dir or cfg.get('output_dir', 'data/supplementary'))
    output = Path(output_dir or cfg.get('layers_dir', 'data/processed/public'))

    lat = float(cfg['centre_lat'])
    lon = float(cfg['centre_lon'])
    box_km = float(cfg['box_km'])
    bounds = box_bounds(lat, lon, box_km)
    west, south, east, north = bounds
    cell_size_m = box_km * 1000.0 / grid_size

    print(f"Building public layers from {source} -> {output} ({grid_size}x{grid_size})")

    elevation, elevation_source_used, elevation_file_used = _load_elevation(
        source, bounds, grid_size, config
    )
    elevation = validate_grid(elevation, 'elevation', expected_shape=(grid_size, grid_size))
    slope = validate_grid(
        compute_slope_grid(elevation, cell_size_m=cell_size_m), 'slope',
        expected_shape=(grid_size, grid_size), min_value=0.0, max_value=90.0,
    )
    vegetation = validate_grid(
        _load_vegetation(source, bounds, grid_size, config), 'vegetation',
        expected_shape=(grid_size, grid_size), min_value=0.0, max_value=1.0,
    )

    series = _load_weather_series(source, config)
    moisture_value = _moisture_proxy(series, config)
    moisture = validate_grid(
        np.full((grid_size, grid_size), moisture_value, dtype=np.float32), 'moisture',
        expected_shape=(grid_size, grid_size), min_value=0.0, max_value=1.0,
    )
    wind_u = validate_grid(
        np.full((grid_size, grid_size), float(series['wind_u'].mean()), dtype=np.float32),
        'wind_u', expected_shape=(grid_size, grid_size),
    )
    wind_v = validate_grid(
        np.full((grid_size, grid_size), float(series['wind_v'].mean()), dtype=np.float32),
        'wind_v', expected_shape=(grid_size, grid_size),
    )

    output.mkdir(parents=True, exist_ok=True)
    layers = {
        'elevation': elevation,
        'slope': slope,
        'vegetation': vegetation,
        'moisture': moisture,
        'wind_u': wind_u,
        'wind_v': wind_v,
    }
    paths = {}
    for name, layer in layers.items():
        path = output / f'{name}.npy'
        np.save(path, layer.astype(np.float32))
        paths[name] = str(path)
        print(f"  {name}: shape={layer.shape}, dtype={layer.dtype}, "
              f"min={layer.min():.4f}, max={layer.max():.4f}")

    weather_path = output / 'weather_10min.npz'
    np.savez(weather_path, **series)
    paths['weather_10min'] = str(weather_path)
    print(f"  weather_10min: {len(series['time'])} steps, "
          f"{series['time'][0]} to {series['time'][-1]}")

    meta = {
        'source_folder': str(source),
        'output_folder': str(output),
        'grid_size': grid_size,
        'box_km': box_km,
        'centre_lat': lat,
        'centre_lon': lon,
        'bounds': {'west': west, 'south': south, 'east': east, 'north': north},
        'cell_size_m': cell_size_m,
        'elevation_source': elevation_source_used,
        'elevation_file': elevation_file_used,
        'elevation_resampling': (
            str(cfg.get('elevation_resampling', 'average')).strip().lower()
            if elevation_source_used == 'copernicus_cog' else None
        ),
        'wind_convention': 'meteorological FROM converted to toward u/v: u=-speed*sin(dir), v=-speed*cos(dir)',
        'moisture_formula': _moisture_formula_text(config),
        'weather_step_minutes': int(cfg.get('weather_step_minutes', 10)),
        'weather_steps': int(len(series['time'])),
        'files': paths,
    }
    meta_path = output / 'layers_meta.json'
    meta_path.write_text(json.dumps(meta, indent=2))
    paths['layers_meta'] = str(meta_path)
    print(f"Public layers saved to {output}")

    return {'paths': paths, 'meta': meta, 'series': series, 'layers': layers}


def _moisture_formula_text(config: dict) -> str:
    cfg = config.get('public_data', {}).get('moisture_proxy', {})
    return (
        "clip(humidity_weight*RH/100 + temperature_weight*(1 - clip(T/45,0,1)) "
        "+ precipitation_weight*(precip>0), 0, 1), time mean over the 10-minute series; "
        f"weights: humidity={cfg.get('humidity_weight', 0.6)}, "
        f"temperature={cfg.get('temperature_weight', 0.25)}, "
        f"precipitation={cfg.get('precipitation_weight', 0.15)}"
    )


def main():
    parser = argparse.ArgumentParser(
        description='Build 64x64 public layers from downloaded supplementary data'
    )
    parser.add_argument('--config', default='config.yaml', help='Config file path')
    args = parser.parse_args()
    build_public_layers(args.config)


if __name__ == "__main__":
    main()
