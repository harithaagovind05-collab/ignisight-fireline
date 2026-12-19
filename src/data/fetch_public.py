"""Download a small public supplementary dataset for ONE test area.

This is a separate download script, not part of the core simulation. The core
simulation must run offline; run this only when you want the public test-area
data. Settings live in config.yaml under `public_data` (centre lat/lon, box
size in km, date range, output folder).

Usage:
    python -m src.data.fetch_public [--config config.yaml]

Datasets:
  1. Elevation from the Open-Meteo Elevation API (Copernicus DEM GLO-90),
     sampled on a small grid across the box.
  2. Land cover from the ESA WorldCover 2021 public S3 bucket. Only the small
     window for the box is read from the remote cloud-optimised GeoTIFF
     (/vsicurl), so the full 3x3 degree tile is never downloaded.
  3. Hourly weather from the Open-Meteo Historical Weather API (wind speed,
     wind direction, temperature, relative humidity, precipitation).
  4. Optional NASA FIRMS hotspots. Only fetched when the API key environment
     variable is set (default FIRMS_API_KEY). The key is never written to any
     file; the recorded URL uses a placeholder instead.

Every download is cached: if the output file already exists it is skipped.
The weather cache file name includes the date range
(weather_openmeteo_<start>_<end>.json), so a changed date range triggers a
fresh download instead of reusing an old file.
Each actual download appends a row to docs/data_sources.md with dataset name,
URL, date downloaded, licence and what it was used for.
"""
import argparse
import json
import os
import time
from datetime import date
from pathlib import Path

import numpy as np
import requests
import yaml

from src.ml.gridding import box_bounds, sample_lat_lon

DEFAULT_TIMEOUT = 30
DEFAULT_RETRIES = 3


class FetchError(RuntimeError):
    """Raised when a public dataset cannot be downloaded."""


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def _http_get(url: str, params: dict = None, timeout: int = DEFAULT_TIMEOUT,
              retries: int = DEFAULT_RETRIES, headers: dict = None,
              display_url: str = None) -> requests.Response:
    """HTTP GET with timeout and retries. Raises FetchError with a clear message."""
    last_error = None
    shown = display_url or url
    for attempt in range(1, retries + 1):
        try:
            response = requests.get(url, params=params, timeout=timeout, headers=headers)
            response.raise_for_status()
            return response
        except Exception as exc:  # requests errors, timeouts, bad status
            last_error = exc
            print(f"  attempt {attempt}/{retries} failed for {shown}: {exc}")
            if attempt < retries:
                time.sleep(min(2 ** (attempt - 1), 8))
    raise FetchError(f"Download failed after {retries} attempt(s): {shown} ({last_error})")


def _cached(output_path: Path, label: str):
    """Return the path if it is already cached, otherwise None."""
    if output_path.exists():
        print(f"[cache] {label} already exists, skipping download: {output_path}")
        return output_path
    return None


def append_source_record(docs_path, dataset: str, url: str, licence: str,
                         purpose: str, downloaded: str = None) -> None:
    """Append one row (dataset, URL, date, licence, used for) to docs/data_sources.md."""
    docs_path = Path(docs_path)
    docs_path.parent.mkdir(parents=True, exist_ok=True)
    downloaded = downloaded or date.today().isoformat()
    safe = lambda text: str(text).replace('|', '/').replace('\n', ' ').strip()
    header = (
        "## Public supplementary downloads\n\n"
        "| Dataset | URL | Date downloaded | Licence | Used for |\n"
        "|---|---|---|---|---|\n"
    )
    text = docs_path.read_text() if docs_path.exists() else ""
    if "## Public supplementary downloads" not in text:
        if text and not text.endswith("\n"):
            text += "\n"
        text += "\n" + header
    row = (
        f"| {safe(dataset)} | {safe(url)} | {safe(downloaded)} | "
        f"{safe(licence)} | {safe(purpose)} |\n"
    )
    docs_path.write_text(text + row)


def worldcover_tile_name(lat: float, lon: float) -> str:
    """ESA WorldCover 3x3 degree tile name for a point, e.g. N09E075."""
    lat0 = int(np.floor(lat / 3.0) * 3)
    lon0 = int(np.floor(lon / 3.0) * 3)
    ns = 'N' if lat0 >= 0 else 'S'
    ew = 'E' if lon0 >= 0 else 'W'
    return f"{ns}{abs(lat0):02d}{ew}{abs(lon0):03d}"


def fetch_elevation(config: dict, out_dir: Path, docs_path: Path) -> Path:
    """Fetch elevation sample points for the box (Open-Meteo Elevation API)."""
    cfg = config.get('public_data', {})
    out_dir = Path(out_dir)
    out_path = out_dir / 'elevation_openmeteo.json'
    cached = _cached(out_path, 'Elevation')
    if cached:
        return cached

    lat = float(cfg['centre_lat'])
    lon = float(cfg['centre_lon'])
    box_km = float(cfg['box_km'])
    timeout = int(cfg.get('timeout', DEFAULT_TIMEOUT))
    retries = int(cfg.get('retries', DEFAULT_RETRIES))
    n = int(cfg.get('elevation_sample_size', 16))
    url = cfg.get('elevation_api', 'https://api.open-meteo.com/v1/elevation')
    west, south, east, north = box_bounds(lat, lon, box_km)
    lats, lons = sample_lat_lon(west, south, east, north, n)

    print(f"Fetching elevation ({len(lats)} sample points, {n}x{n})...")
    elevations = []
    for i in range(0, len(lats), 100):
        lat_chunk = lats[i:i + 100]
        lon_chunk = lons[i:i + 100]
        params = {
            'latitude': ','.join(f'{v:.5f}' for v in lat_chunk),
            'longitude': ','.join(f'{v:.5f}' for v in lon_chunk),
        }
        try:
            response = _http_get(url, params=params, timeout=timeout, retries=retries)
            payload = response.json()
        except FetchError:
            raise
        except Exception as exc:
            raise FetchError(f"Elevation response could not be read: {exc}") from exc
        values = payload.get('elevation')
        if not isinstance(values, list) or len(values) != len(lat_chunk):
            raise FetchError(
                f"Elevation API returned an unexpected payload for chunk {i // 100}"
            )
        elevations.extend(float(v) for v in values)

    record = {
        'source': 'Open-Meteo Elevation API (Copernicus DEM GLO-90)',
        'url': url,
        'downloaded': date.today().isoformat(),
        'licence': 'CC BY 4.0 (Open-Meteo API; Copernicus DEM GLO-90)',
        'centre_lat': lat,
        'centre_lon': lon,
        'box_km': box_km,
        'bounds': {'west': west, 'south': south, 'east': east, 'north': north},
        'lats': [float(v) for v in lats],
        'lons': [float(v) for v in lons],
        'elevation': elevations,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(record, indent=2))
    append_source_record(
        docs_path,
        'Elevation (Copernicus DEM GLO-90 via Open-Meteo)',
        url,
        'CC BY 4.0 (Open-Meteo API; Copernicus DEM GLO-90)',
        'Elevation and slope layers for the 64x64 grid',
        record['downloaded'],
    )
    print(f"Saved elevation to {out_path} ({out_path.stat().st_size:,} bytes)")
    return out_path


def fetch_landcover(config: dict, out_dir: Path, docs_path: Path) -> Path:
    """Fetch ESA WorldCover land cover for the box (window read from public S3 COG)."""
    cfg = config.get('public_data', {})
    out_dir = Path(out_dir)
    out_path = out_dir / 'landcover_worldcover.tif'
    cached = _cached(out_path, 'Land cover')
    if cached:
        return cached

    lat = float(cfg['centre_lat'])
    lon = float(cfg['centre_lon'])
    box_km = float(cfg['box_km'])
    retries = int(cfg.get('retries', DEFAULT_RETRIES))
    base = cfg.get(
        'landcover_tile_url',
        'https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map',
    ).rstrip('/')
    tile = worldcover_tile_name(lat, lon)
    url = f"{base}/ESA_WorldCover_10m_2021_v200_{tile}_Map.tif"
    west, south, east, north = box_bounds(lat, lon, box_km)

    print(f"Fetching ESA WorldCover window from tile {tile}...")
    import rasterio
    from rasterio.windows import from_bounds

    last_error = None
    data = None
    window_transform = None
    crs = None
    for attempt in range(1, retries + 1):
        try:
            with rasterio.open(f"/vsicurl/{url}") as src:
                window = from_bounds(west, south, east, north, transform=src.transform)
                window = window.round_offsets().round_lengths()
                data = src.read(1, window=window)
                window_transform = src.window_transform(window)
                crs = src.crs
            break
        except Exception as exc:
            last_error = exc
            print(f"  attempt {attempt}/{retries} failed for {url}: {exc}")
            if attempt < retries:
                time.sleep(min(2 ** (attempt - 1), 8))
    if data is None:
        raise FetchError(
            f"Land cover download failed after {retries} attempt(s): {url} ({last_error})"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        out_path, 'w', driver='GTiff', height=data.shape[0], width=data.shape[1],
        count=1, dtype=data.dtype, crs=crs, transform=window_transform,
    ) as dst:
        dst.write(data, 1)
    append_source_record(
        docs_path,
        'Land cover (ESA WorldCover 2021 v200, 10 m)',
        url,
        'CC BY 4.0 (ESA WorldCover project; contains modified Copernicus Sentinel data)',
        'Vegetation layer for the 64x64 grid',
    )
    print(f"Saved land cover window to {out_path} ({out_path.stat().st_size:,} bytes)")
    return out_path


def weather_cache_filename(start_date: str, end_date: str) -> str:
    """Cache file name for hourly weather; includes the date range."""
    return f"weather_openmeteo_{start_date}_{end_date}.json"


def fetch_weather(config: dict, out_dir: Path, docs_path: Path) -> Path:
    """Fetch hourly weather for the date range from the Open-Meteo archive API."""
    cfg = config.get('public_data', {})
    out_dir = Path(out_dir)
    start_date = str(cfg['start_date'])
    end_date = str(cfg['end_date'])
    out_path = out_dir / weather_cache_filename(start_date, end_date)
    cached = _cached(out_path, 'Weather')
    if cached:
        return cached

    lat = float(cfg['centre_lat'])
    lon = float(cfg['centre_lon'])
    timeout = int(cfg.get('timeout', DEFAULT_TIMEOUT))
    retries = int(cfg.get('retries', DEFAULT_RETRIES))
    url = cfg.get('weather_api', 'https://archive-api.open-meteo.com/v1/archive')
    hourly_vars = [
        'temperature_2m', 'relative_humidity_2m', 'precipitation',
        'wind_speed_10m', 'wind_direction_10m',
    ]
    params = {
        'latitude': lat,
        'longitude': lon,
        'start_date': start_date,
        'end_date': end_date,
        'hourly': ','.join(hourly_vars),
        'wind_speed_unit': 'ms',
        'timezone': 'UTC',
    }
    print(f"Fetching hourly weather {start_date} to {end_date}...")
    try:
        response = _http_get(url, params=params, timeout=timeout, retries=retries)
        payload = response.json()
    except FetchError:
        raise
    except Exception as exc:
        raise FetchError(f"Weather response could not be read: {exc}") from exc

    hourly = payload.get('hourly')
    if not isinstance(hourly, dict):
        raise FetchError("Weather API returned no 'hourly' block")
    missing = [v for v in hourly_vars if v not in hourly]
    if missing:
        raise FetchError(f"Weather API response is missing variables: {missing}")

    # Unit and time checks: the model expects wind speed in m/s, wind direction
    # in degrees and UTC timestamps. We request wind_speed_unit=ms above; this
    # check makes sure a wrong unit can never be cached silently.
    hourly_units = payload.get('hourly_units')
    if not isinstance(hourly_units, dict):
        raise FetchError("Weather API response has no 'hourly_units' block; cannot verify wind units")
    wind_unit = hourly_units.get('wind_speed_10m')
    if wind_unit != 'm/s':
        raise FetchError(
            f"Weather API returned wind speed in {wind_unit!r}; expected 'm/s' "
            "(request must set wind_speed_unit=ms)"
        )
    wind_dir_unit = hourly_units.get('wind_direction_10m')
    if wind_dir_unit not in ('°', 'deg', 'degrees'):
        raise FetchError(
            f"Weather API returned wind direction in {wind_dir_unit!r}; expected degrees"
        )
    tz = payload.get('timezone')
    utc_offset = payload.get('utc_offset_seconds')
    if (tz is not None and str(tz).upper() not in ('UTC', 'GMT')) or (
            utc_offset is not None and int(utc_offset) != 0):
        raise FetchError(
            f"Weather API response is not in UTC (timezone={tz!r}, "
            f"utc_offset_seconds={utc_offset!r}); request must set timezone=UTC"
        )

    payload['_meta'] = {
        'source': 'Open-Meteo Historical Weather API',
        'url': url,
        'downloaded': date.today().isoformat(),
        'licence': 'CC BY 4.0 (Open-Meteo; underlying models ERA5/ECMWF and national weather services)',
        'centre_lat': lat,
        'centre_lon': lon,
        'box_km': float(cfg['box_km']),
        'start_date': start_date,
        'end_date': end_date,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    append_source_record(
        docs_path,
        'Hourly weather (Open-Meteo Historical Weather API)',
        url,
        'CC BY 4.0 (Open-Meteo; underlying models ERA5/ECMWF and national weather services)',
        'Wind, temperature, humidity, precipitation and moisture proxy layers / time series',
        payload['_meta']['downloaded'],
    )
    print(f"Saved weather to {out_path} ({out_path.stat().st_size:,} bytes)")
    return out_path


def fetch_firms(config: dict, out_dir: Path, docs_path: Path, env: dict = None):
    """
    Fetch NASA FIRMS hotspots, only if the API key environment variable is set.

    Returns the saved path, or None when skipped.
    """
    cfg = config.get('public_data', {})
    env = os.environ if env is None else env
    env_name = cfg.get('firms_key_env', 'FIRMS_API_KEY')
    api_key = env.get(env_name)
    if not api_key:
        print(f"Skipping NASA FIRMS hotspots: environment variable {env_name} is not set.")
        return None

    out_dir = Path(out_dir)
    out_path = out_dir / 'firms_hotspots.csv'
    cached = _cached(out_path, 'NASA FIRMS hotspots')
    if cached:
        return cached

    lat = float(cfg['centre_lat'])
    lon = float(cfg['centre_lon'])
    box_km = float(cfg['box_km'])
    west, south, east, north = box_bounds(lat, lon, box_km)
    bbox = f"{west:.4f},{south:.4f},{east:.4f},{north:.4f}"
    source = cfg.get('firms_source', 'VIIRS_SNPP_NRT')
    day_range = int(cfg.get('firms_day_range', 5))
    end_date = str(cfg.get('end_date'))
    timeout = int(cfg.get('timeout', DEFAULT_TIMEOUT))
    retries = int(cfg.get('retries', DEFAULT_RETRIES))
    base = cfg.get('firms_api', 'https://firms.modaps.eosdis.nasa.gov/api/area/csv').rstrip('/')

    url = f"{base}/{api_key}/{source}/{bbox}/{day_range}/{end_date}"
    display_url = f"{base}/{{FIRMS_API_KEY}}/{source}/{bbox}/{day_range}/{end_date}"
    print(f"Fetching NASA FIRMS hotspots ({source})...")
    try:
        response = _http_get(url, timeout=timeout, retries=retries, display_url=display_url)
    except FetchError:
        raise
    content = response.text
    if not content.strip():
        raise FetchError("NASA FIRMS returned an empty response")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text(content)
    append_source_record(
        docs_path,
        'NASA FIRMS active fire hotspots',
        display_url,
        'NASA FIRMS data are free and open (see FIRMS data licence / NASA open data policy)',
        'Optional hotspot reference for the test area',
    )
    print(f"Saved FIRMS hotspots to {out_path} ({out_path.stat().st_size:,} bytes)")
    return out_path


def fetch_all(config_path: str = "config.yaml") -> dict:
    """Fetch all public datasets for the configured box and print total download size."""
    config = load_config(config_path)
    cfg = config.get('public_data', {})
    out_dir = Path(cfg.get('output_dir', 'data/supplementary'))
    docs_path = Path(cfg.get('docs_path', 'docs/data_sources.md'))
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Public data box: centre=({cfg.get('centre_lat')}, {cfg.get('centre_lon')}), "
          f"box={cfg.get('box_km')} km, output={out_dir}")

    before = {f for f in out_dir.rglob('*') if f.is_file()}
    results = {}
    steps = [
        ('elevation', fetch_elevation),
        ('landcover', fetch_landcover),
        ('weather', fetch_weather),
    ]
    for name, func in steps:
        try:
            results[name] = func(config, out_dir, docs_path)
        except Exception as exc:
            print(f"[error] {name}: {exc}")
            results[name] = exc
    try:
        results['firms'] = fetch_firms(config, out_dir, docs_path)
    except Exception as exc:
        print(f"[error] firms: {exc}")
        results['firms'] = exc

    files = sorted(f for f in out_dir.rglob('*') if f.is_file())
    new_files = [f for f in files if f not in before]
    new_bytes = sum(f.stat().st_size for f in new_files)
    total_bytes = sum(f.stat().st_size for f in files)

    print("\nDownload sizes:")
    for f in files:
        marker = "new" if f in new_files else "cached"
        print(f"  {f.name}: {f.stat().st_size:,} bytes ({marker})")
    print(f"Total downloaded this run: {new_bytes:,} bytes ({new_bytes / 1e6:.3f} MB)")
    print(f"Total supplementary folder: {total_bytes:,} bytes ({total_bytes / 1e6:.3f} MB)")
    return results


def main():
    parser = argparse.ArgumentParser(
        description='Download small public supplementary data for one test area'
    )
    parser.add_argument('--config', default='config.yaml', help='Config file path')
    args = parser.parse_args()
    fetch_all(args.config)


if __name__ == "__main__":
    main()
