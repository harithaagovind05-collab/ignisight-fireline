"""Tests for src.data.fetch_public using local fixtures and mocked HTTP only."""
import json
from pathlib import Path

import pytest
import yaml

from src.data import fetch_public as fp


class FakeResponse:
    def __init__(self, json_data=None, text=''):
        self._json = json_data
        self.text = text

    def raise_for_status(self):
        return None

    def json(self):
        if self._json is None:
            raise ValueError("no JSON in fake response")
        return self._json


def _public_cfg(tmp_path, **overrides):
    cfg = {
        'centre_lat': 11.41,
        'centre_lon': 76.70,
        'box_km': 6.4,
        'start_date': '2024-03-01',
        'end_date': '2024-03-02',
        'output_dir': str(tmp_path / 'supp'),
        'docs_path': str(tmp_path / 'data_sources.md'),
        'timeout': 2,
        'retries': 3,
        'elevation_source': 'copernicus_cog',
        'elevation_sample_size': 4,
        'elevation_request_delay_seconds': 0.0,
        'elevation_cog_base_url': 'https://copernicus-dem-30m.s3.amazonaws.com',
        'firms_source': 'VIIRS_SNPP_NRT',
        'firms_day_range': 5,
        'firms_key_env': 'FIRMS_API_KEY',
    }
    cfg.update(overrides)
    return {'public_data': cfg}


def _weather_payload(units=None, timezone='GMT', utc_offset_seconds=0):
    times = ['2024-03-01T00:00', '2024-03-01T01:00', '2024-03-01T02:00']
    hourly_units = {
        'time': 'iso8601',
        'temperature_2m': '°C',
        'relative_humidity_2m': '%',
        'precipitation': 'mm',
        'wind_speed_10m': 'm/s',
        'wind_direction_10m': '°',
    }
    if units:
        hourly_units.update(units)
    return {
        'timezone': timezone,
        'utc_offset_seconds': utc_offset_seconds,
        'hourly_units': hourly_units,
        'hourly': {
            'time': times,
            'temperature_2m': [25.0, 26.0, 27.0],
            'relative_humidity_2m': [50.0, 45.0, 40.0],
            'precipitation': [0.0, 1.0, 0.0],
            'wind_speed_10m': [5.0, 6.0, 7.0],
            'wind_direction_10m': [90.0, 100.0, 110.0],
        },
    }


def test_worldcover_tile_name():
    assert fp.worldcover_tile_name(11.41, 76.70) == 'N09E075'
    assert fp.worldcover_tile_name(-1.2, -1.5) == 'S03W003'
    assert fp.worldcover_tile_name(0.0, 0.0) == 'N00E000'


def test_copernicus_dem_tile_name_and_url():
    assert fp.copernicus_tile_name(11.44, 76.66) == 'Copernicus_DSM_COG_10_N11_00_E076_00_DEM'
    assert fp.copernicus_tile_name(-0.5, -70.2) == 'Copernicus_DSM_COG_10_S01_00_W071_00_DEM'
    url, tile = fp.copernicus_dem_url(11.44, 76.66)
    assert tile == 'Copernicus_DSM_COG_10_N11_00_E076_00_DEM'
    assert url == (
        'https://copernicus-dem-30m.s3.amazonaws.com/'
        'Copernicus_DSM_COG_10_N11_00_E076_00_DEM/'
        'Copernicus_DSM_COG_10_N11_00_E076_00_DEM.tif'
    )


def test_append_source_record_creates_table_and_rows(tmp_path):
    docs = tmp_path / 'data_sources.md'
    docs.write_text('# Existing doc\n')
    fp.append_source_record(docs, 'Dataset A', 'https://example.org/a', 'CC BY 4.0',
                            'Testing', downloaded='2026-01-01')
    fp.append_source_record(docs, 'Dataset B', 'https://example.org/b', 'CC0',
                            'More testing', downloaded='2026-01-02')

    text = docs.read_text()
    assert text.count('## Public supplementary downloads') == 1
    assert '| Dataset | URL | Date downloaded | Licence | Used for |' in text
    assert '| Dataset A | https://example.org/a | 2026-01-01 | CC BY 4.0 | Testing |' in text
    assert '| Dataset B | https://example.org/b | 2026-01-02 | CC0 | More testing |' in text
    assert text.startswith('# Existing doc')


def test_http_get_retries_then_succeeds(monkeypatch):
    calls = {'n': 0}

    def fake_get(url, params=None, timeout=None, headers=None):
        calls['n'] += 1
        if calls['n'] < 3:
            raise ConnectionError('temporary failure')
        return FakeResponse({'ok': True})

    monkeypatch.setattr(fp.requests, 'get', fake_get)
    monkeypatch.setattr(fp.time, 'sleep', lambda s: None)

    resp = fp._http_get('https://example.org/api', timeout=1, retries=3)
    assert resp.json() == {'ok': True}
    assert calls['n'] == 3


def test_http_get_raises_clear_error_after_retries(monkeypatch):
    def fake_get(url, params=None, timeout=None, headers=None):
        raise TimeoutError('timed out')

    monkeypatch.setattr(fp.requests, 'get', fake_get)
    monkeypatch.setattr(fp.time, 'sleep', lambda s: None)

    with pytest.raises(fp.FetchError) as excinfo:
        fp._http_get('https://example.org/api', timeout=1, retries=2)
    assert 'Download failed after 2 attempt(s)' in str(excinfo.value)
    assert 'https://example.org/api' in str(excinfo.value)


def test_fetch_weather_saves_file_logs_row_and_caches(tmp_path, monkeypatch):
    cfg = _public_cfg(tmp_path)
    out_dir = Path(cfg['public_data']['output_dir'])
    docs = Path(cfg['public_data']['docs_path'])
    calls = []

    def fake_get(url, params=None, timeout=None, headers=None):
        calls.append({'url': url, 'params': params, 'timeout': timeout})
        return FakeResponse(_weather_payload())

    monkeypatch.setattr(fp.requests, 'get', fake_get)

    path = fp.fetch_weather(cfg, out_dir, docs)
    assert path.exists()
    assert path.name == 'weather_openmeteo_2024-03-01_2024-03-02.json'
    assert len(calls) == 1
    params = calls[0]['params']
    assert params['start_date'] == '2024-03-01'
    assert params['end_date'] == '2024-03-02'
    assert params['wind_speed_unit'] == 'ms'
    assert params['timezone'] == 'UTC'
    assert 'wind_direction_10m' in params['hourly']

    saved = json.loads(path.read_text())
    assert 'hourly' in saved
    assert saved['_meta']['source'] == 'Open-Meteo Historical Weather API'
    assert docs.exists()
    docs_text = docs.read_text()
    assert 'Hourly weather (Open-Meteo Historical Weather API)' in docs_text
    assert 'CC BY 4.0' in docs_text

    # Second call is served from cache: no new HTTP call, no duplicate docs row
    path2 = fp.fetch_weather(cfg, out_dir, docs)
    assert path2 == path
    assert len(calls) == 1
    assert docs.read_text().count('Hourly weather (Open-Meteo Historical Weather API)') == 1

    # Changing the date range must trigger a fresh download (new cache file name)
    cfg['public_data']['end_date'] = '2024-03-03'
    path3 = fp.fetch_weather(cfg, out_dir, docs)
    assert path3 != path
    assert path3.name == 'weather_openmeteo_2024-03-01_2024-03-03.json'
    assert path3.exists()
    assert len(calls) == 2
    assert calls[1]['params']['end_date'] == '2024-03-03'


def test_fetch_weather_rejects_wrong_wind_speed_or_direction_units(tmp_path, monkeypatch):
    out_dir = tmp_path / 'supp'
    docs = tmp_path / 'data_sources.md'

    cases = [
        ({'wind_speed_10m': 'km/h'}, {}, 'm/s'),
        ({'wind_direction_10m': 'rad'}, {}, 'degrees'),
        ({}, {'timezone': 'Asia/Kolkata', 'utc_offset_seconds': 19800}, 'UTC'),
    ]
    for units, kwargs, expected in cases:
        cfg = _public_cfg(tmp_path)
        payload = _weather_payload(units=units, **kwargs)
        monkeypatch.setattr(fp.requests, 'get',
                            lambda *a, **k: FakeResponse(payload))
        with pytest.raises(fp.FetchError, match=expected):
            fp.fetch_weather(cfg, out_dir, docs)
        # A bad response must not be cached
        assert list(out_dir.glob('weather_openmeteo_*.json')) == []


def test_fetch_weather_stores_valid_units_and_utc(tmp_path, monkeypatch):
    cfg = _public_cfg(tmp_path)
    out_dir = Path(cfg['public_data']['output_dir'])
    docs = Path(cfg['public_data']['docs_path'])
    monkeypatch.setattr(fp.requests, 'get',
                        lambda *a, **k: FakeResponse(_weather_payload()))
    path = fp.fetch_weather(cfg, out_dir, docs)
    saved = json.loads(path.read_text())
    assert saved['hourly_units']['wind_speed_10m'] == 'm/s'
    assert saved['hourly_units']['wind_direction_10m'] == '°'
    assert saved['utc_offset_seconds'] == 0
    assert saved['timezone'] in ('UTC', 'GMT')


def test_weather_cache_filename_includes_date_range():
    first = fp.weather_cache_filename('2026-02-01', '2026-02-07')
    second = fp.weather_cache_filename('2026-02-01', '2026-04-15')
    assert first == 'weather_openmeteo_2026-02-01_2026-02-07.json'
    assert second == 'weather_openmeteo_2026-02-01_2026-04-15.json'
    assert first != second


def test_fetch_elevation_mocked_chunks(tmp_path, monkeypatch):
    cfg = _public_cfg(tmp_path, elevation_source='openmeteo',
                      elevation_sample_size=12,  # 144 points -> 2 chunks
                      elevation_request_delay_seconds=0.25)
    out_dir = Path(cfg['public_data']['output_dir'])
    docs = Path(cfg['public_data']['docs_path'])
    calls = []
    sleeps = []

    def fake_get(url, params=None, timeout=None, headers=None):
        n = len(params['latitude'].split(','))
        calls.append(n)
        return FakeResponse({'elevation': [1000.0 + i for i in range(n)]})

    monkeypatch.setattr(fp.requests, 'get', fake_get)
    monkeypatch.setattr(fp.time, 'sleep', lambda s: sleeps.append(s))

    path = fp.fetch_elevation(cfg, out_dir, docs)
    assert calls == [100, 44]  # never more than 100 points per request
    assert sleeps == [0.25]  # short pause between requests, none after the last
    assert path.name == 'elevation_openmeteo_12x12.json'
    data = json.loads(path.read_text())
    assert len(data['lats']) == 144
    assert len(data['lons']) == 144
    assert len(data['elevation']) == 144
    assert data['centre_lat'] == 11.41
    assert 'Elevation (Open-Meteo, 12x12 samples' in docs.read_text()


def test_fetch_elevation_default_sample_size_is_32(tmp_path, monkeypatch):
    cfg = _public_cfg(tmp_path, elevation_source='openmeteo')
    cfg['public_data'].pop('elevation_sample_size')
    out_dir = Path(cfg['public_data']['output_dir'])
    docs = Path(cfg['public_data']['docs_path'])
    calls = []

    def fake_get(url, params=None, timeout=None, headers=None):
        n = len(params['latitude'].split(','))
        calls.append(n)
        return FakeResponse({'elevation': [1000.0] * n})

    monkeypatch.setattr(fp.requests, 'get', fake_get)
    path = fp.fetch_elevation(cfg, out_dir, docs)
    assert path.name == 'elevation_openmeteo_32x32.json'
    assert len(calls) == 11  # 1024 points -> 10 full chunks of 100 + 24
    assert calls == [100] * 10 + [24]


def test_fetch_elevation_bad_payload_raises(tmp_path, monkeypatch):
    cfg = _public_cfg(tmp_path, elevation_source='openmeteo')
    out_dir = Path(cfg['public_data']['output_dir'])
    docs = Path(cfg['public_data']['docs_path'])

    def fake_get(url, params=None, timeout=None, headers=None):
        return FakeResponse({'elevation': [1.0]})  # wrong count

    monkeypatch.setattr(fp.requests, 'get', fake_get)

    with pytest.raises(fp.FetchError) as excinfo:
        fp.fetch_elevation(cfg, out_dir, docs)
    assert 'unexpected payload' in str(excinfo.value)


def test_fetch_elevation_falls_back_to_openmeteo_when_cog_fails(tmp_path, monkeypatch, capsys):
    cfg = _public_cfg(tmp_path, elevation_source='copernicus_cog',
                      elevation_sample_size=4)
    out_dir = Path(cfg['public_data']['output_dir'])
    docs = Path(cfg['public_data']['docs_path'])

    def fail_cog(config, out_dir, docs_path):
        raise fp.FetchError('AWS unreachable')

    def fake_get(url, params=None, timeout=None, headers=None):
        n = len(params['latitude'].split(','))
        return FakeResponse({'elevation': [1200.0] * n})

    monkeypatch.setattr(fp, 'fetch_elevation_copernicus', fail_cog)
    monkeypatch.setattr(fp.requests, 'get', fake_get)

    path = fp.fetch_elevation(cfg, out_dir, docs)
    assert path.name == 'elevation_openmeteo_4x4.json'
    out = capsys.readouterr().out
    assert '[fallback]' in out
    assert 'Open-Meteo elevation sampling on a 4x4 grid' in out
    assert 'Elevation (Open-Meteo, 4x4 samples' in docs.read_text()
    assert 'Copernicus DEM GLO-30' not in docs.read_text()


def test_fetch_elevation_unknown_source_raises(tmp_path):
    cfg = _public_cfg(tmp_path, elevation_source='srtm')
    out_dir = Path(cfg['public_data']['output_dir'])
    docs = Path(cfg['public_data']['docs_path'])
    with pytest.raises(fp.FetchError, match='copernicus_cog'):
        fp.fetch_elevation(cfg, out_dir, docs)


def test_cached_files_skip_download_and_old_cache_untouched(tmp_path, monkeypatch):
    cfg = _public_cfg(tmp_path)
    out_dir = Path(cfg['public_data']['output_dir'])
    out_dir.mkdir(parents=True)
    old_cache = out_dir / 'elevation_openmeteo.json'
    old_cache.write_text('{"old": true}')
    (out_dir / 'elevation_copernicus.tif').write_bytes(b'fake cog window')
    (out_dir / 'elevation_openmeteo_4x4.json').write_text('{}')
    (out_dir / 'landcover_worldcover.tif').write_bytes(b'fake tif')
    (out_dir / 'weather_openmeteo_2024-03-01_2024-03-02.json').write_text('{}')
    docs = Path(cfg['public_data']['docs_path'])

    def fail_get(*args, **kwargs):
        raise AssertionError("network must not be called for cached files")

    monkeypatch.setattr(fp.requests, 'get', fail_get)

    assert fp.fetch_elevation(cfg, out_dir, docs) == out_dir / 'elevation_copernicus.tif'
    cfg['public_data']['elevation_source'] = 'openmeteo'
    assert fp.fetch_elevation(cfg, out_dir, docs) == out_dir / 'elevation_openmeteo_4x4.json'
    assert old_cache.read_text() == '{"old": true}'
    assert fp.fetch_landcover(cfg, out_dir, docs) == out_dir / 'landcover_worldcover.tif'
    assert fp.fetch_weather(cfg, out_dir, docs) == out_dir / 'weather_openmeteo_2024-03-01_2024-03-02.json'
    # Cached files must not append new docs rows
    assert not docs.exists()


def test_firms_skipped_without_api_key(tmp_path, capsys):
    cfg = _public_cfg(tmp_path)
    out_dir = Path(cfg['public_data']['output_dir'])
    docs = Path(cfg['public_data']['docs_path'])

    result = fp.fetch_firms(cfg, out_dir, docs, env={})
    assert result is None
    out = capsys.readouterr().out
    assert 'Skipping NASA FIRMS hotspots' in out
    assert 'FIRMS_API_KEY' in out
    assert not docs.exists()


def test_firms_uses_key_from_env_and_never_writes_it(tmp_path, monkeypatch):
    cfg = _public_cfg(tmp_path)
    out_dir = Path(cfg['public_data']['output_dir'])
    docs = Path(cfg['public_data']['docs_path'])
    secret = 'SUPER_SECRET_FIRMS_KEY_123'
    captured = {}

    def fake_http_get(url, params=None, timeout=None, retries=None, headers=None, display_url=None):
        captured['url'] = url
        captured['display_url'] = display_url
        return FakeResponse(text='latitude,longitude,brightness\n11.4,76.7,300\n')

    monkeypatch.setattr(fp, '_http_get', fake_http_get)

    path = fp.fetch_firms(cfg, out_dir, docs, env={'FIRMS_API_KEY': secret})
    assert path.exists()
    assert secret in captured['url']          # key sent only in the request URL
    assert secret not in captured['display_url']
    assert '{FIRMS_API_KEY}' in captured['display_url']

    docs_text = docs.read_text()
    assert secret not in docs_text
    assert '{FIRMS_API_KEY}' in docs_text
    assert 'NASA FIRMS' in docs_text
    # Saved hotspots file has no key either
    assert secret not in path.read_text()


def test_fetch_all_prints_total_size(tmp_path, monkeypatch, capsys):
    cfg = _public_cfg(tmp_path)
    out_dir = Path(cfg['public_data']['output_dir'])
    out_dir.mkdir(parents=True)
    (out_dir / 'elevation_openmeteo.json').write_text('{"a": 1}')
    (out_dir / 'elevation_copernicus.tif').write_bytes(b'12345')
    (out_dir / 'landcover_worldcover.tif').write_bytes(b'12345')
    (out_dir / 'weather_openmeteo_2024-03-01_2024-03-02.json').write_text('{"b": 2}')
    cfg_path = tmp_path / 'config.yaml'
    cfg_path.write_text(yaml.safe_dump(cfg))
    monkeypatch.delenv('FIRMS_API_KEY', raising=False)

    results = fp.fetch_all(str(cfg_path))
    out = capsys.readouterr().out
    assert 'Total downloaded this run: 0 bytes' in out
    assert 'Total supplementary folder:' in out
    assert 'Skipping NASA FIRMS hotspots' in out
    assert results['firms'] is None
    assert results['elevation'] == out_dir / 'elevation_copernicus.tif'
