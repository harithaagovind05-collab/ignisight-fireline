"""Tests for src.ml.profile_data."""
import json
import re
from pathlib import Path

import numpy as np
import rasterio
import pytest
from openpyxl import Workbook
from rasterio.transform import from_origin

from src.ml.profile_data import profile_path, discover_files


MESSY_CSV = """date,temperature,wind_speed,elevation,humidity,burned_area,mixed_col,const_col
2024-01-01,25,5,300,40,0,1,7
2024-01-02,30,-5,450,,5,abc,7
2024-01-03,95,60,6000,120,-2,2.5,7
2024-01-03,95,60,6000,120,-2,2.5,7
2024-01-05,20,3,200,30,1,xyz,7
"""


def test_profile_messy_csv(tmp_path):
    csv_path = tmp_path / 'messy.csv'
    csv_path.write_text(MESSY_CSV)
    out_md = tmp_path / 'data_profile.md'

    result = profile_path(str(csv_path), str(out_md))
    assert Path(result) == out_md
    assert out_md.exists()

    text = out_md.read_text()

    # File heading and overview
    assert '## File: `messy.csv`' in text
    assert 'Shape: 5 rows x 8 columns' in text
    assert 'Duplicate rows: 1' in text

    # Columns, dtypes and missing values
    assert '| humidity | float64 | 1 | 20.0% |' in text
    assert 'Total missing values: 1' in text

    # Numeric summary
    assert '| temperature | 20 | 95 | 53 |' in text
    assert '| wind_speed | -5 | 60 | 24.6 |' in text
    assert '| burned_area | -2 | 5 | 0.4 |' in text

    # Unit hints
    assert 'Likely Fahrenheit' in text
    assert 'Likely km/h' in text
    assert 'Likely feet' in text

    # Mixed types
    assert '### Mixed-type columns' in text
    assert '| mixed_col | 3 | 2 |' in text

    # Date column range and spacing (duplicate date causes an irregular gap)
    assert '### Date columns' in text
    assert '| date | 5 | 2024-01-01 00:00:00 | 2024-01-05 00:00:00 | 1 day(s) |' in text
    assert '| date |' in text and '| YES | 1 |' in text

    # Issues found
    issues = text.split('### Issues found')[1]
    assert '1 duplicate row(s)' in issues
    assert "Constant column 'const_col'" in issues
    assert "Negative value(s) in 'wind_speed'" in issues
    assert "Negative value(s) in 'burned_area'" in issues
    assert "Humidity out of range in 'humidity'" in issues
    assert "Temperature in 'temperature'" in issues
    assert "Mixed types in column 'mixed_col'" in issues
    assert "Date column 'date' has irregular time steps" in issues
    assert "Date column 'date' has 1 duplicate timestamp(s)" in issues

    # The data file is not modified
    assert csv_path.read_text() == MESSY_CSV


def test_profile_folder_finds_supported_files(tmp_path):
    (tmp_path / 'a.csv').write_text(MESSY_CSV)
    (tmp_path / 'sub').mkdir()
    (tmp_path / 'sub' / 'b.json').write_text('[{"x": 1, "y": 2.5}, {"x": 2, "y": 3.5}]')
    (tmp_path / 'notes.txt').write_text('ignore me')

    files = discover_files(str(tmp_path))
    names = sorted(f.name for f in files)
    assert names == ['a.csv', 'b.json']

    out_md = tmp_path / 'profile.md'
    profile_path(str(tmp_path), str(out_md))
    text = out_md.read_text()
    assert 'Files profiled: 2' in text
    assert '## File: `a.csv`' in text
    assert '## File: `sub' in text and 'b.json`' in text
    assert 'notes.txt' not in text
    assert '| y | 2.5 | 3.5 | 3 |' in text


def test_profile_excel_with_missing_and_fahrenheit(tmp_path):
    xlsx = tmp_path / 'weather.xlsx'
    wb = Workbook()
    ws = wb.active
    ws.append(['temperature', 'humidity', 'notes'])
    ws.append([70, 40, 'ok'])
    ws.append([95, None, 'ok'])
    ws.append([80, 55, 'ok'])
    wb.save(xlsx)

    out_md = tmp_path / 'profile.md'
    profile_path(str(xlsx), str(out_md))
    text = out_md.read_text()

    assert '## File: `weather.xlsx`' in text
    assert 'Shape: 3 rows x 3 columns' in text
    # Missing value in humidity
    assert '| humidity | float64 | 1 | 33.3% |' in text
    # Fahrenheit-like temperatures (> 60)
    assert 'Likely Fahrenheit' in text
    issues = text.split('### Issues found')[1]
    assert "Temperature in 'temperature'" in issues
    assert 'could not read' not in text


def _write_geotiff(path: Path, with_crs: bool = True, with_nodata: bool = True):
    arr = np.arange(1, 65, dtype='float32').reshape(8, 8)
    nodata = -9999.0
    if with_nodata:
        arr[0, 0] = nodata
        arr[1, 1] = nodata
        arr[2, 2] = nodata
    profile = {
        'driver': 'GTiff',
        'height': 8,
        'width': 8,
        'count': 1,
        'dtype': 'float32',
        'transform': from_origin(0, 8, 1, 1),
    }
    if with_crs:
        profile['crs'] = 'EPSG:4326'
    if with_nodata:
        profile['nodata'] = nodata
    with rasterio.open(path, 'w', **profile) as dst:
        dst.write(arr, 1)


def test_profile_geotiff_with_crs_and_nodata(tmp_path):
    tif = tmp_path / 'dem.tif'
    _write_geotiff(tif, with_crs=True, with_nodata=True)

    out_md = tmp_path / 'profile.md'
    profile_path(str(tif), str(out_md))
    text = out_md.read_text()

    assert '## File: `dem.tif`' in text
    assert '### Raster info' in text
    assert 'Size: 8 rows x 8 columns, 1 band(s)' in text
    assert 'CRS: EPSG:4326' in text
    assert 'Resolution: 1 x 1' in text
    assert 'Extent: left=0, bottom=0, right=8, top=8' in text
    assert 'NoData value: -9999' in text
    # Band stats exclude the 3 NoData cells (values 1, 10, 19 are masked)
    assert re.search(r'\| 1 \| 2 \| 64 \| [\d.]+ \| 3 \|', text)

    issues = text.split('### Issues found')[1]
    assert 'Band 1 has 3 NoData/masked cell(s)' in issues
    assert 'Raster has no CRS' not in issues
    assert 'could not read' not in text


def test_profile_geotiff_missing_crs_is_flagged(tmp_path):
    tif = tmp_path / 'no_crs.tif'
    _write_geotiff(tif, with_crs=False, with_nodata=False)

    out_md = tmp_path / 'profile.md'
    profile_path(str(tif), str(out_md))
    text = out_md.read_text()

    assert 'CRS: MISSING' in text
    issues = text.split('### Issues found')[1]
    assert 'Raster has no CRS' in issues
    assert 'could not read' not in text


def test_large_csv_is_sampled_and_reported(tmp_path):
    csv_path = tmp_path / 'big.csv'
    rows = ['id,value'] + [f"{i},{i * 2}" for i in range(30)]
    csv_path.write_text('\n'.join(rows) + '\n')

    out_md = tmp_path / 'profile.md'
    # Lower the thresholds so the small test file triggers sampling
    profile_path(str(csv_path), str(out_md), sample_threshold=10, sample_size=15, sample_seed=42)
    text = out_md.read_text()

    assert 'Large table: 30 rows is over the 10-row limit' in text
    assert re.search(r'random sample of \d+ rows \(seed 42\)', text)
    # The sampled shape is smaller than the full table
    shape_match = re.search(r'Shape: (\d+) rows x 2 columns', text)
    assert shape_match is not None
    assert 0 < int(shape_match.group(1)) <= 15


def test_profile_nested_json_object(tmp_path):
    # JSON object with nested dicts/lists is not a table but must be profiled
    payload = {
        'model_name': 'random_forest',
        'thresholds': [0.2, 0.5, 0.8],
        'metrics': {'roc_auc': 0.88, 'precision': 0.5},
        'confusion_matrix': [[816, 64], [47, 64]],
    }
    path = tmp_path / 'results.json'
    path.write_text(json.dumps(payload))
    out_md = tmp_path / 'profile.md'
    profile_path(str(path), str(out_md))
    text = out_md.read_text(encoding='utf-8')
    assert '## File: `results.json`' in text
    assert 'could not read' not in text
    assert 'Shape: 1 rows x 5 columns' in text
    assert 'metrics.roc_auc' in text
    assert '| metrics.roc_auc | 0.88 | 0.88 | 0.88 |' in text


def test_profile_json_object_with_nested_lists(tmp_path):
    # Dict with a list of scalars and a nested dict (like fireline results.json)
    payload = {
        'seeds': [0, 1, 2],
        'strategies': {'NoOp': {'burned_area_cells': [724, 680]}},
    }
    path = tmp_path / 'fireline_results.json'
    path.write_text(json.dumps(payload))
    out_md = tmp_path / 'profile.md'
    profile_path(str(path), str(out_md))
    text = out_md.read_text(encoding='utf-8')
    assert '## File: `fireline_results.json`' in text
    assert 'could not read' not in text
    assert 'Shape: 1 rows x 2 columns' in text


def test_profile_wide_json_schema_is_summarised(tmp_path):
    # A large nested JSON object is profiled as top-level keys, not columns
    payload = {f'field_{i}': {'type': 'string', 'desc': 'x' * 20}
               for i in range(300)}
    path = tmp_path / 'schema.json'
    path.write_text(json.dumps(payload))
    out_md = tmp_path / 'profile.md'
    profile_path(str(path), str(out_md))
    text = out_md.read_text(encoding='utf-8')
    assert '## File: `schema.json`' in text
    assert 'could not read' not in text
    assert 'Shape: 300 rows x 3 columns' in text
    assert len(text) < 20000


def test_profile_csv_with_latin1_encoding(tmp_path):
    csv_path = tmp_path / 'latin1.csv'
    csv_path.write_bytes('name,detail\nA,caf\xe9\nB,th\xe9\n'.encode('latin-1'))
    out_md = tmp_path / 'profile.md'
    profile_path(str(csv_path), str(out_md))
    text = out_md.read_text(encoding='utf-8')
    assert '## File: `latin1.csv`' in text
    assert 'could not read' not in text
    assert 'Shape: 2 rows x 2 columns' in text


def test_profile_csv_with_uneven_fields(tmp_path):
    csv_path = tmp_path / 'uneven.csv'
    csv_path.write_text('a,b\n1,2\n3,4,5\n6,7\n')
    out_md = tmp_path / 'profile.md'
    profile_path(str(csv_path), str(out_md))
    text = out_md.read_text(encoding='utf-8')
    assert '## File: `uneven.csv`' in text
    assert 'could not read' not in text
    assert 'Shape: 2 rows x 2 columns' in text


def test_bad_file_does_not_stop_the_folder(tmp_path):
    (tmp_path / 'good.csv').write_text(MESSY_CSV)
    (tmp_path / 'broken.xlsx').write_text('this is not an excel file')

    out_md = tmp_path / 'profile.md'
    profile_path(str(tmp_path), str(out_md))
    text = out_md.read_text()

    # The bad file is recorded and skipped
    assert '## File: `broken.xlsx`' in text
    assert 'could not read:' in text
    # The good file is still profiled with its issues
    assert '## File: `good.csv`' in text
    assert 'Duplicate rows: 1' in text
    assert 'Files profiled: 2' in text
