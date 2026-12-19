"""Tests for src.ml.profile_data."""
from pathlib import Path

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
