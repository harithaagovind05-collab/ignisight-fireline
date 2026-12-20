"""Tests for the data.source flag and source-folder routing."""
from pathlib import Path

import pandas as pd
import pytest
import yaml

from src.ml import clean_data as cd
from src.ml.predict import get_training_fire_rate
from src.ml.run_pipeline import write_model_report


CLEAN_CSV = """x,y,elevation,temperature,humidity,wind_speed,wind_direction,vegetation,month,day,fire
1,2,300,25,40,5,90,0.5,jan,mon,0
3,4,350,30,35,7,100,0.6,feb,tue,1
5,6,400,20,50,3,80,0.4,mar,wed,0
7,8,450,28,45,6,95,0.7,apr,thu,1
"""


def _config(tmp_path, source):
    dirs = {
        'synthetic': str(tmp_path / 'synthetic'),
        'public': str(tmp_path / 'public'),
        'core': str(tmp_path / 'core'),
    }
    cfg = {
        'data': {
            'source': source,
            'processed_dirs': dirs,
            'n_samples': 20,
            'test_size': 0.2,
            'random_seed': 42,
        },
        'prediction': {'model_path': str(tmp_path / 'models') + '/'},
    }
    path = tmp_path / 'config.yaml'
    path.write_text(yaml.safe_dump(cfg))
    return str(path), dirs


def test_get_active_source_and_folder(tmp_path):
    cfg_path, dirs = _config(tmp_path, 'public')
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    assert cd.get_active_source(cfg) == 'public'
    assert cd.get_source_dir(cfg) == Path(dirs['public'])
    assert cd.get_active_source(config_path=cfg_path) == 'public'

    cfg['data']['source'] = 'core'
    assert cd.get_source_dir(cfg) == Path(dirs['core'])

    cfg['data']['source'] = 'bogus'
    with pytest.raises(ValueError, match='Unknown data.source'):
        cd.get_active_source(cfg)


def test_load_and_clean_reads_matching_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(cd, 'log_issue', lambda message: None)
    cfg_path, dirs = _config(tmp_path, 'public')
    public_dir = Path(dirs['public'])
    public_dir.mkdir(parents=True)
    (public_dir / 'cleaned_data.csv').write_text(CLEAN_CSV)

    df = cd.load_and_clean(cfg_path)
    assert len(df) == 4
    assert list(df['fire']) == [0, 1, 0, 1]
    assert float(df['temperature'].iloc[0]) == 25.0


def test_load_and_clean_public_missing_table_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(cd, 'log_issue', lambda message: None)
    cfg_path, dirs = _config(tmp_path, 'public')
    with pytest.raises(FileNotFoundError) as excinfo:
        cd.load_and_clean(cfg_path)
    msg = str(excinfo.value)
    assert 'public' in msg
    assert 'cleaned_data.csv' in msg
    assert dirs['public'] in msg


def test_load_and_clean_synthetic_still_generates(tmp_path, monkeypatch):
    monkeypatch.setattr(cd, 'log_issue', lambda message: None)
    cfg_path, _ = _config(tmp_path, 'synthetic')
    df = cd.load_and_clean(cfg_path)
    assert len(df) > 0
    assert set(df['fire'].unique()) <= {0, 1}


def test_get_training_fire_rate_uses_active_source_folder(tmp_path):
    cfg_path, dirs = _config(tmp_path, 'core')
    core_dir = Path(dirs['core'])
    core_dir.mkdir(parents=True)
    (core_dir / 'features.csv').write_text('a,fire\n1,0\n2,1\n3,1\n4,0\n')
    assert get_training_fire_rate(cfg_path) == pytest.approx(0.5)


def test_write_model_report_includes_active_source(tmp_path):
    cfg_path, _ = _config(tmp_path, 'public')
    out = tmp_path / 'model_report.md'
    write_model_report(cfg_path, base_rate_check=None, output_path=str(out))
    text = out.read_text()
    assert '## Data source' in text
    assert 'Active data.source: `public`' in text
    assert 'data' in text
