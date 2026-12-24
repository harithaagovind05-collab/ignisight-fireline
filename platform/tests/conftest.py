"""Shared pytest fixtures for the Fireline tests.

The mock data set is built once per test session into a temp folder.
Tests never read the committed data/processed or results folders.
"""
import copy
import os
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def fast_test_config() -> dict:
    """Small version of config.yaml so one mock build takes about 2 seconds."""
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    cfg = copy.deepcopy(cfg)
    cfg["data_profile"] = "mock"
    cfg["grid"]["size"] = 16
    cfg["time"]["n_steps"] = 12
    cfg["runs"]["seeds"] = [7, 42]
    cfg["monte_carlo"]["runs"] = 1
    cfg["monte_carlo"]["snapshot_every"] = 6
    cfg["sensitivity"]["n_units"] = [1, 2]
    cfg["sensitivity"]["seeds"] = 2
    cfg["units"]["n_units"] = 2
    cfg["wind"]["shift_step"] = 6
    cfg["wind"]["shift_ramp_steps"] = 2
    cfg["mock"]["ignition"] = [2, 10]
    cfg["mock"]["fire_jump_cells"] = 4
    cfg["units"]["start_position"] = [14, 2]
    return cfg


@pytest.fixture(scope="session")
def mock_project(tmp_path_factory):
    """Build the mock handover data once into a temp project folder."""
    from mock.make_mock import build_all

    root = tmp_path_factory.mktemp("fireline_mock")
    cfg = fast_test_config()
    cfg.setdefault("paths", {})
    cfg["paths"]["mock_processed"] = "data/processed"
    cfg["paths"]["mock_results"] = "results"
    (root / "config.yaml").write_text(
        yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8"
    )
    build_all(root)
    return root


@pytest.fixture(scope="session")
def full_size_project(tmp_path_factory):
    """Build the mock at the full config.yaml size into a temp folder."""
    from mock.make_mock import build_all

    root = tmp_path_factory.mktemp("fireline_full")
    cfg_text = (ROOT / "config.yaml").read_text(encoding="utf-8")
    (root / "config.yaml").write_text(cfg_text, encoding="utf-8")
    import yaml as _y
    _cfg = _y.safe_load(cfg_text)
    _cfg["data_profile"] = "mock"
    _cfg.setdefault("paths", {})
    _cfg["paths"]["mock_processed"] = "data/processed"
    _cfg["paths"]["mock_results"] = "results"
    (root / "config.yaml").write_text(_y.safe_dump(_cfg, sort_keys=False), encoding="utf-8")
    build_all(root)
    return root


def pytest_collection_modifyitems(config, items):
    """Skip full_size tests unless run_all --mock or -m full_size asked for them."""
    requested = os.environ.get("FIRELINE_FULL_SIZE") == "1"
    markexpr = config.getoption("-m") or ""
    if requested or "full_size" in markexpr:
        return
    skip = pytest.mark.skip(reason="full_size test: run `python run_all.py --mock` or `pytest -m full_size`")
    for item in items:
        if "full_size" in item.keywords:
            item.add_marker(skip)
