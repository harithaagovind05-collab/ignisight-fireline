"""Tests for loading the official platform risk map into the engine."""

from __future__ import annotations

import copy
import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim.config import apply_scenario, load_config  # noqa: E402
from sim.engine import simulate  # noqa: E402
from sim.realdata import risk_map_path, risk_map_sha256  # noqa: E402
from sim.state import make_state  # noqa: E402
from sim.strategy import NoOpStrategy  # noqa: E402
from export_contract import export_run  # noqa: E402


def _load_cfg():
    from sim import coredata

    if not coredata.resolve_core_reference_file("resources.csv").exists():
        pytest.skip(coredata.MISSING_CORE_DATA_MSG)
    return load_config(ROOT / "config.yaml")


def test_rock_cells_are_zero_in_engine_risk_map():
    cfg = apply_scenario(_load_cfg(), "windy_shift")
    state = make_state(cfg, seed=7)
    land_cover = np.flipud(
        np.load(ROOT.parent / "data" / "processed" / "core" / "land_cover_code.npy")
    )
    rock = land_cover == 2
    assert bool(np.all(np.asarray(state["risk_map"])[rock] == 0))


def test_engine_risk_map_equals_platform_file():
    cfg = apply_scenario(_load_cfg(), "windy_shift")
    state = make_state(cfg, seed=7)
    official = np.load(
        ROOT.parent / "platform" / "data" / "processed" / "risk_map.npy"
    )
    assert np.array_equal(
        np.asarray(state["risk_map"]), official.astype(np.float32)
    )


def test_data_sources_contains_risk_map_path_and_hash(tmp_path):
    cfg = apply_scenario(_load_cfg(), "windy_shift")
    state = make_state(cfg, seed=0)
    result = simulate(state, NoOpStrategy(), seed=0, cfg=cfg)
    path = export_run(result, cfg, "none", 0, tmp_path)
    with np.load(path, allow_pickle=True) as z:
        data_sources = z["data_sources"].item()
    assert "risk_map_path" in data_sources
    assert "risk_map_sha256" in data_sources
    risk_path = Path(data_sources["risk_map_path"])
    assert risk_path.is_file()
    assert data_sources["risk_map_sha256"] == hashlib.sha256(
        risk_path.read_bytes()
    ).hexdigest()


def test_legacy_risk_map_option_still_works():
    cfg = copy.deepcopy(_load_cfg())
    cfg.setdefault("risk_map", {})["source"] = "models_legacy"
    cfg = apply_scenario(cfg, "windy_shift")
    state = make_state(cfg, seed=7)
    old = np.load(ROOT.parent / "models" / "risk_map.npy")
    assert np.array_equal(
        np.asarray(state["risk_map"]), np.clip(old, 0.0, 1.0).astype(np.float32)
    )


def test_risk_map_path_falls_back_to_platform_risk_file():
    cfg = _load_cfg()
    cfg = apply_scenario(cfg, "windy_shift")
    cfg.setdefault("risk_map", {})["path"] = None
    from sim.realdata import repo_root, _risk_map_source_path

    root = repo_root(cfg)
    rd = cfg.get("repo_data") or {}
    models_dir = root / rd.get("models_dir", "models")
    resolved = _risk_map_source_path(cfg, root, rd, models_dir)
    assert resolved == root / "platform" / "data" / "processed" / "risk_map.npy"


def test_missing_platform_risk_map_raises():
    cfg = _load_cfg()
    cfg = apply_scenario(cfg, "windy_shift")
    cfg.setdefault("risk_map", {})["path"] = "platform/data/processed/does_not_exist.npy"
    from sim.realdata import repo_root, _risk_map_source_path

    root = repo_root(cfg)
    rd = cfg.get("repo_data") or {}
    models_dir = root / rd.get("models_dir", "models")
    with pytest.raises(FileNotFoundError):
        _risk_map_source_path(cfg, root, rd, models_dir)
