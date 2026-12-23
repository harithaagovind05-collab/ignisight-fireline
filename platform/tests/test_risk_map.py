"""Properties of the risk map layers.

The property "risk is zero on non-burnable cells" holds for the real map
(the Monte Carlo risk map masks non-burnable cells). The mock map is a smooth
random field and does not mask them. The active-profile test therefore
reads the data_source.json flag and skips on mock data. The second test
checks the built real map path under data_real/.
"""
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def _config() -> dict:
    cfg_path = ROOT / "config.yaml"
    if not cfg_path.exists():
        pytest.skip("config.yaml missing")
    return yaml.safe_load(cfg_path.read_text(encoding="utf-8"))


def _flag_source(flag_path: Path) -> str | None:
    if not flag_path.exists():
        return None
    try:
        payload = json.loads(flag_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    return payload.get("source")


def _is_real_profile(cfg: dict) -> bool:
    return str(cfg.get("data_profile", "mock")).lower() == "real"


def _real_root(cfg: dict) -> Path:
    return ROOT / str((cfg.get("paths") or {}).get("real_root", "data_real"))


def _active_processed_dir(cfg: dict) -> Path:
    if _is_real_profile(cfg):
        return _real_root(cfg) / "processed"
    processed = (cfg.get("paths") or {}).get("processed", "data/processed")
    return ROOT / str(processed)


def _active_flag(cfg: dict) -> Path:
    if _is_real_profile(cfg):
        return _real_root(cfg) / "data_source.json"
    return ROOT / "results" / "data_source.json"


def _assert_risk_map_properties(risk_map: np.ndarray, vegetation: np.ndarray,
                               label: str) -> None:
    assert risk_map.shape == (64, 64), label
    assert risk_map.dtype == np.float32, label
    assert np.all(np.isfinite(risk_map)), label
    assert risk_map.min() >= 0.0, label
    assert risk_map.max() <= 1.0, label
    assert float(risk_map.std()) > 0.05, label

    non_burnable = np.asarray(vegetation) == 0.0
    assert np.all(risk_map[non_burnable] == 0.0), label


def test_risk_map_properties():
    cfg = _config()
    source = _flag_source(_active_flag(cfg))
    if source != "real":
        pytest.skip(
            "risk map property test needs the real map: data_source.json says "
            f"source={source!r}. The mock risk map is a smooth random field and "
            "does not set non-burnable cells to zero."
        )
    proc = _active_processed_dir(cfg)
    rm = np.load(proc / "risk_map.npy")
    vegetation = np.load(proc / "vegetation.npy")
    _assert_risk_map_properties(rm, vegetation, "active real risk map")


def test_real_risk_map_properties():
    cfg = _config()
    real_root = _real_root(cfg)
    source = _flag_source(real_root / "data_source.json")
    if source != "real":
        pytest.skip(
            "real risk map not built: data_real/data_source.json says "
            f"source={source!r} (run `python run_all.py --real` to build it)"
        )
    proc = real_root / "processed"
    rm = np.load(proc / "risk_map.npy")
    vegetation = np.load(proc / "vegetation.npy")
    _assert_risk_map_properties(rm, vegetation, "real risk map")


def _platform_risk_map_path() -> Path:
    path = ROOT / "data" / "processed" / "risk_map.npy"
    if not path.exists():
        pytest.skip("platform risk_map.npy not built (run python -m src.core.build_risk_map)")
    return path


def test_platform_risk_map_horizon_properties():
    rm = np.load(_platform_risk_map_path())
    assert rm.shape == (64, 64)
    assert rm.dtype == np.float32
    assert np.all(np.isfinite(rm))
    assert rm.min() >= 0.0
    assert rm.max() <= 1.0
    assert float(rm.std()) > 0.05

    burnable_path = ROOT.parent / "data" / "processed" / "core" / "burnable.npy"
    if burnable_path.exists():
        rock = ~np.flipud(np.load(burnable_path)).astype(bool)
        assert np.all(rm[rock] == 0.0)


def test_c2015_outputs():
    root = ROOT / "data" / "processed"
    rm_path = root / "risk_map_c2015.npy"
    arrival_path = root / "arrival_time_c2015.npy"
    if not rm_path.exists() or not arrival_path.exists():
        pytest.skip("C2015 risk/arrival maps not built (run python -m src.core.build_risk_map)")
    rm = np.load(rm_path)
    assert rm.shape == (64, 64)
    assert rm.dtype == np.float32
    assert np.all(np.isfinite(rm))
    assert rm.min() >= 0.0
    assert rm.max() <= 1.0

    arrival = np.load(arrival_path)
    assert arrival.shape == (64, 64)
    assert np.all(np.isfinite(arrival))
    assert float(arrival.min()) >= 0.0
    assert float(arrival.max()) <= 144.0

    burnable_path = ROOT.parent / "data" / "processed" / "core" / "burnable.npy"
    if burnable_path.exists():
        rock = ~np.flipud(np.load(burnable_path)).astype(bool)
        assert np.all(rm[rock] == 0.0)
