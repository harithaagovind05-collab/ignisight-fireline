import numpy as np
from pathlib import Path


def test_risk_map_properties():
    root = Path(__file__).resolve().parents[1]
    rm = np.load(root / "data" / "processed" / "risk_map.npy")
    assert rm.shape == (64, 64)
    assert rm.dtype == np.float32
    assert np.all(np.isfinite(rm))
    assert rm.min() >= 0.0
    assert rm.max() <= 1.0

    burnable = np.load(root.parent / "data" / "processed" / "core" / "burnable.npy")
    burnable_engine = np.flipud(burnable).astype(bool)
    rock = ~burnable_engine
    assert np.all(rm[rock] == 0.0)