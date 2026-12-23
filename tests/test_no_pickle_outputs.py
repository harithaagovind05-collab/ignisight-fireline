"""Verify ML-exported arrays load with allow_pickle=False (no object arrays).

Does not check Isaac's run files (platform/results/{strategy}_{seed}.npz), which
currently store pickled object keys ('unit_actions', 'replan_events', 'metrics',
'data_sources'). For burn_prob_*.npz, verifies the numeric arrays the dashboard
uses ('burn_prob', 'snapshot_steps'); note for Isaac: the 'data_sources' key is
currently a pickled object dict.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "platform" / "data" / "processed"
RESULTS_DIR = ROOT / "platform" / "results"
BURN_PROB_NUMERIC_KEYS = ("burn_prob", "snapshot_steps")


def test_platform_processed_npy_no_pickle():
    files = sorted(PROC_DIR.glob("*.npy"))
    assert files, f"No .npy files found in {PROC_DIR}"
    for path in files:
        arr = np.load(path, allow_pickle=False)
        assert arr.dtype != object, f"{path.name} has object dtype"


def test_platform_burn_prob_npz_no_pickle():
    files = sorted(RESULTS_DIR.glob("burn_prob_*.npz"))
    if not files:
        pytest.skip("burn_prob_*.npz not present in platform/results/")
    for path in files:
        with np.load(path, allow_pickle=False) as z:
            for key in BURN_PROB_NUMERIC_KEYS:
                assert key in z.files, f"{path.name} missing key {key!r}"
                arr = z[key]
                assert arr.dtype != object, f"{path.name}:{key} has object dtype"
