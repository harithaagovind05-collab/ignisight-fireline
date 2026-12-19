"""Full-size mock test (config.yaml size, 64 x 64, 144 steps).

Plain `pytest -q` skips this test to stay fast. `python run_all.py --mock`
sets FIRELINE_FULL_SIZE=1, so it runs there. You can also run it with
`pytest -q -m full_size`.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from check_contract import build_report  # noqa: E402


@pytest.mark.full_size
def test_full_size_mock_passes_contract(full_size_project):
    cfg = yaml.safe_load((full_size_project / "config.yaml").read_text(encoding="utf-8"))
    size = int(cfg["grid"]["size"])
    n_steps = int(cfg["time"]["n_steps"])
    assert size == int(yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))["grid"]["size"])
    assert n_steps == int(yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))["time"]["n_steps"])
    with np.load(full_size_project / "results" / f"none_{cfg['runs']['seeds'][0]}.npz", allow_pickle=True) as z:
        fs = z["fire_state"]
    assert fs.shape == (n_steps + 1, size, size)

    report = build_report(full_size_project, mock=True)
    failed = [(name, detail) for name, status, detail in report.rows if status == "FAIL"]
    assert not failed, failed
