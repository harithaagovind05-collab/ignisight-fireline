"""Contract test: the mock data set must pass every check in check_contract.py."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from check_contract import build_report  # noqa: E402


def test_mock_data_passes_contract(mock_project):
    report = build_report(mock_project)
    failed = [(name, detail) for name, status, detail in report.rows if status == "FAIL"]
    assert not failed, failed
