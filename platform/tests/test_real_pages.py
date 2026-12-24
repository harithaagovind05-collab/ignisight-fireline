"""Real-profile AppTest checks for Home.py and all pages, plus units_core.json vs resources.csv."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.viz import player  # noqa: E402

PAGE_PATHS = [ROOT / "app" / "Home.py"] + sorted((ROOT / "app" / "pages").glob("*.py"))


@pytest.mark.parametrize("page_path", PAGE_PATHS, ids=[p.name for p in PAGE_PATHS])
def test_all_pages_load_on_real_profile(monkeypatch, page_path):
    """Every page in platform/app/pages/ plus Home.py loads on the real data profile with no exception."""
    cfg = player.load_config(ROOT)
    if cfg.get("data_profile") != "real" or not (ROOT / "data_real").exists():
        pytest.skip("real data profile not built in platform/data_real")
    monkeypatch.setenv("FIRELINE_ROOT", str(ROOT))
    at = AppTest.from_file(str(page_path), default_timeout=60).run()
    assert not at.exception, f"{page_path.name} raised: {[e.message for e in at.exception]}"


def test_key_limits_lines_non_empty():
    """player.key_limits_lines returns a non-empty list of non-empty strings."""
    cfg = player.load_config(ROOT)
    lines = player.key_limits_lines(ROOT, cfg)
    assert isinstance(lines, list) and len(lines) > 0
    assert all(isinstance(line, str) and line.strip() for line in lines)


def test_units_core_matches_resources_csv():
    """units_core.json matches fireline.sim.coredata.units_from_resources() when resources.csv is present."""
    candidates = [
        REPO / "data" / "raw" / "core_reference" / "resources.csv",
        REPO / "data" / "core" / "core_reference" / "resources.csv",
    ]
    res_path = next((p for p in candidates if p.exists()), None)
    if res_path is None:
        pytest.skip("resources.csv not present in data/raw or data/core")

    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from fireline.sim.coredata import units_from_resources

    from_csv = units_from_resources(res_path)
    core_json = json.loads((ROOT / "data" / "processed" / "units_core.json").read_text(encoding="utf-8"))
    from_json = core_json["units"]

    assert len(from_csv) == len(from_json) == 6
    assert from_csv == from_json
    assert [u["cooldown_steps"] for u in from_csv] == [3, 4, 5, 3, 5, 4]
    assert from_csv[5]["id"] == "U6" and from_csv[5]["speed_cells_per_step"] == 8.5
