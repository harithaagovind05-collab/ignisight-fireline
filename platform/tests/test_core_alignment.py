"""Phase 5 B2b core-data alignment tests.

Covers layer selection (core vs public fallback), the core units adapter,
per-unit checker rules, strategy_map and the Methods core vs supplementary
table. All tests build a small temp project; they never write into data_real/.
"""
import json
import math
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from check_contract import build_report, step_budget  # noqa: E402
from src.data import core_units, real_adapters  # noqa: E402
from src.viz import player  # noqa: E402

PAGES = ROOT / "app" / "pages"
RESOURCES_HEADER = "unit_id,start_cell,speed_m_per_min,capacity_cells,cooldown_min\n"
RESOURCES_BODY = (
    "U1,C0000,90,8,30\nU2,C0063,80,10,40\nU3,C4032,70,12,45\n"
    "U4,C4095,100,6,25\nU5,C0032,60,14,50\nU6,C2048,85,9,35\n"
)


def _config():
    return yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))


def _write_cfg(platform, cfg):
    path = platform / "config.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))


def make_project(tmp_path, profile="real", core_layers=(), resources=True,
                 core_layer_values=(2100.0, 20.0, 0.4, 0.3)):
    """Temp repo with public files, optional core layers and core resources."""
    repo = tmp_path / "repo"
    platform = repo / "platform"
    platform.mkdir(parents=True)
    cfg = _config()
    cfg["data_profile"] = profile
    cfg["paths"]["core_layers"] = "../data/processed/core"
    cfg["paths"]["core_resources"] = "../core_reference/resources.csv"
    (platform / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    size = int(cfg["grid"]["size"])
    n_steps = int(cfg["time"]["n_steps"])
    public = repo / "data" / "processed" / "public"
    (public / "scenarios").mkdir(parents=True)
    (public / "outputs" / "wind_shift").mkdir(parents=True)
    (repo / "docs").mkdir()

    public_values = {
        "elevation": np.full((size, size), 1800.0, dtype=np.float32),
        "slope": np.full((size, size), 10.0, dtype=np.float32),
        "vegetation": np.full((size, size), 0.6, dtype=np.float32),
        "moisture": np.full((size, size), 0.5, dtype=np.float32),
    }
    for name, arr in public_values.items():
        np.save(public / f"{name}.npy", arr)
    np.save(public / "outputs" / "wind_shift" / "risk_map.npy",
            np.full((size, size), 0.5, dtype=np.float32))
    np.savez(public / "scenarios" / "wind_shift.npz",
             wind_speed=np.full(n_steps, 2.0, dtype=np.float32),
             wind_direction=np.full(n_steps, 270.0, dtype=np.float32))
    (repo / "docs" / "data_issues_log.md").write_text("Synthetic log\n", encoding="utf-8")

    if core_layers:
        core = repo / "data" / "processed" / "core"
        core.mkdir(parents=True)
        names = ("elevation", "slope", "vegetation", "moisture")
        for name in core_layers:
            value = core_layer_values[names.index(name)]
            np.save(core / f"{name}.npy", np.full((size, size), value, dtype=np.float32))

    if resources:
        res_dir = repo / "core_reference"
        res_dir.mkdir(parents=True)
        (res_dir / "resources.csv").write_text(RESOURCES_HEADER + RESOURCES_BODY, encoding="utf-8")

    info = real_adapters.build_real(platform)
    return platform, info, public_values


def _run_page(root, monkeypatch, page):
    monkeypatch.setenv("FIRELINE_ROOT", str(root))
    at = AppTest.from_file(str(PAGES / page), default_timeout=30)
    return at.run()


# --------------------------------------------------------------------------
# Layer source: core when all four layers exist, else public fallback
# --------------------------------------------------------------------------
def test_core_layers_copied_when_all_four_present(tmp_path):
    all_layers = ("elevation", "slope", "vegetation", "moisture")
    platform, info, public_values = make_project(tmp_path, core_layers=all_layers)
    assert info["layer_source"] == "core"
    assert info["core_layers_missing"] == []
    flag = json.loads((platform / "data_real" / "data_source.json").read_text(encoding="utf-8"))
    assert flag["source"] == "real"
    assert flag["layer_source"] == "core"
    assert flag["core_layers_missing"] == []
    assert flag["risk_map"]["source"] == "public"
    assert flag["weather"]["source"] == "public"
    assert all(v == "core" for v in flag["layers"].values())
    proc = platform / "data_real" / "processed"
    elevation = np.load(proc / "elevation.npy")
    assert float(elevation[0, 0]) == pytest.approx(2100.0)
    assert float(elevation[0, 0]) != pytest.approx(float(public_values["elevation"][0, 0]))
    assert float(np.load(proc / "moisture.npy")[0, 0]) == pytest.approx(0.3)
    assert player.layer_source_notice(platform) is None


def test_fallback_to_public_when_core_layers_missing(tmp_path, monkeypatch):
    platform, info, public_values = make_project(
        tmp_path, core_layers=("elevation", "slope"))
    assert info["layer_source"] == "public"
    assert info["core_layers_missing"] == ["vegetation", "moisture"]
    flag = json.loads((platform / "data_real" / "data_source.json").read_text(encoding="utf-8"))
    assert flag["layer_source"] == "public"
    assert flag["core_layers_missing"] == ["vegetation", "moisture"]
    proc = platform / "data_real" / "processed"
    for name, arr in public_values.items():
        assert np.allclose(np.load(proc / f"{name}.npy"), arr)
    notice = player.layer_source_notice(platform) or ""
    assert "Layers from public data (supplementary). Core layers missing" in notice
    assert "vegetation" in notice and "moisture" in notice

    # Page 1 and Methods both show the notice.
    for page in ("1_Data_and_Risk.py", "8_Methods.py"):
        at = _run_page(platform, monkeypatch, page)
        assert not at.exception, [e.message for e in at.exception]
        warnings = " ".join(w.value for w in at.warning)
        assert "Layers from public data (supplementary). Core layers missing" in warnings
        assert "vegetation" in warnings and "moisture" in warnings


# --------------------------------------------------------------------------
# Units from core resources.csv
# --------------------------------------------------------------------------
def test_units_adapter_reads_resources_from_config(tmp_path):
    platform, info, _ = make_project(tmp_path, core_layers=())
    units = info["units"]
    assert units["found"] is True and units["count"] == 6
    data = json.loads((platform / "data_real" / "units.json").read_text(encoding="utf-8"))
    assert data["source"] == "core_resources"
    assert data["resources_path"] == "../core_reference/resources.csv"
    got = {u["name"]: u for u in data["units"]}
    assert got["U1"]["start"] == [0, 0]          # C0000
    assert got["U2"]["start"] == [0, 63]         # C0063
    assert got["U3"]["start"] == [63, 0]         # C4032
    assert got["U4"]["start"] == [63, 63]        # C4095
    assert got["U5"]["start"] == [0, 32]         # C0032
    assert got["U6"]["start"] == [32, 0]         # C2048
    assert got["U1"]["speed_cells_per_step"] == pytest.approx(9.0)
    assert got["U2"]["speed_cells_per_step"] == pytest.approx(8.0)
    assert got["U6"]["speed_cells_per_step"] == pytest.approx(8.5)
    assert [got[f"U{i}"]["capacity_cells_per_step"] for i in range(1, 7)] == [8, 10, 12, 6, 14, 9]
    assert [got[f"U{i}"]["cooldown_steps"] for i in range(1, 7)] == [3, 4, 5, 3, 5, 4]
    flag = json.loads((platform / "data_real" / "data_source.json").read_text(encoding="utf-8"))
    assert flag["units"]["source"] == "core_resources"
    assert flag["units"]["found"] is True and flag["units"]["count"] == 6
    assert flag["units"]["file"] == "data_real/units.json"


def test_units_missing_resources_shows_owner_message(tmp_path):
    platform, info, _ = make_project(tmp_path, resources=False)
    units = info["units"]
    assert units["found"] is False
    assert "file missing" in units["message"]
    assert "resources.csv" in units["message"]
    assert "owner: ML lead" in units["message"]
    assert not (platform / "data_real" / "units.json").exists()
    flag = json.loads((platform / "data_real" / "data_source.json").read_text(encoding="utf-8"))
    assert flag["units"]["found"] is False
    assert flag["units"]["owner"] == "ML lead"
    with pytest.raises(player.MissingFileError) as exc:
        core_units.read_resources(_config(), platform)
    assert "owner: ML lead" in str(exc.value)


def test_mock_units_match_core_resources_table(tmp_path):
    cfg = _config()
    res = ROOT.parent / "real dataset" / "core_reference" / "resources.csv"
    if not res.exists():
        pytest.skip("core resources.csv not unpacked in this checkout")
    cfg["paths"]["core_resources"] = "../real dataset/core_reference/resources.csv"
    units = core_units.read_resources(cfg, ROOT)
    rules = core_units.unit_rules(cfg, int(cfg["units"]["n_units"]))
    assert len(rules) == len(units) == 6
    for u, r in zip(units, rules):
        assert r["speed_cells_per_step"] == pytest.approx(u["speed_cells_per_step"])
        assert r["capacity_cells_per_step"] == u["capacity_cells_per_step"]
        assert r["cooldown_steps"] == u["cooldown_steps"]
        assert cfg["units"]["start_position"][u["unit_id"]] == u["start"]


def test_strategy_map_in_config():
    cfg = _config()
    assert cfg["strategy_map"] == {
        "none": "noop",
        "nearest": "sim_fixture",
        "risk": "+priority",
        "risk_firebreak": "+all",
    }
    assert cfg["sensitivity"]["n_units"] == [1, 2, 3, 4, 5, 6]
    assert cfg["paths"]["layer_source"] == "core"
    assert cfg["units"]["source"] == "core_resources"


# --------------------------------------------------------------------------
# Per-unit checker rules
# --------------------------------------------------------------------------
def test_checker_uses_per_unit_speed_and_cooldown(tmp_path, mock_project):
    root = tmp_path / "per_unit_speed"
    shutil.copytree(mock_project, root)
    cfg = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    for entry in cfg["units"]["per_unit"]:
        entry["speed_cells_per_step"] = 0.5
    (root / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    fails = [r for r in build_report(root).rows if r[1] == "FAIL"]
    assert any("unit speed" in detail and "per_unit" in detail for _, _, detail in fails), fails

    root2 = tmp_path / "per_unit_cooldown"
    shutil.copytree(mock_project, root2)
    cfg = yaml.safe_load((root2 / "config.yaml").read_text(encoding="utf-8"))
    for entry in cfg["units"]["per_unit"]:
        entry["cooldown_steps"] = 11
    (root2 / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    fails = [r for r in build_report(root2).rows if r[1] == "FAIL"]
    assert any("cooldown" in detail and "per_unit" in detail for _, _, detail in fails), fails


# --------------------------------------------------------------------------
# Methods core vs supplementary table
# --------------------------------------------------------------------------
def test_methods_core_vs_supplementary_table(tmp_path, monkeypatch):
    platform, info, _ = make_project(tmp_path, core_layers=("elevation", "slope"))
    at = _run_page(platform, monkeypatch, "8_Methods.py")
    assert not at.exception, [e.message for e in at.exception]
    md = " ".join(m.value for m in at.markdown)
    assert "Core vs supplementary data" in md or any(
        "Core vs supplementary data" in h.value for h in at.header)
    assert "| Layers | public |" in md
    assert "core layers missing: vegetation, moisture" in md
    assert "| Weather (wind) | public |" in md
    assert "| Risk map | public |" in md
    assert "| Units | core_resources |" in md
    assert "units.json" in md
