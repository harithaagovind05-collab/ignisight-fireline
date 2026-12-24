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
                 core_layer_values=(2100.0, 20.0, 0.4, 0.3), core_wind=None):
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

    if core_layers or core_wind is not None:
        core = repo / "data" / "processed" / "core"
        core.mkdir(parents=True)
        names = ("elevation", "slope", "vegetation", "moisture")
        layer_files = cfg["paths"]["core_layer_files"]
        for name in core_layers:
            value = core_layer_values[names.index(name)]
            np.save(core / layer_files[name], np.full((size, size), value, dtype=np.float32))
        if core_wind is not None:
            speed_ms, direction_from = core_wind
            hours = np.arange(24, dtype=np.int64)
            speed = np.broadcast_to(np.asarray(speed_ms, dtype=np.float32), (24, size, size))
            direction = np.broadcast_to(np.asarray(direction_from, dtype=np.float32), (24, size, size))
            rad = np.deg2rad(direction.astype(np.float64))
            u = (-speed * np.sin(rad)).astype(np.float32)
            v = (-speed * np.cos(rad)).astype(np.float32)
            np.savez(core / "wind_hourly.npz", hours=hours, wind_u=u, wind_v=v,
                     wind_speed=(np.hypot(u, v)).astype(np.float32), wind_direction=direction)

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
    cfg = _config()
    assert cfg["paths"]["core_layer_files"] == {
        "elevation": "elevation.npy",
        "slope": "slope.npy",
        "vegetation": "fuel_density.npy",
        "moisture": "fuel_moisture.npy",
    }
    platform, info, public_values = make_project(tmp_path, core_layers=all_layers)
    core = tmp_path / "repo" / "data" / "processed" / "core"
    assert (core / "fuel_density.npy").exists() and (core / "fuel_moisture.npy").exists()
    assert not (core / "vegetation.npy").exists() and not (core / "moisture.npy").exists()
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
    assert got["U1"]["start"] == [63, 0]          # C0000
    assert got["U2"]["start"] == [63, 63]         # C0063
    assert got["U3"]["start"] == [0, 0]           # C4032
    assert got["U4"]["start"] == [0, 63]          # C4095
    assert got["U5"]["start"] == [63, 32]         # C0032
    assert got["U6"]["start"] == [31, 0]          # C2048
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
        pytest.skip("organizer zip not in repo; put it in data/raw/ (core resources.csv not found)")
    cfg["paths"]["core_resources"] = "../real dataset/core_reference/resources.csv"
    units = core_units.read_resources(cfg, ROOT)
    rules = core_units.unit_rules(cfg, int(cfg["units"]["n_units"]))
    assert len(rules) == len(units) == 6
    for u, r in zip(units, rules):
        assert r["speed_cells_per_step"] == pytest.approx(u["speed_cells_per_step"])
        assert r["capacity_cells_per_step"] == u["capacity_cells_per_step"]
        assert r["cooldown_steps"] == u["cooldown_steps"]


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


# --------------------------------------------------------------------------
# Core wind_hourly.npz -> wind_schedule (144, 2), km/h, TOWARD
# --------------------------------------------------------------------------
def test_wind_schedule_from_core_hourly_interpolates_and_converts(tmp_path):
    size = 64
    hours = np.arange(24, dtype=np.int64)
    speed_ms = 1.0 + 0.1 * hours  # hour 0: 1.0 m/s, hour 23: 3.3 m/s
    u = np.broadcast_to(np.asarray(speed_ms, dtype=np.float32)[:, None, None], (24, size, size))
    v = np.zeros((24, size, size), dtype=np.float32)
    path = tmp_path / "wind_hourly.npz"
    np.savez(path, hours=hours, wind_u=u, wind_v=v,
             wind_speed=u.astype(np.float32), wind_direction=np.full((24, size, size), 270.0, dtype=np.float32))
    wind = real_adapters.wind_schedule_from_core_hourly(path, 144, 10)
    assert wind.shape == (144, 2) and wind.dtype == np.float32
    # FROM 270 (west) -> TOWARD 90 (east). 1 m/s = 3.6 km/h.
    assert float(wind[0, 0]) == pytest.approx(3.6, abs=1e-4)
    assert float(wind[0, 1]) == pytest.approx(90.0, abs=1e-4)
    # Step 6 is hour 1: 1.1 m/s -> 3.96 km/h (linear interpolation).
    assert float(wind[6, 0]) == pytest.approx(1.1 * 3.6, abs=1e-4)
    # Step 36 is hour 6: 1.6 m/s -> 5.76 km/h.
    assert float(wind[36, 0]) == pytest.approx(1.6 * 3.6, abs=1e-4)
    # Steps after hour 23 hold the last hourly value (3.3 m/s -> 11.88 km/h).
    assert float(wind[143, 0]) == pytest.approx(3.3 * 3.6, abs=1e-4)
    assert np.allclose(wind[:, 1], 90.0, atol=1e-4)


def test_core_wind_used_with_from_270_and_methods_shows_core(tmp_path, monkeypatch):
    all_layers = ("elevation", "slope", "vegetation", "moisture")
    platform, info, _ = make_project(
        tmp_path, core_layers=all_layers, core_wind=(2.0, 270.0))
    assert info["layer_source"] == "core"
    assert info["core_layers_missing"] == []
    assert info["weather"]["source"] == "core"
    flag = json.loads((platform / "data_real" / "data_source.json").read_text(encoding="utf-8"))
    assert flag["weather"] == {"source": "core", "file": "data/processed/core/wind_hourly.npz"}
    assert flag["layer_source"] == "core" and flag["core_layers_missing"] == []
    wind = np.load(platform / "data_real" / "processed" / "wind_schedule.npy")
    assert wind.shape == (144, 2) and wind.dtype == np.float32
    assert float(wind[0, 0]) == pytest.approx(2.0 * 3.6, abs=1e-4)
    assert float(wind[-1, 0]) == pytest.approx(2.0 * 3.6, abs=1e-4)
    assert np.allclose(wind[:, 1], 90.0, atol=1e-4)  # FROM 270 -> TOWARD 90
    assert player.layer_source_notice(platform) is None
    at = _run_page(platform, monkeypatch, "8_Methods.py")
    assert not at.exception, [e.message for e in at.exception]
    md = " ".join(m.value for m in at.markdown)
    assert "| Weather (wind) | core | data/processed/core/wind_hourly.npz -> wind_schedule.npy" in md
    assert "| Layers | core |" in md


# --------------------------------------------------------------------------
# Committed derived table (units_core.json) for fresh clones
# --------------------------------------------------------------------------
def test_units_fallback_to_committed_table_when_resources_missing(tmp_path):
    platform, info, _ = make_project(tmp_path, resources=True)
    res = tmp_path / "repo" / "core_reference" / "resources.csv"
    assert res.exists()
    assert (platform / "data" / "processed" / "units_core.json").exists()
    res.unlink()
    info2 = real_adapters.build_real(platform)
    units = info2["units"]
    assert units["found"] is True
    assert units["source"] == "committed derived table (organizer file not in repo)"
    assert units["count"] == 6
    data = json.loads((platform / "data_real" / "units.json").read_text(encoding="utf-8"))
    assert data["source"] == "committed derived table (organizer file not in repo)"
    assert len(data["units"]) == 6


def test_units_core_consistency_passes_when_equal(tmp_path):
    platform, info, _ = make_project(tmp_path, resources=True)
    from check_contract import build_report
    rep = build_report(platform, mock=False, partial=True, profile="real")
    items = [r for r in rep.rows if "units_core.json vs core resources.csv" in r[0]]
    assert items, "consistency check not registered"
    assert items[0][1] == "PASS", items[0][2]


def test_units_core_consistency_fails_when_different(tmp_path):
    platform, info, _ = make_project(tmp_path, resources=True)
    core_path = platform / "data" / "processed" / "units_core.json"
    payload = json.loads(core_path.read_text(encoding="utf-8"))
    payload["units"][0]["speed_cells_per_step"] = 999.0
    core_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    from check_contract import build_report
    rep = build_report(platform, mock=False, partial=True, profile="real")
    items = [r for r in rep.rows if "units_core.json vs core resources.csv" in r[0]]
    assert items, "consistency check not registered"
    assert items[0][1] == "FAIL", items[0][2]
    assert "resources.csv" in items[0][2] and "units_core.json" in items[0][2]
    assert "speed_cells_per_step" in items[0][2]
