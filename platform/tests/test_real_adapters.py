"""Phase 5 B1 real-data adapter tests.

Covers the wind direction/unit conversion, layer shape/dtype/range checks,
the coverage table with known missing items, the partial checker, the
data_profile switch, and that real mode never shows mock numbers.
All tests build a small temp platform from the real adapter code; they never
write into the repo's own data_real/ or results_real/.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import run_all  # noqa: E402
from check_contract import build_report  # noqa: E402
from src.data import coverage, real_adapters  # noqa: E402
from src.viz import player, player_data  # noqa: E402

PAGES = ROOT / "app" / "pages"


def _config():
    return yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))


def _write_cfg(platform, cfg):
    path = platform / "config.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))


def make_real_project(tmp_path, profile="mock", risk_range=(0.1, 0.9),
                      wind_from=270.0, wind_speed_ms=2.0):
    """Temp repo with teammate-style public files and a platform folder."""
    repo = tmp_path / "repo"
    platform = repo / "platform"
    platform.mkdir(parents=True)
    cfg = _config()
    cfg["data_profile"] = profile
    cfg["paths"]["scenario"] = "wind_shift"
    cfg["paths"]["real_processed"] = "data_real/processed"
    cfg["paths"]["real_results_profile"] = "results_real"
    cfg["paths"]["mock_processed"] = "data/processed"
    cfg["paths"]["mock_results"] = "results"
    (platform / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    public = repo / "data" / "processed" / "public"
    (public / "scenarios").mkdir(parents=True)
    (public / "outputs" / "wind_shift").mkdir(parents=True)
    (repo / "docs").mkdir()
    size = int(cfg["grid"]["size"])
    n_steps = int(cfg["time"]["n_steps"])

    rng = np.random.default_rng(0)
    elevation = np.linspace(1700.0, 2400.0, size * size, dtype=np.float32).reshape(size, size)
    slope = np.linspace(0.0, 30.0, size * size, dtype=np.float32).reshape(size, size)
    vegetation = rng.random((size, size)).astype(np.float32)
    moisture = np.full((size, size), 0.55, dtype=np.float32)
    for name, arr in (("elevation", elevation), ("slope", slope),
                      ("vegetation", vegetation), ("moisture", moisture)):
        np.save(public / f"{name}.npy", arr)

    risk = np.linspace(risk_range[0], risk_range[1], size * size, dtype=np.float32).reshape(size, size)
    np.save(public / "outputs" / "wind_shift" / "risk_map.npy", risk)

    speed_ms = np.full(n_steps, wind_speed_ms, dtype=np.float32)
    direction_from = np.full(n_steps, wind_from, dtype=np.float32)
    np.savez(public / "scenarios" / "wind_shift.npz",
             wind_speed=speed_ms, wind_direction=direction_from)

    (repo / "docs" / "data_issues_log.md").write_text(
        "Synthetic cleaning log line\n", encoding="utf-8")

    # Mock-profile files (different risk values) to prove profile isolation.
    mock_proc = platform / "data" / "processed"
    mock_proc.mkdir(parents=True)
    mock_results = platform / "results"
    mock_results.mkdir(parents=True)
    np.save(mock_proc / "risk_map.npy", np.full((size, size), 0.111, dtype=np.float32))
    (mock_results / "data_source.json").write_text(
        json.dumps({"source": "mock"}), encoding="utf-8")

    info = real_adapters.build_real(platform)
    return platform, info


# --------------------------------------------------------------------------
# Wind adapter: direction, units, page-2 arrow
# --------------------------------------------------------------------------
def test_wind_adapter_direction_and_units():
    # Wind blowing FROM west (270) blows TOWARD east (90).
    west = real_adapters.wind_schedule_from_sources(np.array([1.0]), np.array([270.0]))
    assert west.shape == (1, 2)
    assert west.dtype == np.float32
    assert float(west[0, 0]) == pytest.approx(3.6)   # 1 m/s -> 3.6 km/h
    assert float(west[0, 1]) == pytest.approx(90.0)

    # Page-2 arrow for TOWARD 90 points east: map vector is +col, arrow x grows.
    assert player.wind_vector_rc(90.0) == pytest.approx((0.0, 1.0))
    (x0, y0), (x1, y1) = player.wind_arrow_segment(90.0, 5.0, 5.0, 2.0)
    assert x1 > x0
    assert y1 == pytest.approx(y0)

    # Quarter/half turn wrap checks.
    cases = {0.0: 180.0, 90.0: 270.0, 180.0: 0.0, 270.0: 90.0, 300.0: 120.0}
    for direction_from, expected_toward in cases.items():
        out = real_adapters.wind_schedule_from_sources(np.array([2.0]), np.array([direction_from]))
        assert float(out[0, 1]) == pytest.approx(expected_toward)
        assert float(out[0, 0]) == pytest.approx(7.2)


def test_wind_adapter_rejects_bad_values():
    with pytest.raises(ValueError, match="outside"):
        real_adapters.wind_schedule_from_sources(np.array([200.0]), np.array([270.0]))
    with pytest.raises(ValueError, match="NaN|inf"):
        real_adapters.wind_schedule_from_sources(np.array([np.nan]), np.array([270.0]))
    with pytest.raises(ValueError, match="shape"):
        real_adapters.wind_schedule_from_sources(np.array([1.0, 2.0]), np.array([270.0]))


# --------------------------------------------------------------------------
# Layers, risk map and wind file checks
# --------------------------------------------------------------------------
def test_layers_wind_and_risk_map_shape_dtype_range(tmp_path):
    platform, info = make_real_project(tmp_path, wind_from=270.0, wind_speed_ms=2.0)
    cfg = _config()
    size = int(cfg["grid"]["size"])
    n_steps = int(cfg["time"]["n_steps"])
    proc = platform / "data_real" / "processed"

    for name in ("elevation", "slope", "vegetation", "moisture", "risk_map"):
        arr = np.load(proc / f"{name}.npy")
        assert arr.shape == (size, size)
        assert arr.dtype == np.float32
        assert bool(np.isfinite(arr).all())

    risk = np.load(proc / "risk_map.npy")
    assert float(risk.min()) >= 0.0 and float(risk.max()) <= 1.0
    assert float(risk.max()) == pytest.approx(0.9, abs=1e-5)

    wind = np.load(proc / "wind_schedule.npy")
    assert wind.shape == (n_steps, 2)
    assert wind.dtype == np.float32
    assert float(wind[0, 0]) == pytest.approx(7.2, abs=1e-4)
    assert float(wind[0, 1]) == pytest.approx(90.0)
    assert info["rows"][-1]["item"].startswith("outcome:")

    # Validation rejects bad shape, dtype, NaN and range.
    good = np.zeros((size, size), dtype=np.float32)
    with pytest.raises(ValueError, match="shape"):
        real_adapters.validate_layer("elevation", good[:-1, :], size)
    with pytest.raises(ValueError, match="dtype"):
        real_adapters.validate_layer("elevation", good.astype(np.float64), size)
    bad = good.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN|inf"):
        real_adapters.validate_layer("risk_map", bad, size)
    high = good.copy()
    high[0, 0] = 1.5
    with pytest.raises(ValueError, match="range"):
        real_adapters.validate_layer("risk_map", high, size)

    out_dir = tmp_path / "bad_output"
    out_dir.mkdir()
    np.save(out_dir / "risk_map.npy", high)
    with pytest.raises(ValueError, match="range"):
        real_adapters.risk_map_from_scenario(out_dir, size)


# --------------------------------------------------------------------------
# Coverage table and missing items
# --------------------------------------------------------------------------
def test_coverage_table_lists_known_missing_items(tmp_path):
    platform, info = make_real_project(tmp_path)
    rows = info["rows"]
    by_item = {r["item"]: r for r in rows}

    # 5 layers + wind + model_metrics + 20 runs + 4 burn_prob + leaderboard
    # + sensitivity + cleaning log + 2 outcome rows = 36 items.
    assert len(rows) == 36
    for name in ("elevation", "slope", "vegetation", "moisture", "risk_map"):
        assert by_item[f"data_real/processed/{name}.npy"]["found"] is True
        assert by_item[f"data_real/processed/{name}.npy"]["passes"] == "yes"
    assert by_item["data_real/processed/wind_schedule.npy"]["found"] is True
    assert by_item["data_real/processed/wind_schedule.npy"]["owner"] == "Simulation engineer"
    assert by_item["data_real/docs/cleaning_log.md"]["found"] is True
    assert by_item["data_real/docs/cleaning_log.md"]["owner"] == "ML lead"
    assert "synthetic-data notice" in by_item["data_real/docs/cleaning_log.md"]["detail"]

    metrics = by_item["data_real/processed/model_metrics.json"]
    assert metrics["found"] is False and metrics["owner"] == "ML lead"
    lb = by_item["results_real/leaderboard.csv"]
    assert lb["found"] is False and lb["owner"] == "Agents lead"
    sens = by_item["results_real/sensitivity.csv"]
    assert sens["found"] is False and sens["owner"] == "Agents lead"
    run_row = by_item["results_real/risk_firebreak_7.npz"]
    assert run_row["found"] is False and run_row["owner"] == "Simulation engineer"
    bp_row = by_item["results_real/burn_prob_risk.npz"]
    assert bp_row["found"] is False and bp_row["owner"] == "Simulation engineer"

    missing = coverage.missing_items(rows)
    cfg = _config()
    seeds = [int(s) for s in cfg["runs"]["seeds"]]
    expected_missing = {"data_real/processed/model_metrics.json",
                        "results_real/leaderboard.csv",
                        "results_real/sensitivity.csv"}
    expected_missing |= {f"results_real/{s}_{seed}.npz"
                         for s in ("none", "nearest", "risk", "risk_firebreak")
                         for seed in seeds}
    expected_missing |= {f"results_real/burn_prob_{s}.npz"
                         for s in ("none", "nearest", "risk", "risk_firebreak")}
    assert set(missing) == expected_missing


# --------------------------------------------------------------------------
# Partial checker
# --------------------------------------------------------------------------
def test_partial_checker_checks_only_existing_and_exits_2(tmp_path, capsys):
    platform, info = make_real_project(tmp_path)
    rep = build_report(platform, mock=False, partial=True, profile="real")
    statuses = [s for _, s, _ in rep.rows]
    assert "FAIL" not in statuses
    assert rep.ok is True
    assert rep.complete is False
    assert statuses.count("MISSING") == 29  # 27 missing files + 2 outcome rules
    missing_rows = [(n, d) for n, s, d in rep.rows if s == "MISSING"]
    assert any("model_metrics.json" in n and "ML lead" in d for n, d in missing_rows)
    assert any("leaderboard.csv" in n and "Agents lead" in d for n, d in missing_rows)

    code = __import__("check_contract").main(["--root", str(platform), "--partial", "--profile", "real"])
    out = capsys.readouterr().out
    assert code == 2
    assert "MISSING" in out
    assert "model_metrics.json" in out
    assert "results_real/leaderboard.csv" in out

    # A corrupted existing layer fails both the coverage table and the checker.
    risk_path = platform / "data_real" / "processed" / "risk_map.npy"
    bad = np.load(risk_path).astype(np.float32)
    bad[0, 0] = np.nan
    np.save(risk_path, bad)
    rows = coverage.coverage_rows(platform, profile="real")
    risk_row = next(r for r in rows if r["item"] == "data_real/processed/risk_map.npy")
    assert risk_row["found"] is True
    assert risk_row["passes"] == "no"
    rep_bad = build_report(platform, mock=False, partial=True, profile="real")
    fails = [(n, d) for n, s, d in rep_bad.rows if s == "FAIL"]
    assert any("risk_map.npy" in n for n, _ in fails)
    assert __import__("check_contract").main(
        ["--root", str(platform), "--partial", "--profile", "real"]) == 1


# --------------------------------------------------------------------------
# Profile switch, data_source flags, mock folder untouched
# --------------------------------------------------------------------------
def test_real_adapters_never_touch_mock_folder_and_write_real_flag(tmp_path):
    platform, info = make_real_project(tmp_path)
    mock_flag = json.loads((platform / "results" / "data_source.json").read_text(encoding="utf-8"))
    assert mock_flag == {"source": "mock"}
    real_flag = json.loads((platform / "data_real" / "data_source.json").read_text(encoding="utf-8"))
    assert real_flag["source"] == "real"
    assert "data_real/processed/model_metrics.json" in real_flag["missing"]
    assert "results_real/leaderboard.csv" in real_flag["missing"]
    assert (platform / "results_real").is_dir()
    assert list((platform / "results_real").iterdir()) == []
    # Mock risk_map stays at its own value (0.111); real one is different.
    mock_risk = np.load(platform / "data" / "processed" / "risk_map.npy")
    real_risk = np.load(platform / "data_real" / "processed" / "risk_map.npy")
    assert float(mock_risk[0, 0]) == pytest.approx(0.111)
    assert float(real_risk[0, 0]) != pytest.approx(0.111)


def test_profile_switch_loads_right_folder(tmp_path):
    platform, info = make_real_project(tmp_path)
    platform_str = str(platform)

    cfg_mock = player_data.load_config(platform_str)
    assert player.data_profile(cfg_mock) == "mock"
    assert player.processed_rel(cfg_mock, "risk_map.npy") == "data/processed/risk_map.npy"
    assert player.results_rel(cfg_mock, "leaderboard.csv") == "results/leaderboard.csv"
    risk_mock = player_data.load_risk_map(platform_str)
    assert float(risk_mock[0, 0]) == pytest.approx(0.111)
    assert "MOCK DATA" in (player.data_source_notice(platform) or "")

    cfg = _config()
    cfg["data_profile"] = "real"
    cfg["paths"]["real_processed"] = "data_real/processed"
    cfg["paths"]["real_results_profile"] = "results_real"
    cfg["paths"]["mock_processed"] = "data/processed"
    cfg["paths"]["mock_results"] = "results"
    _write_cfg(platform, cfg)

    cfg_real = player_data.load_config(platform_str)
    assert player.data_profile(cfg_real) == "real"
    assert player.processed_rel(cfg_real, "risk_map.npy") == "data_real/processed/risk_map.npy"
    assert player.results_rel(cfg_real, "leaderboard.csv") == "results_real/leaderboard.csv"
    assert player.profile_rel(cfg_real, "docs/cleaning_log.md") == "data_real/docs/cleaning_log.md"
    risk_real = player_data.load_risk_map(platform_str)
    assert float(risk_real[0, 0]) != pytest.approx(0.111)
    assert float(risk_real.max()) == pytest.approx(0.9, abs=1e-5)
    wind_real = player_data.load_wind(platform_str)
    assert wind_real.shape == (int(_config()["time"]["n_steps"]), 2)
    assert float(wind_real[0, 1]) == pytest.approx(90.0)
    notice = player.data_source_notice(platform)
    assert "PARTIAL REAL DATA: 27 items missing" in (notice or "")  # real flag with gaps
    assert "MOCK DATA" not in (notice or "")
    text = player_data.load_text(platform_str, "docs/cleaning_log.md")
    assert "synthetic-data log" in text.lower()


# --------------------------------------------------------------------------
# Real mode never shows mock numbers
# --------------------------------------------------------------------------
def _run_page(platform, monkeypatch, page_name):
    monkeypatch.setenv("FIRELINE_ROOT", str(platform))
    at = AppTest.from_file(str(PAGES / page_name), default_timeout=30)
    return at.run()


def test_real_mode_pages_show_owner_messages_not_mock_numbers(tmp_path, monkeypatch):
    platform, info = make_real_project(tmp_path)
    cfg = _config()
    cfg["data_profile"] = "real"
    cfg["paths"]["real_processed"] = "data_real/processed"
    cfg["paths"]["real_results_profile"] = "results_real"
    cfg["paths"]["mock_processed"] = "data/processed"
    cfg["paths"]["mock_results"] = "results"
    _write_cfg(platform, cfg)

    # Page 1: real layers and risk map load; missing model metrics show owner;
    # the cleaning log shows the synthetic-data notice; no mock metric value.
    at = _run_page(platform, monkeypatch, "1_Data_and_Risk.py")
    assert not at.exception, [e.message for e in at.exception]
    errors = " ".join(e.value for e in at.error)
    assert "data_real/processed/model_metrics.json" in errors
    assert "ML lead" in errors
    markdown = " ".join(m.value for m in at.markdown).lower()
    assert "synthetic-data log" in markdown
    metric_values = [m.value for m in at.metric]
    assert "0.910" not in metric_values
    assert any("MOCK DATA" in w.value for w in at.warning) is False
    assert any("PARTIAL REAL DATA" in w.value and "items missing" in w.value for w in at.warning)

            # Page 2: refuse to start with the missing run owner message.
    monkeypatch.setenv("FIRELINE_ROOT", str(platform))
    at = AppTest.from_file(str(PAGES / "2_Simulation.py"), default_timeout=30)
    at.session_state["sim_mode"] = "Single strategy"
    at.session_state["sim_strategy"] = "risk_firebreak"
    at = at.run()
    assert not at.exception, [e.message for e in at.exception]
    errors = " ".join(e.value for e in at.error)
    assert "results_real/risk_firebreak_" in errors
    assert "Simulation engineer" in errors
    assert len(at.metric) == 0

    # Page 4: refuse to start with the leaderboard owner message.
    at = _run_page(platform, monkeypatch, "4_Leaderboard.py")
    assert not at.exception, [e.message for e in at.exception]
    errors = " ".join(e.value for e in at.error)
    assert "results_real/leaderboard.csv" in errors
    assert "Agents lead" in errors
    assert len(at.metric) == 0

    # Page 6: refuse to start with the sensitivity owner message.
    at = _run_page(platform, monkeypatch, "6_Sensitivity.py")
    assert not at.exception, [e.message for e in at.exception]
    errors = " ".join(e.value for e in at.error)
    assert "results_real/sensitivity.csv" in errors
    assert "Agents lead" in errors
    assert not any("--mock" in i.value for i in at.info)


# --------------------------------------------------------------------------
# run_all --real
# --------------------------------------------------------------------------
def test_run_all_real_prints_coverage_and_exits_2_while_missing(tmp_path, monkeypatch, capsys):
    platform, info = make_real_project(tmp_path)
    monkeypatch.setattr(run_all, "ROOT", platform)
    code = run_all.main(["--real"])
    out = capsys.readouterr().out
    assert code == 2
    assert "COVERAGE:" in out
    assert "data_real/processed/model_metrics.json" in out
    assert "results_real/leaderboard.csv" in out
    assert "ML lead" in out and "Agents lead" in out
    assert "MISSING" in out
    flag = json.loads((platform / "data_real" / "data_source.json").read_text(encoding="utf-8"))
    assert flag["source"] == "real"
    assert "results_real/sensitivity.csv" in flag["missing"]
    mock_flag = json.loads((platform / "results" / "data_source.json").read_text(encoding="utf-8"))
    assert mock_flag == {"source": "mock"}


# --------------------------------------------------------------------------
# run_all --mc
# --------------------------------------------------------------------------
def test_run_all_mc_missing_exporter_exits_2(tmp_path, monkeypatch, capsys):
    platform, info = make_real_project(tmp_path)
    monkeypatch.setattr(run_all, "ROOT", platform)
    code = run_all.main(["--mc", "3"])
    out = capsys.readouterr().out
    assert code == 2
    assert "exporter missing" in out
    assert "data" in out
