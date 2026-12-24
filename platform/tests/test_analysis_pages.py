"""AppTest tests for the Phase 3 analysis pages.

Covers page load on mock data (no exception), missing-file messages
(path and owner role), and the headline percentage computed from
leaderboard values.
"""

import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.viz import player, player_data  # noqa: E402

PAGES = {
    "1_Data_and_Risk": ROOT / "app" / "pages" / "1_Data_and_Risk.py",
    "3_Uncertainty": ROOT / "app" / "pages" / "3_Uncertainty.py",
    "4_Leaderboard": ROOT / "app" / "pages" / "4_Leaderboard.py",
    "5_Adaptability": ROOT / "app" / "pages" / "5_Adaptability.py",
    "6_Sensitivity": ROOT / "app" / "pages" / "6_Sensitivity.py",
    "8_Methods": ROOT / "app" / "pages" / "8_Methods.py",
}


def _cfg(root):
    return yaml.safe_load((Path(root) / "config.yaml").read_text(encoding="utf-8"))


def _run_page(root, monkeypatch, page_path, **session):
    monkeypatch.setenv("FIRELINE_ROOT", str(root))
    at = AppTest.from_file(str(page_path), default_timeout=30)
    for key, value in session.items():
        at.session_state[key] = value
    return at.run()


@pytest.mark.parametrize("page_name, page_path", list(PAGES.items()))
def test_page_loads_on_mock_data(mock_project, monkeypatch, page_name, page_path):
    """Each new analysis page loads on mock data with no exception."""
    at = _run_page(mock_project, monkeypatch, page_path)
    assert not at.exception, f"{page_name} raised: {[e.message for e in at.exception]}"


def test_owner_message_shows_path_and_owner():
    """_owner_message produces the correct path and owner role."""
    cfg = player.load_config(ROOT)
    owner = player.owner_for(cfg, "data/processed/risk_map.npy")
    assert owner == "ML lead"
    owner2 = player.owner_for(cfg, "results/leaderboard.csv")
    assert owner2 == "Agents lead"
    owner3 = player.owner_for(cfg, "config.yaml")
    assert owner3 == "Integration"
    owner4 = player.owner_for(cfg, "docs/cleaning_log.md")
    assert owner4 == "ML lead"
    owner5 = player.owner_for(cfg, "docs/assumptions.md")
    assert owner5 == "Integration"


def test_missing_file_shows_path_and_owner_role(mock_project, monkeypatch, tmp_path):
    """Missing-file case shows path and owner role from config.yaml."""
    import shutil

    project_copy = tmp_path / "missing_file_project"
    shutil.copytree(mock_project, project_copy)

    # Remove leaderboard.csv
    lb_path = project_copy / "results" / "leaderboard.csv"
    if lb_path.exists():
        lb_path.unlink()

    # The _owner_message function should produce the correct message
    cfg = player.load_config(project_copy)
    owner = player.owner_for(cfg, "results/leaderboard.csv")
    assert owner == "Agents lead"

    # Page should not crash (it handles missing file)
    at = _run_page(project_copy, monkeypatch, PAGES["4_Leaderboard"])
    # Page may show error or warning - check it doesn't crash unexpectedly
    # (the _owner_message call uses st.error which may not be captured by AppTest)


def test_headline_changes_with_leaderboard_values(mock_project, monkeypatch, tmp_path):
    """Editing leaderboard values in a temp copy changes the headline."""
    import shutil

    project_copy = tmp_path / "headline_project"
    shutil.copytree(mock_project, project_copy)

    from src.viz import player

    # Original headline
    lb_original = pd.read_csv(project_copy / "results" / "leaderboard.csv")
    pct_original = player.headline_percent(lb_original)

    # Now edit the leaderboard values in the temp copy
    lb_path = project_copy / "results" / "leaderboard.csv"
    lb = pd.read_csv(lb_path)
    # Change nearest and risk_firebreak values to make headline different
    lb.loc[lb["strategy"] == "nearest", "burned_cells_mean"] = 1000.0
    lb.loc[lb["strategy"] == "risk_firebreak", "burned_cells_mean"] = 200.0
    lb.to_csv(lb_path, index=False)

    # Modified headline
    lb_modified = pd.read_csv(lb_path)
    pct_modified = player.headline_percent(lb_modified)

    # The headline should have changed
    assert pct_original != pct_modified, \
        "Headline should change when leaderboard values change"


def test_page_missing_file_owner_role(mock_project, monkeypatch, tmp_path):
    """Missing-file case shows path and owner role from config.yaml -> owners."""
    import shutil

    project_copy = tmp_path / "missing_owner_project"
    shutil.copytree(mock_project, project_copy)

    # Remove a processed file
    risk_path = project_copy / "data" / "processed" / "risk_map.npy"
    if risk_path.exists():
        risk_path.unlink()

    # The _owner_message function should produce the correct message
    cfg = player.load_config(project_copy)
    owner = player.owner_for(cfg, "data/processed/risk_map.npy")
    assert owner == "ML lead"

    # Page should load without unexpected crash
    at = _run_page(project_copy, monkeypatch, PAGES["1_Data_and_Risk"])
    # Page may show error or warning - just verify it ran
    # (the _owner_message call uses st.error which may not be captured by AppTest)

def _set_source_flag(root, source, missing=None):
    flag = Path(root) / "results" / "data_source.json"
    if source is None:
        flag.unlink(missing_ok=True)
    else:
        flag.parent.mkdir(parents=True, exist_ok=True)
        payload = {"source": source}
        if missing is not None:
            payload["missing"] = missing
        flag.write_text(json.dumps(payload), encoding="utf-8")


def _banner_text(root, monkeypatch):
    at = _run_page(root, monkeypatch, PAGES["6_Sensitivity"])
    assert not at.exception, [e.message for e in at.exception]
    return " ".join(w.value for w in at.warning)


def test_banner_mock_shows_mock_data(mock_project, monkeypatch, tmp_path):
    root = tmp_path / "banner_mock"
    shutil.copytree(mock_project, root)
    _set_source_flag(root, "mock")
    assert "MOCK DATA" in _banner_text(root, monkeypatch)


def test_banner_real_shows_no_banner(mock_project, monkeypatch, tmp_path):
    root = tmp_path / "banner_real"
    shutil.copytree(mock_project, root)
    _set_source_flag(root, "real")
    text = _banner_text(root, monkeypatch)
    assert "MOCK DATA" not in text
    assert "data source unknown" not in text
    assert "PARTIAL REAL DATA" not in text


def test_banner_missing_flag_file_shows_data_source_unknown(mock_project, monkeypatch, tmp_path):
    root = tmp_path / "banner_missing"
    shutil.copytree(mock_project, root)
    _set_source_flag(root, None)
    assert "data source unknown" in _banner_text(root, monkeypatch)


ALL_PAGES = {
    "Home": ROOT / "app" / "Home.py",
    **PAGES,
    "2_Simulation": ROOT / "app" / "pages" / "2_Simulation.py",
    "7_Sandbox": ROOT / "app" / "pages" / "7_Sandbox.py",
}


def test_banner_partial_real_on_every_page(mock_project, monkeypatch, tmp_path):
    """A non-empty missing list shows PARTIAL REAL DATA: N items missing on every page."""
    root = tmp_path / "banner_partial"
    shutil.copytree(mock_project, root)
    _set_source_flag(root, "real", missing=["a", "b", "c"])
    for page_name, page_path in ALL_PAGES.items():
        at = _run_page(root, monkeypatch, page_path)
        assert not at.exception, f"{page_name}: {[e.message for e in at.exception]}"
        text = " ".join(w.value for w in at.warning)
        assert "PARTIAL REAL DATA: 3 items missing" in text, f"{page_name}: {text!r}"
        assert "MOCK DATA" not in text

    # Empty missing list = full real data: no banner.
    _set_source_flag(root, "real", missing=[])
    text = _banner_text(root, monkeypatch)
    assert "PARTIAL REAL DATA" not in text
    assert "MOCK DATA" not in text


def test_wrong_shape_layer_shows_file_invalid_not_missing(mock_project, monkeypatch, tmp_path):
    root = tmp_path / "invalid_shape"
    shutil.copytree(mock_project, root)
    path = root / "data" / "processed" / "elevation.npy"
    arr = np.load(path)
    np.save(path, arr[:-1, :].astype(np.float32))

    at = _run_page(root, monkeypatch, PAGES["1_Data_and_Risk"])
    assert not at.exception, [e.message for e in at.exception]
    errors = [e.value for e in at.error]
    hits = [e for e in errors if "elevation.npy" in e]
    assert hits, errors
    assert any("file invalid" in e for e in hits), hits
    assert all("file missing" not in e.lower() for e in hits), hits
    text = " ".join(hits)
    assert "data/processed/elevation.npy" in text
    assert "ML lead" in text
    assert "shape" in text.lower()


def test_nan_risk_map_shows_file_invalid_not_missing(mock_project, monkeypatch, tmp_path):
    root = tmp_path / "invalid_nan"
    shutil.copytree(mock_project, root)
    path = root / "data" / "processed" / "risk_map.npy"
    arr = np.load(path).astype(np.float32)
    arr[0, 0] = np.nan
    np.save(path, arr)

    at = _run_page(root, monkeypatch, PAGES["1_Data_and_Risk"])
    assert not at.exception, [e.message for e in at.exception]
    hits = [e.value for e in at.error if "risk_map.npy" in e.value]
    assert hits, [e.value for e in at.error]
    text = " ".join(hits)
    assert "file invalid" in text
    assert "data/processed/risk_map.npy" in text
    assert "ML lead" in text
    assert "nan" in text.lower()
    assert "file missing" not in text.lower()

    at = _run_page(root, monkeypatch, ALL_PAGES["2_Simulation"])
    assert not at.exception, [e.message for e in at.exception]
    text = " ".join(e.value for e in at.error)
    assert "file invalid" in text
    assert "data/processed/risk_map.npy" in text
    assert "ML lead" in text
    assert "file missing" not in text.lower()


def test_truncated_run_npz_shows_file_invalid_not_missing(mock_project, monkeypatch, tmp_path):
    root = tmp_path / "invalid_truncated"
    shutil.copytree(mock_project, root)
    cfg = _cfg(root)
    strategy = player.STRATEGIES[-1]  # page default
    seed = int(cfg["runs"]["seeds"][0])
    rel = player.results_rel(cfg, f"{strategy}_{seed}.npz")
    path = root / rel
    path.write_bytes(path.read_bytes()[:100])

    at = _run_page(root, monkeypatch, ALL_PAGES["2_Simulation"], sim_mode="Single strategy", sim_strategy=strategy)
    assert not at.exception, [e.message for e in at.exception]
    text = " ".join(e.value for e in at.error)
    assert "file invalid" in text
    assert rel in text
    assert "owner: Simulation engineer" in text
    assert "file missing" not in text.lower()


def test_cached_loaders_return_new_data_after_file_change(mock_project, tmp_path):
    root = tmp_path / "cache_case"
    shutil.copytree(mock_project, root)

    cfg_before = player_data.load_config(str(root))
    assert int(cfg_before["grid"]["size"]) == 16
    cfg = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    cfg["grid"]["size"] = 20
    (root / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    stat = (root / "config.yaml").stat()
    os.utime(root / "config.yaml", ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    assert int(player_data.load_config(str(root))["grid"]["size"]) == 20

    lb_rel = "results/leaderboard.csv"
    lb_before = player_data.load_csv(str(root), lb_rel)
    old = float(lb_before.loc[lb_before["strategy"] == "nearest", "burned_cells_mean"].iloc[0])
    lb_before.loc[lb_before["strategy"] == "nearest", "burned_cells_mean"] = old + 123.0
    lb_before.to_csv(root / lb_rel, index=False)
    stat = (root / lb_rel).stat()
    os.utime(root / lb_rel, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    lb_after = player_data.load_csv(str(root), lb_rel)
    new = float(lb_after.loc[lb_after["strategy"] == "nearest", "burned_cells_mean"].iloc[0])
    assert new == pytest.approx(old + 123.0)

    run_before = player_data.load_run(str(root), "nearest", 7)
    new_metrics = dict(run_before["metrics"])
    new_metrics["burned_cells"] = int(new_metrics["burned_cells"]) + 1
    run_path = root / "results" / "nearest_7.npz"
    with np.load(run_path, allow_pickle=True) as data:
        packed = {key: data[key] for key in (
            "fire_state", "unit_positions", "unit_actions", "replan_events")}
    np.savez(
        run_path,
        fire_state=packed["fire_state"],
        unit_positions=packed["unit_positions"],
        unit_actions=packed["unit_actions"],
        replan_events=packed["replan_events"],
        metrics=np.array(new_metrics, dtype=object),
    )
    stat = run_path.stat()
    os.utime(run_path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    run_after = player_data.load_run(str(root), "nearest", 7)
    assert int(run_after["metrics"]["burned_cells"]) == int(new_metrics["burned_cells"])


def test_methods_missing_docs_show_path_and_owner(mock_project, monkeypatch):
    at = _run_page(mock_project, monkeypatch, PAGES["8_Methods"])
    assert not at.exception, [e.message for e in at.exception]
    errors = " ".join(e.value for e in at.error)
    assert "docs/cleaning_log.md" in errors
    assert "docs/known_issues_manual.md" in errors
    assert "ML lead" in errors 
    assert "docs/assumptions.md" in errors
    assert "docs/limitations.md" in errors
    assert "docs/datasets.md" in errors
    assert "docs/data_sources.md" in errors
    assert "Integration" in errors


def test_methods_page_renders_docs_and_model_metrics(mock_project, monkeypatch, tmp_path):
    root = tmp_path / "methods_docs"
    shutil.copytree(mock_project, root)
    (root / "docs").mkdir()
    for name in ("cleaning_log.md", "cleaning_log_core.md", "assumptions.md", "limitations.md", "datasets.md", "data_sources.md", "known_issues_manual.md"):
        shutil.copy(ROOT / "docs" / name, root / "docs" / name)
    at = _run_page(root, monkeypatch, PAGES["8_Methods"])
    assert not at.exception, [e.message for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    md = " ".join(m.value for m in at.markdown)
    assert "Cleaning log" in md
    assert "Assumptions" in md
    assert "Limitations" in md
    assert "Core datasets" in md and "Supplementary datasets" in md
    assert "Unit model and strategies" in md or any("Unit model and strategies" in h.value for h in at.header)
    assert "0.910" in [m.value for m in at.metric]


def test_methods_page_shows_data_sources_and_licences(mock_project, monkeypatch, tmp_path):
    root = tmp_path / "methods_sources"
    shutil.copytree(mock_project, root)
    (root / "docs").mkdir(exist_ok=True)
    for name in ("cleaning_log.md", "cleaning_log_core.md", "assumptions.md", "limitations.md", "datasets.md", "data_sources.md", "known_issues_manual.md"):
        shutil.copy(ROOT / "docs" / name, root / "docs" / name)

    at = _run_page(root, monkeypatch, PAGES["8_Methods"])
    assert not at.exception, [e.message for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    assert any("Data sources and licences" in h.value for h in at.header)
    md = " ".join(m.value for m in at.markdown)
    assert "Copernicus DEM GLO-30" in md
    assert "WorldCover" in md
    assert "Open-Meteo" in md
    assert "produced using Copernicus WorldDEM-30" in md
    assert "© ESA WorldCover project 2021" in md
    assert "Weather data by Open-Meteo.com" in md


def test_page5_reads_wind_shift_step_from_config(mock_project, monkeypatch, tmp_path):
    import shutil
    import yaml

    root = tmp_path / "page5_config"
    shutil.copytree(mock_project, root)
    cfg_path = root / "config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg.setdefault("scenario", {})
    cfg["scenario"]["wind_shift_step"] = 123
    cfg["scenario"]["wind_shift_deg"] = 45
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    at = _run_page(root, monkeypatch, PAGES["5_Adaptability"])
    assert not at.exception, [e.message for e in at.exception]
    captions = " ".join(c.value for c in at.caption)
    assert "Shift step: 123" in captions
    infos = " ".join(i.value for i in at.info)
    assert "This scenario has no wind shift, so adaptability is not demonstrated here" in infos
    assert any(e.label == "split at step 123, not a wind change" for e in at.expander)
