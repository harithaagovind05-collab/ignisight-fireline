"""Config-driven behaviour tests.

Numbers come from config.yaml (never hard-coded), the mock respects
sensitivity.seeds, and run_all.py has the right exit codes.
"""
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import tokenize
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from check_contract import build_report  # noqa: E402
from mock.make_mock import STRATEGIES, build_all, load_config, make_model_metrics, simulate  # noqa: E402
import run_all  # noqa: E402

FORBIDDEN_LITERALS = {"64", "144", "145", "100"}


def copy_root(tmp_path, source, tag="case"):
    dst = tmp_path / tag
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy(source / "config.yaml", dst / "config.yaml")
    shutil.copytree(source / "data" / "processed", dst / "data" / "processed")
    shutil.copytree(source / "results", dst / "results")
    return dst


def load_cfg(root):
    return yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))


def save_cfg(root, cfg):
    (root / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


def failed(root):
    return [(name, detail) for name, status, detail in build_report(root).rows if status == "FAIL"]


def small_config(tmp_path, **changes):
    """Small, fast config for mock tests. Same structure as config.yaml."""
    cfg = load_config(ROOT)
    cfg = copy.deepcopy(cfg)
    cfg.setdefault("paths", {})
    cfg["paths"]["mock_processed"] = "data/processed"
    cfg["paths"]["mock_results"] = "results"
    cfg["grid"]["size"] = 16
    cfg["time"]["n_steps"] = 24
    cfg["runs"]["seeds"] = [7, 13, 21]
    cfg["monte_carlo"]["runs"] = 2
    cfg["monte_carlo"]["snapshot_every"] = 6
    cfg["sensitivity"]["n_units"] = [1, 2, 3]
    cfg["sensitivity"]["seeds"] = 3
    cfg["mock"]["ignition"] = [4, 12]
    cfg["mock"]["fire_jump_cells"] = 4
    cfg["units"]["start_position"] = [14, 2]
    cfg["wind"]["shift_step"] = 12
    cfg["wind"]["shift_ramp_steps"] = 2
    for dotted, value in changes.items():
        section, key = dotted.split(".")
        cfg[section][key] = value
    root = tmp_path / "small"
    root.mkdir(parents=True, exist_ok=True)
    save_cfg(root, cfg)
    return root


# --------------------------------------------------------------------------
# Checker reads config.yaml
# --------------------------------------------------------------------------
def test_checker_uses_grid_size_and_steps_from_config(tmp_path, mock_project):
    base_cfg = load_cfg(mock_project)

    def change(tag, section, key, value):
        root = copy_root(tmp_path, mock_project, tag)
        assert not failed(root)
        cfg = load_cfg(root)
        cfg[section][key] = value
        save_cfg(root, cfg)
        return failed(root)

    new_size = int(base_cfg["grid"]["size"]) * 2
    fails = change("grid", "grid", "size", new_size)
    assert any("elevation.npy" in name and str(new_size) in detail for name, detail in fails), fails

    new_steps = int(base_cfg["time"]["n_steps"]) + 1
    fails = change("steps", "time", "n_steps", new_steps)
    assert any("wind_schedule.npy" in name and str(new_steps) in detail for name, detail in fails), fails

    base_units = int(base_cfg["units"]["n_units"])
    new_units = base_units - 1 if base_units > 1 else base_units + 1
    fails = change("units", "units", "n_units", new_units)
    want_shape = f"({int(base_cfg['time']['n_steps']) + 1}, {new_units}, 2)"
    assert any("risk_7.npz" in name and want_shape in detail for name, detail in fails), fails


def test_mock_has_no_hard_coded_run_parameters(tmp_path):
    for rel in ("mock/make_mock.py", "check_contract.py", "run_all.py"):
        # grid/time/cell numbers must come from config.yaml, not literals
        src = (ROOT / rel).read_text(encoding="utf-8")
        found = []
        for tok in tokenize.generate_tokens(StringIO(src).readline):
            if tok.type == tokenize.NUMBER and tok.string in FORBIDDEN_LITERALS:
                found.append((tok.start[0], tok.string))
        assert not found, f"{rel} has hard-coded grid/time/cell numbers: {found}"

    # The mock must follow config shapes, not 64 x 64 / 144 steps.
    root = small_config(tmp_path)
    build_all(root)
    risk = np.load(root / "data" / "processed" / "risk_map.npy")
    wind = np.load(root / "data" / "processed" / "wind_schedule.npy")
    with np.load(root / "results" / "none_7.npz", allow_pickle=True) as z:
        fs = z["fire_state"]
    with np.load(root / "results" / "burn_prob_none.npz") as z:
        steps = z["snapshot_steps"]
        bp = z["burn_prob"]
    assert risk.shape == (16, 16)
    assert wind.shape == (24, 2)
    assert fs.shape == (25, 16, 16)
    assert steps.tolist() == [0, 6, 12, 18, 24]
    assert bp.shape == (5, 16, 16)
    for strategy in STRATEGIES:
        for seed in (7, 13, 21):
            assert (root / "results" / f"{strategy}_{seed}.npz").exists()

    # precision and recall must come from the confusion matrix.
    m = make_model_metrics()
    (tn, fp), (fn, tp) = m["confusion_matrix"]
    assert m["precision"] == pytest.approx(round(tp / (tp + fp), 3))
    assert m["recall"] == pytest.approx(round(tp / (tp + fn), 3))


def test_mock_has_no_absolute_paths():
    pattern = re.compile(r"(?:[A-Za-z]:\\\\|[A-Za-z]:/|/Users/|/home/)")
    files = [ROOT / "check_contract.py", ROOT / "run_all.py", ROOT / "config.yaml"]
    files += sorted((ROOT / "mock").glob("*.py"))
    files += sorted((ROOT / "app").rglob("*.py"))
    hits = []
    for path in files:
        text = path.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(text.splitlines(), 1):
            if pattern.search(line):
                hits.append(f"{path.relative_to(ROOT)}:{lineno}: {line.strip()}")
    assert not hits, f"absolute paths found: {hits}"


# --------------------------------------------------------------------------
# sensitivity.seeds from config
# --------------------------------------------------------------------------
def test_mock_sensitivity_seeds_from_config(tmp_path):
    # Too few seeds: must raise a clear error, not silently use 2 seeds.
    bad = small_config(tmp_path / "bad_one", **{"sensitivity.seeds": 1})
    with pytest.raises(ValueError, match="(?i)sensitivity"):
        build_all(bad)

    # More seeds than runs.seeds: must raise a clear error.
    bad = small_config(tmp_path / "bad_many", **{"sensitivity.seeds": 4})
    with pytest.raises(ValueError, match="(?i)sensitivity"):
        build_all(bad)

    # Valid seeds: the sweep uses exactly sensitivity.seeds seeds.
    root = small_config(tmp_path / "good")
    build_all(root)
    cfg = load_config(root)
    seeds = [int(s) for s in cfg["runs"]["seeds"][: int(cfg["sensitivity"]["seeds"])]]
    layers = {}
    for name in ("elevation", "slope", "vegetation", "moisture", "risk_map"):
        layers[name] = np.load(root / "data" / "processed" / f"{name}.npy")
    wind = np.load(root / "data" / "processed" / "wind_schedule.npy")
    sens = pd.read_csv(root / "results" / "sensitivity.csv")
    assert len(sens) == len(STRATEGIES) * len(cfg["sensitivity"]["n_units"])
    for _, row in sens.iterrows():
        strategy = row["strategy"]
        nu = int(row["n_units"])
        burns = [
            simulate(layers, wind, cfg, strategy, seed, n_units=nu, record=False)["metrics"]["burned_cells"]
            for seed in seeds
        ]
        assert float(row["mean_burned"]) == pytest.approx(float(np.mean(burns)), abs=0.01), (
            f"{strategy} n_units={nu}: mean_burned {row['mean_burned']} != mean over {len(seeds)} seeds {burns}")


# --------------------------------------------------------------------------
# run_all.py exit codes
# --------------------------------------------------------------------------
def make_project(tmp_path, mock_project):
    proj = tmp_path / "proj"
    proj.mkdir(parents=True, exist_ok=True)
    for name in ("run_all.py", "check_contract.py"):
        shutil.copy(ROOT / name, proj / name)
    shutil.copy(mock_project / "config.yaml", proj / "config.yaml")
    shutil.copytree(ROOT / "mock", proj / "mock", ignore=shutil.ignore_patterns("__pycache__"))
    (proj / "tests").mkdir(exist_ok=True)
    return proj


def run_project(proj, in_test=True):
    env = dict(os.environ)
    env.pop("FIRELINE_FULL_SIZE", None)
    if in_test:
        env["FIRELINE_IN_TEST"] = "1"  # recursion guard: run_all skips its pytest step
    else:
        env.pop("FIRELINE_IN_TEST", None)
    return subprocess.run(
        [sys.executable, str(proj / "run_all.py"), "--mock"],
        cwd=proj, capture_output=True, text=True, timeout=180, env=env,
    )


def test_run_all_exit_codes(tmp_path, mock_project, monkeypatch):
    # Not wired yet -> exit code 2.
    assert run_all.main([]) == 2

    proj = make_project(tmp_path, mock_project)
    (proj / "tests" / "test_smoke.py").write_text("def test_smoke():\n    assert True\n", encoding="utf-8")

    # Success: mock build and contract check pass; the pytest step is skipped by the
    # recursion guard -> exit 0 (real subprocess, so the CLI exit code is tested).
    ok = run_project(proj)
    assert ok.returncode == 0, f"run_all --mock failed:\n{ok.stdout}\n{ok.stderr}"
    assert "passed" in (ok.stdout + ok.stderr).lower(), (
        f"run_all --mock did not report checker results:\n{ok.stdout}\n{ok.stderr}")
    assert "pytest step skipped" in (ok.stdout + ok.stderr).lower(), (
        f"FIRELINE_IN_TEST=1 did not skip the pytest step:\n{ok.stdout}\n{ok.stderr}")

    # Contract check fails -> non-zero exit. Call run_all.main in-process with a
    # stubbed checker and mock build (same gate code, no extra Python start-up;
    # the real build + checker run is already tested by the subprocess above).
    import check_contract as check_module
    import mock.make_mock as mock_module
    original_check_main = check_module.main
    original_build = mock_module.build_all

    def fake_check(argv=None):
        print("TOTAL: 1 checks, 0 passed, 1 failed")
        return 1

    monkeypatch.setattr(run_all, "ROOT", proj)
    monkeypatch.setattr(check_module, "main", fake_check)
    monkeypatch.setattr(mock_module, "build_all", lambda root=None: None)
    monkeypatch.setenv("FIRELINE_IN_TEST", "1")
    bad_check_code = run_all.main(["--mock"])
    assert bad_check_code != 0, "run_all --mock passed with a failing checker"

    # Tests fail -> non-zero exit. Run without FIRELINE_IN_TEST so run_all runs pytest.
    # The temp project has only a tiny smoke test, so there is no recursion.
    monkeypatch.setattr(check_module, "main", lambda argv=None: 0)
    monkeypatch.delenv("FIRELINE_IN_TEST", raising=False)
    (proj / "tests" / "test_smoke.py").write_text("def test_smoke():\n    assert False\n", encoding="utf-8")
    bad_tests_code = run_all.main(["--mock"])
    assert bad_tests_code != 0, "run_all --mock passed with failing tests"
    monkeypatch.setattr(check_module, "main", original_check_main)
    monkeypatch.setattr(mock_module, "build_all", original_build)


def test_run_all_real_writes_flag_under_data_real_not_mock(tmp_path, monkeypatch):
    root = tmp_path / "real_project"
    (root / "results").mkdir(parents=True)
    (root / "results" / "data_source.json").write_text(
        json.dumps({"source": "mock"}), encoding="utf-8")
    rows = [
        {"item": "data_real/processed/model_metrics.json", "found": False,
         "passes": "-", "owner": "ML lead", "detail": "file missing"},
        {"item": "results_real/leaderboard.csv", "found": True,
         "passes": "yes", "owner": "Agents lead", "detail": ""},
    ]

    def fake_adapters(r):
        real_dir = Path(r) / "data_real"
        real_dir.mkdir(parents=True, exist_ok=True)
        (real_dir / "data_source.json").write_text(
            json.dumps({"source": "real", "missing": ["data_real/processed/model_metrics.json"]}),
            encoding="utf-8")
        return {"rows": rows, "missing": ["data_real/processed/model_metrics.json"]}

    monkeypatch.setattr(run_all, "ROOT", root)
    monkeypatch.setattr(run_all, "run_real_adapters", fake_adapters)
    monkeypatch.setattr(run_all, "print_coverage", lambda rows: None)
    import check_contract as check_module
    monkeypatch.setattr(check_module, "main", lambda argv=None: 2)
    assert run_all.main(["--real"]) == 2

    flag = json.loads((root / "data_real" / "data_source.json").read_text(encoding="utf-8"))
    assert flag["source"] == "real"
    assert "data_real/processed/model_metrics.json" in flag["missing"]
    mock_flag = json.loads((root / "results" / "data_source.json").read_text(encoding="utf-8"))
    assert mock_flag == {"source": "mock"}

    done_rows = [{"item": "data_real/processed/elevation.npy", "found": True,
                  "passes": "yes", "owner": "ML lead", "detail": ""}]
    monkeypatch.setattr(run_all, "run_real_adapters", lambda r: {"rows": done_rows, "missing": []})
    monkeypatch.setattr(check_module, "main", lambda argv=None: 0)
    assert run_all.main(["--real"]) == 0
    assert json.loads((root / "results" / "data_source.json").read_text(encoding="utf-8")) == {"source": "mock"}
