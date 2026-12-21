"""Negative tests for check_contract.py.

Each test copies the handover data to a temp folder, corrupts one item and
asserts that the checker fails with a clear message. A clean copy must pass
first, so a failure is caused by the corruption and not by broken data.
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from check_contract import build_report  # noqa: E402

PROC = Path("data") / "processed"
RES = Path("results")

OWNER_EXPECT = {
    "data/processed/risk_map.npy": "ML lead",
    "results/risk_7.npz": "Simulation engineer",
    "results/leaderboard.csv": "Agents lead",
    "results/sensitivity.csv": "Agents lead",
    "results/burn_prob_risk.npz": "Simulation engineer",
    "config.yaml": "Integration",
}


def copy_root(tmp_path, source, tag="case"):
    """Make a fresh copy of the handover files that the checker reads."""
    dst = tmp_path / tag
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy(source / "config.yaml", dst / "config.yaml")
    shutil.copytree(source / "data" / "processed", dst / PROC)
    shutil.copytree(source / "results", dst / RES)
    return dst


def failed(root):
    return [(name, detail) for name, status, detail in build_report(root).rows if status == "FAIL"]


_CLEAN_FAILS: dict[str, list] = {}


def clean_fails(source):
    """Checker FAIL rows for the unmodified mock. Checked once per session for speed."""
    key = str(source)
    if key not in _CLEAN_FAILS:
        _CLEAN_FAILS[key] = failed(source)
    return _CLEAN_FAILS[key]


def corrupt_and_fail(tmp_path, source, tag, corrupt):
    """Copy the clean data, prove the source passes, corrupt the copy, return the FAIL rows."""
    root = copy_root(tmp_path, source, tag)
    clean = clean_fails(source)  # every copy is made straight from this clean source
    assert not clean, f"clean copy must pass the checker: {clean}"
    corrupt(root)
    fails = failed(root)
    assert fails, f"checker wrongly passed the corrupted copy ({tag})"
    return fails


def load_run(root, name="risk_7.npz"):
    with np.load(root / RES / name, allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


def save_run(root, data, name="risk_7.npz"):
    np.savez(root / RES / name, **data)


def object_array(items):
    arr = np.empty(len(items), dtype=object)
    for i, item in enumerate(items):
        arr[i] = item
    return arr


# --------------------------------------------------------------------------
# Shape, dtype, range, values
# --------------------------------------------------------------------------
def test_checker_catches_bad_shape_dtype_and_range(tmp_path, mock_project):
    def bad_shape(root):
        a = np.load(root / PROC / "risk_map.npy")
        np.save(root / PROC / "risk_map.npy", a[:-1, :].astype(np.float32))

    def bad_dtype(root):
        a = np.load(root / PROC / "risk_map.npy")
        np.save(root / PROC / "risk_map.npy", a.astype(np.float64))

    def bad_range(root):
        a = np.load(root / PROC / "risk_map.npy").astype(np.float32)
        a[5, 5] = 1.5
        np.save(root / PROC / "risk_map.npy", a)

    for tag, fn in [("shape", bad_shape), ("dtype", bad_dtype), ("range", bad_range)]:
        fails = corrupt_and_fail(tmp_path, mock_project, tag, fn)
        assert any("risk_map.npy" in name for name, _ in fails), fails


def test_checker_catches_nan_inf_and_bad_values(tmp_path, mock_project):
    def nan_risk(root):
        a = np.load(root / PROC / "risk_map.npy").astype(np.float32)
        a[5, 5] = np.nan
        np.save(root / PROC / "risk_map.npy", a)

    def inf_elevation(root):
        a = np.load(root / PROC / "elevation.npy").astype(np.float32)
        a[0, 0] = np.inf
        np.save(root / PROC / "elevation.npy", a)

    def bad_fire_state(root):
        run = load_run(root)
        fs = run["fire_state"].copy()
        fs[10, 5, 5] = 4
        run["fire_state"] = fs
        save_run(root, run)

    fails = corrupt_and_fail(tmp_path, mock_project, "nan", nan_risk)
    assert any("risk_map.npy" in name and "nan" in detail.lower() for name, detail in fails), fails

    fails = corrupt_and_fail(tmp_path, mock_project, "inf", inf_elevation)
    assert any("elevation.npy" in name for name, _ in fails), fails

    fails = corrupt_and_fail(tmp_path, mock_project, "state", bad_fire_state)
    assert any("risk_7.npz" in name for name, _ in fails), fails


def test_checker_catches_missing_and_misspelt_files(tmp_path, mock_project):
    def missing(root):
        (root / PROC / "risk_map.npy").unlink()

    def misspelt(root):
        (root / RES / "risk_7.npz").rename(root / RES / "riskk_7.npz")

    fails = corrupt_and_fail(tmp_path, mock_project, "missing", missing)
    assert any("risk_map.npy" in name and "missing" in detail.lower() for name, detail in fails), fails

    fails = corrupt_and_fail(tmp_path, mock_project, "misspelt", misspelt)
    assert any("results/risk_7.npz" in name.replace("\\", "/") for name, _ in fails), fails


def test_checker_catches_wrong_step_count(tmp_path, mock_project):
    def short_run(root):
        run = load_run(root)
        run["fire_state"] = run["fire_state"][:-1]
        run["unit_positions"] = run["unit_positions"][:-1]
        save_run(root, run)

    fails = corrupt_and_fail(tmp_path, mock_project, "frames", short_run)
    assert any("risk_7.npz" in name and ("shape" in detail.lower() or "145" in detail) for name, detail in fails), fails


def test_checker_catches_out_of_grid_position(tmp_path, mock_project):
    def outside(root):
        run = load_run(root)
        up = run["unit_positions"].copy()
        up[3, 0, 0] = 64
        run["unit_positions"] = up
        save_run(root, run)

    fails = corrupt_and_fail(tmp_path, mock_project, "position", outside)
    assert any("risk_7.npz" in name and "unit_positions" in detail for name, detail in fails), fails


# --------------------------------------------------------------------------
# Fire state rules
# --------------------------------------------------------------------------
def test_checker_catches_reverted_burn_and_missing_ignition(tmp_path, mock_project):
    def no_ignition(root):
        run = load_run(root)
        fs = run["fire_state"].copy()
        fs[0] = 0
        run["fire_state"] = fs
        save_run(root, run)

    def reverted_burn(root):
        run = load_run(root)
        fs = run["fire_state"].copy()
        rr, cc = np.argwhere(fs[5] == 2)[0]
        fs[6:144, rr, cc] = 0  # burnt cell goes back to unburnt; final frame stays equal
        run["fire_state"] = fs
        save_run(root, run)

    fails = corrupt_and_fail(tmp_path, mock_project, "ignition", no_ignition)
    assert any("risk_7.npz" in name and ("ignition" in detail.lower() or "burning" in detail.lower())
               for name, detail in fails), fails

    fails = corrupt_and_fail(tmp_path, mock_project, "revert", reverted_burn)
    assert any("risk_7.npz" in name and ("revert" in detail.lower() or "un-burnt" in detail.lower()
                                         or "burnt" in detail.lower())
               for name, detail in fails), fails


# --------------------------------------------------------------------------
# Unit speed, timing and targets
# --------------------------------------------------------------------------
def test_checker_catches_path_cost_speed_violation(tmp_path, mock_project):
    """The path-cost rule (diagonal sqrt(2)) is enforced, not only cell counts."""
    root = copy_root(tmp_path, mock_project, "path_cost")
    assert not clean_fails(mock_project)
    cfg = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    cfg["units"]["speed_cells_per_step"] = 0.5
    (root / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    fails = failed(root)
    assert any("risk_7.npz" in name and ("speed" in detail.lower() or "path cost" in detail.lower())
               for name, detail in fails), fails


def test_path_cost_rules_match_between_checker_and_fireline(monkeypatch):
    """Same inputs through both cost rules: 3 straight OK, 2 diagonal OK, 3 diagonal rejected."""
    import check_contract

    monkeypatch.syspath_prepend(str(ROOT.parent))
    from fireline.sim.units import _octile

    speed = 3.0
    cases = [
        ((0, 3), True, "3 straight"),
        ((2, 2), True, "2 diagonal"),
        ((3, 3), False, "3 diagonal"),
    ]
    for (dr, dc), expected_ok, label in cases:
        checker_cost = check_contract.path_cost_cells(dr, dc)
        fireline_cost = _octile(0, 0, dr, dc)
        assert checker_cost == pytest.approx(fireline_cost), label
        assert (checker_cost <= speed + 1e-9) is expected_ok, (
            f"{label}: checker cost {checker_cost:.3f} with speed {speed}")
        assert (fireline_cost <= speed + 1e-9) is expected_ok, (
            f"{label}: fireline cost {fireline_cost:.3f} with speed {speed}")


def test_checker_catches_unit_teleport_and_speed_violation(tmp_path, mock_project):
    def teleport(root):
        run = load_run(root)
        up = run["unit_positions"].copy()
        size = run["fire_state"].shape[1]
        pos = int(up[10, 0, 1])
        up[10, 0, 1] = pos + 3 if pos + 3 <= size - 1 else pos - 3
        run["unit_positions"] = up
        save_run(root, run)

    def move_too_far(root):
        run = load_run(root)
        actions = [dict(a) for a in run["unit_actions"]]
        idx = next(i for i, a in enumerate(actions) if a["action"] == "move")
        extra = 10000.0
        actions[idx]["distance"] = float(actions[idx]["distance"]) + extra
        run["unit_actions"] = object_array(actions)
        metrics = dict(run["metrics"].item())
        metrics["distance"] = float(metrics["distance"]) + extra
        run["metrics"] = np.array(metrics, dtype=object)
        save_run(root, run)

    def wrong_target(root):
        run = load_run(root)
        actions = [dict(a) for a in run["unit_actions"]]
        idx = next(i for i, a in enumerate(actions) if a["action"] == "move")
        actions[idx]["target"] = [0, 0]
        run["unit_actions"] = object_array(actions)
        save_run(root, run)

    fails = corrupt_and_fail(tmp_path, mock_project, "teleport", teleport)
    assert any("risk_7.npz" in name and ("speed" in detail.lower() or "move" in detail.lower()
                                         or "chebyshev" in detail.lower())
               for name, detail in fails), fails

    fails = corrupt_and_fail(tmp_path, mock_project, "distance", move_too_far)
    assert any("risk_7.npz" in name for name, _ in fails), fails

    fails = corrupt_and_fail(tmp_path, mock_project, "target", wrong_target)
    assert any("risk_7.npz" in name and "target" in detail.lower() for name, detail in fails), fails


# --------------------------------------------------------------------------
# Summary files
# --------------------------------------------------------------------------
def test_checker_catches_wrong_leaderboard_and_sensitivity_values(tmp_path, mock_project):
    def mean_wrong(root):
        path = root / RES / "leaderboard.csv"
        df = pd.read_csv(path)
        df.loc[df["strategy"] == "nearest", "burned_cells_mean"] = 99999.0
        df.to_csv(path, index=False)

    def std_wrong(root):
        path = root / RES / "leaderboard.csv"
        df = pd.read_csv(path)
        df.loc[df["strategy"] == "none", "burned_cells_std"] = 0.0
        df.to_csv(path, index=False)

    def sensitivity_wrong(root):
        path = root / RES / "sensitivity.csv"
        df = pd.read_csv(path)
        df.loc[6, "mean_burned"] = 5000.0
        df.loc[6, "ci_low"] = 0.0
        df.loc[6, "ci_high"] = 6000.0
        df.to_csv(path, index=False)

    def ordering_wrong(root):
        # none is still worst and risk_firebreak still best, but nearest and risk swap.
        path = root / RES / "leaderboard.csv"
        df = pd.read_csv(path)
        mask_n, mask_r = df["strategy"] == "nearest", df["strategy"] == "risk"
        df.loc[mask_n, "burned_cells_mean"] = 500.0
        df.loc[mask_r, "burned_cells_mean"] = 900.0
        df.to_csv(path, index=False)

    def sensitivity_trend_wrong(root):
        # Row 6 is nearest, n_units=2 (mean 914). Make n_units=3 (row 7, mean 856) higher.
        path = root / RES / "sensitivity.csv"
        df = pd.read_csv(path)
        df.loc[7, "mean_burned"] = 1500.0
        df.loc[7, "ci_low"] = 0.0
        df.loc[7, "ci_high"] = 2500.0
        df.to_csv(path, index=False)

    fails = corrupt_and_fail(tmp_path, mock_project, "lb_mean", mean_wrong)
    assert any("leaderboard.csv" in name for name, _ in fails), fails

    fails = corrupt_and_fail(tmp_path, mock_project, "lb_std", std_wrong)
    assert any("leaderboard.csv" in name for name, _ in fails), fails

    fails = corrupt_and_fail(tmp_path, mock_project, "sens", sensitivity_wrong)
    assert any("sensitivity.csv" in name for name, _ in fails), fails

    fails = corrupt_and_fail(tmp_path, mock_project, "order", ordering_wrong)
    assert any("leaderboard.csv" in name for name, _ in fails), fails

    fails = corrupt_and_fail(tmp_path, mock_project, "sens_trend", sensitivity_trend_wrong)
    assert any("sensitivity.csv" in name for name, _ in fails), fails


# --------------------------------------------------------------------------
# Missing file names path and owner
# --------------------------------------------------------------------------
def test_checker_names_missing_file_and_owner(tmp_path, mock_project):
    missing_files = [
        "data/processed/risk_map.npy",
        "results/risk_7.npz",
        "results/leaderboard.csv",
        "results/sensitivity.csv",
        "results/burn_prob_risk.npz",
        "config.yaml",
    ]
    for i, rel in enumerate(missing_files):
        root = copy_root(tmp_path, mock_project, f"owner_{i}")
        (root / rel).unlink()
        fails = failed(root)
        assert fails, f"checker passed when {rel} was missing"
        hits = [(name, detail) for name, detail in fails if name.replace("\\", "/") == rel]
        assert hits, f"no FAIL row named {rel}: {fails}"
        name, detail = hits[0]
        assert "missing" in detail.lower(), f"{rel}: detail does not say missing: {detail}"
        role = OWNER_EXPECT[rel]
        assert role.lower() in detail.lower(), f"{rel}: owner {role!r} not in detail: {detail}"
        assert "owner" in detail.lower(), f"{rel}: detail does not label the owner: {detail}"
