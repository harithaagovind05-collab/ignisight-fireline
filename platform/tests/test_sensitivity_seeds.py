"""Tests for the relaxed sensitivity seed rule (subset, balance, all-row stats)."""
from __future__ import annotations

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

import check_contract  # noqa: E402
from check_contract import _sensitivity_stats, build_report, check_sensitivity  # noqa: E402

PAGE6 = ROOT / "app" / "pages" / "6_Sensitivity.py"


def _copy(mock_project, tmp_path, name):
    root = tmp_path / name
    shutil.copytree(mock_project, root)
    return root


def _cfg(root):
    return yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))


def _write_cfg(root, cfg):
    (root / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


def _cells(raw):
    return sorted((str(s), int(n)) for s, n in raw[["strategy", "n_units"]].drop_duplicates().itertuples(index=False, name=None))


def _write_sens(root, seed_lists, value_fn):
    """Write sensitivity_runs.csv and matching sensitivity.csv over all rows."""
    raw_path = root / "results" / "sensitivity_runs.csv"
    old = pd.read_csv(raw_path)
    cells = _cells(old)
    rows = []
    for ci, (strategy, nu) in enumerate(cells):
        for j, seed in enumerate(seed_lists[(strategy, nu)] if isinstance(seed_lists, dict) else seed_lists):
            rows.append({"strategy": strategy, "n_units": nu, "seed": int(seed),
                         "burned_cells": int(value_fn(ci, strategy, nu, j, seed))})
    raw = pd.DataFrame(rows, columns=check_contract.SENSITIVITY_RUNS_COLS)
    raw.to_csv(raw_path, index=False)
    cfg = _cfg(root)
    conf = float(cfg["sensitivity"]["confidence"])
    out = []
    for strategy, nu in cells:
        vals = raw[(raw["strategy"] == strategy) & (raw["n_units"] == nu)]["burned_cells"].to_numpy(float)
        mean, lo, hi = _sensitivity_stats(vals, conf)
        out.append({"strategy": strategy, "n_units": nu,
                    "mean_burned": mean, "ci_low": lo, "ci_high": hi})
    pd.DataFrame(out, columns=check_contract.SENSITIVITY_COLS).to_csv(
        root / "results" / "sensitivity.csv", index=False)
    return raw


def _run_check(root):
    cfg = _cfg(root)
    return check_sensitivity(root / "results", cfg, root=root)()


def test_five_seeds_pass(tmp_path, mock_project):
    root = _copy(mock_project, tmp_path, "five")
    cfg = _cfg(root)
    cfg["runs"]["seeds"] = [7, 42, 101, 202, 303]
    cfg["sensitivity"]["seeds"] = 5
    _write_cfg(root, cfg)
    _write_sens(root, cfg["runs"]["seeds"], lambda ci, s, nu, j, seed: 1000 + ci * 50 + j * 10)
    detail = _run_check(root)
    assert "5 seeds per cell" in detail


def test_twenty_seeds_pass_with_extra_seeds(tmp_path, mock_project):
    root = _copy(mock_project, tmp_path, "twenty")
    extra = list(range(1000, 1018))
    seeds = [7, 42] + extra  # config seeds 7, 42 are a subset
    _write_sens(root, seeds, lambda ci, s, nu, j, seed: 1000 + ci * 50 + j * 37)
    detail = _run_check(root)
    assert "20 seeds per cell" in detail


def test_config_seed_missing_from_file_fails(tmp_path, mock_project):
    root = _copy(mock_project, tmp_path, "missing")
    raw = pd.read_csv(root / "results" / "sensitivity_runs.csv")
    raw = raw[raw["seed"] != 42]
    raw.to_csv(root / "results" / "sensitivity_runs.csv", index=False)
    with pytest.raises(AssertionError) as exc:
        _run_check(root)
    msg = str(exc.value)
    assert "missing config seeds [42]" in msg, msg
    assert "n_units=1" in msg


def test_unbalanced_seed_sets_fail(tmp_path, mock_project):
    root = _copy(mock_project, tmp_path, "unbalanced")
    raw = pd.read_csv(root / "results" / "sensitivity_runs.csv")
    raw = raw[~((raw["strategy"] == "none") & (raw["n_units"] == 1) & (raw["seed"] == 42))]
    raw.to_csv(root / "results" / "sensitivity_runs.csv", index=False)
    with pytest.raises(AssertionError) as exc:
        _run_check(root)
    msg = str(exc.value)
    assert "none n_units=1" in msg, msg
    assert "missing seeds [42]" in msg, msg


def test_duplicate_row_fails(tmp_path, mock_project):
    root = _copy(mock_project, tmp_path, "dup")
    raw = pd.read_csv(root / "results" / "sensitivity_runs.csv")
    dup = raw.iloc[[0]].copy()
    pd.concat([raw, dup], ignore_index=True).to_csv(
        root / "results" / "sensitivity_runs.csv", index=False)
    with pytest.raises(AssertionError) as exc:
        _run_check(root)
    msg = str(exc.value)
    assert "duplicate" in msg.lower(), msg
    assert "none n_units=1 seed=7" in msg, msg


def test_wrong_mean_over_twenty_seeds_fails(tmp_path, mock_project):
    root = _copy(mock_project, tmp_path, "wrongmean")
    subset = {7, 42}
    extra = list(range(1000, 1018))
    seeds = [7, 42] + extra
    raw = _write_sens(root, seeds, lambda ci, s, nu, j, seed: 1000 + ci * 50 + j * 37)
    subset_vals = raw[(raw["strategy"] == "none") & (raw["n_units"] == 1)
                      & (raw["seed"].isin(subset))]["burned_cells"].to_numpy(float)
    wrong = float(np.mean(subset_vals))
    full_vals = raw[(raw["strategy"] == "none") & (raw["n_units"] == 1)]["burned_cells"].to_numpy(float)
    assert abs(wrong - float(np.mean(full_vals))) > 1.0
    path = root / "results" / "sensitivity.csv"
    sens = pd.read_csv(path)
    mask = (sens["strategy"] == "none") & (sens["n_units"] == 1)
    sens.loc[mask, "mean_burned"] = wrong
    sens.loc[mask, "ci_low"] = 0.0
    sens.loc[mask, "ci_high"] = 1e6
    sens.to_csv(path, index=False)
    with pytest.raises(AssertionError) as exc:
        _run_check(root)
    msg = str(exc.value)
    assert "mean_burned" in msg and "over all rows" in msg, msg


def test_page6_shows_seed_count_and_leaderboard_note(tmp_path, mock_project, monkeypatch):
    root = _copy(mock_project, tmp_path, "page6")
    seeds = [7, 42] + list(range(1000, 1018))
    _write_sens(root, seeds, lambda ci, s, nu, j, seed: 1000 + ci * 50 + j * 37)
    monkeypatch.setenv("FIRELINE_ROOT", str(root))
    at = AppTest.from_file(str(PAGE6), default_timeout=30).run()
    assert not at.exception, [e.message for e in at.exception]
    captions = " ".join(c.value for c in at.caption)
    assert "20 seeds per cell" in captions, captions
    assert "leaderboard uses" in captions and "2 seeds per row" in captions, captions
    assert "sensitivity uses 20 seeds per cell" in captions, captions


def test_known_issues_report_names_seed_count(mock_project, tmp_path, capsys):
    gen = tmp_path / "known_issues.md"
    code = check_contract.main(["--root", str(mock_project), "--mock",
                                "--write-known-issues", str(gen)])
    assert code == 0
    out = capsys.readouterr().out
    assert "Seeds per cell in sensitivity_runs.csv: 2" in out, out
    text = gen.read_text(encoding="utf-8")
    assert "Seeds per cell in sensitivity_runs.csv: 2" in text, text
    rep = build_report(mock_project)
    sens_rows = [d for n, s, d in rep.rows if n.endswith("sensitivity.csv")]
    assert sens_rows and "2 seeds per cell" in sens_rows[0], rep.rows
    assert rep.meta["sensitivity_seeds"] == 2
