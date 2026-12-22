"""Mock data sanity tests.

These tests check the mock handover data against the rules of the contract.
They build the mock once into a temp folder (the repo files are not touched).
"""
import hashlib
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mock.make_mock import STRATEGIES, build_all, load_config  # noqa: E402
from src.data.core_units import unit_rules  # noqa: E402


def file_hashes(root):
    out = {}
    for folder in (root / "data" / "processed", root / "results"):
        for p in sorted(folder.glob("*")):
            if p.suffix in (".npz", ".npy", ".csv", ".json"):
                out[f"{folder.name}/{p.name}"] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def load_run(root, strategy, seed):
    with np.load(root / "results" / f"{strategy}_{seed}.npz", allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


def move_distance(a, b):
    """Engine distance in cells: 1 per orthogonal step, sqrt(2) per diagonal step."""
    dr = abs(int(a[0]) - int(b[0]))
    dc = abs(int(a[1]) - int(b[1]))
    return min(dr, dc) * math.sqrt(2.0) + (max(dr, dc) - min(dr, dc))


def chebyshev(a, b):
    """Chebyshev distance in cells: max(|dr|, |dc|)."""
    return max(abs(int(a[0]) - int(b[0])), abs(int(a[1]) - int(b[1])))


def test_mock_is_deterministic_across_rebuilds(mock_project, tmp_path):
    second = tmp_path / "second_build"
    second.mkdir(parents=True, exist_ok=True)
    (second / "config.yaml").write_text(
        (mock_project / "config.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    build_all(second)
    h1 = file_hashes(mock_project)
    h2 = file_hashes(second)
    assert set(h1) == set(h2)
    changed = [k for k in h1 if h1[k] != h2[k]]
    assert not changed, f"mock output differs between two builds: {changed}"


def test_different_seeds_give_different_burns(mock_project):
    cfg = load_config(mock_project)
    seeds = [int(s) for s in cfg["runs"]["seeds"]]
    for strategy in STRATEGIES:
        burns = [load_run(mock_project, strategy, s)["metrics"].item()["burned_cells"] for s in seeds]
        assert len(set(burns)) > 1, f"{strategy}: all seeds give the same burned_cells {burns}"


def test_burnt_cells_never_revert_and_count_never_drops(mock_project):
    cfg = load_config(mock_project)
    for strategy in STRATEGIES:
        for seed in cfg["runs"]["seeds"]:
            run = load_run(mock_project, strategy, seed)
            fs = run["fire_state"]
            assert int((fs[0] == 1).sum()) > 0, f"{strategy}_{seed}: fire_state[0] has no burning cell"
            assert int((fs[0] == 2).sum()) == 0 and int((fs[0] == 3).sum()) == 0, \
                f"{strategy}_{seed}: fire_state[0] has burnt or protected cells"
            reverted = (fs[:-1] == 2) & (fs[1:] != 2)
            assert int(reverted.sum()) == 0, f"{strategy}_{seed}: burnt cells reverted to non-burnt"
            counts = (fs == 2).sum(axis=(1, 2))
            assert (np.diff(counts) >= 0).all(), f"{strategy}_{seed}: burnt cell count dropped"


def test_units_respect_speed_limit_from_config(mock_project):
    cfg = load_config(mock_project)
    cell_m = float(cfg["grid"]["cell_size_m"])
    for strategy in STRATEGIES:
        for seed in cfg["runs"]["seeds"]:
            run = load_run(mock_project, strategy, seed)
            up = run["unit_positions"]
            actions = list(run["unit_actions"])
            metrics = run["metrics"].item()
            rules = unit_rules(cfg, up.shape[1])
            budgets = [int(math.floor(r["speed_cells_per_step"] + 1e-9)) for r in rules]
            for t in range(up.shape[0] - 1):
                for k in range(up.shape[1]):
                    moved_cells = chebyshev(up[t, k], up[t + 1, k])
                    assert moved_cells <= budgets[k], (
                        f"{strategy}_{seed}: unit {k} moved {moved_cells} cells in one step "
                        f"(limit floor({rules[k]['speed_cells_per_step']})={budgets[k]})")

            total = 0.0
            for a in actions:
                t, k = int(a["step"]), int(a["unit_id"])
                moved = move_distance(up[t, k], up[t + 1, k])
                if a["action"] == "move":
                    expect = moved * cell_m
                    assert abs(float(a["distance"]) - expect) <= 0.01, (
                        f"{strategy}_{seed}: move distance {a['distance']} != {moved:.3f} cells * "
                        f"{cell_m} m = {expect}")
                    assert chebyshev(up[t, k], up[t + 1, k]) <= budgets[k]
                    total += float(a["distance"])
                else:
                    assert float(a["distance"]) == 0.0
                    assert moved == 0, f"{strategy}_{seed}: {a['action']} moved the unit"
            assert abs(float(metrics["distance"]) - total) <= 0.5, (
                f"{strategy}_{seed}: metrics.distance {metrics['distance']} != sum of action distances {total:.1f}")


def test_mock_actions_respect_config_cooldown_for_every_strategy(mock_project):
    cfg = load_config(mock_project)
    cooldowns = [int(r["cooldown_steps"]) for r in unit_rules(cfg)]
    for strategy in STRATEGIES:
        for seed in cfg["runs"]["seeds"]:
            run = load_run(mock_project, strategy, seed)
            last_by_unit = {}
            for a in run["unit_actions"]:
                if a["action"] not in ("suppress", "firebreak"):
                    continue
                uid, step = int(a["unit_id"]), int(a["step"])
                cooldown = cooldowns[uid]
                if uid in last_by_unit:
                    assert step - last_by_unit[uid] > cooldown, (
                        f"{strategy}_{seed}: unit {uid} acted at steps "
                        f"{last_by_unit[uid]} and {step} with cooldown {cooldown}")
                last_by_unit[uid] = step


def test_move_target_and_step_rule(mock_project):
    cfg = load_config(mock_project)
    cell_m = float(cfg["grid"]["cell_size_m"])
    for strategy in STRATEGIES:
        for seed in cfg["runs"]["seeds"]:
            run = load_run(mock_project, strategy, seed)
            up = run["unit_positions"]
            budgets = [int(math.floor(r["speed_cells_per_step"] + 1e-9))
                       for r in unit_rules(cfg, up.shape[1])]
            for a in run["unit_actions"]:
                if a["action"] != "move":
                    continue
                t, k = int(a["step"]), int(a["unit_id"])
                before, after = up[t, k], up[t + 1, k]
                target = a["target"]
                assert chebyshev(before, after) <= budgets[k], (
                    f"{strategy}_{seed}: unit {k} moved {chebyshev(before, after)} cells in one step")
                assert chebyshev(after, target) <= chebyshev(before, target), (
                    f"{strategy}_{seed}: move ends farther from target {target}: "
                    f"{before.tolist()} -> {after.tolist()}")
                assert abs(float(a["distance"]) - move_distance(before, after) * cell_m) <= 0.01


def test_mock_strategy_ordering_none_nearest_risk_firebreak(mock_project):
    cfg = load_config(mock_project)
    lb = pd.read_csv(mock_project / "results" / "leaderboard.csv").set_index("strategy")
    means = [float(lb.loc[s, "burned_cells_mean"]) for s in STRATEGIES]
    assert means == sorted(means, reverse=True), f"leaderboard order is not none >= nearest >= risk >= risk_firebreak: {means}"
    assert means[0] > means[-1], f"no strategy saves burned area: {means}"

    sens = pd.read_csv(mock_project / "results" / "sensitivity.csv")
    for strategy in STRATEGIES:
        rows = sens[sens["strategy"] == strategy].sort_values("n_units")
        assert len(rows) == len(cfg["sensitivity"]["n_units"])
        vals = rows["mean_burned"].to_numpy(dtype=float)
        assert (np.diff(vals) <= 1e-9).all(), f"{strategy}: mean_burned does not fall as n_units rises: {vals.tolist()}"
    # At the default unit count, the sweep must match the leaderboard.
    n_units = int(cfg["units"]["n_units"])
    for strategy in STRATEGIES:
        row = sens[(sens["strategy"] == strategy) & (sens["n_units"] == n_units)]
        assert len(row) == 1
        assert abs(float(row["mean_burned"].iloc[0]) - float(lb.loc[strategy, "burned_cells_mean"])) <= 0.01


def test_leaderboard_matches_run_files_and_headline_percent(mock_project):
    cfg = load_config(mock_project)
    seeds = [int(s) for s in cfg["runs"]["seeds"]]
    lb = pd.read_csv(mock_project / "results" / "leaderboard.csv").set_index("strategy")
    recomp = {}
    for strategy in STRATEGIES:
        metrics = [load_run(mock_project, strategy, s)["metrics"].item() for s in seeds]
        assert int(lb.loc[strategy, "n_seeds"]) == len(seeds)
        for key in ("burned_cells", "containment_step", "units_used", "distance"):
            vals = np.array([m[key] for m in metrics], dtype=float)
            mean = float(vals.mean())
            std = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            assert abs(float(lb.loc[strategy, f"{key}_mean"]) - mean) <= 0.01, (
                f"{strategy} {key}_mean {lb.loc[strategy, f'{key}_mean']} != {mean}")
            assert abs(float(lb.loc[strategy, f"{key}_std"]) - std) <= 0.01, (
                f"{strategy} {key}_std {lb.loc[strategy, f'{key}_std']} != {std}")
        recomp[strategy] = float(np.mean([m["burned_cells"] for m in metrics]))

    best = min(recomp, key=recomp.get)
    headline = (1.0 - recomp[best] / recomp["none"]) * 100.0
    lb_headline = (1.0 - float(lb.loc[best, "burned_cells_mean"]) / float(lb.loc["none", "burned_cells_mean"])) * 100.0
    assert abs(headline - lb_headline) <= 0.1
    assert 0.0 < headline < 100.0
