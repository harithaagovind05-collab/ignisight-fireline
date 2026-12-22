"""Generate mock handover data for Mission 01: The Fireline (Phase 1).

This script creates fake but realistic files in the exact format of
docs/contract.md, so the dashboard can be built before teammates finish.

Run from the repo root:
    python mock/make_mock.py
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.ndimage import gaussian_filter
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

STRATEGIES = ["none", "nearest", "risk", "risk_firebreak"]
NEIGHBOURS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
NINE = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)]
SQRT2 = math.sqrt(2.0)


def move_distance_cells(a, b) -> float:
    """Engine distance in cells: 1 per orthogonal cell step, sqrt(2) per diagonal."""
    dr = abs(int(a[0]) - int(b[0]))
    dc = abs(int(a[1]) - int(b[1]))
    return min(dr, dc) * SQRT2 + (max(dr, dc) - min(dr, dc))


def step_toward(pos, target, budget_steps: int, size: int) -> tuple[int, int]:
    """Move up to budget_steps cells (8-connected, one cell per step) toward target."""
    r, c = int(pos[0]), int(pos[1])
    tr, tc = int(target[0]), int(target[1])
    for _ in range(max(int(budget_steps), 0)):
        if (r, c) == (tr, tc):
            break
        sr = 0 if r == tr else (1 if tr > r else -1)
        sc = 0 if c == tc else (1 if tc > c else -1)
        nr, nc = r + sr, c + sc
        if not (0 <= nr < size and 0 <= nc < size):
            break
        r, c = nr, nc
    return r, c


# --------------------------------------------------------------------------
# Config and helpers
# --------------------------------------------------------------------------
def load_config(root: Path = ROOT) -> dict:
    with open(Path(root) / "config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def smooth_field(rng: np.random.Generator, size: int, sigma: float, detail: float = 0.25) -> np.ndarray:
    """Smooth random field in 0..1: a broad surface plus a little detail."""
    broad = gaussian_filter(rng.standard_normal((size, size)), sigma, mode="reflect")
    fine = gaussian_filter(rng.standard_normal((size, size)), max(sigma / 4.0, 1.0), mode="reflect")
    field = broad / broad.std() + detail * fine / fine.std()
    field = (field - field.min()) / (field.max() - field.min())
    return field


def shift2d(a: np.ndarray, dr: int, dc: int) -> np.ndarray:
    """out[r, c] = a[r - dr, c - dc] with zero fill at the edges."""
    out = np.zeros_like(a)
    h, w = a.shape
    out[max(dr, 0):h + min(dr, 0), max(dc, 0):w + min(dc, 0)] = \
        a[max(-dr, 0):h + min(-dr, 0), max(-dc, 0):w + min(-dc, 0)]
    return out


def wind_vectors(wind: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Wind direction (degrees, blowing toward, clockwise from north) -> (row, col) unit vector."""
    rad = np.deg2rad(wind[:, 1].astype(np.float64))
    return -np.cos(rad), np.sin(rad)


def align(a: np.ndarray | tuple, b: np.ndarray | tuple) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na, nb = np.hypot(*a), np.hypot(*b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.clip((a @ b) / (na * nb), -1.0, 1.0))


# --------------------------------------------------------------------------
# Layers and wind
# --------------------------------------------------------------------------
def make_layers(cfg: dict, rng: np.random.Generator) -> dict[str, np.ndarray]:
    size = int(cfg["grid"]["size"])
    cell_m = float(cfg["grid"]["cell_size_m"])
    elo, ehi = cfg["mock"]["elevation_range_m"]

    elev_n = smooth_field(rng, size, sigma=size / 6.0)
    elevation = elo + (ehi - elo) * elev_n
    gy, gx = np.gradient(elevation, cell_m)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))

    vegetation = np.clip(0.30 + 0.85 * smooth_field(rng, size, sigma=size / 9.0) - 0.35 * elev_n, 0.05, 0.98)
    moisture = np.clip(
        0.18 + 0.55 * smooth_field(rng, size, sigma=size / 8.0) + 0.32 * elev_n - 0.18 * vegetation, 0.02, 0.98
    )
    slope_n = slope / max(float(slope.max()), 1e-6)
    risk = 0.42 * vegetation + 0.22 * slope_n + 0.24 * (1.0 - moisture) + 0.12 * elev_n
    risk = (risk - risk.min()) / (risk.max() - risk.min())

    layers = {
        "elevation": elevation,
        "slope": slope,
        "vegetation": vegetation,
        "moisture": moisture,
        "risk_map": risk,
    }
    return {k: v.astype(np.float32) for k, v in layers.items()}


def make_wind(cfg: dict) -> np.ndarray:
    n_steps = int(cfg["time"]["n_steps"])
    wcfg = cfg["wind"]
    rng = np.random.default_rng(int(cfg["project"]["seed"]) + 101)
    t = np.arange(n_steps)
    base_speed = float(wcfg["base_speed_kmh"])
    noise = float(cfg["mock"]["wind_speed_noise"])
    speed = base_speed * (0.82 + 0.28 * np.sin(2 * np.pi * t / n_steps + 0.6))
    speed = speed * (1.0 + noise * (rng.random(n_steps) * 2.0 - 1.0))

    shift = int(wcfg["shift_step"])
    ramp = max(int(wcfg["shift_ramp_steps"]), 1)
    base_dir = float(wcfg["base_direction_deg"])
    angle = float(wcfg["shift_angle_deg"])
    direction = np.full(n_steps, base_dir, dtype=np.float64)
    for i in range(shift, n_steps):
        frac = min((i - shift + 1) / ramp, 1.0)
        direction[i] = base_dir + angle * frac
        speed[i] *= float(wcfg["speed_after_shift_factor"])

    speed = np.clip(speed, 0.0, 120.0)
    direction = direction % 360.0
    return np.stack([speed, direction], axis=1).astype(np.float32)


# --------------------------------------------------------------------------
# Mock simulation (deliberately simple cellular automaton + mock units)
# --------------------------------------------------------------------------
def _weather_factor(t: int, cfg: dict) -> float:
    shift = int(cfg["wind"]["shift_step"])
    n_steps = int(cfg["time"]["n_steps"])
    end = float(cfg["mock"]["weather_factor_at_end"])
    if t < shift:
        return 1.0
    x = (t - shift) / max(n_steps - shift, 1)
    if x < 0.25:
        return 1.15
    return 1.15 + (end - 1.15) * (x - 0.25) / 0.75


def simulate(layers: dict, wind: np.ndarray, cfg: dict, strategy: str, seed: int,
             n_units: int | None = None, record: bool = True,
             snapshot_steps: list[int] | None = None) -> dict:
    """Run one mock fire + unit simulation and return contract arrays."""
    size = int(cfg["grid"]["size"])
    cell_m = float(cfg["grid"]["cell_size_m"])
    n_steps = int(cfg["time"]["n_steps"])
    ucfg = cfg["units"]
    n_units = int(ucfg["n_units"] if n_units is None else n_units)
    # Per-unit speed, capacity and cooldown from config.yaml -> units.per_unit.
    # The mock uses the same units as the core resource table (not tuned).
    from check_contract import unit_rules
    rules = unit_rules(cfg, n_units)
    step_budgets = [int(math.floor(r["speed_cells_per_step"] + 1e-9)) for r in rules]
    capacities = [int(r["capacity_cells_per_step"]) for r in rules]
    cooldowns = [int(r["cooldown_steps"]) for r in rules]
    base_rate = float(cfg["mock"]["base_spread_rate"])
    fb_half = int(cfg["mock"]["firebreak_half_length"])
    jump_cells = int(cfg["mock"]["fire_jump_cells"])
    shift_step = int(cfg["wind"]["shift_step"])

    risk = layers["risk_map"].astype(np.float64)
    moisture = layers["moisture"].astype(np.float64)
    rng = np.random.default_rng(seed)
    vrow, vcol = wind_vectors(wind)

    state = np.zeros((size, size), dtype=np.int8)
    ir, ic = cfg["mock"]["ignition"]
    # burn_age: 0 = not burning, 1 = burning first step, 2 = burning second step.
    # A cell burns for two steps and can spread in both, then becomes burnt (state 2).
    # This keeps the mock fire alive long enough to react to the wind shift.
    burn_age = np.zeros((size, size), dtype=np.int8)
    for dr, dc in NINE:  # a small 3 x 3 ignition cluster
        state[int(ir) + dr, int(ic) + dc] = 1
        burn_age[int(ir) + dr, int(ic) + dc] = 1

    units = np.zeros((n_units, 2), dtype=np.int64)
    sp = ucfg["start_position"]
    if isinstance(sp[0], (list, tuple)):
        starts = [(int(p[0]), int(p[1])) for p in sp]
    else:
        starts = [(int(sp[0]), int(sp[1]) + k) for k in range(n_units)]
    for k in range(n_units):
        sr, sc = starts[min(k, len(starts) - 1)]
        units[k] = (min(size - 1, max(0, sr)), min(size - 1, max(0, sc)))
    last_act = np.full(n_units, -10**9, dtype=np.int64)

    snap_set = set(snapshot_steps or [])
    snapshots: dict[int, np.ndarray] = {}
    if 0 in snap_set:
        snapshots[0] = state.copy()

    if record:
        fire_state = np.zeros((n_steps + 1, size, size), dtype=np.int8)
        positions = np.zeros((n_steps + 1, n_units, 2), dtype=np.int16)
        fire_state[0] = state
        positions[0] = units
    actions: list[dict] = []
    replans: list[tuple[int, str]] = []
    jump_recorded = False

    for t in range(n_steps):
        wr, wc = float(vrow[t]), float(vcol[t])
        wvec = (wr, wc)

        if t == shift_step and strategy != "none":
            replans.append((int(t), "wind_shift"))

        # ---------------- units act ----------------
        if strategy != "none":
            for k in range(n_units):
                burning = state == 1
                bcoords = np.argwhere(burning)
                if len(bcoords) == 0:
                    break
                ur, uc = int(units[k, 0]), int(units[k, 1])
                act = None
                target = None

                if strategy == "risk_firebreak":
                    # Suppress any burning cell next to the unit first.
                    near = []
                    for dr, dc in NINE:
                        rr, cc = ur + dr, uc + dc
                        if 0 <= rr < size and 0 <= cc < size and state[rr, cc] == 1:
                            near.append((float(risk[rr, cc]), rr, cc))
                    if near:
                        near.sort(reverse=True)
                        act, target = "suppress", (near[0][1], near[0][2])
                    else:
                        # Move toward the highest-risk burning cell (same target rule as `risk`).
                        d = np.hypot(bcoords[:, 0] - ur, bcoords[:, 1] - uc)
                        score = risk[bcoords[:, 0], bcoords[:, 1]] / (1.0 + 0.25 * d)
                        idx = int(np.argmax(score))
                        tr, tc = int(bcoords[idx, 0]), int(bcoords[idx, 1])
                        cheb = max(abs(tr - ur), abs(tc - uc))
                        if cheb <= 1:
                            act, target = "suppress", (tr, tc)
                        else:
                            # Build a firebreak on an unburnt front cell next to the unit, if any.
                            fb = None
                            for dr, dc in NEIGHBOURS:
                                rr, cc = ur + dr, uc + dc
                                if 0 <= rr < size and 0 <= cc < size and state[rr, cc] == 0:
                                    touches = False
                                    for er, ec in NINE:
                                        r2, c2 = rr + er, cc + ec
                                        if 0 <= r2 < size and 0 <= c2 < size and state[r2, c2] == 1:
                                            touches = True
                                            break
                                    if touches:
                                        sc = float(risk[rr, cc]) + 0.45 * align((rr - ur, cc - uc), wvec)
                                        if fb is None or sc > fb[0]:
                                            fb = (sc, rr, cc)
                            if fb is not None:
                                act, target = "firebreak", (fb[1], fb[2])
                            else:
                                act, target = "move", (tr, tc)

                if act is None:  # nearest, risk, or the risk_firebreak fallback
                    d = np.hypot(bcoords[:, 0] - ur, bcoords[:, 1] - uc)
                    if strategy == "risk":
                        score = risk[bcoords[:, 0], bcoords[:, 1]] / (1.0 + 0.25 * d)
                        idx = int(np.argmax(score))
                    else:
                        idx = int(np.argmin(d))
                    tr, tc = int(bcoords[idx, 0]), int(bcoords[idx, 1])
                    cheb = max(abs(tr - ur), abs(tc - uc))
                    act, target = ("suppress" if cheb <= 1 else "move"), (tr, tc)

                tr, tc = target
                capacity = capacities[k]
                cooldown = cooldowns[k]
                if act == "move":
                    # Contract decision: at most floor(speed_k) cell steps in 8 directions;
                    # distance is the octile cell-step cost (1 orthogonal, sqrt(2) diagonal).
                    nr, nc = step_toward((ur, uc), (tr, tc), step_budgets[k], size)
                    moved = move_distance_cells((ur, uc), (nr, nc))
                    units[k] = (nr, nc)
                    actions.append({
                        "unit_id": k, "step": t, "action": "move",
                        "target": [tr, tc],
                        "risk_score": float(risk[tr, tc]),
                        "wind_alignment": align((nr - ur, nc - uc), wvec),
                        "distance": float(moved * cell_m),
                    })
                elif t - int(last_act[k]) > cooldown:
                    al = align((tr - ur, tc - uc), wvec)
                    if act == "suppress":
                        removed = 0
                        cand = []
                        for dr, dc in NINE:
                            rr, cc = tr + dr, tc + dc
                            if 0 <= rr < size and 0 <= cc < size and state[rr, cc] == 1:
                                cand.append((float(risk[rr, cc]), rr, cc))
                        cand.sort(reverse=True)
                        for _, rr, cc in cand[:capacity]:
                            state[rr, cc] = 2
                            burn_age[rr, cc] = 0
                            removed += 1
                        if removed > 0:
                            last_act[k] = t
                            actions.append({
                                "unit_id": k, "step": t, "action": "suppress",
                                "target": [tr, tc],
                                "risk_score": float(risk[tr, tc]),
                                "wind_alignment": al, "distance": 0.0,
                            })
                    else:  # firebreak: suppress near the target too, then line perpendicular to wind
                        cand = []
                        for dr, dc in NINE:
                            rr, cc = tr + dr, tc + dc
                            if 0 <= rr < size and 0 <= cc < size and state[rr, cc] == 1:
                                cand.append((float(risk[rr, cc]), rr, cc))
                        cand.sort(reverse=True)
                        for _, rr, cc in cand[:capacity]:
                            state[rr, cc] = 2
                            burn_age[rr, cc] = 0
                        pr, pc = -wc, wr
                        protected = 0
                        for off in range(-fb_half, fb_half + 1):
                            rr = int(round(tr + off * pr))
                            cc = int(round(tc + off * pc))
                            if 0 <= rr < size and 0 <= cc < size and state[rr, cc] == 0:
                                state[rr, cc] = 3
                                protected += 1
                        if protected > 0:
                            last_act[k] = t
                            actions.append({
                                "unit_id": k, "step": t, "action": "firebreak",
                                "target": [tr, tc],
                                "risk_score": float(risk[tr, tc]),
                                "wind_alignment": al, "distance": 0.0,
                            })

        # ---------------- fire spread ----------------
        weather = _weather_factor(t, cfg)
        strength = float(np.clip(0.45 + 0.05 * float(wind[t, 0]), 0.3, 1.6))
        p_base = base_rate * weather * (0.50 + 1.50 * risk) * (1.25 - 0.55 * moisture)
        burning = state == 1
        # q = chance that a cell gets no ignition from any burning neighbour.
        # Each (burning cell -> neighbour) edge is an independent Bernoulli trial,
        # so one uniform random draw per step is enough.
        q = np.ones((size, size), dtype=np.float64)
        for dr, dc in NEIGHBOURS:
            src = shift2d(burning, dr, dc)
            if not src.any():
                continue
            nrm = float(np.hypot(dr, dc))
            factor = float(np.clip(1.0 + strength * (dr * wr + dc * wc) / nrm, 0.10, 2.30))
            p_dir = np.clip(p_base * factor, 0.0, 0.95)
            q *= 1.0 - p_dir * src
        new_burning = (rng.random((size, size)) < (1.0 - q)) & (state == 0)

        n_new = int(new_burning.sum())
        if strategy != "none" and not jump_recorded and n_new >= jump_cells and t + 1 <= n_steps:
            replans.append((int(t + 1), "fire_jump"))
            jump_recorded = True

        next_state = state.copy()
        next_age = burn_age.copy()
        done = burning & (burn_age >= 2)
        next_state[done] = 2
        next_age[done] = 0
        next_age[burning & ~done] += 1
        next_state[new_burning] = 1
        next_age[new_burning] = 1
        state, burn_age = next_state, next_age

        if record:
            fire_state[t + 1] = state
            positions[t + 1] = units
        if (t + 1) in snap_set:
            snapshots[t + 1] = state.copy()

    # ---------------- metrics ----------------
    final = state
    burned_cells = int((final == 2).sum())
    containment_step = -1
    if record:
        burning_counts = (fire_state == 1).sum(axis=(1, 2))
        zero_steps = np.where(burning_counts[1:] == 0)[0]
        if len(zero_steps) > 0:
            containment_step = int(zero_steps[0] + 1)
    else:
        # Re-run logic is not needed: track via a final check is not possible,
        # so callers that need containment_step must use record=True.
        containment_step = -1
    units_used = int(len({a["unit_id"] for a in actions}))
    distance = float(round(sum(a["distance"] for a in actions), 1))
    metrics = {
        "burned_cells": burned_cells,
        "containment_step": containment_step,
        "units_used": units_used,
        "distance": distance,
    }

    out = {"metrics": metrics}
    if record:
        out.update({
            "fire_state": fire_state,
            "unit_positions": positions,
            "unit_actions": actions,
            "replan_events": replans,
        })
    if snapshot_steps is not None:
        out["snapshots"] = snapshots
    return out


# --------------------------------------------------------------------------
# Writers
# --------------------------------------------------------------------------
def object_array(items: list) -> np.ndarray:
    """1-D object array that holds one Python object (dict, tuple, ...) per element."""
    arr = np.empty(len(items), dtype=object)
    for i, item in enumerate(items):
        arr[i] = item
    return arr


def save_run(path: Path, res: dict, wind: np.ndarray | None = None) -> None:
    payload = {
        "fire_state": res["fire_state"].astype(np.int8),
        "unit_positions": res["unit_positions"].astype(np.int16),
        "unit_actions": object_array(res["unit_actions"]),
        "replan_events": object_array(res["replan_events"]),
        "metrics": np.array(res["metrics"], dtype=object),
    }
    if wind is not None:
        payload["wind_schedule"] = np.asarray(wind, dtype=np.float32)
    np.savez(path, **payload)


def metrics_from_confusion_matrix(confusion_matrix) -> dict:
    """Derive precision and recall from a [[TN, FP], [FN, TP]] confusion matrix."""
    (tn, fp), (fn, tp) = [[int(v) for v in row] for row in confusion_matrix]
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return {"precision": round(precision, 3), "recall": round(recall, 3)}


def make_model_metrics(confusion_matrix=None, roc_auc: float = 0.91, feature_importance=None) -> dict:
    """Build model metrics. Precision and recall are derived from the confusion matrix."""
    if confusion_matrix is None:
        confusion_matrix = [[820, 63], [71, 267]]
    if feature_importance is None:
        feature_importance = {
            "vegetation": 0.31,
            "moisture": 0.24,
            "slope": 0.17,
            "elevation": 0.12,
            "wind_speed": 0.09,
            "wind_alignment": 0.07,
        }
    matrix = [[int(v) for v in row] for row in confusion_matrix]
    derived = metrics_from_confusion_matrix(matrix)
    return {
        "roc_auc": float(roc_auc),
        "precision": derived["precision"],
        "recall": derived["recall"],
        "confusion_matrix": matrix,
        "feature_importance": dict(feature_importance),
    }


def summarize_runs(runs: dict[str, list[dict]]) -> pd.DataFrame:
    rows = []
    for strategy in STRATEGIES:
        metrics = [r["metrics"] for r in runs[strategy]]
        row = {"strategy": strategy, "n_seeds": len(metrics)}
        for key in ("burned_cells", "containment_step", "units_used", "distance"):
            vals = np.array([m[key] for m in metrics], dtype=np.float64)
            row[f"{key}_mean"] = round(float(vals.mean()), 3)
            row[f"{key}_std"] = round(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0, 3)
        rows.append(row)
    cols = ["strategy", "n_seeds",
            "burned_cells_mean", "burned_cells_std",
            "containment_step_mean", "containment_step_std",
            "units_used_mean", "units_used_std",
            "distance_mean", "distance_std"]
    return pd.DataFrame(rows)[cols]


def build_all(root: Path = ROOT) -> dict:
    root = Path(root)
    cfg = load_config(root)
    paths = cfg.get("paths") or {}
    proc = root / str(paths.get("mock_processed", "data_mock/processed")).replace("/", os.sep)
    results = root / str(paths.get("mock_results", "results_mock")).replace("/", os.sep)
    proc.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)

    n_steps = int(cfg["time"]["n_steps"])
    seeds = [int(s) for s in cfg["runs"]["seeds"]]
    n_sens = int(cfg["sensitivity"]["seeds"])
    if n_sens < 2:
        raise ValueError(
            f"config.yaml sensitivity.seeds={n_sens} is invalid: it must be at least 2 "
            "(a standard deviation and a confidence interval need at least 2 seeds)")
    if n_sens > len(seeds):
        raise ValueError(
            f"config.yaml sensitivity.seeds={n_sens} is invalid: it is larger than "
            f"len(runs.seeds)={len(seeds)}")
    sens_seeds = seeds[:n_sens]

    # 1. Layers and wind
    rng = np.random.default_rng(int(cfg["project"]["seed"]))
    layers = make_layers(cfg, rng)
    for name, arr in layers.items():
        np.save(proc / f"{name}.npy", arr.astype(np.float32))
    wind = make_wind(cfg)
    np.save(proc / "wind_schedule.npy", wind.astype(np.float32))

    # 2. Model metrics
    with open(proc / "model_metrics.json", "w", encoding="utf-8") as f:
        json.dump(make_model_metrics(), f, indent=2)

    # 3. Run files
    runs: dict[str, list[dict]] = {s: [] for s in STRATEGIES}
    for strategy in STRATEGIES:
        for seed in seeds:
            res = simulate(layers, wind, cfg, strategy, seed, record=True)
            save_run(results / f"{strategy}_{seed}.npz", res, wind=wind)
            runs[strategy].append(res)
    leaderboard = summarize_runs(runs)
    leaderboard.to_csv(results / "leaderboard.csv", index=False)

    # 4. Burn probability (Monte Carlo)
    every = int(cfg["monte_carlo"]["snapshot_every"])
    snap_steps = list(range(0, n_steps + 1, every))
    mc_runs = int(cfg["monte_carlo"]["runs"])
    seed_base = int(cfg["monte_carlo"]["seed_base"])
    for strategy in STRATEGIES:
        acc = np.zeros((len(snap_steps), int(cfg["grid"]["size"]), int(cfg["grid"]["size"])), dtype=np.float64)
        for i in range(mc_runs):
            res = simulate(layers, wind, cfg, strategy, seed_base + i, record=False,
                           snapshot_steps=snap_steps)
            snaps = res["snapshots"]
            for j, st in enumerate(snap_steps):
                acc[j] += (snaps[st] == 2)
        acc /= max(mc_runs, 1)
        np.savez(
            results / f"burn_prob_{strategy}.npz",
            burn_prob=acc.astype(np.float32),
            snapshot_steps=np.array(snap_steps, dtype=np.int32),
        )

    # 5. Sensitivity sweep (only burned_cells is used, so full records are not needed)
    sens_rows = []
    sens_raw = []

    # 6. Write data source flag
    data_source = {"source": "mock"}
    with open(results / "data_source.json", "w", encoding="utf-8") as f:
        json.dump(data_source, f)

    # 7. Return
    for strategy in STRATEGIES:
        for nu in cfg["sensitivity"]["n_units"]:
            burned = []
            for seed in sens_seeds:
                res = simulate(layers, wind, cfg, strategy, seed, n_units=int(nu), record=False)
                burned.append(res["metrics"]["burned_cells"])
                sens_raw.append({
                    "strategy": strategy, "n_units": int(nu),
                    "seed": int(seed), "burned_cells": int(res["metrics"]["burned_cells"]),
                })
            arr = np.array(burned, dtype=np.float64)
            mean = float(arr.mean())
            half = float(student_t.ppf(0.975, len(arr) - 1) * arr.std(ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
            sens_rows.append({
                "strategy": strategy, "n_units": int(nu),
                "mean_burned": round(mean, 3),
                "ci_low": round(max(mean - half, 0.0), 3),
                "ci_high": round(mean + half, 3),
            })
    pd.DataFrame(sens_rows, columns=["strategy", "n_units", "mean_burned", "ci_low", "ci_high"]) \
        .to_csv(results / "sensitivity.csv", index=False)
    pd.DataFrame(sens_raw, columns=["strategy", "n_units", "seed", "burned_cells"]) \
        .to_csv(results / "sensitivity_runs.csv", index=False)

    return {"layers": layers, "wind": wind, "runs": runs, "leaderboard": leaderboard}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate mock Fireline handover data.")
    ap.add_argument("--root", default=str(ROOT), help="project root (default: fireline/)")
    args = ap.parse_args(argv)
    out = build_all(Path(args.root))
    print(f"[mock] wrote layers, wind, model metrics to {Path(args.root) / 'data' / 'processed'}")
    print(f"[mock] wrote runs, burn_prob, leaderboard, sensitivity to {Path(args.root) / 'results'}")
    print(out["leaderboard"][["strategy", "burned_cells_mean", "containment_step_mean", "distance_mean"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
