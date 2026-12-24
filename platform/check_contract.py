"""Check every handover file against docs/contract.md.

Usage:
    python check_contract.py [--root PATH] [--mock] [--partial]

The checker reads data_profile, paths.processed and paths.results from
config.yaml. With data_profile=real it checks data_real/processed and
results_real instead.

Correctness checks are hard failures in both modes.
Outcome checks (strategy ordering and sensitivity trend) are hard failures
with --mock and warnings without it (real data).
With --partial the checker checks only items that exist, lists missing items
as MISSING with their owner role, and exits with code 2 when any item is
missing.
Prints a PASS/FAIL/WARN/MISSING table and exits with code 1 on any hard failure.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

STRATEGIES = ["none", "nearest", "risk", "risk_firebreak"]
LAYERS = ["elevation", "slope", "vegetation", "moisture", "risk_map"]
METRIC_NAMES = ["burned_cells", "containment_step", "units_used", "distance"]
ACTION_KEYS = {"unit_id", "step", "action", "target", "risk_score", "wind_alignment", "distance"}
METRIC_KEYS = {"burned_cells", "containment_step", "units_used", "distance"}
OWNER_ROLES = ["ML lead", "Simulation engineer", "Agents lead", "Integration"]
REQUIRED_CONFIG = {
    "grid": ["size", "cell_size_m"],
    "time": ["n_steps", "step_minutes"],
    "units": ["n_units", "speed_cells_per_step", "capacity_cells_per_step", "cooldown_steps", "start_position"],
    "wind": ["base_speed_kmh", "base_direction_deg", "shift_step", "shift_angle_deg", "speed_after_shift_factor"],
    "runs": ["seeds"],
    "monte_carlo": ["runs", "seed_base", "snapshot_every"],
    "sensitivity": ["n_units", "seeds", "confidence"],
    "checks": ["summary_tolerance", "distance_tolerance_m", "metric_tolerance"],
    "paths": ["processed", "results", "scenario", "real_root", "real_results"],
}
SQRT2 = math.sqrt(2.0)
PROFILES = ("mock", "real")
LEADERBOARD_COLS = ["strategy", "n_seeds",
                    "burned_cells_mean", "burned_cells_std",
                    "containment_step_mean", "containment_step_std",
                    "units_used_mean", "units_used_std",
                    "distance_mean", "distance_std"]
SENSITIVITY_COLS = ["strategy", "n_units", "mean_burned", "ci_low", "ci_high"]
SENSITIVITY_RUNS_COLS = ["strategy", "n_units", "seed", "burned_cells"]

_SENSITIVITY_CACHE: dict[str, dict] = {}


class OutcomeWarning(Exception):
    """Outcome check failed in real-data mode: show WARN, do not fail."""


class MissingItem(AssertionError):
    """A handover file is missing. Carries the path and the owner role."""

    def __init__(self, rel: str, owner: str):
        self.rel = _norm_rel(rel)
        self.owner = owner
        super().__init__(f"file missing: {self.rel} (owner: {owner})")


class Report:
    def __init__(self, partial: bool = False) -> None:
        self.rows: list[tuple[str, str, str]] = []
        self.partial = bool(partial)
        self.meta: dict = {}

    def add(self, name: str, fn) -> None:
        try:
            detail = fn()
            self.rows.append((name, "PASS", "" if detail is None else str(detail)))
        except OutcomeWarning as exc:
            self.rows.append((name, "WARN", str(exc)))
        except MissingItem as exc:
            status = "MISSING" if self.partial else "FAIL"
            self.rows.append((name, status, str(exc)))
        except Exception as exc:  # noqa: BLE001 - every failure must show up in the table
            self.rows.append((name, "FAIL", f"{type(exc).__name__}: {exc}"))

    @property
    def ok(self) -> bool:
        return all(status != "FAIL" for _, status, _ in self.rows)

    @property
    def complete(self) -> bool:
        return all(status != "MISSING" for _, status, _ in self.rows)

    def print(self) -> None:
        name_w = max([len("Check")] + [len(n) for n, _, _ in self.rows])
        print(f"{'Check'.ljust(name_w)}  {'Status':<7}  Detail")
        print("-" * (name_w + 8 + 60))
        for name, status, detail in self.rows:
            print(f"{name.ljust(name_w)}  {status:<7}  {detail}")
        n_pass = sum(1 for _, s, _ in self.rows if s == "PASS")
        n_warn = sum(1 for _, s, _ in self.rows if s == "WARN")
        n_fail = sum(1 for _, s, _ in self.rows if s == "FAIL")
        n_missing = sum(1 for _, s, _ in self.rows if s == "MISSING")
        print("-" * (name_w + 8 + 60))
        print(f"TOTAL: {len(self.rows)} checks, {n_pass} passed, {n_warn} warnings, "
              f"{n_fail} failed, {n_missing} missing")
        if self.meta.get("sensitivity_seeds") is not None:
            print(f"Seeds per cell in sensitivity_runs.csv: {self.meta['sensitivity_seeds']}")


def expect(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _fmt(a: np.ndarray) -> str:
    return f"[{float(a.min()):.3g}, {float(a.max()):.3g}]"


def _is_int(v) -> bool:
    return isinstance(v, (int, np.integer)) and not isinstance(v, bool)


def _is_num(v) -> bool:
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)


def _norm_rel(rel) -> str:
    return str(rel).replace("\\", "/")


def owner_for(cfg: dict | None, rel: str) -> str:
    """Owner role for a relative path, taken from config.yaml -> owners."""
    rel = _norm_rel(rel)
    entries = (cfg or {}).get("owners")
    if isinstance(entries, list):
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            match = _norm_rel(entry.get("match", ""))
            owner = entry.get("owner")
            if match and isinstance(owner, str) and owner and (rel == match or rel.startswith(match)):
                return owner
    if rel == "config.yaml":
        return "Integration"
    return "unknown owner (add an owners entry to config.yaml)"


def require_file(path: Path, rel: str, cfg: dict | None) -> None:
    if not path.exists():
        raise MissingItem(rel, owner_for(cfg, rel))


def profile_data_dirs(cfg: dict | None) -> tuple[str, str]:
    """(processed rel dir, results rel dir) for the active data_profile."""
    cfg = cfg or {}
    paths = cfg.get("paths") or {}
    profile = str(cfg.get("data_profile", "mock")).lower()
    if profile == "real":
        real_processed = _norm_rel(paths.get("real_processed", "data/processed")).strip("/")
        real_results = _norm_rel(paths.get("real_results_profile", "results")).strip("/")
        return real_processed, real_results
    mock_processed = _norm_rel(paths.get("mock_processed", "data_mock/processed")).strip("/")
    mock_results = _norm_rel(paths.get("mock_results", "results_mock")).strip("/")
    return mock_processed, mock_results


def step_budget(speed) -> int:
    """Max cell steps a unit may move in one step: floor(speed_cells_per_step)."""
    return int(math.floor(float(speed) + 1e-9))


def unit_rules(cfg: dict, n_units: int | None = None) -> list[dict]:
    """Per-unit speed, capacity and cooldown (units.per_unit, scalar fallback)."""
    ucfg = cfg.get("units") or {}
    n = int(ucfg.get("n_units", 1) if n_units is None else n_units)
    per = ucfg.get("per_unit") or []
    out: list[dict] = []
    for k in range(n):
        entry = per[k] if k < len(per) and isinstance(per[k], dict) else {}
        out.append({
            "unit_id": k,
            "speed_cells_per_step": float(entry.get("speed_cells_per_step", ucfg["speed_cells_per_step"])),
            "capacity_cells_per_step": int(entry.get("capacity_cells_per_step", ucfg["capacity_cells_per_step"])),
            "cooldown_steps": int(entry.get("cooldown_steps", ucfg["cooldown_steps"])),
        })
    return out


def chebyshev_cells(a, b) -> int:
    """Chebyshev distance in cells: max(|dr|, |dc|)."""
    return max(abs(int(a[0]) - int(b[0])), abs(int(a[1]) - int(b[1])))


def move_distance_cells(before, after) -> float:
    """Engine distance in cells: 1 per orthogonal cell step, sqrt(2) per diagonal step."""
    dr = abs(int(before[0]) - int(after[0]))
    dc = abs(int(before[1]) - int(after[1]))
    return min(dr, dc) * SQRT2 + (max(dr, dc) - min(dr, dc))


def move_rule_violation(before, after, target, speed) -> str | None:
    """Check one move against the movement rule. Return a message, or None if valid.

    Per step a unit moves at most floor(speed) cells in 8 directions (Chebyshev).
    After the move it is not farther (Chebyshev) from its target than before.
    """
    budget = step_budget(speed)
    cells = chebyshev_cells(before, after)
    if cells > budget:
        return (f"moves {cells} cells in one step > floor(speed) {budget} cells "
                f"(units.speed_cells_per_step)")
    before_d = chebyshev_cells(before, target)
    after_d = chebyshev_cells(after, target)
    if after_d > before_d:
        return (f"ends {after_d} cells (Chebyshev) from target {list(target)}, "
                f"farther than before ({before_d} cells)")
    return None


def _outcome_fail(msg: str, strict: bool) -> None:
    if strict:
        raise AssertionError(msg)
    raise OutcomeWarning(msg)


# --------------------------------------------------------------------------
# Individual checks
# --------------------------------------------------------------------------
def check_config(cfg: dict) -> str:
    missing = [f"{sec}.{k}" for sec, keys in REQUIRED_CONFIG.items()
               for k in keys if sec not in cfg or k not in cfg[sec]]
    expect(not missing, f"missing keys: {missing}")
    seeds = cfg["runs"]["seeds"]
    expect(isinstance(seeds, list) and len(seeds) > 0, "runs.seeds must be a non-empty list")
    expect(0 <= int(cfg["wind"]["shift_step"]) < int(cfg["time"]["n_steps"]),
           "wind.shift_step must be inside the run")
    for key in REQUIRED_CONFIG["checks"]:
        val = cfg["checks"][key]
        expect(_is_num(val) and float(val) > 0.0, f"checks.{key}={val!r} must be a positive number")
    n_units_list = cfg["sensitivity"]["n_units"]
    expect(isinstance(n_units_list, list) and len(n_units_list) > 0
           and all(_is_int(n) and int(n) > 0 for n in n_units_list),
           f"sensitivity.n_units={n_units_list!r} must be a non-empty list of positive ints")
    n_sens = cfg["sensitivity"]["seeds"]
    expect(_is_int(n_sens) and 2 <= int(n_sens) <= len(seeds),
           f"sensitivity.seeds={n_sens!r} must be an int between 2 and len(runs.seeds)={len(seeds)}")
    conf = cfg["sensitivity"]["confidence"]
    expect(_is_num(conf) and 0.0 < float(conf) < 1.0,
           f"sensitivity.confidence={conf!r} must be between 0 and 1")
    entries = cfg.get("owners")
    expect(isinstance(entries, list) and len(entries) > 0, "owners must be a non-empty list in config.yaml")
    for i, entry in enumerate(entries):
        expect(isinstance(entry, dict) and isinstance(entry.get("match"), str) and entry.get("match")
               and isinstance(entry.get("owner"), str) and entry.get("owner"),
               f"owners[{i}] must be {{match: path/prefix, owner: role}}")
        expect(entry["owner"] in OWNER_ROLES,
               f"owners[{i}].owner={entry['owner']!r} is not one of {OWNER_ROLES}")
    have_roles = {entry["owner"] for entry in entries if isinstance(entry, dict) and entry.get("owner")}
    expect(set(OWNER_ROLES) <= have_roles, f"owners mapping must use all roles {OWNER_ROLES}, got {sorted(have_roles)}")
    profile = cfg.get("data_profile", "mock")
    expect(isinstance(profile, str) and profile.lower() in PROFILES,
           f"data_profile={profile!r} must be one of {list(PROFILES)}")
    for key in ("processed", "results", "scenario", "real_root", "real_results"):
        val = (cfg.get("paths") or {}).get(key)
        expect(isinstance(val, str) and len(val.strip()) > 0, f"paths.{key}={val!r} must be a non-empty string")
    layer_source = str((cfg.get("paths") or {}).get("layer_source", "core")).lower()
    expect(layer_source in ("core", "public"),
           f"paths.layer_source={layer_source!r} must be 'core' or 'public'")
    unit_source = cfg["units"].get("source")
    expect(isinstance(unit_source, str) and unit_source.strip() != "",
           "units.source must be a non-empty string (for example core_resources)")
    per_unit = cfg["units"].get("per_unit")
    if per_unit is not None:
        expect(isinstance(per_unit, list), "units.per_unit must be a list of per-unit rule dicts")
        for i, entry in enumerate(per_unit):
            expect(isinstance(entry, dict), f"units.per_unit[{i}] must be a dict")
            if "speed_cells_per_step" in entry:
                v = entry["speed_cells_per_step"]
                expect(_is_num(v) and float(v) > 0.0,
                       f"units.per_unit[{i}].speed_cells_per_step={v!r} must be positive")
            if "capacity_cells_per_step" in entry:
                v = entry["capacity_cells_per_step"]
                expect(_is_int(v) and int(v) >= 0,
                       f"units.per_unit[{i}].capacity_cells_per_step={v!r} must be a non-negative int")
            if "cooldown_steps" in entry:
                v = entry["cooldown_steps"]
                expect(_is_int(v) and int(v) >= 0,
                       f"units.per_unit[{i}].cooldown_steps={v!r} must be a non-negative int")
    strategy_map = cfg.get("strategy_map")
    if strategy_map is not None:
        expect(isinstance(strategy_map, dict), "strategy_map must be a mapping")
        expect(set(STRATEGIES) <= set(strategy_map),
               f"strategy_map must map all strategies {STRATEGIES}, got {sorted(strategy_map)}")
        expect(all(isinstance(strategy_map[s], str) and strategy_map[s].strip() for s in STRATEGIES),
               "strategy_map values must be non-empty strings")
    sp = cfg["units"]["start_position"]
    expect(isinstance(sp, list) and len(sp) > 0, "units.start_position must be a non-empty list")
    if isinstance(sp[0], (list, tuple)):
        starts = sp
    else:
        starts = [sp]
    expect(all(isinstance(p, (list, tuple)) and len(p) == 2 and all(_is_int(v) for v in p) for p in starts),
           f"units.start_position={sp!r} must be [row, col] or a list of [row, col] cells")
    size = int(cfg["grid"]["size"])
    expect(all(0 <= int(p[0]) < size and 0 <= int(p[1]) < size for p in starts),
           f"units.start_position={sp!r} is outside the {size} x {size} grid")
    return (f"size={cfg['grid']['size']}, n_steps={cfg['time']['n_steps']}, "
            f"n_units={cfg['units']['n_units']}, seeds={seeds}, profile={profile}")


def check_layer(proc: Path, name: str, size: int, cfg: dict, base_rel: str = "data/processed"):
    def run() -> str:
        rel = f"{base_rel}/{name}.npy"
        p = proc / f"{name}.npy"
        require_file(p, rel, cfg)
        a = np.load(p, allow_pickle=False)
        expect(a.shape == (size, size), f"shape {a.shape} != {(size, size)}")
        expect(a.dtype == np.float32, f"dtype {a.dtype} != float32")
        expect(bool(np.isfinite(a).all()), "contains NaN or inf")
        lo, hi = float(a.min()), float(a.max())
        if name == "elevation":
            expect(0.0 <= lo and hi <= 6000.0, f"range {_fmt(a)} outside 0..6000")
        elif name == "slope":
            expect(lo >= 0.0 and hi <= 90.0, f"range {_fmt(a)} outside 0..90")
        else:
            expect(0.0 <= lo and hi <= 1.0, f"range {_fmt(a)} outside 0..1")
        return f"range {_fmt(a)}, mean {float(a.mean()):.3g}"
    return run


def check_wind(proc: Path, n_steps: int, cfg: dict, base_rel: str = "data/processed"):
    def run() -> str:
        rel = f"{base_rel}/wind_schedule.npy"
        p = proc / "wind_schedule.npy"
        require_file(p, rel, cfg)
        w = np.load(p, allow_pickle=False)
        expect(w.shape == (n_steps, 2), f"shape {w.shape} != {(n_steps, 2)}")
        expect(w.dtype == np.float32, f"dtype {w.dtype} != float32")
        expect(bool(np.isfinite(w).all()), "contains NaN or inf")
        expect(0.0 <= w[:, 0].min() and w[:, 0].max() <= 120.0, f"speed range {_fmt(w[:, 0])} outside 0..120")
        expect(0.0 <= w[:, 1].min() and w[:, 1].max() <= 360.0, f"direction range {_fmt(w[:, 1])} outside 0..360")
        return (f"speed {_fmt(w[:, 0])} km/h, direction {_fmt(w[:, 1])} deg, "
                f"start dir {float(w[0, 1]):.0f}, end dir {float(w[-1, 1]):.0f}")
    return run


def check_model_metrics(proc: Path, cfg: dict, base_rel: str = "data/processed"):
    def run() -> str:
        rel = f"{base_rel}/model_metrics.json"
        p = proc / "model_metrics.json"
        require_file(p, rel, cfg)
        m = json.loads(p.read_text(encoding="utf-8"))
        for key in ("roc_auc", "precision", "recall"):
            expect(key in m, f"missing key {key}")
            expect(_is_num(m[key]) and 0.0 <= float(m[key]) <= 1.0, f"{key}={m[key]!r} outside 0..1")
        expect("confusion_matrix" in m, "missing key confusion_matrix")
        cm = np.asarray(m["confusion_matrix"])
        expect(cm.shape == (2, 2), f"confusion_matrix shape {cm.shape} != (2, 2)")
        expect(bool(np.issubdtype(cm.dtype, np.integer)) and int(cm.min()) >= 0, "confusion_matrix must be non-negative ints")
        cm_i = cm.astype(np.int64)
        tn, fp, fn, tp = int(cm_i[0, 0]), int(cm_i[0, 1]), int(cm_i[1, 0]), int(cm_i[1, 1])
        tol = float(cfg["checks"]["metric_tolerance"])
        want_precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        want_recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        expect(abs(float(m["precision"]) - want_precision) <= tol,
               f"precision={m['precision']} != TP/(TP+FP)={tp}/({tp}+{fp})={want_precision:.3f}")
        expect(abs(float(m["recall"]) - want_recall) <= tol,
               f"recall={m['recall']} != TP/(TP+FN)={tp}/({tp}+{fn})={want_recall:.3f}")
        fi = m.get("feature_importance")
        expect(isinstance(fi, dict) and len(fi) > 0, "feature_importance must be a non-empty object")
        expect(all(_is_num(v) for v in fi.values()), "feature_importance values must be numbers")
        return (f"roc_auc={m['roc_auc']}, precision={m['precision']}, recall={m['recall']}, "
                f"cm=[[{tn},{fp}],[{fn},{tp}]], {len(fi)} features")
    return run


def check_run(results: Path, strategy: str, seed: int, n_steps: int, size: int, n_units: int, cfg: dict,
              base_rel: str = "results", proc: Path | None = None, proc_rel: str = "data/processed"):
    def run() -> str:
        rel = f"{base_rel}/{strategy}_{seed}.npz"
        p = results / f"{strategy}_{seed}.npz"
        require_file(p, rel, cfg)
        with np.load(p, allow_pickle=True) as z:
            keys = set(z.files)
            need = {"fire_state", "unit_positions", "unit_actions", "replan_events", "metrics"}
            expect(need <= keys, f"missing keys {sorted(need - keys)}")
            fs = z["fire_state"]
            up = z["unit_positions"]
            raw_actions = z["unit_actions"]
            raw_events = z["replan_events"]
            raw_metrics = z["metrics"]
            _keys = set(z.files)
            _run_wind = z["wind_schedule"] if "wind_schedule" in _keys else None
            _run_data_sources = None
            if "data_sources" in _keys:
                try:
                    _run_data_sources = z["data_sources"]
                    if isinstance(_run_data_sources, np.ndarray):
                        _run_data_sources = (_run_data_sources.item()
                                            if _run_data_sources.shape == ()
                                            else _run_data_sources.tolist())
                except Exception:  # noqa: BLE001
                    _run_data_sources = None
            _run_layer_source = None
            if "layer_source" in _keys:
                try:
                    v = z["layer_source"]
                    _run_layer_source = v.item() if isinstance(v, np.ndarray) and v.shape == () else (v.tolist() if isinstance(v, np.ndarray) else v)
                except Exception:  # noqa: BLE001
                    _run_layer_source = None
            _run_layer_hash = None
            if "layer_hash" in _keys:
                try:
                    v = z["layer_hash"]
                    _run_layer_hash = v.item() if isinstance(v, np.ndarray) and v.shape == () else (v.tolist() if isinstance(v, np.ndarray) else v)
                except Exception:  # noqa: BLE001
                    _run_layer_hash = None
            _run_layers = None
            if "layers" in _keys:
                try:
                    v = z["layers"]
                    _run_layers = v.item() if isinstance(v, np.ndarray) and v.shape == () else (v.tolist() if isinstance(v, np.ndarray) else v)
                except Exception:  # noqa: BLE001
                    _run_layers = None

        rules = unit_rules(cfg, n_units)
        speeds = [float(r["speed_cells_per_step"]) for r in rules]
        cooldowns = [int(r["cooldown_steps"]) for r in rules]
        cell_m = float(cfg["grid"]["cell_size_m"])
        dist_tol = float(cfg["checks"]["distance_tolerance_m"])

        # fire_state
        expect(fs.shape == (n_steps + 1, size, size), f"fire_state shape {fs.shape} != {(n_steps + 1, size, size)}")
        expect(fs.dtype == np.int8, f"fire_state dtype {fs.dtype} != int8")
        expect(set(np.unique(fs).tolist()) <= {0, 1, 2, 3}, f"fire_state values {sorted(set(np.unique(fs).tolist()))}")
        expect(int((fs[0] == 1).sum()) > 0, "fire_state[0] has no burning cell (ignition missing)")
        expect(int((fs[0] == 2).sum()) == 0 and int((fs[0] == 3).sum()) == 0, "fire_state[0] has burnt or protected cells")
        reverted = (fs[:-1] == 2) & (fs[1:] != 2)
        n_rev = int(reverted.sum())
        expect(n_rev == 0, f"fire_state has {n_rev} burnt cell(s) that revert to a non-burnt value")

        # unit_positions
        expect(up.shape == (n_steps + 1, n_units, 2), f"unit_positions shape {up.shape} != {(n_steps + 1, n_units, 2)}")
        expect(np.issubdtype(up.dtype, np.integer), f"unit_positions dtype {up.dtype} is not integer")
        expect(up.min() >= 0 and up.max() < size, f"unit_positions range [{up.min()}, {up.max()}] outside 0..{size - 1}")

        # unit speed: each unit k moves at most floor(speed_k) cell steps per step
        up_i = up.astype(np.int64)
        step_d = np.abs(np.diff(up_i, axis=0))  # (n_steps, n_units, 2)
        step_cells = step_d.max(axis=2)  # (n_steps, n_units) Chebyshev cells moved
        budgets = np.array([step_budget(s) for s in speeds], dtype=np.int64)
        over = step_cells > budgets[None, :]
        if bool(over.any()):
            cand = np.argwhere(over)
            worst_t, worst_k = max(cand.tolist(), key=lambda p: int(step_cells[p[0], p[1]] - budgets[p[1]]))
            expect(False,
                   f"unit speed: unit {int(worst_k)} moves {int(step_cells[worst_t, worst_k])} cells in one step "
                   f"at step {int(worst_t)} > floor(speed) {int(budgets[worst_k])} cells "
                   f"(units.per_unit[{int(worst_k)}].speed_cells_per_step={speeds[worst_k]})")

        # unit_actions
        expect(isinstance(raw_actions, np.ndarray) and raw_actions.dtype == object, "unit_actions must be an object array")
        actions = list(raw_actions)
        move_keys = set()
        for i, a in enumerate(actions):
            expect(isinstance(a, dict), f"action {i} is not a dict")
            expect(set(a.keys()) == ACTION_KEYS, f"action {i} keys {sorted(a.keys())} != {sorted(ACTION_KEYS)}")
            expect(_is_int(a["unit_id"]) and 0 <= int(a["unit_id"]) < n_units, f"action {i} unit_id={a['unit_id']}")
            expect(_is_int(a["step"]) and 0 <= int(a["step"]) < n_steps, f"action {i} step={a['step']}")
            expect(a["action"] in {"move", "suppress", "firebreak"}, f"action {i} action={a['action']!r}")
            tgt = a["target"]
            expect(isinstance(tgt, (list, tuple)) and len(tgt) == 2
                   and all(_is_int(v) and 0 <= int(v) < size for v in tgt), f"action {i} target={tgt!r}")
            expect(_is_num(a["risk_score"]) and 0.0 <= float(a["risk_score"]) <= 1.0, f"action {i} risk_score={a['risk_score']}")
            expect(_is_num(a["wind_alignment"]) and -1.0 <= float(a["wind_alignment"]) <= 1.0,
                   f"action {i} wind_alignment={a['wind_alignment']}")
            expect(_is_num(a["distance"]) and float(a["distance"]) >= 0.0 and np.isfinite(float(a["distance"])),
                   f"action {i} distance={a['distance']}")
            t_int, k_int = int(a["step"]), int(a["unit_id"])
            before = [int(v) for v in up[t_int, k_int]]
            after = [int(v) for v in up[t_int + 1, k_int]]
            if a["action"] == "move":
                target = [int(v) for v in tgt]
                violation = move_rule_violation(before, after, target, speeds[k_int])
                expect(violation is None,
                       f"move action {i} (step {t_int}, unit {k_int}): {violation}")
                moved = move_distance_cells(before, after)
                want_m = moved * cell_m
                expect(abs(float(a["distance"]) - want_m) <= dist_tol,
                       f"move action {i}: distance {a['distance']} != {moved:.3f} cells x {cell_m} m = {want_m}")
                move_keys.add((t_int, k_int))
            else:
                expect(float(a["distance"]) == 0.0, f"action {i} is {a['action']} but distance != 0")
                expect(after == before,
                       f"{a['action']} action {i} (step {t_int}, unit {k_int}) changed the unit position "
                       f"from {before} to {after}")
        # every position change must come from a move action at that step
        for t_int, k_int in zip(*np.nonzero(step_cells > 0)):
            expect((int(t_int), int(k_int)) in move_keys,
                   f"unit {int(k_int)} changed position at step {int(t_int)} without a move action")
        # per-unit cooldown: suppress/firebreak actions of unit k are more than
        # cooldown_steps[k] steps apart (units.per_unit[k].cooldown_steps)
        act_times = sorted((int(a["step"]), int(a["unit_id"])) for a in actions
                           if a["action"] in ("suppress", "firebreak"))
        last_by_unit: dict[int, int] = {}
        for t_int, k_int in act_times:
            cd = cooldowns[k_int]
            if k_int in last_by_unit:
                gap = t_int - last_by_unit[k_int]
                expect(gap > cd,
                       f"cooldown: unit {k_int} acted at steps {last_by_unit[k_int]} and {t_int} "
                       f"with cooldown {cd} steps (units.per_unit[{k_int}].cooldown_steps)")
            last_by_unit[k_int] = t_int
        if strategy == "none":
            expect(len(actions) == 0, f"strategy none must have no actions, found {len(actions)}")

        # replan_events
        expect(isinstance(raw_events, np.ndarray) and raw_events.dtype == object, "replan_events must be an object array")
        events = list(raw_events)
        for i, ev in enumerate(events):
            expect(isinstance(ev, (tuple, list)) and len(ev) == 2, f"replan event {i} is not a (step, reason) pair")
            expect(_is_int(ev[0]) and 0 <= int(ev[0]) <= n_steps, f"replan event {i} step={ev[0]}")
            expect(isinstance(ev[1], str) and len(ev[1]) > 0, f"replan event {i} reason={ev[1]!r}")
        if strategy == "none":
            expect(len(events) == 0, f"strategy none must have no replan events, found {len(events)}")

        # metrics
        expect(isinstance(raw_metrics, np.ndarray) and raw_metrics.dtype == object and raw_metrics.shape == (),
               "metrics must be a 0-d object array holding a dict")
        mt = raw_metrics.item()
        expect(isinstance(mt, dict), "metrics is not a dict")
        expect(set(mt.keys()) == METRIC_KEYS, f"metrics keys {sorted(mt.keys())} != {sorted(METRIC_KEYS)}")
        expect(_is_int(mt["burned_cells"]) and 0 <= int(mt["burned_cells"]) <= size * size, f"burned_cells={mt['burned_cells']}")
        expect(int(mt["burned_cells"]) == int((fs[-1] == 2).sum()),
               f"burned_cells={mt['burned_cells']} != burnt cells in final state {int((fs[-1] == 2).sum())}")
        expect(_is_int(mt["containment_step"]) and -1 <= int(mt["containment_step"]) <= n_steps,
               f"containment_step={mt['containment_step']}")
        if int(mt["containment_step"]) != -1:
            cs = int(mt["containment_step"])
            expect(int((fs[cs] == 1).sum()) == 0, f"fire still burns at containment_step {cs}")
            if cs > 1:
                expect(int((fs[1:cs] == 1).sum(axis=(1, 2)).min()) > 0,
                       "containment_step is not the first step without burning")
        expect(_is_int(mt["units_used"]) and 0 <= int(mt["units_used"]) <= n_units, f"units_used={mt['units_used']}")
        expect(int(mt["units_used"]) == len({int(a["unit_id"]) for a in actions}),
               f"units_used={mt['units_used']} does not match the actions")
        expect(_is_num(mt["distance"]) and float(mt["distance"]) >= 0.0, f"distance={mt['distance']}")
        total_dist = sum(float(a["distance"]) for a in actions)
        expect(abs(float(mt["distance"]) - total_dist) <= dist_tol,
               f"distance={mt['distance']} != sum of action distances {total_dist:.1f}")
        if strategy == "none":
            expect(int(mt["units_used"]) == 0 and float(mt["distance"]) == 0.0, "strategy none must not use units")

        # Optional consistency: run unit starts must equal units.json (real profile).
        _real_root_rel = _norm_rel((cfg.get("paths") or {}).get("real_root", "data_real")).strip("/")
        _units_json_path = Path(results).parent / _real_root_rel / "units.json"
        if _units_json_path.exists() and str(cfg.get("data_profile", "")).lower() == "real":
            try:
                _uj = json.loads(_units_json_path.read_text(encoding="utf-8"))
                _expected_starts = [tuple(int(v) for v in u.get("start", []))
                                    for u in (_uj.get("units") or [])]
            except Exception:  # noqa: BLE001
                _expected_starts = None
            if _expected_starts is not None and len(_expected_starts) == n_units:
                _run_starts = [tuple(int(v) for v in row) for row in up[0].tolist()]
                expect(_run_starts == [tuple(int(v) for v in s) for s in _expected_starts],
                       f"unit starts { _run_starts} != units.json {_expected_starts}")

        # Optional consistency: scenario id and ignition cell.
                # Re-read scenario_id from the already-opened run (z is closed); use _keys.
        _scenario_value = None
        if "scenario_id" in _keys:
            try:
                with np.load(p, allow_pickle=True) as _z2:
                    _sv = _z2["scenario_id"]
                    _scenario_value = _sv.item() if isinstance(_sv, np.ndarray) and _sv.shape == () else (
                        _sv.tolist() if isinstance(_sv, np.ndarray) else _sv)
            except Exception:  # noqa: BLE001
                _scenario_value = None
        if _scenario_value is not None:
            _catalog = Path(results).parent.parent / "real dataset" / "scenario_catalog.csv"
            _expected_ign = None
            if _catalog.exists():
                try:
                    import csv as _csv
                    with _catalog.open(newline="", encoding="utf-8") as _fh:
                        for _row in _csv.DictReader(_fh):
                            if str(_row.get("scenario_id")) == str(_scenario_value):
                                cell = str(_row.get("initial_ignition_cell", "")).strip()
                                if cell.startswith("C") and cell[1:].isdigit():
                                    _idx = int(cell[1:])
                                    _expected_ign = {(size - 1 - (_idx // size), _idx % size)}
                                break
                except Exception:  # noqa: BLE001
                    _expected_ign = None
            if _expected_ign is not None:
                _actual_ign = {(int(r), int(c)) for r, c in np.argwhere(fs[0] == 1).tolist()}
                expect(_actual_ign == _expected_ign,
                       f"scenario {_scenario_value}: ignition {_actual_ign} != {_expected_ign}")
        else:
            if "scenario_id" not in keys:
                raise OutcomeWarning("run does not record its scenario")

        # Optional consistency: wind_schedule vs dashboard wind.
        wind_tol = float((cfg.get("checks") or {}).get("wind_tolerance", 0.1))
        recorded_wind = _run_wind if '_run_wind' in locals() else None
        if recorded_wind is not None:
            rw = np.asarray(recorded_wind)
            expect(rw.shape == (n_steps, 2), f"wind_schedule shape {rw.shape} != {(n_steps, 2)}")
            expect(rw.dtype in (np.float32, np.float64), f"wind_schedule dtype {rw.dtype} not float")
            expect(bool(np.isfinite(rw).all()), "wind_schedule contains NaN or inf")
            dash_wind = None
            if proc is not None:
                dw_path = Path(proc) / "wind_schedule.npy"
                if dw_path.exists():
                    dash_wind = np.load(dw_path, allow_pickle=False)
            if dash_wind is not None:
                expect(np.asarray(dash_wind).shape == rw.shape,
                       f"wind_schedule shape {rw.shape} != dashboard {np.asarray(dash_wind).shape}")
                if not np.allclose(rw, np.asarray(dash_wind), atol=wind_tol, rtol=0.0):
                    raise AssertionError("run used different wind than dashboard")
        else:
            # only warn if the run file has no wind_schedule key at all
            if "wind_schedule" not in keys:
                raise OutcomeWarning("run does not record its wind")

        # Optional consistency: layers (source name or hash).
        dash_layer_source = None
        if proc is not None:
            # try data_source.json next to processed parent
            try:
                ds_path = Path(proc).parent / "data_source.json"
                if ds_path.exists():
                    _p = json.loads(ds_path.read_text(encoding="utf-8"))
                    if isinstance(_p, dict) and "layer_source" in _p:
                        dash_layer_source = str(_p["layer_source"])
            except Exception:  # noqa: BLE001
                dash_layer_source = None
        if dash_layer_source is None:
            dash_layer_source = str((cfg.get("paths") or {}).get("layer_source", "core")).lower()

        recorded_layer = None
        if isinstance(_run_data_sources, dict) and "layers" in _run_data_sources:
            recorded_layer = _run_data_sources.get("layers")
        elif _run_layer_source is not None:
            recorded_layer = _run_layer_source
        elif _run_layers is not None:
            recorded_layer = _run_layers

        if recorded_layer is not None:
            # normalise dict->value if needed
            if isinstance(recorded_layer, dict):
                # use first value if all same, else the dict itself
                vals = list(recorded_layer.values())
                if vals and all(v == vals[0] for v in vals):
                    recorded_layer = vals[0]
            if isinstance(recorded_layer, str):
                if recorded_layer.lower() in ("core", "public"):
                    if recorded_layer.lower() != str(dash_layer_source).lower():
                        raise AssertionError("run used different layers than dashboard")
            # layer hash comparison
            if _run_layer_hash is not None and proc is not None:
                try:
                    import hashlib as _hl
                    h = _hl.sha256()
                    for name in ("elevation", "slope", "vegetation", "moisture"):
                        lp = Path(proc) / f"{name}.npy"
                        if lp.exists():
                            h.update(np.load(lp, allow_pickle=False).tobytes())
                    if str(_run_layer_hash) != h.hexdigest():
                        raise AssertionError("run used different layers than dashboard")
                except AssertionError:
                    raise
                except Exception:  # noqa: BLE001
                    pass
        else:
            if not (isinstance(_run_data_sources, dict) and "layers" in (_run_data_sources or {})):
                raise OutcomeWarning("run does not record its layers")

        return (f"burned={mt['burned_cells']}, contained@{mt['containment_step']}, "
                f"actions={len(actions)}, events={len(events)}")
    return run


def check_burn_prob(results: Path, strategy: str, n_steps: int, size: int, every: int, cfg: dict,
                    base_rel: str = "results"):
    def run() -> str:
        rel = f"{base_rel}/burn_prob_{strategy}.npz"
        p = results / f"burn_prob_{strategy}.npz"
        require_file(p, rel, cfg)
        with np.load(p, allow_pickle=False) as z:
            expect({"burn_prob", "snapshot_steps"} <= set(z.files), f"missing keys, found {sorted(z.files)}")
            bp = z["burn_prob"]
            steps = z["snapshot_steps"]
        expected_steps = np.arange(0, n_steps + 1, every)
        expect(np.array_equal(steps, expected_steps), f"snapshot_steps {steps.tolist()[:4]}... != 0..{n_steps} step {every}")
        expect(bp.shape == (len(expected_steps), size, size),
               f"shape {bp.shape} != {(len(expected_steps), size, size)}")
        expect(bp.dtype == np.float32, f"dtype {bp.dtype} != float32")
        expect(bool(np.isfinite(bp).all()), "contains NaN or inf")
        expect(float(bp.min()) >= 0.0 and float(bp.max()) <= 1.0, f"range {_fmt(bp)} outside 0..1")
        diffs = np.diff(bp.astype(np.float64), axis=0)
        expect(float(diffs.min()) >= -1e-6, f"burn_prob decreases over time (min diff {float(diffs.min()):.3g})")
        return f"snapshots={len(expected_steps)}, final mean={float(bp[-1].mean()):.3f}, max={float(bp[-1].max()):.2f}"
    return run


def check_leaderboard(results: Path, seeds: list[int], cfg: dict, base_rel: str = "results"):
    def run() -> str:
        rel = f"{base_rel}/leaderboard.csv"
        p = results / "leaderboard.csv"
        require_file(p, rel, cfg)
        df = pd.read_csv(p)
        expect(list(df.columns) == LEADERBOARD_COLS, f"columns {list(df.columns)} != {LEADERBOARD_COLS}")
        expect(list(df["strategy"]) == STRATEGIES, f"strategies {list(df['strategy'])} != {STRATEGIES}")
        num = df.drop(columns=["strategy"])
        expect(bool(num.apply(pd.to_numeric, errors="coerce").notna().all().all()), "non-numeric values found")
        expect(bool(np.isfinite(num.to_numpy(dtype=float)).all()), "non-finite values found")
        expect((df["n_seeds"] == len(seeds)).all(), f"n_seeds must equal {len(seeds)}")

        # Recompute every mean and std from the run files.
        tol = float(cfg["checks"]["summary_tolerance"])
        lb = df.set_index("strategy")
        for strategy in STRATEGIES:
            row = lb.loc[strategy]
            metrics = []
            for seed in seeds:
                run_rel = f"{base_rel}/{strategy}_{seed}.npz"
                run_path = results / f"{strategy}_{seed}.npz"
                require_file(run_path, run_rel, cfg)
                with np.load(run_path, allow_pickle=True) as z:
                    m = z["metrics"].item()
                expect(isinstance(m, dict) and set(METRIC_NAMES) <= set(m.keys()),
                       f"{run_rel}: metrics missing keys {sorted(set(METRIC_NAMES) - set(m.keys() if isinstance(m, dict) else []))}")
                metrics.append(m)
            for key in METRIC_NAMES:
                vals = np.array([m[key] for m in metrics], dtype=float)
                mean = float(vals.mean())
                std = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
                got_mean = float(row[f"{key}_mean"])
                got_std = float(row[f"{key}_std"])
                expect(abs(got_mean - mean) <= tol,
                       f"{strategy}: {key}_mean={got_mean} != recomputed {mean:.3f} from run files")
                expect(abs(got_std - std) <= tol,
                       f"{strategy}: {key}_std={got_std} != recomputed {std:.3f} from run files")
        return ", ".join(f"{r.strategy}={r.burned_cells_mean:.0f}" for r in df.itertuples())
    return run


def _load_sensitivity_raw(root: Path, cfg: dict, proc_rel: str = "data/processed",
                          results_rel: str = "results") -> dict:
    """Per-seed burned cells for every (strategy, n_units) of the sweep.

    Uses {results}/sensitivity_runs.csv when it exists. Otherwise, in the mock
    profile only, it recomputes with the deterministic mock generator. The real
    profile never recomputes real sensitivity from the mock generator. The
    result is cached by config + layer + wind content, so repeated checks are
    fast.
    """
    seeds = [int(s) for s in cfg["runs"]["seeds"]]
    n_sens = int(cfg["sensitivity"]["seeds"])
    expect(2 <= n_sens <= len(seeds),
           f"sensitivity.seeds={n_sens} must be an int between 2 and len(runs.seeds)={len(seeds)}")
    sens_seeds = seeds[:n_sens]
    n_units_list = [int(n) for n in cfg["sensitivity"]["n_units"]]
    expected_pairs = {(s, nu) for s in STRATEGIES for nu in n_units_list}

    raw_rel = f"{results_rel}/sensitivity_runs.csv"
    raw_path = root / results_rel / "sensitivity_runs.csv"
    if not raw_path.exists() and str(cfg.get("data_profile", "mock")).lower() == "real":
        require_file(raw_path, raw_rel, cfg)
    if raw_path.exists():
        rdf = pd.read_csv(raw_path)
        expect(list(rdf.columns) == SENSITIVITY_RUNS_COLS,
               f"sensitivity_runs.csv columns {list(rdf.columns)} != {SENSITIVITY_RUNS_COLS}")
        got_pairs = set(zip(rdf["strategy"], rdf["n_units"].astype(int)))
        expect(got_pairs == expected_pairs, "sensitivity_runs.csv rows do not match strategy x sensitivity.n_units")
        dup_mask = rdf.duplicated(["strategy", "n_units", "seed"], keep=False)
        if bool(dup_mask.any()):
            dups = rdf[dup_mask].sort_values(["strategy", "n_units", "seed"])
            names = sorted({f"{r.strategy} n_units={int(r.n_units)} seed={int(r.seed)}"
                            for r in dups.itertuples(index=False)})
            raise AssertionError("sensitivity_runs.csv duplicate (strategy, n_units, seed) rows: "
                                 + ", ".join(names))
        raw = {}
        seed_sets = {}
        for (strategy, nu), g in rdf.groupby(["strategy", "n_units"]):
            key = (str(strategy), int(nu))
            raw[key] = g["burned_cells"].to_numpy(dtype=float)
            seed_sets[key] = set(g["seed"].astype(int).tolist())
        from collections import Counter
        set_counts = Counter(frozenset(s) for s in seed_sets.values())
        ref_set = set(max(set_counts.items(), key=lambda kv: (kv[1], sorted(kv[0])))[0])
        for key in sorted(seed_sets):
            got = seed_sets[key]
            if got != ref_set:
                missing = sorted(ref_set - got)
                extra = sorted(got - ref_set)
                parts = []
                if missing:
                    parts.append(f"missing seeds {missing}")
                if extra:
                    parts.append(f"extra seeds {extra}")
                raise AssertionError(
                    f"sensitivity_runs.csv {key[0]} n_units={key[1]}: seed set differs from other cells "
                    f"({'; '.join(parts)})")
        required = sorted(set(sens_seeds))
        for key in sorted(seed_sets):
            missing_cfg = sorted(set(required) - seed_sets[key])
            if missing_cfg:
                raise AssertionError(
                    f"sensitivity_runs.csv {key[0]} n_units={key[1]}: missing config seeds {missing_cfg}")
        return raw

    size = int(cfg["grid"]["size"])
    n_steps = int(cfg["time"]["n_steps"])
    proc = root / proc_rel
    layers = {}
    for name in ("elevation", "slope", "vegetation", "moisture", "risk_map"):
        rel = f"{proc_rel}/{name}.npy"
        path = proc / f"{name}.npy"
        require_file(path, rel, cfg)
        arr = np.load(path, allow_pickle=False)
        expect(arr.shape == (size, size), f"{rel} shape {arr.shape} != {(size, size)}")
        layers[name] = arr
    wind_rel = f"{proc_rel}/wind_schedule.npy"
    wind_path = proc / "wind_schedule.npy"
    require_file(wind_path, wind_rel, cfg)
    wind = np.load(wind_path, allow_pickle=False)
    expect(wind.shape == (n_steps, 2), f"{wind_rel} shape {wind.shape} != {(n_steps, 2)}")

    key_src = json.dumps(
        {k: cfg.get(k) for k in ("grid", "time", "units", "wind", "runs", "monte_carlo",
                                 "sensitivity", "mock", "project")},
        sort_keys=True, default=str,
    )
    h = hashlib.sha256(key_src.encode("utf-8"))
    for name in sorted(layers):
        h.update(np.ascontiguousarray(layers[name]).tobytes())
    h.update(np.ascontiguousarray(wind).tobytes())
    key = h.hexdigest()
    if key not in _SENSITIVITY_CACHE:
        try:
            from mock.make_mock import simulate
        except Exception as exc:
            raise AssertionError(
                "cannot recompute sensitivity: results/sensitivity_runs.csv is missing and the mock generator "
                "is not importable") from exc
        raw = {}
        for strategy in STRATEGIES:
            for nu in n_units_list:
                burns = [
                    int(simulate(layers, wind, cfg, strategy, seed, n_units=nu, record=False)["metrics"]["burned_cells"])
                    for seed in sens_seeds
                ]
                raw[(strategy, nu)] = np.array(burns, dtype=float)
        _SENSITIVITY_CACHE.clear()
        _SENSITIVITY_CACHE[key] = raw
    return _SENSITIVITY_CACHE[key]


def _sensitivity_stats(burns: np.ndarray, confidence: float) -> tuple[float, float, float]:
    from scipy.stats import t as student_t

    n = len(burns)
    mean = float(burns.mean())
    if n > 1:
        std = float(burns.std(ddof=1))
        half = float(student_t.ppf(1.0 - (1.0 - confidence) / 2.0, n - 1) * std / np.sqrt(n))
    else:
        half = 0.0
    return mean, max(mean - half, 0.0), mean + half


def check_sensitivity(results: Path, cfg: dict, root: Path | None = None,
                      proc_rel: str = "data/processed", results_rel: str = "results"):
    def run() -> str:
        rel = f"{results_rel}/sensitivity.csv"
        p = results / "sensitivity.csv"
        require_file(p, rel, cfg)
        df = pd.read_csv(p)
        expect(list(df.columns) == SENSITIVITY_COLS, f"columns {list(df.columns)} != {SENSITIVITY_COLS}")
        expect(set(df["strategy"]) == set(STRATEGIES), f"strategies {sorted(set(df['strategy']))} != {STRATEGIES}")
        expected_pairs = {(s, int(n)) for s in STRATEGIES for n in cfg["sensitivity"]["n_units"]}
        got_pairs = set(zip(df["strategy"], df["n_units"].astype(int)))
        expect(got_pairs == expected_pairs, "rows do not match strategy x sensitivity.n_units")
        for col in ("n_units", "mean_burned", "ci_low", "ci_high"):
            expect(bool(np.isfinite(pd.to_numeric(df[col]).to_numpy(dtype=float)).all()), f"{col} has non-finite values")
        expect((df["n_units"] > 0).all(), "n_units must be positive")
        expect(bool(((df["ci_low"] <= df["mean_burned"]) & (df["mean_burned"] <= df["ci_high"])).all()),
               "need ci_low <= mean_burned <= ci_high")

        # Recompute mean and 95% CI from the raw runs.
        tol = float(cfg["checks"]["summary_tolerance"])
        confidence = float(cfg["sensitivity"]["confidence"])
        base_root = results.parent if root is None else root
        raw = _load_sensitivity_raw(base_root, cfg, proc_rel, results_rel)
        seed_counts = sorted({len(raw[key]) for key in raw})
        n_seeds = seed_counts[0] if len(seed_counts) == 1 else seed_counts
        for row in df.itertuples(index=False):
            key = (str(row.strategy), int(row.n_units))
            expect(key in raw, f"sensitivity: no raw runs for strategy={key[0]}, n_units={key[1]}")
            mean, lo, hi = _sensitivity_stats(raw[key], confidence)
            expect(abs(float(row.mean_burned) - mean) <= tol,
                   f"sensitivity {key}: mean_burned={row.mean_burned} != recomputed {mean:.3f} over all rows")
            expect(abs(float(row.ci_low) - lo) <= tol,
                   f"sensitivity {key}: ci_low={row.ci_low} != recomputed {lo:.3f} over all rows")
            expect(abs(float(row.ci_high) - hi) <= tol,
                   f"sensitivity {key}: ci_high={row.ci_high} != recomputed {hi:.3f} over all rows")
        return (f"{len(df)} rows, {len(cfg['sensitivity']['n_units'])} unit counts x {len(STRATEGIES)} strategies, "
                f"{n_seeds} seeds per cell")
    return run


def check_outcome_ordering(results: Path, cfg: dict, strict: bool, base_rel: str = "results"):
    def run() -> str:
        rel = f"{base_rel}/leaderboard.csv"
        p = results / "leaderboard.csv"
        require_file(p, rel, cfg)
        df = pd.read_csv(p)
        expect(set(df["strategy"]) == set(STRATEGIES), f"strategies {sorted(set(df['strategy']))} != {STRATEGIES}")
        means = df.set_index("strategy")["burned_cells_mean"].astype(float)
        vals = [float(means[s]) for s in STRATEGIES]
        detail = ", ".join(f"{s}={v:.0f}" for s, v in zip(STRATEGIES, vals))
        ok = all(vals[i] >= vals[i + 1] for i in range(len(vals) - 1))
        if not ok:
            _outcome_fail(f"expected none >= nearest >= risk >= risk_firebreak on burned area, got {detail}", strict)
        return detail
    return run


def check_outcome_sensitivity_trend(results: Path, cfg: dict, strict: bool, base_rel: str = "results"):
    def run() -> str:
        rel = f"{base_rel}/sensitivity.csv"
        p = results / "sensitivity.csv"
        require_file(p, rel, cfg)
        df = pd.read_csv(p)
        expect(set(df["strategy"]) == set(STRATEGIES), f"strategies {sorted(set(df['strategy']))} != {STRATEGIES}")
        tol = float(cfg["checks"]["summary_tolerance"])
        bad = []
        for strategy in STRATEGIES:
            rows = df[df["strategy"] == strategy].sort_values("n_units")
            vals = rows["mean_burned"].astype(float).to_numpy()
            units = rows["n_units"].astype(int).to_numpy()
            for i in range(len(vals) - 1):
                if vals[i + 1] > vals[i] + tol:
                    bad.append(f"{strategy}: n_units {units[i]}->{units[i + 1]} mean_burned {vals[i]:.3f}->{vals[i + 1]:.3f}")
        if bad:
            _outcome_fail("mean_burned must fall (or stay equal) as n_units rises: " + "; ".join(bad), strict)
        return f"{len(STRATEGIES)} strategies non-increasing with n_units"
    return run


# --------------------------------------------------------------------------
# Entry points
# --------------------------------------------------------------------------

def check_units_core_consistency(root: Path, cfg: dict) -> str:
    """When resources.csv and units_core.json both exist, their unit tables must match."""
    root = Path(root)
    resources_rel = str((cfg.get("paths") or {}).get("core_resources",
                         "../data/raw/core_reference/resources.csv"))
    resources_path = root / resources_rel
    units_core_path = root / "data" / "processed" / "units_core.json"
    if not resources_path.exists() or not units_core_path.exists():
        return "skipped"
    import sys
    from pathlib import Path as _P
    _repo = _P(root).resolve().parent
    if str(_repo) not in sys.path:
        sys.path.insert(0, str(_repo))
    try:
        from fireline.sim import coredata as _coredata
    except Exception as exc:  # noqa: BLE001
        raise AssertionError(f"resources.csv vs units_core.json: could not import coredata: {exc}")
    try:
        derived = _coredata.units_from_resources(
            str(resources_path),
            time_step_minutes=float((cfg.get("time") or {}).get("step_minutes", 10.0)),
            cell_size_m=float((cfg.get("grid") or {}).get("cell_size_m", 100.0)),
            orientation="engine")
    except Exception as exc:  # noqa: BLE001
        raise AssertionError(f"resources.csv vs units_core.json: could not read resources.csv: {exc}")
    try:
        core_payload = json.loads(units_core_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AssertionError(f"resources.csv vs units_core.json: could not read units_core.json: {exc}")
    core_list = core_payload.get("units") if isinstance(core_payload, dict) else None
    if not isinstance(core_list, list):
        raise AssertionError("resources.csv vs units_core.json: units_core.json has no units list")
    if len(derived) != len(core_list):
        raise AssertionError(
            f"resources.csv vs units_core.json: unit count differs "
            f"({len(derived)} vs {len(core_list)})")
    for i, (d, c) in enumerate(zip(derived, core_list)):
        if not isinstance(c, dict):
            raise AssertionError(f"resources.csv vs units_core.json: unit {i} is not an object")
        if str(d.get("id")) != str(c.get("id", c.get("unit_id", i))):
            raise AssertionError(
                f"resources.csv vs units_core.json: unit {i} id differs "
                f"({d.get('id')} vs {c.get('id', c.get('unit_id'))})")
        if list(d["start"]) != [int(x) for x in (c.get("start") or [])]:
            raise AssertionError(
                f"resources.csv vs units_core.json: unit {i} start differs "
                f"({d['start']} vs {c.get('start')})")
        if abs(float(d["speed_cells_per_step"]) - float(c.get("speed_cells_per_step", 0.0))) > 1e-9:
            raise AssertionError(
                f"resources.csv vs units_core.json: unit {i} speed_cells_per_step differs "
                f"({d['speed_cells_per_step']} vs {c.get('speed_cells_per_step')})")
        if int(d["capacity_cells"]) != int(c.get("capacity_cells", c.get("capacity_cells_per_step", -1))):
            raise AssertionError(
                f"resources.csv vs units_core.json: unit {i} capacity_cells differs "
                f"({d['capacity_cells']} vs {c.get('capacity_cells', c.get('capacity_cells_per_step'))})")
        if int(d["cooldown_steps"]) != int(c.get("cooldown_steps", -1)):
            raise AssertionError(
                f"resources.csv vs units_core.json: unit {i} cooldown_steps differs "
                f"({d['cooldown_steps']} vs {c.get('cooldown_steps')})")
    return f"{len(derived)} units consistent"


def check_wind_override_summary(root: Path, cfg: dict, strict: bool = False) -> str:
    """Warn if wind_override summary.csv columns are missing or burned_mean drifts."""
    root = Path(root)
    repo_root = root.parent
    base = repo_root / "fireline" / "outputs" / "wind_override"
    summary_path = base / "summary.csv"
    if not summary_path.exists():
        return "skipped"
    import pandas as pd
    sdf = pd.read_csv(summary_path)
    expected_cols = ["strategy", "seeds", "burned_mean", "burned_std",
                     "burned_gained_before_72", "burned_gained_after_72",
                     "not_contained_rate", "replan_events_mean"]
    missing_cols = [c for c in expected_cols if c not in sdf.columns]
    if missing_cols:
        _outcome_fail(f"wind_override summary.csv missing columns: {missing_cols}", strict)
    burned_path = base / "burned_over_time.csv"
    if burned_path.exists() and "burned_mean" in sdf.columns and "strategy" in sdf.columns:
        bdf = pd.read_csv(burned_path)
        if {"strategy", "seed", "step", "burned_cells"} <= set(bdf.columns):
            last = bdf.groupby(["strategy", "seed"])["burned_cells"].last().reset_index()
            rec = last.groupby("strategy")["burned_cells"].mean()
            for _, row in sdf.iterrows():
                strat = str(row["strategy"])
                if strat in rec.index:
                    diff = abs(float(row["burned_mean"]) - float(rec.loc[strat]))
                    if diff > 0.01:
                        _outcome_fail(
                            f"wind_override {strat}: burned_mean={row['burned_mean']} "
                            f"differs from burned_over_time.csv by {diff:.4f} > 0.01", strict)
    return f"{len(sdf)} strategies in wind_override summary"


def build_report(root: Path = ROOT, mock: bool = True, partial: bool = False,
                 profile: str | None = None) -> Report:
    """Run all checks on the handover files under root.

    mock=True (default) makes outcome checks hard failures, as for the Phase 1
    mock data. The CLI passes mock=False unless --mock is given, so outcome
    checks are warnings on real data.
    partial=True checks only items that exist and lists missing items as
    MISSING with their owner role. profile overrides data_profile from config
    (used by run_all.py --real).
    """
    root = Path(root)
    rep = Report(partial=partial)

    cfg: dict = {}
    try:
        cfg_path = root / "config.yaml"
        expect(cfg_path.exists(), f"file missing: config.yaml (owner: {owner_for(None, 'config.yaml')})")
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if profile is not None and isinstance(cfg, dict):
            cfg = dict(cfg)
            cfg["data_profile"] = profile
    except Exception as exc:  # noqa: BLE001
        rep.add("config.yaml", lambda e=exc: (_ for _ in ()).throw(e))
        return rep

    rep.add("config.yaml", lambda: check_config(cfg))
    if not isinstance(cfg, dict):
        return rep
    proc_rel, results_rel = profile_data_dirs(cfg)
    proc = root / proc_rel
    results = root / results_rel
    size = int(cfg["grid"]["size"])
    n_steps = int(cfg["time"]["n_steps"])
    n_units = int(cfg["units"]["n_units"])
    seeds = [int(s) for s in cfg["runs"]["seeds"]]
    every = int(cfg["monte_carlo"]["snapshot_every"])

    for name in LAYERS:
        rep.add(f"{proc_rel}/{name}.npy", check_layer(proc, name, size, cfg, base_rel=proc_rel))
    rep.add(f"{proc_rel}/wind_schedule.npy", check_wind(proc, n_steps, cfg, base_rel=proc_rel))
    rep.add(f"{proc_rel}/model_metrics.json", check_model_metrics(proc, cfg, base_rel=proc_rel))

    _units_core_path = root / "data" / "processed" / "units_core.json"
    _resources_path = root / str((cfg.get("paths") or {}).get("core_resources", "../data/raw/core_reference/resources.csv"))
    if _units_core_path.exists() and _resources_path.exists():
        rep.add("data/processed/units_core.json vs core resources.csv",
                lambda: check_units_core_consistency(root, cfg))

    _wo_summary = root.parent / "fireline" / "outputs" / "wind_override" / "summary.csv"
    if _wo_summary.exists():
        rep.add("fireline/outputs/wind_override/summary.csv",
                lambda m=mock: check_wind_override_summary(root, cfg, m))

    for strategy in STRATEGIES:
        for seed in seeds:
            rep.add(f"{results_rel}/{strategy}_{seed}.npz",
                    check_run(results, strategy, seed, n_steps, size, n_units, cfg,
                             base_rel=results_rel, proc=proc, proc_rel=proc_rel))
    for strategy in STRATEGIES:
        rep.add(f"{results_rel}/burn_prob_{strategy}.npz",
                check_burn_prob(results, strategy, n_steps, size, every, cfg, base_rel=results_rel))

    rep.add(f"{results_rel}/leaderboard.csv", check_leaderboard(results, seeds, cfg, base_rel=results_rel))
    rep.add(f"{results_rel}/sensitivity.csv",
            check_sensitivity(results, cfg, root, proc_rel, results_rel))
    raw_sens = results / "sensitivity_runs.csv"
    if raw_sens.exists():
        try:
            _rdf = pd.read_csv(raw_sens)
            _counts = sorted(set(int(v) for v in _rdf.groupby(["strategy", "n_units"])["seed"].nunique()))
            rep.meta["sensitivity_seeds"] = _counts[0] if len(_counts) == 1 else None
        except Exception:  # noqa: BLE001
            rep.meta["sensitivity_seeds"] = None
    elif str(cfg.get("data_profile", "mock")).lower() != "real":
        rep.meta["sensitivity_seeds"] = int(cfg["sensitivity"]["seeds"])
    rep.add("outcome: strategy ordering (burned area)",
            check_outcome_ordering(results, cfg, mock, base_rel=results_rel))
    rep.add("outcome: sensitivity falls as n_units rises",
            check_outcome_sensitivity_trend(results, cfg, mock, base_rel=results_rel))
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check handover files against docs/contract.md.")
    ap.add_argument("--root", default=str(ROOT), help="project root (default: platform/)")
    ap.add_argument("--mock", action="store_true",
                    help="make outcome checks (ordering, sensitivity trend) hard failures, for mock data")
    ap.add_argument("--partial", action="store_true",
                    help="check only items that exist; list missing items as MISSING and exit 2")
    ap.add_argument("--profile", choices=["mock", "real"], default=None,
                    help="override data_profile from config.yaml (default: read config)")
    ap.add_argument("--write-known-issues", default=None,
                    help="write current FAIL/WARN lines to this path")
    args = ap.parse_args(argv)
    rep = build_report(Path(args.root), mock=args.mock, partial=args.partial, profile=args.profile)
    rep.print()
    if args.write_known_issues:
        out = Path(args.write_known_issues)
        out.parent.mkdir(parents=True, exist_ok=True)
        issue_rows = [row for row in rep.rows if row[1] in ("FAIL", "WARN")]
        generated_at = datetime.now().astimezone().isoformat(timespec="seconds")
        lines = ["# Known issues (generated)", "",
                 f"Generated at: {generated_at}", ""]
        seed_count = rep.meta.get("sensitivity_seeds")
        if seed_count is not None:
            lines += [f"Seeds per cell in sensitivity_runs.csv: {seed_count}", ""]
        if issue_rows:
            for name, status, detail in issue_rows:
                lines.append(f"- {status}: {name}: {detail}")
        else:
            lines.append("No FAIL or WARN lines in the last checker run.")
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if not rep.ok:
        return 1
    if args.partial and not rep.complete:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
