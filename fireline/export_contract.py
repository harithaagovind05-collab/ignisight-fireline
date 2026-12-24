"""Export FIRELINE runs in the platform data contract format.

Source of truth: ``platform/docs/contract.md`` (sections 5-7) and
``platform/check_contract.py``.

Output layout under ``--out`` (default ``fireline/export/``)::

    results/{strategy}_{seed}.npz      section 5
    results/burn_prob_{strategy}.npz   section 6
    results/leaderboard.csv            section 7
    data/processed/wind_schedule.npy   section 3

The exporter never writes into ``platform/``.

Usage:
    python export_contract.py --scenario windy_shift --strategies none,nearest \
        --seeds 0-4 --out fireline/export/
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import argparse
import copy
import csv
import hashlib
from datetime import datetime, timezone
import json
import math
import platform as _py_platform
import subprocess
from pathlib import Path

import numpy as np

try:
    from agents.fireline_strategies import PriorityFirelineStrategy
except Exception:  # pragma: no cover - optional dependency
    PriorityFirelineStrategy = None

_mock_simulate = None
try:
    import importlib.util

    _mock_path = _REPO_ROOT / "platform" / "mock" / "make_mock.py"
    if _mock_path.is_file():
        _spec = importlib.util.spec_from_file_location(
            "fireline_make_mock", _mock_path
        )
        if _spec is not None and _spec.loader is not None:
            _mock_mod = importlib.util.module_from_spec(_spec)
            _spec.loader.exec_module(_mock_mod)
            _mock_simulate = getattr(_mock_mod, "simulate", None)
except Exception:  # pragma: no cover - optional dependency
    _mock_simulate = None

from sim.config import apply_scenario, load_config
from sim.engine import simulate
from sim.state import make_state
from sim.strategy import NearestBurningStrategy, NoOpStrategy
try:
    from sim.realdata import risk_map_path, risk_map_sha256
except Exception:  # pragma: no cover
    risk_map_path = lambda cfg: None
    risk_map_sha256 = lambda cfg: None
from sim.weather import weather_at

ROOT = Path(__file__).resolve().parent
SQRT2 = math.sqrt(2.0)
STRATEGY_ORDER = ("none", "nearest", "risk", "risk_firebreak")
LEADERBOARD_COLS = [
    "strategy", "n_seeds",
    "burned_cells_mean", "burned_cells_std",
    "containment_step_mean", "containment_step_std",
    "units_used_mean", "units_used_std",
    "distance_mean", "distance_std",
]
SENSITIVITY_CONTAINMENT_COLS = [
    "strategy", "n_units", "n_seeds", "n_contained",
    "share_not_contained", "containment_step_mean_contained",
    "burning_cells_end_mean_not_contained", "burned_cells_mean",
]
STRATEGY_REGISTRY = {
    "none": lambda cfg: NoOpStrategy(),
    "nearest": lambda cfg: NearestBurningStrategy(),
}
if PriorityFirelineStrategy is not None:
    STRATEGY_REGISTRY["risk"] = (
        lambda cfg: PriorityFirelineStrategy(cfg, use_firebreaks=False)
    )
    STRATEGY_REGISTRY["risk_firebreak"] = (
        lambda cfg: PriorityFirelineStrategy(cfg, use_firebreaks=True)
    )
_NAME_MAP = {
    "noop": "none",
    "noopstrategy": "none",
    "none": "none",
    "nearest": "nearest",
    "nearestburning": "nearest",
    "nearestburningstrategy": "nearest",
}


def normalize_strategy_name(name) -> str:
    """Map NoOp -> none, NearestBurning -> nearest; keep other names."""
    raw = name.__name__ if isinstance(name, type) else str(name)
    return _NAME_MAP.get(raw.strip().lower(), raw.strip())


def _octile_cells(before, after) -> float:
    """Contract distance in cells: 1 orthogonal, sqrt(2) diagonal."""
    dr = abs(int(before[0]) - int(after[0]))
    dc = abs(int(before[1]) - int(after[1]))
    return min(dr, dc) * SQRT2 + (max(dr, dc) - min(dr, dc))


def _cosine(v, w) -> float:
    nv = math.hypot(float(v[0]), float(v[1]))
    nw = math.hypot(float(w[0]), float(w[1]))
    if nv == 0.0 or nw == 0.0:
        return 0.0
    c = (float(v[0]) * float(w[0]) + float(v[1]) * float(w[1])) / (nv * nw)
    return float(max(-1.0, min(1.0, c)))


def _wind_toward(wind_dir_from_deg: float) -> float:
    return (float(wind_dir_from_deg) + 180.0) % 360.0


def _wind_vector_grid(wind_dir_toward_deg: float) -> tuple[float, float]:
    """Contract grid wind vector for a TOWARD direction: (-cos, sin)."""
    rad = math.radians(float(wind_dir_toward_deg))
    return (-math.cos(rad), math.sin(rad))


def _timeline(result: dict, n_steps: int) -> tuple[np.ndarray, np.ndarray]:
    """(fire_state, unit_positions) on the 145-frame contract timeline."""
    init_fs = np.asarray(result["initial_fire_state"], dtype=np.int8)
    size = init_fs.shape[0]
    hist = np.asarray(result["fire_history"], dtype=np.int8)
    t_run = min(int(hist.shape[0]), int(n_steps))
    fs = np.empty((n_steps + 1, size, size), dtype=np.int8)
    fs[0] = init_fs
    if t_run > 0:
        fs[1:1 + t_run] = hist[:t_run]
    if t_run < n_steps:
        fs[1 + t_run:] = fs[t_run]  # repeat last frame after early stop

    init_up = np.asarray(result["initial_unit_positions"], dtype=np.int16)
    n_units = int(init_up.shape[0])
    up = np.empty((n_steps + 1, n_units, 2), dtype=np.int16)
    up[0] = init_up.reshape(n_units, 2)
    if n_units > 0:
        pos = np.asarray(result["unit_positions"], dtype=np.int16).reshape(-1, n_units, 2)
        if t_run > 0:
            up[1:1 + t_run] = pos[:t_run]
    if t_run < n_steps:
        up[1 + t_run:] = up[t_run]
    return fs, up


def _unit_id_map(cfg: dict, result: dict) -> dict:
    units = cfg.get("units", []) or []
    ids = [str(spec.get("id", f"u{i + 1}")) for i, spec in enumerate(units)]
    mapping = {uid: i for i, uid in enumerate(ids)}
    n_units = int(np.asarray(result["initial_unit_positions"]).shape[0])
    for ev in result.get("unit_events", []) or []:
        uid = str(ev.get("unit_id"))
        if uid not in mapping and len(mapping) < n_units:
            mapping[uid] = len(mapping)
    return mapping


def _wind_schedule_array(result: dict, n_steps: int = 144,
                         cfg: dict | None = None) -> np.ndarray:
    """Wind schedule rows (n_steps, 2) float32: km/h and TOWARD degrees.

    A run that stops early has fewer weather rows than ``n_steps``. With a
    cfg, the remaining steps use the scenario weather series (not a repeat of
    the last row), so every run and the dashboard wind file agree.
    """
    weather = result.get("weather_used") or result.get("weather_history") or []
    rows = []
    for w in weather[:n_steps]:
        from_deg = float(w["wind_dir_from_deg"] if "wind_dir_from_deg" in w
                         else w.get("wind_dir_deg", 0.0))
        rows.append([
            float(w.get("wind_speed", 0.0)) * 3.6,
            (from_deg + 180.0) % 360.0,
        ])
    while len(rows) < n_steps:
        t = len(rows)
        if cfg is not None:
            ws, wd, _ms = weather_at(t, cfg)
            rows.append([float(ws) * 3.6, (float(wd) + 180.0) % 360.0])
        elif rows:
            rows.append(rows[-1])
        else:
            rows.append([0.0, 0.0])
    return np.asarray(rows[:n_steps], dtype=np.float32)



def _git_commit() -> str | None:
    """Best-effort git HEAD of the repo containing this exporter."""
    try:
        out = subprocess.check_output(
            ["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return out.strip() or None
    except Exception:
        return None



def _git_dirty() -> bool:
    """Best-effort dirty flag for the repo containing this exporter."""
    try:
        out = subprocess.check_output(
            ["git", "-C", str(_REPO_ROOT), "status", "--porcelain"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return bool(out.strip())
    except Exception:
        return False


def _config_hash(cfg: dict) -> str:
    """Deterministic SHA-256 of the run config (timestamps/paths excluded)."""
    payload = {k: v for k, v in cfg.items() if not str(k).startswith("_")}
    text = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _data_sources_for(cfg: dict) -> dict:
    """Contract 5.6 data_sources dict plus spread model and config hash.

    ``layers``, ``weather``, ``units`` are each core|public (contract 5.6).
    ``spread_model`` names the spread backend and ``config_hash`` is the
    SHA-256 of the run config.
    """
    repo = cfg.get("repo_data") or {}
    raw = str(repo.get("source", "core")).lower()
    src = "public" if raw == "legacy_public" else "core"
    weather_src = src
    wcfg = cfg.get("weather") or {}
    if str(wcfg.get("source", "weather_10min")) == "scenario_npz":
        weather_src = "public"
    spread = cfg.get("spread") or {}
    model = str(spread.get("model", "fitted"))
    if model == "fitted":
        fitted = spread.get("fitted") or {}
        model = f"fitted(wind_speed_scale={fitted.get('wind_speed_scale')}," \
                f"burn_steps_slope={fitted.get('burn_steps_slope')})"
    result = {
        "layers": src,
        "weather": weather_src,
        "units": src,
        "spread_model": model,
        "config_hash": _config_hash(cfg),
        "git_commit": _git_commit(),
        "git_dirty": _git_dirty(),
        "python_version": _py_platform.python_version(),
        "numpy_version": np.__version__,
        "exported_at": datetime.now(timezone.utc).isoformat(),
    }
    rm_cfg = cfg.get("risk_map") or {}
    rm_source = str(rm_cfg.get("source", "platform")).strip().lower()
    result["risk_map_source"] = rm_source
    path = risk_map_path(cfg)
    if path is not None:
        pstr = str(path)
        result["risk_map_path"] = pstr
        result["risk_map_file"] = pstr
        result["risk_map"] = pstr
    rhash = risk_map_sha256(cfg)
    if rhash is not None:
        result["risk_map_sha256"] = rhash
        result["risk_map_hash"] = rhash
    return result


def _ignition_cells_for(cfg: dict, result: dict) -> np.ndarray:
    """Ignition cells as (k, 2) int engine (row, col)."""
    cells = result.get("ignition_cells")
    if cells is None or len(cells) == 0:
        cells = cfg.get("ignition") or []
    arr = np.asarray([[int(r), int(c)] for r, c in cells], dtype=np.int32)
    return arr.reshape(-1, 2)


def _cell_id_from_engine(r: int, c: int, size: int = 64) -> str:
    """Engine (row, col) -> CORE cell id ``Cnnnn`` (row 0 = south)."""
    core_row = size - 1 - int(r)
    return f"C{core_row * size + int(c):04d}"


def _ignition_cell_ids_for(cells: np.ndarray, size: int = 64) -> np.ndarray:
    ids = [_cell_id_from_engine(int(r), int(c), size) for r, c in cells]
    return np.asarray(ids, dtype=str)


def _risk_map_for(cfg: dict, seed: int) -> np.ndarray:
    state = make_state(cfg, seed=seed)
    return np.asarray(state["risk_map"], dtype=np.float64)


def _wind_at(result: dict, step: int) -> tuple[float, float]:
    weather = result.get("weather_used") or result.get("weather_history") or []
    if not weather:
        return 0.0, 0.0
    w = weather[min(max(int(step), 0), len(weather) - 1)]
    if "wind_dir_from_deg" in w:
        return float(w["wind_speed"]), float(w["wind_dir_from_deg"])
    return float(w.get("wind_speed", 0.0)), float(w.get("wind_dir_deg", 0.0))


def _build_actions(result: dict, cfg: dict, up: np.ndarray,
                   risk_map: np.ndarray) -> tuple[list[dict], list[dict]]:
    """Build contract unit_actions from engine unit_events.

    A fireline unit can move and act in the same engine step. The contract
    cannot show a suppress/firebreak with a position change, so the move is
    recorded at step t and the action is placed at the next step where the
    unit stays in place (normally t+1, during cooldown). Actions with no
    such step (for example at the last step) are returned as ``dropped``.
    """
    n_steps = up.shape[0] - 1
    cell_m = float(cfg.get("cell_size_m", 100.0))
    uid_map = _unit_id_map(cfg, result)
    cooldowns = {
        i: int((spec or {}).get("cooldown_steps", 0))
        for i, spec in enumerate(cfg.get("units") or [])
    }
    actions: list[dict] = []
    dropped: list[dict] = []
    occupied: set[tuple[int, int]] = set()
    last_act: dict[int, int] = {}

    def _stable_act_step(start: int, uid: int) -> int | None:
        """First idle step >= start that keeps the contract cooldown gap."""
        lo = int(start)
        if uid in last_act:
            lo = max(lo, last_act[uid] + int(cooldowns.get(uid, 0)) + 1)
        for s in range(lo, n_steps):
            if (s, uid) in occupied:
                continue
            if np.array_equal(up[s, uid], up[s + 1, uid]):
                return s
        return None

    def _base(uid: int, step: int, kind: str, target, distance: float,
              alignment: float) -> dict:
        tr, tc = int(target[0]), int(target[1])
        return {
            "unit_id": int(uid),
            "step": int(step),
            "action": kind,
            "target": [tr, tc],
            "risk_score": float(risk_map[tr, tc]),
            "wind_alignment": float(alignment),
            "distance": float(distance),
        }

    events = sorted(
        result.get("unit_events", []) or [],
        key=lambda e: (int(e.get("step", 0)), uid_map.get(str(e.get("unit_id")), 0)),
    )
    for ev in events:
        kind = ev.get("kind", "idle")
        if kind == "idle":
            continue
        step = int(ev["step"])
        uid = uid_map.get(str(ev.get("unit_id")))
        if uid is None or not (0 <= step < n_steps):
            continue
        target = ev.get("target")
        if target is None:
            continue
        before = [int(v) for v in ev["from"]]
        after = [int(v) for v in ev["to"]]
        moved = before != after

        if moved:
            _ws, wd_from = _wind_at(result, step)
            wvec = _wind_vector_grid(_wind_toward(wd_from))
            vec = (after[0] - before[0], after[1] - before[1])
            dist_m = _octile_cells(before, after) * cell_m
            # The contract move target is the destination cell the unit moves
            # toward. An A* detour can step farther (Chebyshev) from the
            # strategy target for one step, so record the actual destination.
            move_target = [int(v) for v in after]
            actions.append(_base(uid, step, "move", move_target,
                                 dist_m, _cosine(vec, wvec)))
            occupied.add((step, uid))

        if kind in ("suppress", "firebreak"):
            if not moved:
                cd_ok = (uid not in last_act or
                         step - last_act[uid] > int(cooldowns.get(uid, 0)))
                if (cd_ok and step < n_steps and (step, uid) not in occupied
                        and np.array_equal(up[step, uid], up[step + 1, uid])):
                    act_step = step
                else:
                    act_step = _stable_act_step(step + 1, uid)
                pos = before
            else:
                act_step = _stable_act_step(step + 1, uid)
                pos = after if act_step is None else [int(v) for v in up[act_step, uid]]
            if act_step is None:
                dropped.append(dict(ev))
                continue
            _ws, wd_from = _wind_at(result, act_step)
            wvec = _wind_vector_grid(_wind_toward(wd_from))
            tvec = (int(target[0]) - int(pos[0]), int(target[1]) - int(pos[1]))
            actions.append(_base(uid, act_step, kind, target, 0.0, _cosine(tvec, wvec)))
            occupied.add((act_step, uid))
            last_act[uid] = act_step

    actions.sort(key=lambda a: (a["step"], a["unit_id"],
                                0 if a["action"] == "move" else 1))
    return actions, dropped


def _metrics_from(actions: list[dict], fs: np.ndarray) -> dict:
    n_steps = fs.shape[0] - 1
    burned = int((fs[n_steps] == 2).sum())
    containment = -1
    for t in range(1, n_steps + 1):
        if int((fs[t] == 1).sum()) == 0:
            containment = int(t)
            break
    units_used = len({int(a["unit_id"]) for a in actions})
    distance = float(sum(float(a["distance"]) for a in actions))
    return {
        "burned_cells": int(burned),
        "containment_step": int(containment),
        "units_used": int(units_used),
        "distance": float(distance),
    }


def _object_array(items: list) -> np.ndarray:
    arr = np.empty(len(items), dtype=object)
    for i, item in enumerate(items):
        arr[i] = item
    return arr


def export_run(result: dict, cfg: dict, strategy_name: str, seed: int,
               out_dir: str | Path, extra_arrays: dict | None = None,
               replan_events=None, filename: str | None = None) -> Path:
    """Write ``results/{strategy}_{seed}.npz`` per contract section 5.

    ``extra_arrays`` adds extra named arrays. ``replan_events`` overrides
    the default empty replan event list (must be an iterable of
    ``(step, reason)`` pairs). ``filename`` overrides the output file name.
    """
    name = normalize_strategy_name(strategy_name)
    out = Path(out_dir)
    results_dir = out / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    n_steps = int(cfg.get("max_steps", 144))
    fs, up = _timeline(result, n_steps)
    risk_map = _risk_map_for(cfg, int(seed))
    actions, dropped = _build_actions(result, cfg, up, risk_map)
    if dropped:
        print(f"warning: dropped {len(dropped)} action(s) with no stable step")
    metrics = _metrics_from(actions, fs)

    metrics_arr = np.empty((), dtype=object)
    metrics_arr[()] = metrics
    ds_arr = np.empty((), dtype=object)
    ds_arr[()] = _data_sources_for(cfg)
    scenario = result.get("scenario") or cfg.get("_scenario_name")
    path = results_dir / (filename or f"{name}_{int(seed)}.npz")
    ignited = _ignition_cells_for(cfg, result)
    extra = {
        "wind_schedule": _wind_schedule_array(result, n_steps, cfg=cfg),
        "data_sources": ds_arr,
        "n_steps": np.asarray(int(n_steps), dtype=np.int64),
        "ignited_cells": ignited,
        "ignited_cell_ids": _ignition_cell_ids_for(
            ignited, int(cfg.get("grid_size", 64))
        ),
    }
    extra["scenario_id"] = np.asarray(str(scenario) if scenario else "")
    if extra_arrays:
        extra.update(extra_arrays)
    if replan_events is None:
        events_arr = np.empty(0, dtype=object)
    else:
        events_arr = _object_array([(int(t), str(reason)) for t, reason in replan_events])
    np.savez(
        path,
        fire_state=fs.astype(np.int8),
        unit_positions=up.astype(np.int16),
        unit_actions=_object_array(actions),
        replan_events=events_arr,
        metrics=metrics_arr,
        **extra,
    )
    return path


def export_wind_schedule(result: dict, out_dir: str | Path,
                         n_steps: int = 144, cfg: dict | None = None) -> Path:
    """Write ``data/processed/wind_schedule.npy`` per contract section 3."""
    out = Path(out_dir)
    proc = out / "data" / "processed"
    proc.mkdir(parents=True, exist_ok=True)
    arr = _wind_schedule_array(result, n_steps, cfg=cfg)
    path = proc / "wind_schedule.npy"
    np.save(path, arr)
    return path


def export_burn_prob(strategy, state: dict, cfg: dict, n_runs: int,
                     out_dir: str | Path, strategy_obj=None,
                     seed_base: int | None = None,
                     snapshot_every: int | None = None) -> Path:
    """Write ``results/burn_prob_{strategy}.npz`` per contract section 6."""
    name = normalize_strategy_name(strategy)
    if strategy_obj is None:
        if name not in STRATEGY_REGISTRY:
            raise KeyError(
                f"No strategy factory for {name!r}; pass strategy_obj=..."
            )
        _factory = STRATEGY_REGISTRY[name]
        strategy_obj = lambda f=_factory, c=cfg: f(c)
    out = Path(out_dir)
    results_dir = out / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    n_steps = int(cfg.get("max_steps", 144))
    every = int(snapshot_every if snapshot_every is not None else cfg.get("snapshot_every", 6))
    snapshots = np.arange(0, n_steps + 1, every)
    if seed_base is None:
        seed_base = int(cfg.get("rng_default_seed", 0))
    counts = np.zeros((len(snapshots), int(cfg.get("grid_size", 64)),
                       int(cfg.get("grid_size", 64))), dtype=np.int64)
    for i in range(int(n_runs)):
        result = simulate(state, strategy_obj(), seed=int(seed_base) + i, cfg=cfg)
        fs, _up = _timeline(result, n_steps)
        counts += (fs[snapshots] == 2)
    bp = (counts / float(max(1, int(n_runs)))).astype(np.float32)
    path = results_dir / f"burn_prob_{name}.npz"
    ds_arr = np.empty((), dtype=object)
    ds_arr[()] = _data_sources_for(cfg)
    np.savez(
        path,
        burn_prob=bp,
        snapshot_steps=snapshots.astype(np.int64),
        data_sources=ds_arr,
    )
    return path


def export_leaderboard(runs: dict, seeds: list[int], out_dir: str | Path,
                       cfg: dict) -> Path:
    """Write ``results/leaderboard.csv`` per contract section 7.

    ``runs`` maps strategy name -> list of simulate() result dicts, one per
    seed in ``seeds``. Only strategies present in ``runs`` get a row, in the
    canonical order none, nearest, risk, risk_firebreak.
    """
    out = Path(out_dir)
    results_dir = out / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    named = {}
    for key, res_list in runs.items():
        named[normalize_strategy_name(key)] = res_list
    order = [s for s in STRATEGY_ORDER if s in named]
    order += [s for s in named if s not in order]
    rows = []
    for name in order:
        metrics = []
        for seed, res in zip(seeds, named[name]):
            fs, up = _timeline(res, int(cfg.get("max_steps", 144)))
            actions, _dropped = _build_actions(res, cfg, up,
                                               _risk_map_for(cfg, int(seed)))
            metrics.append(_metrics_from(actions, fs))
        row = {"strategy": name, "n_seeds": len(metrics)}
        for key in ("burned_cells", "containment_step", "units_used", "distance"):
            vals = np.asarray([m[key] for m in metrics], dtype=np.float64)
            row[f"{key}_mean"] = float(vals.mean()) if vals.size else 0.0
            row[f"{key}_std"] = float(vals.std(ddof=1)) if vals.size > 1 else 0.0
        rows.append(row)
    path = results_dir / "leaderboard.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LEADERBOARD_COLS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in LEADERBOARD_COLS})
    return path


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (Numerical Recipes)."""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < 1e-30:
        d = 1e-30
    d = 1.0 / d
    h = d
    for m in range(1, 200):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_bt = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
             + a * math.log(x) + b * math.log(1.0 - x))
    bt = math.exp(ln_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _t_cdf(t: float, df: float) -> float:
    x = df / (df + t * t)
    ib = _betainc(df / 2.0, 0.5, x)
    return 1.0 - 0.5 * ib if t > 0 else 0.5 * ib


def _t_ppf(p: float, df: float) -> float:
    lo, hi = -1.0e4, 1.0e4
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _sensitivity_stats(burns, confidence: float):
    """Mean and two-sided confidence interval for burned cells."""
    n = len(burns)
    mean = float(np.asarray(burns, dtype=float).mean())
    if n > 1:
        std = float(np.asarray(burns, dtype=float).std(ddof=1))
        t_val = _t_ppf(1.0 - (1.0 - confidence) / 2.0, n - 1)
        half = float(t_val * std / (n ** 0.5))
    else:
        half = 0.0
    return mean, max(mean - half, 0.0), mean + half



def sensitivity_seeds(cfg: dict, n_seeds: int | None = None) -> list[int]:
    """Seeds for one sensitivity setting.

    Default: the first ``cfg['sensitivity']['seeds']`` seeds of
    ``cfg['runs']['seeds']``. With ``n_seeds`` larger than the config seeds,
    keep all config seeds first, then add extra seeds 100, 101, ... (skipping
    any seed already in the list) until the requested count is reached.
    """
    seeds_all = [int(s) for s in cfg["runs"]["seeds"]]
    n_sens = int(cfg["sensitivity"]["seeds"])
    base = seeds_all[:n_sens]
    if n_seeds is None:
        return base
    n_seeds = int(n_seeds)
    if n_seeds < len(seeds_all):
        raise ValueError(
            f"n_seeds={n_seeds} must include all config seeds {seeds_all}"
        )
    seeds = list(seeds_all)
    extra = 100
    while len(seeds) < n_seeds:
        if extra not in seeds:
            seeds.append(extra)
        extra += 1
    return seeds


def export_sensitivity(cfg: dict, out_dir: str | Path,
                       strategies: list[str] | None = None,
                       layers: dict | None = None,
                       wind: "np.ndarray | None" = None,
                       fireline_cfg: dict | None = None,
                       scenario: str | None = None,
                       n_seeds: int | None = None,
                       containment_out: str | Path | None = None) -> Path:
    """Write ``results/sensitivity.csv`` and ``sensitivity_runs.csv`` (contract 8).

    When ``containment_out`` is given, also write a per-cell containment
    summary CSV (defined in ``SENSITIVITY_CONTAINMENT_COLS``).

    The sweep uses the FIRELINE engine on the real scenario (platform
    ``paths.scenario``, default wind_shift) so ``burned_cells`` has the
    contract meaning (value 2 in the final ``fire_state`` frame). For each
    strategy and ``n_units`` value in ``cfg["sensitivity"]["n_units"]`` the
    scenario is run with its first N units (resources.csv order). Seeds come
    from :func:`sensitivity_seeds`; the default is the first
    ``cfg["sensitivity"]["seeds"]`` run seeds. ``n_seeds`` adds extra seeds
    (100, 101, ...) after the config seeds. The full-unit rows for the config
    seeds therefore match the same-seed run files from :func:`export_run`.
    """
    if not (isinstance(cfg, dict) and "sensitivity" in cfg and "runs" in cfg):
        import yaml

        with open(_REPO_ROOT / "platform" / "config.yaml", "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
    out = Path(out_dir)
    results_dir = out / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    base = load_config(ROOT / "config.yaml") if fireline_cfg is None else fireline_cfg
    scen = scenario or (cfg.get("paths") or {}).get("scenario") or "wind_shift"
    base_sc = apply_scenario(base, scen)
    n_steps = int(base_sc.get("max_steps", 144))

    sens_seeds = sensitivity_seeds(cfg, n_seeds)
    n_units_list = [int(n) for n in cfg["sensitivity"]["n_units"]]
    confidence = float(cfg["sensitivity"]["confidence"])
    if strategies is None:
        strategies = [s for s in STRATEGY_ORDER if s in STRATEGY_REGISTRY]
    else:
        strategies = [normalize_strategy_name(s) for s in strategies]

    rows = []
    raw_rows = []
    containment_rows = []
    for strategy in strategies:
        if strategy not in STRATEGY_REGISTRY:
            raise KeyError(
                f"No strategy factory for {strategy!r}; known: {sorted(STRATEGY_REGISTRY)}"
            )
        for nu in n_units_list:
            unit_cfg = copy.deepcopy(base_sc)
            unit_cfg["units"] = copy.deepcopy((base_sc.get("units") or [])[:nu])
            burns = []
            containment_steps = []
            burning_ends = []
            for seed in sens_seeds:
                state = make_state(unit_cfg, seed=seed)
                result = simulate(
                    state, STRATEGY_REGISTRY[strategy](unit_cfg),
                    seed=seed, cfg=unit_cfg,
                )
                fs, _up = _timeline(result, n_steps)
                burned = int((fs[n_steps] == 2).sum())
                burning_end = int((fs[n_steps] == 1).sum())
                containment = -1
                for t in range(1, n_steps + 1):
                    if int((fs[t] == 1).sum()) == 0:
                        containment = int(t)
                        break
                burns.append(burned)
                containment_steps.append(containment)
                burning_ends.append(burning_end)
                raw_rows.append({
                    "strategy": strategy,
                    "n_units": int(nu),
                    "seed": int(seed),
                    "burned_cells": burned,
                })
            mean, lo, hi = _sensitivity_stats(np.asarray(burns, dtype=float), confidence)
            rows.append({
                "strategy": strategy,
                "n_units": int(nu),
                "mean_burned": float(mean),
                "ci_low": float(lo),
                "ci_high": float(hi),
            })
            if containment_out is not None:
                contained_steps = [c for c in containment_steps if c >= 0]
                not_contained_ends = [
                    b for b, c in zip(burning_ends, containment_steps) if c < 0
                ]
                n = len(containment_steps)
                containment_rows.append({
                    "strategy": strategy,
                    "n_units": int(nu),
                    "n_seeds": int(n),
                    "n_contained": int(len(contained_steps)),
                    "share_not_contained": float((n - len(contained_steps)) / n) if n else 0.0,
                    "containment_step_mean_contained": (
                        float(np.mean(contained_steps)) if contained_steps else ""
                    ),
                    "burning_cells_end_mean_not_contained": (
                        float(np.mean(not_contained_ends)) if not_contained_ends else ""
                    ),
                    "burned_cells_mean": float(mean),
                })

    path = results_dir / "sensitivity.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["strategy", "n_units", "mean_burned", "ci_low", "ci_high"]
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    raw_path = results_dir / "sensitivity_runs.csv"
    with open(raw_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["strategy", "n_units", "seed", "burned_cells"]
        )
        writer.writeheader()
        for row in raw_rows:
            writer.writerow(row)
    if containment_out is not None:
        containment_path = Path(containment_out)
        containment_path.parent.mkdir(parents=True, exist_ok=True)
        with open(containment_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f, fieldnames=SENSITIVITY_CONTAINMENT_COLS
            )
            writer.writeheader()
            for row in containment_rows:
                writer.writerow(row)
    return path


def _parse_seeds(text: str) -> list[int]:
    seeds: list[int] = []
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            seeds.extend(range(int(lo), int(hi) + 1))
        else:
            seeds.append(int(part))
    return seeds


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export FIRELINE runs in the contract format.")
    ap.add_argument("--scenario", default=None, help="scenario name from config.yaml")
    ap.add_argument("--strategies", default="none,nearest",
                    help="comma list: none, nearest (aliases NoOp, NearestBurning)")
    ap.add_argument("--seeds", default="0-4", help="seeds, e.g. 0-4 or 0,1,2")
    ap.add_argument("--out", default=str(ROOT / "export"),
                    help="output root folder (default fireline/export/)")
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--burn-prob-runs", type=int, default=0,
                    help="number of runs for burn_prob_*.npz (0 = skip)")
    ap.add_argument("--sensitivity", action="store_true",
                    help="write results/sensitivity.csv and sensitivity_runs.csv only")
    ap.add_argument("--sensitivity-seeds", type=int, default=None,
                    help="seeds per sensitivity setting (default: config seeds; extra seeds are 100, 101, ...)")
    ap.add_argument("--sensitivity-out", dest="sensitivity_out",
                    default=str(_REPO_ROOT / "platform" / "results"),
                    help="output folder for sensitivity.csv/sensitivity_runs.csv "
                         "(default platform/results)")
    ap.add_argument("--containment-out", dest="containment_out", default=None,
                    help="write per-cell containment summary CSV to FILE "
                         "during the sensitivity sweep")
    args = ap.parse_args(argv)

    base_cfg = load_config(args.config)
    cfg = apply_scenario(base_cfg, args.scenario)
    seeds = _parse_seeds(args.seeds)
    out = Path(args.out)
    if args.sensitivity or args.sensitivity_seeds is not None:
        import yaml

        with open(_REPO_ROOT / "platform" / "config.yaml", "r", encoding="utf-8") as f:
            plat_cfg = yaml.safe_load(f)
        sens_strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]
        sens_out = Path(args.sensitivity_out)
        path = export_sensitivity(
            plat_cfg, sens_out, strategies=sens_strategies,
            fireline_cfg=base_cfg, scenario=args.scenario,
            n_seeds=args.sensitivity_seeds,
            containment_out=args.containment_out,
        )
        # Write the sensitivity files directly in --sensitivity-out (not under
        # a nested results/ folder) so the folder holds sensitivity.csv and
        # sensitivity_runs.csv at its top level.
        results_dir = sens_out / "results"
        if results_dir.is_dir():
            for name in ("sensitivity.csv", "sensitivity_runs.csv"):
                src = results_dir / name
                if src.is_file():
                    src.replace(sens_out / name)
            try:
                results_dir.rmdir()
            except OSError:
                pass
        print(f"wrote {sens_out / 'sensitivity.csv'}")
        if args.containment_out:
            print(f"wrote {Path(args.containment_out)}")
        return 0
    runs: dict[str, list[dict]] = {}
    for label in [s.strip() for s in args.strategies.split(",") if s.strip()]:
        name = normalize_strategy_name(label)
        if name not in STRATEGY_REGISTRY:
            raise SystemExit(
                f"unknown strategy {label!r}; known: {sorted(STRATEGY_REGISTRY)}"
            )
        factory = STRATEGY_REGISTRY[name]
        runs[name] = []
        for seed in seeds:
            state = make_state(cfg, seed=seed)
            result = simulate(state, factory(cfg), seed=seed, cfg=cfg)
            export_run(result, cfg, name, seed, out)
            runs[name].append(result)
        if args.burn_prob_runs > 0:
            state0 = make_state(cfg, seed=seeds[0])
            export_burn_prob(name, state0, cfg, args.burn_prob_runs, out,
                             strategy_obj=lambda f=factory, c=cfg: f(c))
        print(f"exported {name}: {len(seeds)} run file(s)")

    first = next(iter(runs.values()))
    if first:
        export_wind_schedule(first[0], out, n_steps=int(cfg.get("max_steps", 144)), cfg=cfg)
    export_leaderboard(runs, seeds, out, cfg)
    print(f"wrote {out / 'results'} and {out / 'data' / 'processed'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
