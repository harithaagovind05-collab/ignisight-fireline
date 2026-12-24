"""Pure helpers for the Phase 2 simulation player.

No Streamlit and no plotting calls live here, so the logic is easy to test.
All tunable numbers (grid size, steps, cell size, seeds, delays) come from
config.yaml. The only literals here are colours and unit conversions.
Tests can point the player at a temp mock folder with the env var FIRELINE_ROOT.
"""
from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path

import numpy as np
import yaml

STRATEGIES = ("none", "nearest", "risk", "risk_firebreak")

# Colour-blind safe dark-mode palette (high contrast on charcoal).
STATE_COLORS = {
    "unburnt": "#1E232C",
    "burning": "#F97316",
    "burnt": "#4B5563",
    "protected": "#38BDF8",
}
STATE_LABELS = {
    "unburnt": "Unburnt",
    "burning": "Burning",
    "burnt": "Burnt",
    "protected": "Protected",
}
LEGEND_ORDER = ("unburnt", "burning", "burnt", "protected")
STATE_VALUES = {"unburnt": 0, "burning": 1, "burnt": 2, "protected": 3}
UNIT_COLORS = ("#38BDF8", "#E879F9", "#34D399", "#E2E8F0")
RISK_COLORSCALE = [
    [0.0, "#1E232C"],
    [0.25, "#2E2B52"],
    [0.5, "#5B4A9E"],
    [0.75, "#9E77C9"],
    [1.0, "#E9D5FF"],
]
SQUARE_METRES_PER_HECTARE = 10_000.0


class MissingFileError(Exception):
    """A data file is missing. The message names the path and the owner role."""

    def __init__(self, rel_path: str, owner: str):
        self.rel_path = rel_path
        self.owner = owner
        super().__init__(f"file missing: {rel_path} (owner: {owner})")


class InvalidFileError(Exception):
    """A data file exists but is corrupt or has bad values."""

    def __init__(self, rel_path: str, owner: str, reason: str):
        self.rel_path = _norm_rel(rel_path)
        self.owner = owner
        self.reason = reason
        super().__init__(f"file invalid: {self.rel_path} (owner: {owner}): {reason}")


def _norm_rel(rel) -> str:
    return str(rel).replace("\\", "/")


def project_root() -> Path:
    """Project root. FIRELINE_ROOT overrides it (used by tests with a temp mock)."""
    override = os.environ.get("FIRELINE_ROOT")
    if override:
        return Path(override)
    return Path(__file__).resolve().parents[2]


def owner_for(cfg: dict | None, rel: str) -> str:
    """Owner role for a relative path, from config.yaml -> owners. First match wins."""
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
    if not Path(path).exists():
        raise MissingFileError(_norm_rel(rel), owner_for(cfg, rel))


def load_config(root: Path | str | None = None) -> dict:
    root = Path(root) if root is not None else project_root()
    path = root / "config.yaml"
    if not path.exists():
        raise MissingFileError("config.yaml", owner_for(None, "config.yaml"))
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def data_profile(cfg: dict) -> str:
    """Active data profile from config.yaml: 'mock' (default) or 'real'."""
    return str(cfg.get("data_profile", "mock")).lower()


def mock_processed_rel(cfg: dict) -> str:
    paths = cfg.get("paths") or {}
    return _norm_rel(paths.get("mock_processed", "data_mock/processed")).strip("/")


def mock_results_rel(cfg: dict) -> str:
    paths = cfg.get("paths") or {}
    return _norm_rel(paths.get("mock_results", "results_mock")).strip("/")


def real_root_rel(cfg: dict) -> str:
    paths = cfg.get("paths") or {}
    return _norm_rel(paths.get("real_root", "data_real")).strip("/")


def real_results_root_rel(cfg: dict) -> str:
    paths = cfg.get("paths") or {}
    return _norm_rel(paths.get("real_results", "results_real")).strip("/")


def real_processed_rel(cfg: dict) -> str:
    paths = cfg.get("paths") or {}
    return _norm_rel(paths.get("real_processed", "data/processed")).strip("/")


def real_results_rel(cfg: dict) -> str:
    paths = cfg.get("paths") or {}
    return _norm_rel(paths.get("real_results_profile", "results")).strip("/")



def processed_rel(cfg: dict, name: str) -> str:
    """Processed-file path for the active profile (mock or real)."""
    if data_profile(cfg) == "real":
        return f"{real_processed_rel(cfg)}/{name}"
    return f"{mock_processed_rel(cfg)}/{name}"


def results_rel(cfg: dict, name: str) -> str:
    """Results-file path for the active profile (mock or real)."""
    if data_profile(cfg) == "real":
        return f"{real_results_rel(cfg)}/{name}"
    return f"{mock_results_rel(cfg)}/{name}"


def processed_dir(cfg: dict) -> str:
    return processed_rel(cfg, "").rstrip("/")


def results_dir(cfg: dict) -> str:
    return results_rel(cfg, "").rstrip("/")


def profile_rel(cfg: dict, rel: str) -> str:
    """Map a canonical contract path to the active profile folder."""
    rel = _norm_rel(rel)
    if data_profile(cfg) != "real":
        return rel
    if rel == "docs/cleaning_log.md":
        return f"{real_root_rel(cfg)}/docs/cleaning_log.md"
    if rel.startswith("data/processed/"):
        return processed_rel(cfg, rel[len("data/processed/"):])
    if rel.startswith("results/"):
        return results_rel(cfg, rel[len("results/"):])
    return rel


# --------------------------------------------------------------------------
# Time, area and step helpers
# --------------------------------------------------------------------------
def step_to_clock(step: int, step_minutes: int) -> str:
    """Clock time as HH:MM for a step number and the minutes per step from config."""
    total_minutes = max(int(step), 0) * int(step_minutes)
    hours, minutes = divmod(total_minutes, 60)
    return f"{hours:02d}:{minutes:02d}"


def hectares_from_cells(n_cells: int, cell_size_m: float) -> float:
    """Area in hectares for a number of grid cells and the cell size in metres."""
    return float(n_cells) * float(cell_size_m) ** 2 / SQUARE_METRES_PER_HECTARE


def advance_step(step: int, n_steps: int) -> int:
    """Next step for play, clamped to the last step."""
    step = int(step)
    n_steps = int(n_steps)
    if step >= n_steps:
        return n_steps
    return max(step + 1, 0)


def speed_names(cfg: dict) -> list[str]:
    return list(cfg["player"]["speed_delays_ms"].keys())


def play_delay_ms(cfg: dict, name: str) -> int:
    return int(cfg["player"]["speed_delays_ms"][name])


# --------------------------------------------------------------------------
# Colours and legend
# --------------------------------------------------------------------------
def fire_legend() -> list[dict]:
    """One fixed legend: unburnt, burning, burnt, protected/firebreak."""
    return [
        {"key": key, "label": STATE_LABELS[key], "color": STATE_COLORS[key]}
        for key in LEGEND_ORDER
    ]


def state_color(value: int) -> str:
    """Fixed colour for a fire_state cell value (0..3)."""
    for key, state_value in STATE_VALUES.items():
        if int(value) == state_value:
            return STATE_COLORS[key]
    raise ValueError(f"unknown fire_state value: {value!r}")


def fire_colorscale() -> list:
    """Plotly colours for fire_state values with zmin=-0.5 and zmax=3.5."""
    c = STATE_COLORS
    return [
        [0.0, c["unburnt"]], [0.25, c["unburnt"]],
        [0.25, c["burning"]], [0.5, c["burning"]],
        [0.5, c["burnt"]], [0.75, c["burnt"]],
        [0.75, c["protected"]], [1.0, c["protected"]],
    ]


def unit_color(unit_index: int) -> str:
    return UNIT_COLORS[int(unit_index) % len(UNIT_COLORS)]


# --------------------------------------------------------------------------
# Wind arrow
# --------------------------------------------------------------------------
def wind_vector_rc(direction_deg: float) -> tuple[float, float]:
    """Wind direction (blowing toward, clockwise from north) as (row, col)."""
    rad = math.radians(float(direction_deg))
    return -math.cos(rad), math.sin(rad)


def wind_arrow_angle(direction_deg: float) -> float:
    """Arrow angle in map degrees (0 = east, 90 = north, counter-clockwise)."""
    return (90.0 - float(direction_deg)) % 360.0


def wind_arrow_segment(direction_deg: float, cx: float, cy: float,
                       length: float) -> tuple[tuple[float, float], tuple[float, float]]:
    """Start and end points of a wind arrow centred on (cx, cy), north up."""
    angle = math.radians(wind_arrow_angle(direction_deg))
    dx, dy = math.cos(angle), math.sin(angle)
    half = float(length) / 2.0
    return (float(cx) - dx * half, float(cy) - dy * half), (float(cx) + dx * half, float(cy) + dy * half)


# --------------------------------------------------------------------------
# Units: trails, cooling down, counters
# --------------------------------------------------------------------------
def unit_trails(positions: np.ndarray, step: int, trail_steps: int) -> list[np.ndarray]:
    """Past positions of each unit from max(0, step - trail_steps) to step (inclusive)."""
    positions = np.asarray(positions)
    last = max(0, min(int(step), positions.shape[0] - 1))
    first = max(0, last - int(trail_steps))
    n_units = positions.shape[1] if positions.ndim == 3 else 0
    return [positions[first:last + 1, k, :].astype(float) for k in range(n_units)]


def cooling_unit_ids(actions: list, step: int, n_units: int, cooldown_steps: int) -> list[int]:
    """Units that must wait at this frame: they did suppress/firebreak in the last cooldown steps."""
    cooldown = int(cooldown_steps)
    if cooldown <= 0:
        return []
    step = int(step)
    last: dict[int, int] = {}
    for action in actions or []:
        if action.get("action") not in ("suppress", "firebreak"):
            continue
        unit_id = int(action["unit_id"])
        act_step = int(action["step"])
        if act_step < step:
            last[unit_id] = max(last.get(unit_id, -1), act_step)
    cooling = [
        unit_id for unit_id, act_step in last.items()
        if 0 < step - act_step <= cooldown and 0 <= unit_id < int(n_units)
    ]
    return sorted(cooling)


def grid_counters(frame: np.ndarray, actions: list, step: int, cell_size_m: float) -> dict:
    """Live counters for one grid at the current step."""
    frame = np.asarray(frame)
    burned_cells = int(np.count_nonzero(frame == 2))
    active_fires = int(np.count_nonzero(frame == 1))
    active_units = len({
        int(action["unit_id"]) for action in (actions or [])
        if int(action["step"]) < int(step)
    })
    return {
        "burned_cells": burned_cells,
        "hectares": hectares_from_cells(burned_cells, cell_size_m),
        "active_fires": active_fires,
        "units_active": active_units,
    }


# --------------------------------------------------------------------------
# Replan events
# --------------------------------------------------------------------------
def merge_replan_events(event_lists: list) -> list[tuple[int, str]]:
    """Sorted, unique replan events from one or more runs."""
    merged: dict[tuple[int, str], tuple[int, str]] = {}
    for events in event_lists or []:
        for item in events or []:
            step, reason = int(item[0]), str(item[1])
            merged[(step, reason)] = (step, reason)
    return sorted(merged.values(), key=lambda item: (item[0], item[1]))


def replan_options(events: list) -> list[dict]:
    """Selectbox choices for replan events, sorted by step."""
    return [
        {"step": step, "reason": reason, "label": f"Step {step} - {reason}"}
        for step, reason in merge_replan_events([events or []])
    ]


def jump_to_replan(events: list, label: str | None) -> int | None:
    """Step for a replan selectbox label. None if the label is empty or unknown."""
    if not label:
        return None
    for option in replan_options(events):
        if option["label"] == label:
            return int(option["step"])
    return None

def headline_percent(lb: "pd.DataFrame", baseline: str = "nearest",
                      strategy: str = "risk_firebreak") -> float | None:
    """Percent burned-area cut for a strategy vs a baseline, from leaderboard values.

    Signed: positive means the strategy burned less than the baseline.
    """
    try:
        baseline_mean = float(lb[lb["strategy"] == baseline]["burned_cells_mean"].iloc[0])
        rf_mean = float(lb[lb["strategy"] == strategy]["burned_cells_mean"].iloc[0])
    except (KeyError, IndexError, ValueError):
        return None
    if baseline_mean == 0:
        return None
    pct = (baseline_mean - rf_mean) / baseline_mean * 100.0
    return pct


def headline_seed_count(lb: "pd.DataFrame", strategy: str = "risk_firebreak") -> int | None:
    """Seed count for the headline strategy, from the leaderboard n_seeds column."""
    try:
        row = lb[lb["strategy"] == strategy].iloc[0]
        n = int(row["n_seeds"])
    except (KeyError, IndexError, TypeError, ValueError):
        return None
    return n if n > 0 else None


def _headline_phrase(pct: float | None, baseline: str, n: int | None) -> str | None:
    """Build the headline phrase from a signed percent."""
    if pct is None:
        return None
    seed_suffix = f" ({n} seeds)" if n is not None else ""
    if pct > 0:
        return f"burned {pct:.1f}% less than {baseline}{seed_suffix}"
    if pct < 0:
        return f"burned {abs(pct):.1f}% more than {baseline}{seed_suffix}"
    return "no clear difference (within seed spread)"


def headline_metric_label(lb: "pd.DataFrame", baseline: str = "nearest",
                          strategy: str = "risk_firebreak") -> str | None:
    """Metric label with the real percent and the seed count from the data."""
    pct = headline_percent(lb, baseline, strategy=strategy)
    # Baseline of zero: no percent.
    try:
        baseline_mean = float(lb[lb["strategy"] == baseline]["burned_cells_mean"].iloc[0])
    except (KeyError, IndexError, ValueError):
        baseline_mean = None
    if baseline_mean == 0:
        return None
    n = headline_seed_count(lb, strategy)
    return _headline_phrase(pct, baseline, n)


def headline_label(*args, **kwargs) -> str | None:
    return headline_metric_label(*args, **kwargs)


def headline_text(*args, **kwargs) -> str | None:
    return headline_metric_label(*args, **kwargs)


def headline_sentence(*args, **kwargs) -> str | None:
    return headline_metric_label(*args, **kwargs)


def headline(*args, **kwargs) -> str | None:
    return headline_metric_label(*args, **kwargs)


def _resolve_diminishing_inputs(*args, **kwargs):
    """Resolve (strategy, dataframe, root) from flexible call signatures."""
    strategy = kwargs.get("strategy") or kwargs.get("name")
    df = kwargs.get("raw_df", kwargs.get("df", kwargs.get("data", kwargs.get("dataframe"))))
    root = kwargs.get("root", kwargs.get("root_path", kwargs.get("project_root")))
    for arg in args:
        if isinstance(arg, str):
            low = arg.lower()
            if low in {s.lower() for s in STRATEGIES}:
                strategy = arg
                continue
            # treat as project root if it looks like a path
            try:
                p = Path(arg)
                if p.exists():
                    root = p
                    continue
            except Exception:  # noqa: BLE001
                pass
            if strategy is None:
                strategy = arg
            continue
        try:
            import pandas as _pd
            if isinstance(arg, _pd.DataFrame):
                df = arg
                continue
        except Exception:  # noqa: BLE001
            pass
        if isinstance(arg, (Path,)):
            root = Path(arg)
            continue
        # maybe a root-like object
        try:
            root = Path(arg)
            if root.exists():
                continue
        except Exception:  # noqa: BLE001
            pass
    if strategy is None:
        strategy = "risk"
    return str(strategy), df, root


def _load_sensitivity_runs(root: Path, cfg=None):
    """Load sensitivity_runs.csv for a project root, or None."""
    root_path = Path(root)
    if cfg is None:
        try:
            cfg = load_config(root_path)
        except Exception:  # noqa: BLE001
            cfg = None
    candidates = []
    if isinstance(cfg, dict):
        try:
            candidates.append(root_path / results_rel(cfg, "sensitivity_runs.csv"))
        except Exception:  # noqa: BLE001
            pass
    candidates.append(root_path / "results" / "sensitivity_runs.csv")
    candidates.append(root_path / "results_mock" / "sensitivity_runs.csv")
    for path in candidates:
        if path.exists():
            try:
                import pandas as _pd
                return _pd.read_csv(path)
            except Exception:  # noqa: BLE001
                continue
    return None


def _fmt_cells(value) -> str:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return str(value)
    if abs(f - round(f)) < 1e-9:
        return str(int(round(f)))
    return f"{f:.1f}"


def diminishing_returns_text(*args, **kwargs) -> str:
    """Text about diminishing returns for one strategy, computed from sensitivity_runs data.

    Returns 'Diminishing returns observed' when the mean burned area falls with
    every added unit and each drop is smaller than the one before. Otherwise
    returns the 'No clear diminishing returns ...' sentence. Returns '' for a
    flat curve or when data is missing.
    """
    strategy, df, root = _resolve_diminishing_inputs(*args, **kwargs)
    if df is None and root is not None:
        df = _load_sensitivity_runs(root)
    if df is None:
        try:
            df = _load_sensitivity_runs(project_root())
        except Exception:  # noqa: BLE001
            df = None
    if df is None:
        return ""
    try:
        import pandas as _pd
        work = df
        if not isinstance(work, _pd.DataFrame) or work.empty:
            return ""
        if "strategy" not in work.columns or "n_units" not in work.columns or "burned_cells" not in work.columns:
            return ""
        sub = work[work["strategy"].astype(str) == str(strategy)]
        if sub.empty:
            return ""
        grouped = sub.groupby("n_units")["burned_cells"].mean()
        units = sorted(grouped.index.tolist(), key=lambda v: float(v))
        means = [float(grouped[u]) for u in units]
        if len(means) < 2:
            return ""
        # seeds per cell
        s_per_cell = None
        if "seed" in sub.columns:
            counts = sub.groupby("n_units")["seed"].nunique()
            if len(counts) > 0:
                if len(set(int(v) for v in counts.tolist())) == 1:
                    s_per_cell = int(counts.iloc[0])
                else:
                    s_per_cell = int(min(counts.tolist()))
        if s_per_cell is None:
            s_per_cell = int(sub["burned_cells"].shape[0] // max(len(units), 1))
        # largest within-cell best-to-worst gap (max - min at a single n_units)
        seed_spread = 0.0
        spread_unit = None
        try:
            for u in units:
                vals = sub[sub["n_units"] == u]["burned_cells"].astype(float)
                if vals.empty:
                    continue
                gap = float(vals.max()) - float(vals.min())
                if spread_unit is None or gap > seed_spread:
                    seed_spread = gap
                    spread_unit = u
        except Exception:  # noqa: BLE001
            seed_spread = 0.0
            spread_unit = None
        flat = (max(means) - min(means)) <= 1e-9
        monotone_falling = all(means[i] > means[i + 1] for i in range(len(means) - 1))
        drops = [means[i] - means[i + 1] for i in range(len(means) - 1)]
        drops_decreasing = all(drops[i] > drops[i + 1] for i in range(len(drops) - 1))
        if flat:
            return ""
        if monotone_falling and drops_decreasing:
            return "Diminishing returns observed"
        # largest drop
        best_idx = 0
        best_drop = drops[0]
        for i in range(1, len(drops)):
            if drops[i] > best_drop:
                best_drop = drops[i]
                best_idx = i
        n_from = units[best_idx]
        n_to = units[best_idx + 1]
        lead = (
            "Mean burned cells falls as units increase"
            if monotone_falling
            else "Mean burned cells does not fall monotonically as units increase"
        )
        gap_unit_text = f" at {spread_unit} units" if spread_unit is not None else ""
        text = (
            f"{lead}, with no clear diminishing returns for the {strategy} strategy. "
            f"The largest mean drop is from {n_from} to {n_to} units ({_fmt_cells(best_drop)} cells), "
            f"but results vary widely between runs "
            f"(best-to-worst gap up to {_fmt_cells(seed_spread)} cells{gap_unit_text}, {s_per_cell} seeds per cell), "
            f"so gains at {n_from} and {n_to} units are uncertain."
        )
        return text
    except Exception:  # noqa: BLE001
        return ""


def diminishing_returns_sentence(*args, **kwargs) -> str:
    return diminishing_returns_text(*args, **kwargs)


def diminishing_returns_message(*args, **kwargs) -> str:
    return diminishing_returns_text(*args, **kwargs)


def diminishing_returns_note(*args, **kwargs) -> str:
    return diminishing_returns_text(*args, **kwargs)


def diminishing_returns_for_strategy(*args, **kwargs) -> str:
    return diminishing_returns_text(*args, **kwargs)


def _run_metrics(root_path: Path, cfg: dict, strategy: str, seed: int) -> dict | None:
    path = root_path / results_rel(cfg, f"{strategy}_{int(seed)}.npz")
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=True) as z:
            metrics = z["metrics"]
            return dict(metrics.item() if getattr(metrics, "shape", ()) == () else metrics)
    except Exception:  # noqa: BLE001 - missing or bad run file
        return None


def containment_by_strategy(root: Path | str | None = None, seeds: list[int] | None = None,
                            strategies=None) -> dict[str, dict]:
    """Containment summary computed from run files.

    Not-contained runs (containment_step = -1) are left out of the mean step.
    Each entry has: seeds, contained, rate (contained / seeds),
    mean_contained_step, not_contained.
    """
    root_path = Path(root) if root is not None else project_root()
    try:
        cfg = load_config(root_path)
    except Exception:  # noqa: BLE001
        return {}
    if seeds is None:
        seeds = [int(s) for s in cfg["runs"]["seeds"]]
    names = list(strategies) if strategies else list(STRATEGIES)
    out: dict[str, dict] = {}
    for strategy in names:
        steps: list[int] = []
        for seed in seeds:
            metrics = _run_metrics(root_path, cfg, strategy, seed)
            if metrics is None or "containment_step" not in metrics:
                continue
            try:
                steps.append(int(metrics["containment_step"]))
            except (TypeError, ValueError):
                continue
        contained = [s for s in steps if s >= 0]
        n = len(steps)
        out[strategy] = {
            "seeds": n,
            "contained": len(contained),
            "rate": (len(contained) / n) if n > 0 else None,
            "mean_contained_step": (sum(contained) / len(contained)) if contained else None,
            "not_contained": n - len(contained),
        }
    return out


def identical_strategy_notes(root: Path | str | None = None, seeds: list[int] | None = None,
                             strategies=None) -> list[str]:
    """Sentences for strategy pairs with identical burned_cells for every seed.

    Names come from the run files, not from a hard-coded pair.
    """
    root_path = Path(root) if root is not None else project_root()
    try:
        cfg = load_config(root_path)
    except Exception:  # noqa: BLE001
        return []
    if seeds is None:
        seeds = [int(s) for s in cfg["runs"]["seeds"]]
    names = list(strategies) if strategies else list(STRATEGIES)
    data: dict[str, tuple[dict[int, int], dict[int, float]]] = {}
    for strategy in names:
        burned: dict[int, int] = {}
        dist: dict[int, float] = {}
        for seed in seeds:
            metrics = _run_metrics(root_path, cfg, strategy, seed)
            if metrics is None or "burned_cells" not in metrics:
                continue
            try:
                burned[int(seed)] = int(metrics["burned_cells"])
                dist[int(seed)] = float(metrics.get("distance", 0.0))
            except (TypeError, ValueError):
                continue
        if burned:
            data[strategy] = (burned, dist)
    notes: list[str] = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if a not in data or b not in data:
                continue
            ba, da = data[a]
            bb, db = data[b]
            common = sorted(set(ba) & set(bb))
            if not common or not all(ba[s] == bb[s] for s in common):
                continue
            distance_differs = any(abs(da.get(s, 0.0) - db.get(s, 0.0)) > 1e-9 for s in common)
            suffix = "(only distance differs)" if distance_differs else "(distance is identical too)"
            notes.append(
                f"{a} and {b} gave identical results in these runs {suffix}. "
                "Agents lead to confirm whether the firebreak action is used."
            )
    return notes


def seed_spread_caption(*args, **kwargs) -> str:
    """Caption for the Page 4 headline: seed spread for the headline strategy.

    Format: 'Seed spread: <strategy> burned min..max cells over S seeds; N of S seeds
    <strategy> burned more than nearest.' Computed from run files.
    """
    root = kwargs.get("root", kwargs.get("root_path", kwargs.get("project_root")))
    strategy = kwargs.get("strategy", "risk_firebreak")
    baseline = kwargs.get("baseline", "nearest")
    for arg in args:
        if isinstance(arg, str):
            low = arg.lower()
            if low in {s.lower() for s in STRATEGIES}:
                strategy = arg
                continue
            try:
                p = Path(arg)
                if p.exists():
                    root = p
                    continue
            except Exception:  # noqa: BLE001
                pass
            if root is None:
                root = Path(arg)
            continue
        try:
            import pandas as _pd
            if isinstance(arg, _pd.DataFrame):
                continue
        except Exception:  # noqa: BLE001
            pass
        try:
            root = Path(arg)
        except Exception:  # noqa: BLE001
            pass
    if root is None:
        root = project_root()
    root_path = Path(root)
    try:
        cfg = load_config(root_path)
    except Exception:  # noqa: BLE001
        return ""
    seeds = [int(s) for s in cfg["runs"]["seeds"]]
    rf_burned: dict[int, int] = {}
    base_burned: dict[int, int] = {}
    for seed in seeds:
        m_rf = _run_metrics(root_path, cfg, strategy, seed)
        if m_rf is not None and "burned_cells" in m_rf:
            try:
                rf_burned[int(seed)] = int(m_rf["burned_cells"])
            except (TypeError, ValueError):
                pass
        m_base = _run_metrics(root_path, cfg, baseline, seed)
        if m_base is not None and "burned_cells" in m_base:
            try:
                base_burned[int(seed)] = int(m_base["burned_cells"])
            except (TypeError, ValueError):
                pass
    if not rf_burned:
        return ""
    vals = list(rf_burned.values())
    mn = min(vals)
    mx = max(vals)
    s = len(vals)
    common = sorted(set(rf_burned) & set(base_burned))
    n_more = sum(1 for seed in common if rf_burned[seed] > base_burned[seed])
    return (
        f"Seed spread: {strategy} burned {mn}..{mx} cells over {s} seeds; "
        f"{n_more} of {s} seeds {strategy} burned more than {baseline}."
    )


def seed_spread_text(*args, **kwargs) -> str:
    return seed_spread_caption(*args, **kwargs)


def headline_seed_spread(*args, **kwargs) -> str:
    return seed_spread_caption(*args, **kwargs)


def seed_spread_note(*args, **kwargs) -> str:
    return seed_spread_caption(*args, **kwargs)


def risk_map_comparison_caption(root: Path | str | None = None,
                                cfg: dict | None = None) -> str:
    """Caption naming the page risk map file and the strategy risk map file, with ranges."""
    root_path = Path(root) if root is not None else project_root()
    if cfg is None:
        try:
            cfg = load_config(root_path)
        except Exception:  # noqa: BLE001
            return ""
    shown_rel = processed_rel(cfg, "risk_map.npy")
    strategy_rel = "models/risk_map.npy"

    def _load(path: Path):
        try:
            arr = np.asarray(np.load(path), dtype=float)
            if arr.size == 0:
                return None
            return float(arr.min()), float(arr.max()), arr
        except Exception:  # noqa: BLE001
            return None

    strategy_map = _load(root_path.parent / "models" / "risk_map.npy")
    shown_map = _load(root_path / shown_rel)
    if strategy_map is None:
        strategy_text = f"Strategies in the demo runs use {strategy_rel} (range not available)"
    else:
        strategy_text = (
            f"Strategies in the demo runs use {strategy_rel} "
            f"(range {strategy_map[0]:.3f} to {strategy_map[1]:.3f})"
        )
    if shown_map is None:
        shown_text = f"this page shows {shown_rel} (range not available)"
    else:
        shown_text = (
            f"this page shows {shown_rel} "
            f"(range {shown_map[0]:.3f} to {shown_map[1]:.3f})"
        )
    caption = f"{strategy_text}; {shown_text}"
    if strategy_map is not None and shown_map is not None:
        if strategy_map[2].shape == shown_map[2].shape and np.allclose(strategy_map[2], shown_map[2]):
            caption += ". These maps are the same."
        else:
            caption += ". These maps differ."
    return caption


def ever_ignited_by_strategy(root: Path | str | None = None, seeds: list[int] | None = None) -> dict:
    """Mean cells ever in state 1 or 2, computed by the dashboard from run files."""
    root_path = Path(root) if root is not None else project_root()
    cfg = load_config(root_path)
    if seeds is None:
        seeds = [int(s) for s in cfg["runs"]["seeds"]]
    out: dict[str, float | None] = {}
    for strategy in STRATEGIES:
        counts: list[int] = []
        for seed in seeds:
            run_path = root_path / results_rel(cfg, f"{strategy}_{seed}.npz")
            if not run_path.exists():
                continue
            try:
                with np.load(run_path, allow_pickle=True) as z:
                    fs = np.asarray(z["fire_state"])
                ever = int((((fs == 1) | (fs == 2)).any(axis=0)).sum())
                counts.append(ever)
            except Exception:  # noqa: BLE001
                continue
        out[strategy] = (float(sum(counts) / len(counts)) if counts else None)
    return out


def wind_source_match(root: Path | str | None = None) -> str:
    """Say whether the active wind schedule matches the core or a public scenario."""
    root_path = Path(root) if root is not None else project_root()
    try:
        cfg = load_config(root_path)
    except Exception:  # noqa: BLE001
        return "unknown"
    rel = processed_rel(cfg, "wind_schedule.npy")
    path = root_path / rel
    if not path.exists():
        return "unknown"
    try:
        wind = np.load(path)
    except Exception:  # noqa: BLE001
        return "unknown"
    n_steps = int(cfg["time"]["n_steps"])
    step_minutes = int(cfg["time"].get("step_minutes", 10))
    if str(root_path) not in __import__("sys").path:
        __import__("sys").path.insert(0, str(root_path))
    try:
        from src.data import real_adapters
    except Exception:  # noqa: BLE001
        real_adapters = None
    matches: list[str] = []
    if real_adapters is not None:
        core_path = root_path.parent / "data" / "processed" / "core" / "wind_hourly.npz"
        if core_path.exists():
            try:
                core_wind = real_adapters.wind_schedule_from_core_hourly(core_path, n_steps, step_minutes)
                if np.allclose(wind, core_wind):
                    matches.append("core")
            except Exception:  # noqa: BLE001
                pass
        scen_path = root_path.parent / "data" / "processed" / "public" / "scenarios" / "windy_dry.npz"
        if scen_path.exists():
            try:
                scen_wind = real_adapters.wind_schedule_from_scenario(scen_path)
                if np.allclose(wind, scen_wind):
                    matches.append("windy_dry public scenario")
            except Exception:  # noqa: BLE001
                pass
    if len(matches) == 2:
        return "core and windy_dry public scenario"
    if matches:
        return matches[0]
    return "neither"


def data_source_notice(root: Path | str | None = None) -> str | None:
    """Banner text from the data_source.json flag of the active profile.

    The mock profile reads results/data_source.json; the real profile reads
    {real_root}/data_source.json. Returns the MOCK DATA text for source 'mock',
    None for 'real', and the 'data source unknown' notice when the flag file
    is missing or unreadable.
    """
    root_path = Path(root) if root is not None else project_root()
    flag = root_path / "results" / "data_source.json"
    cfg_path = root_path / "config.yaml"
    if cfg_path.exists():
        try:
            cfg = load_config(root_path)
        except Exception:  # noqa: BLE001 - unreadable config falls back to mock flag
            cfg = None
        if isinstance(cfg, dict) and data_profile(cfg) == "real":
            flag = root_path / real_root_rel(cfg) / "data_source.json"
    if not flag.exists():
        return "data source unknown"
    try:
        payload = json.loads(flag.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "data source unknown"
    source = payload.get("source") if isinstance(payload, dict) else None
    missing = payload.get("missing") if isinstance(payload, dict) else None
    if source == "mock":
        return "MOCK DATA: run files were generated by the mock generator."
    if source == "real":
        if isinstance(missing, list) and len(missing) > 0:
            return f"PARTIAL REAL DATA: {len(missing)} items missing"
        return None
    return "data source unknown"


def _circular_diff_deg(a: float, b: float) -> float:
    return abs((float(b) - float(a) + 180.0) % 360.0 - 180.0)


def wind_shift_in_run(wind, shift_step: int, shift_deg: float, window: int = 6) -> bool:
    """True when the run wind turns at least shift_deg*0.5 within `window` steps of shift_step."""
    try:
        arr = np.asarray(wind)
    except Exception:  # noqa: BLE001
        return False
    if arr.ndim != 2 or arr.shape[1] < 2 or arr.shape[0] == 0:
        return False
    n = int(arr.shape[0])
    step = int(shift_step)
    if step < 0 or step >= n:
        return False
    threshold = float(shift_deg) * 0.5
    pre_dir = float(arr[step - 1, 1]) if step > 0 else float(arr[0, 1])
    end = min(n, step + int(window) + 1)
    for i in range(step, end):
        if _circular_diff_deg(pre_dir, float(arr[i, 1])) >= threshold:
            return True
    return False


def run_data_sources(run) -> dict | None:
    """Return the run's data_sources dict, or None if missing/invalid."""
    if not isinstance(run, dict):
        return None
    ds = run.get("data_sources")
    if isinstance(ds, dict):
        return ds
    return None


def run_data_sources_all_core(run) -> bool:
    ds = run_data_sources(run)
    if not ds:
        return False
    for key in ("layers", "weather", "units"):
        if str(ds.get(key, "")).lower() != "core":
            return False
    return True


def data_sources_warning(runs) -> str | None:
    """Warning text if any run is missing data_sources or not all core."""
    items = runs if isinstance(runs, (list, tuple)) else [runs]
    for run in items:
        if not run_data_sources_all_core(run):
            return ("Run data_sources is missing or not all core "
                    "(layers/weather/units must all be 'core').")
    return None


def data_source_payload(root: Path | str | None = None) -> dict | None:
    """Parsed data_source.json of the active profile, or None."""
    root_path = Path(root) if root is not None else project_root()
    flag = root_path / "results" / "data_source.json"
    cfg_path = root_path / "config.yaml"
    if cfg_path.exists():
        try:
            cfg = load_config(root_path)
        except Exception:  # noqa: BLE001
            cfg = None
        if isinstance(cfg, dict) and data_profile(cfg) == "real":
            flag = root_path / real_root_rel(cfg) / "data_source.json"
    if not flag.exists():
        return None
    try:
        payload = json.loads(flag.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def layer_source_notice(root: Path | str | None = None) -> str | None:
    """Notice for pages when real layers come from public data (supplementary)."""
    root_path = Path(root) if root is not None else project_root()
    cfg_path = root_path / "config.yaml"
    if cfg_path.exists():
        try:
            if data_profile(load_config(root_path)) != "real":
                return None
        except Exception:  # noqa: BLE001
            return None
    payload = data_source_payload(root_path)
    if not payload or payload.get("layer_source") != "public":
        return None
    missing = payload.get("core_layers_missing") or []
    if isinstance(missing, list) and missing:
        return ("Layers from public data (supplementary). "
                "Core layers missing: " + ", ".join(str(m) for m in missing))
    return "Layers from public data (supplementary)."


def scenario_labels(cfg: dict) -> dict:
    """Scenario labels from config.yaml -> scenario_labels."""
    labels = (cfg or {}).get("scenario_labels")
    return labels if isinstance(labels, dict) else {}


def run_scenario_id(run) -> str | None:
    """Scenario id recorded in a run dict, or None if missing or empty."""
    if not isinstance(run, dict):
        return None
    value = run.get("scenario_id")
    if isinstance(value, np.ndarray):
        value = value.item() if value.shape == () else (
            value.tolist() if value.size != 1 else value.reshape(-1)[0])
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def scenario_label(cfg: dict, scenario_id) -> str:
    """Label for a run scenario_id. Known ids use scenario_labels; others show the raw id."""
    text = None if scenario_id is None else str(scenario_id).strip()
    if not text:
        return "unlabelled (no scenario_id in run)"
    label = scenario_labels(cfg).get(text)
    if isinstance(label, str) and label.strip():
        return label.strip()
    return f"{text} (unlabelled)"


def scenario_caption(cfg: dict, scenario_id) -> str:
    """Caption text for pages 2 to 6."""
    return f"Scenario: {scenario_label(cfg, scenario_id)}"


def scenario_id_from_file(path) -> str | None:
    """Read scenario_id from one run .npz file. None if missing or unreadable."""
    try:
        with np.load(Path(path), allow_pickle=True) as data:
            if "scenario_id" not in data.files:
                return None
            value = data["scenario_id"]
            if isinstance(value, np.ndarray):
                value = value.item() if value.shape == () else value.tolist()
    except Exception:  # noqa: BLE001 - missing or bad run file
        return None
    return run_scenario_id({"scenario_id": value})


def profile_scenario_id(root_path: Path | str | None = None, cfg: dict | None = None) -> str | None:
    """First scenario_id found in the active profile's run files, or None."""
    root_path = Path(root_path) if root_path is not None else project_root()
    if cfg is None:
        try:
            cfg = load_config(root_path)
        except Exception:  # noqa: BLE001
            return None
    seeds = [int(s) for s in ((cfg.get("runs") or {}).get("seeds") or [])]
    for strategy in STRATEGIES:
        for seed in seeds:
            path = root_path / results_rel(cfg, f"{strategy}_{seed}.npz")
            if path.exists():
                scenario_id = scenario_id_from_file(path)
                if scenario_id is not None:
                    return scenario_id
    return None


MODEL_METRICS_SOURCE_SENTENCE = (
    "The ROC-AUC of 0.832 in model_metrics.json comes from the organisers' real core data. "
    "It does not come from synthetic data. "
    "The spread model was trained on historical_transitions.csv (12,000 rows after removing 120 exact duplicates, 120 scenarios). "
    "It was validated with 5-fold cross-validation grouped by scenario_id, so no scenario appears in both the training and test folds. "
    "The metrics are pooled out-of-fold predictions: ROC-AUC 0.832, PR-AUC 0.578, Brier 0.116 (base rate 0.197). "
    "The exported 6-hour risk_map.npy is not a trained classifier's output and not a heuristic index. "
    "It is a Monte Carlo result from our calibrated fire simulator, which uses the trained spread model inside it. "
    "It is the share of runs in which each cell burns within 6 hours, over 200 random ignition cells with 20 random seeds each. "
    "The map itself has no ground truth to validate against. "
    "Its inputs are validated separately: the spread model by cross-validation, and the simulator by calibration against the labelled CAL01 fire. "
    "Source: ML lead, 2026-12-23."
)


def core_vs_supplementary_rows(root: Path | str | None = None) -> list[list[str]]:
    """Rows [item, source, detail] for the Methods core vs supplementary table."""
    root_path = Path(root) if root is not None else project_root()
    payload = data_source_payload(root)
    if not payload:
        return []
    try:
        cfg = load_config(root_path) if (root_path / "config.yaml").exists() else {}
    except Exception:  # noqa: BLE001
        cfg = {}
    scenario_id = profile_scenario_id(root_path, cfg)
    scenario_row = ["Scenario", scenario_id or "unknown", scenario_label(cfg, scenario_id)]
    if payload.get("source") == "mock":
        return [["Data", "mock", "mock/make_mock.py; units from config.yaml"], scenario_row]
    layer_source = str(payload.get("layer_source", "unknown"))
    missing = payload.get("core_layers_missing") or []
    layer_names = payload.get("layers") or {}
    detail = ", ".join(f"{k}={v}" for k, v in layer_names.items()) if layer_names else "elevation, slope, vegetation, moisture"
    if isinstance(missing, list) and missing:
        detail += "; core layers missing: " + ", ".join(str(m) for m in missing)
    rows = [scenario_row, ["Layers", layer_source, detail]]
    weather = payload.get("weather") or {}
    weather_file = weather.get("file")
    weather_detail = f"{weather_file} -> wind_schedule.npy" if weather_file else "wind_schedule.npy"
    if weather.get("note"):
        weather_detail += f" ({weather['note']})"
    weather_detail += f"; matches {wind_source_match(root_path)}"
    rows.append(["Weather (wind)", str(weather.get("source", "unknown")), weather_detail])
    risk = payload.get("risk_map") or {}
    rows.append(["Risk map", str(risk.get("source", "unknown")),
                 "Monte Carlo of the calibrated fire simulator (ML lead), no ground truth"])
    units = payload.get("units") or {}
    if units.get("found"):
        rows.append(["Units", str(units.get("source", "core_resources")),
                     f"core_reference/resources.csv -> {units.get('file')} ({units.get('count')} units)"])
    else:
        rows.append(["Units", str(units.get("source", "core_resources")),
                     str(units.get("message", "missing (owner: unknown)"))])
    return rows


def shift_window_metrics(fire_states: list, shift_step: int, n_steps: int) -> dict | None:
    """Burned cells gained and active fires before/after the wind-shift step.

    Each fire_state array has shape (n_steps + 1, rows, cols). Counts are
    computed per run, then averaged across runs. 'Before' is steps
    0 .. shift_step - 1; 'after' is steps shift_step .. n_steps.
    """
    arrays = [np.asarray(fs) for fs in (fire_states or [])]
    if not arrays:
        return None
    shift = max(0, min(int(shift_step), int(n_steps)))
    last = min(int(n_steps), min(a.shape[0] for a in arrays) - 1)
    if last < 0:
        return None
    shift = min(shift, last)
    burned = np.array([(a[: last + 1] == 2).sum(axis=(1, 2)) for a in arrays], dtype=float)
    active = np.array([(a[: last + 1] == 1).sum(axis=(1, 2)) for a in arrays], dtype=float)
    mean_burned = burned.mean(axis=0)
    mean_active = active.mean(axis=0)
    before_end = max(shift - 1, 0)
    after_start = min(shift, last)
    return {
        "gained_before": float(mean_burned[before_end] - mean_burned[0]),
        "gained_after": float(mean_burned[last] - mean_burned[after_start]),
        "active_before": float(mean_active[: before_end + 1].mean()),
        "active_after": float(mean_active[after_start: last + 1].mean()),
    }


# --------------------------------------------------------------------------
# Unit decision explainability
# --------------------------------------------------------------------------
EXPLANATION_FIELDS = ("action", "target", "risk_score", "wind_alignment", "distance")


def last_unit_action(actions: list, unit_id: int, step: int) -> dict | None:
    """Last action for one unit at one step, or None when the step has none."""
    found = None
    for action in actions or []:
        if not isinstance(action, dict):
            continue
        try:
            if int(action.get("unit_id")) == int(unit_id) and int(action.get("step")) == int(step):
                found = action
        except (TypeError, ValueError):
            continue
    return found


def explanation_sentence(action: dict | None, cell_size_m: float, unit_id=None, step=None) -> str:
    """Plain sentence for one unit decision. Never raises on missing fields."""
    if action is None:
        uid = "?" if unit_id is None else int(unit_id)
        when = f" at step {int(step)}" if step is not None else " at this step"
        return f"No action for unit {uid}{when}."

    uid = action.get("unit_id", unit_id)
    if uid is None:
        uid = "?"
    missing = [key for key in EXPLANATION_FIELDS if key not in action or action.get(key) is None]
    if missing:
        return f"Action data for unit {uid} is incomplete: missing {', '.join(missing)}."

    try:
        target = action["target"]
        row, col = int(target[0]), int(target[1])
    except (TypeError, ValueError, IndexError, KeyError):
        return f"Action data for unit {uid} is incomplete: invalid target."

    try:
        risk = float(action["risk_score"])
        alignment = float(action["wind_alignment"])
        distance_m = float(action["distance"])
        cells = int(round(distance_m / float(cell_size_m))) if float(cell_size_m) > 0 else 0
    except (TypeError, ValueError, ZeroDivisionError):
        return f"Action data for unit {uid} is incomplete: invalid numbers."

    kind = str(action["action"]).lower()
    if kind == "suppress":
        lead = f"Unit {uid} went to ({row},{col}) and suppressed"
    elif kind == "firebreak":
        lead = f"Unit {uid} went to ({row},{col}) and built a firebreak"
    else:
        lead = f"Unit {uid} went to ({row},{col})"
    return (
        f"{lead}: risk {risk:.2f}, wind alignment {alignment:.1f}, {cells} cells away."
    )


# --------------------------------------------------------------------------
# Methods page helpers (pipeline, unit table, strategy note, key limits)
# --------------------------------------------------------------------------
PIPELINE_STEP_NAMES = (
    "Organizer data (core + supplementary)",
    "Cleaning",
    "Spread model (validated)",
    "Fire simulation",
    "Risk map (Monte Carlo of the simulation)",
    "Units and strategies",
)


def page_count(pages_dir: Path | str | None = None) -> int:
    """Count the numbered page files (1_*.py, 2_*.py, ...) in app/pages."""
    if pages_dir is None:
        pages_dir = Path(__file__).resolve().parents[2] / "app" / "pages"
    try:
        return len([p for p in Path(pages_dir).glob("*.py") if p.name[:1].isdigit()])
    except OSError:
        return 0


def pipeline_steps(n_pages: int | None = None) -> list[str]:
    """Pipeline steps in display order, without file names."""
    if n_pages is None:
        n_pages = page_count()
    tail = f"Dashboard ({n_pages} page files, offline Streamlit)" if n_pages else "Dashboard (offline Streamlit)"
    return list(PIPELINE_STEP_NAMES) + [tail]


def pipeline_text(n_pages: int | None = None) -> str:
    return "\n        |\n        v\n".join(pipeline_steps(n_pages))


def pipeline_files_text(n_pages: int | None = None) -> str:
    """Pipeline with file names, for the technical details expander."""
    if n_pages is None:
        n_pages = page_count()
    files = (
        "core_reference/*.csv, calibration_truth.csv, scenario_catalog.csv",
        "data/processed/*.npy, model_metrics.json",
        "model_metrics.json, feature importance",
        "wind_schedule.npy, results/{strategy}_{seed}.npz",
        "risk_map.npy",
        "data_real/units.json, results/leaderboard.csv, results/sensitivity.csv",
        f"app/pages/*.py ({n_pages} page files, offline Streamlit)",
    )
    names = list(PIPELINE_STEP_NAMES) + ["Dashboard"]
    lines: list[str] = []
    for i, (name, file_list) in enumerate(zip(names, files)):
        if i:
            lines.append("        |")
            lines.append("        v")
        lines.append(f"{name}  ->  {file_list}")
    return "\n".join(lines)


def _unit_rows_from_units_json(payload: dict) -> list[dict]:
    rows: list[dict] = []
    for u in payload.get("units") or []:
        start = u.get("start")
        start_pair = None
        try:
            if start is not None and len(start) >= 2:
                start_pair = (int(start[0]), int(start[1]))
        except (TypeError, ValueError):
            start_pair = None
        rows.append({
            "unit_id": int(u.get("unit_id", u.get("id", len(rows)))),
            "start": start_pair,
            "speed": float(u.get("speed_cells_per_step")),
            "capacity": int(u.get("capacity_cells_per_step", u.get("capacity_cells", 0))),
            "cooldown": int(u.get("cooldown_steps")),
        })
    return rows


def _units_comparison_warnings(root_path: Path, cfg: dict, rows: list[dict],
                               units_rel: str) -> list[str]:
    warnings: list[str] = []
    if not rows:
        return warnings
    try:
        import check_contract
        rules = check_contract.unit_rules(cfg, len(rows))
    except Exception:  # noqa: BLE001
        rules = []
    for k, (row, rule) in enumerate(zip(rows, rules)):
        rs = float(rule.get("speed_cells_per_step", 0.0))
        rc = int(rule.get("cooldown_steps", 0))
        if abs(float(row["speed"]) - rs) > 1e-9 or int(row["cooldown"]) != rc:
            warnings.append(
                f"Unit {k} speed/cooldown differ: {units_rel} has speed "
                f"{row['speed']:g} cells/step and cooldown {row['cooldown']} steps; "
                f"the checker (check_contract.unit_rules, config.yaml units.per_unit) has "
                f"speed {rs:g} cells/step and cooldown {rc} steps."
            )
    seeds = [int(s) for s in ((cfg.get("runs") or {}).get("seeds") or [])]
    for strategy in STRATEGIES:
        for seed in seeds:
            run_rel = results_rel(cfg, f"{strategy}_{seed}.npz")
            path = root_path / run_rel
            if not path.exists():
                continue
            try:
                with np.load(path, allow_pickle=True) as z:
                    up0 = np.asarray(z["unit_positions"])[0]
            except Exception:  # noqa: BLE001
                continue
            run_starts = [(int(r[0]), int(r[1])) for r in up0.tolist()]
            diffs: list[str] = []
            for k, row in enumerate(rows):
                if k >= len(run_starts):
                    break
                if row["start"] is not None and tuple(row["start"]) != run_starts[k]:
                    diffs.append(
                        f"unit {k}: {units_rel} has {tuple(row['start'])}, "
                        f"{run_rel} unit_positions[0] has {run_starts[k]}"
                    )
            if diffs:
                warnings.append("Start positions differ: " + "; ".join(diffs) + ".")
    return warnings


def units_table(root: Path | str | None = None, cfg: dict | None = None) -> dict:
    """Per-unit table from the real profile units file (data_real/units.json).

    Returns rows (unit_id, start, speed, capacity, cooldown), the source label,
    the file path, and warnings when the file differs from the run files
    (unit_positions[0]) or the checker's per-unit speed and cooldown.
    """
    root_path = Path(root) if root is not None else project_root()
    if cfg is None:
        cfg = load_config(root_path)
    units_rel = f"{real_root_rel(cfg)}/units.json"
    path = root_path / units_rel
    rows: list[dict] = []
    source = "core_resources/resources.csv"
    file_note = units_rel
    note = None
    if path.exists():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            payload = None
        if isinstance(payload, dict) and payload.get("units"):
            try:
                rows = _unit_rows_from_units_json(payload)
            except Exception:  # noqa: BLE001
                rows = []
            resources_path = str(payload.get("resources_path") or "")
            src = str(payload.get("source") or "")
            note = payload.get("note") or payload.get("assumption")
            if "committed derived table" in src:
                source = "committed derived table (organizer file not in repo)"
            elif ("core_resources" in src or "resources.csv" in src
                  or "core_reference" in src or resources_path):
                source = "from core_reference/resources.csv"
    if not rows:
        ucfg = cfg.get("units") or {}
        n_units = int(ucfg.get("n_units", 0) or 0)
        sp = ucfg.get("start_position") or []
        starts: list[tuple[int, int]] = []
        if sp and isinstance(sp[0], (list, tuple)):
            starts = [(int(p[0]), int(p[1])) for p in sp]
        elif len(sp) >= 2:
            starts = [(int(sp[0]), int(sp[1]) + k) for k in range(n_units)]
        per = ucfg.get("per_unit") or []
        for k in range(n_units):
            entry = per[k] if k < len(per) and isinstance(per[k], dict) else {}
            rows.append({
                "unit_id": k,
                "start": starts[k] if k < len(starts) else None,
                "speed": float(entry.get("speed_cells_per_step", ucfg.get("speed_cells_per_step"))),
                "capacity": int(entry.get("capacity_cells_per_step", ucfg.get("capacity_cells_per_step"))),
                "cooldown": int(entry.get("cooldown_steps", ucfg.get("cooldown_steps"))),
            })
        file_note = "config.yaml"
        source = f"{ucfg.get('source', 'config')}/config.yaml"
    warnings = _units_comparison_warnings(root_path, cfg, rows, units_rel)
    return {"rows": rows, "source": source, "file": file_note, "note": note, "warnings": warnings}


def _parse_firebreak_usage(path: Path, strategy: str, baseline: str):
    """(S, N, K, M) from fireline/outputs/firebreak_usage.md, or None."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    equal = total = orders = None
    section = None
    header = None
    for line in lines:
        s = line.strip()
        if s.startswith("## "):
            section = s[3:].strip()
            header = None
            continue
        if not s.startswith("|"):
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if not cells or all(set(c) <= set("-: ") for c in cells):
            continue
        if header is None:
            header = cells
            continue
        low_section = (section or "").lower()
        if "engine orders" in low_section and cells and cells[0] == strategy:
            for i, h in enumerate(header):
                if h.lower() == "firebreak" and i < len(cells):
                    try:
                        orders = int(float(cells[i]))
                    except ValueError:
                        pass
        if "30 seeds" in low_section and baseline in header and strategy in header:
            try:
                va = float(cells[header.index(baseline)])
                vb = float(cells[header.index(strategy)])
            except (ValueError, IndexError):
                continue
            total = (total or 0) + 1
            if va == vb:
                equal = (equal or 0) + 1
    if equal is None or not total:
        return None
    return equal, total, orders, total


def strategy_equality_note(root: Path | str | None = None, cfg: dict | None = None,
                           strategy: str = "risk_firebreak", baseline: str = "risk") -> str | None:
    """Computed note on how often two strategies give the same burned cells.

    Uses fireline/outputs/firebreak_usage.md when present, else the run files.
    """
    root_path = Path(root) if root is not None else project_root()
    if cfg is None:
        cfg = load_config(root_path)
    md = root_path.parent / "fireline" / "outputs" / "firebreak_usage.md"
    if md.exists():
        parsed = _parse_firebreak_usage(md, strategy, baseline)
        if parsed is not None:
            s_cnt, n_cnt, k_cnt, m_cnt = parsed
            if k_cnt is None:
                k_cnt = 0
            return (f"{strategy} equals {baseline} in {s_cnt} of {n_cnt} seeds; "
                    f"firebreak orders: {k_cnt} in {m_cnt} runs")
    seeds = [int(s) for s in ((cfg.get("runs") or {}).get("seeds") or [])]
    equal = total = 0
    orders = 0
    runs = 0
    for seed in seeds:
        m_a = _run_metrics(root_path, cfg, strategy, seed)
        m_b = _run_metrics(root_path, cfg, baseline, seed)
        if m_a is None or m_b is None:
            continue
        if "burned_cells" not in m_a or "burned_cells" not in m_b:
            continue
        total += 1
        if int(m_a["burned_cells"]) == int(m_b["burned_cells"]):
            equal += 1
    run_rel_dir = results_dir(cfg)
    for path in sorted((root_path / run_rel_dir).glob(f"{strategy}_*.npz")):
        try:
            with np.load(path, allow_pickle=True) as z:
                actions = list(z["unit_actions"])
        except Exception:  # noqa: BLE001
            continue
        runs += 1
        orders += sum(1 for a in actions if isinstance(a, dict) and a.get("action") == "firebreak")
    if total == 0:
        return None
    return (f"{strategy} equals {baseline} in {equal} of {total} seeds; "
            f"firebreak orders: {orders} in {runs} runs")


def _leaderboard_seed_count(root_path: Path, cfg: dict) -> int | None:
    path = root_path / results_rel(cfg, "leaderboard.csv")
    try:
        import pandas as _pd
        df = _pd.read_csv(path)
        if "n_seeds" in df.columns and len(df) > 0:
            return int(df["n_seeds"].iloc[0])
    except Exception:  # noqa: BLE001
        pass
    try:
        seeds = (cfg.get("runs") or {}).get("seeds") or []
        return len(seeds) or None
    except Exception:  # noqa: BLE001
        return None


def _sensitivity_seed_count(root_path: Path, cfg: dict) -> int | None:
    path = root_path / results_rel(cfg, "sensitivity_runs.csv")
    try:
        import pandas as _pd
        df = _pd.read_csv(path)
        if "seed" in df.columns and len(df) > 0:
            return int(df["seed"].nunique())
    except Exception:  # noqa: BLE001
        pass
    try:
        n = (cfg.get("sensitivity") or {}).get("seeds")
        return int(n) if n else None
    except Exception:  # noqa: BLE001
        return None


def key_limits_lines(root: Path | str | None = None, cfg: dict | None = None) -> list[str]:
    """Four short key-limit lines, read from docs/limitations.md and the data files."""
    root_path = Path(root) if root is not None else project_root()
    if cfg is None:
        try:
            cfg = load_config(root_path)
        except Exception:  # noqa: BLE001
            cfg = {}
    rel = "docs/limitations.md"
    try:
        rel = profile_rel(cfg, rel)
    except Exception:  # noqa: BLE001
        pass
    path = root_path / rel
    if not path.exists():
        return []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return []
    low = text.lower()
    lines: list[str] = []
    if "demo scenario is our own" in low:
        lines.append("Demo scenario is our own what-if scenario; it is not an organiser scenario.")
    if "no wind shift" in low and "demo runs" in low:
        lines.append("No wind shift in the demo runs; adaptability is not demonstrated.")
    if "no ground truth" in low:
        lines.append("Risk map has no ground truth to validate against.")
    lb_seeds = _leaderboard_seed_count(root_path, cfg)
    sens_seeds = _sensitivity_seed_count(root_path, cfg)
    if lb_seeds is None or sens_seeds is None:
        m = re.search(r"leaderboard uses (\d+) seeds;\s*sensitivity uses (\d+) seeds", low)
        if m:
            lb_seeds = lb_seeds if lb_seeds is not None else int(m.group(1))
            sens_seeds = sens_seeds if sens_seeds is not None else int(m.group(2))
    if lb_seeds is not None and sens_seeds is not None:
        lines.append(f"Leaderboard uses {lb_seeds} seeds; sensitivity uses {sens_seeds} seeds.")
    return lines


NAV_PAGES: tuple[tuple[str, str, str], ...] = (
    ("Home.py", "Home", ":material/home:"),
    ("pages/1_Data_and_Risk.py", "Data and Risk", ":material/map:"),
    ("pages/2_Simulation.py", "Simulation", ":material/local_fire_department:"),
    ("pages/3_Uncertainty.py", "Uncertainty", ":material/analytics:"),
    ("pages/4_Leaderboard.py", "Leaderboard", ":material/leaderboard:"),
    ("pages/5_Adaptability.py", "Adaptability", ":material/air:"),
    ("pages/6_Sensitivity.py", "Sensitivity", ":material/trending_up:"),
    ("pages/8_Methods.py", "Methods", ":material/menu_book:"),
    ("pages/9_Blackout.py", "Blackout", ":material/radar:"),
)


def render_sidebar_nav() -> None:
    """Render Ignisight branding + sidebar navigation for the 9 active pages."""
    try:
        import streamlit as _st
        from src.viz import theme as _theme
    except Exception:  # pragma: no cover
        return
    _theme.inject_css()
    _theme.render_brand_sidebar()
    with _st.sidebar:
        for rel_page, label, icon in NAV_PAGES:
            try:
                _st.page_link(rel_page, label=label, icon=icon)
            except Exception:
                # Single-page AppTest runs do not register sibling pages.
                break
        _st.divider()
