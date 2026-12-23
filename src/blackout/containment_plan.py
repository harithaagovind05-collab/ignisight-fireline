"""Generate a bonus blackout containment plan for BLIND01 and BLIND02.

Uses only:
- ``outputs/blackout/BLIND01.csv`` and ``outputs/blackout/BLIND02.csv``
  (strictly rows with ``checkpoint_step == c`` at checkpoint ``c`` — no future info)
- ``data/raw/core_reference/resources.csv`` (6 units: start cell, speed, capacity, cooldown)
- ``data/raw/core_reference/terrain.csv`` (burnable mask and fuel density)

Writes:
- ``outputs/blackout/containment_plan.csv``
- ``docs/blackout_containment_plan.md``
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
BLIND_DIR = ROOT / "outputs" / "blackout"
RESOURCES_PATH = ROOT / "data" / "raw" / "core_reference" / "resources.csv"
TERRAIN_PATH = ROOT / "data" / "raw" / "core_reference" / "terrain.csv"
PLAN_CSV = BLIND_DIR / "containment_plan.csv"
REPORT_MD = ROOT / "docs" / "blackout_containment_plan.md"

SCENARIOS = ("BLIND01", "BLIND02")
CHECKPOINTS = (18, 30, 42, 54, 66)
CELL_SIZE_M = 100.0
GRID_SIZE = 64

# Thresholds for action selection (using only current-checkpoint predictions).
SUPPRESS_BURN_THRESHOLD = 0.35
FIREBREAK_BURN_MAX = 0.25
THREAT_POOL_SIZE = 80
ETA_SCALE_MIN = 30.0
NEAREST_MIN_P60 = 0.05

PLAN_COLS = [
    "scenario_id",
    "checkpoint_step",
    "checkpoint_minute",
    "unit_id",
    "start_cell",
    "target_cell",
    "action",
    "distance_m",
    "eta_min",
    "arrival_min",
    "cooldown_until_min",
    "remaining_capacity",
    "p_burning_now",
    "p_affected_now",
    "p_new_30",
    "p_new_60",
    "priority_score",
    "rationale",
]


def _cell_xy_m(cell_id: str) -> Tuple[float, float]:
    idx = int(cell_id[1:])
    row, col = divmod(idx, GRID_SIZE)
    return col * CELL_SIZE_M, row * CELL_SIZE_M


def _distance_m(cell_a: str, cell_b: str) -> float:
    ax, ay = _cell_xy_m(cell_a)
    bx, by = _cell_xy_m(cell_b)
    return math.hypot(ax - bx, ay - by)


def load_terrain_features(path: Path = TERRAIN_PATH) -> pd.DataFrame:
    df = pd.read_csv(path).drop_duplicates(subset=["cell_id"]).copy()
    df["fuel_density"] = pd.to_numeric(df["fuel_density"], errors="coerce")
    df.loc[df["fuel_density"] <= -900, "fuel_density"] = np.nan
    df["burnable"] = df["land_cover"].astype(str).str.lower() != "rock"
    med = float(df.loc[df["burnable"], "fuel_density"].median())
    df["fuel_density"] = df["fuel_density"].fillna(med).clip(0.0, 1.0)
    return df[["cell_id", "burnable", "fuel_density", "land_cover"]].sort_values("cell_id").reset_index(drop=True)


def _prepare_checkpoint_df(blind_df: pd.DataFrame, terrain_df: pd.DataFrame, step: int) -> pd.DataFrame:
    cur = blind_df[blind_df["checkpoint_step"] == int(step)].copy()
    cur = cur.merge(terrain_df, on="cell_id", how="left")
    cur["burnable"] = cur["burnable"].fillna(False).astype(bool)
    cur["fuel_density"] = cur["fuel_density"].fillna(0.0).astype(float)
    # Ahead-of-front firebreak value (targets cells with high predicted new spread
    # in the next 30-60 min). Suppress is reserved for active fronts with low
    # remaining ahead-of-front spread candidates.
    cur["firebreak_value"] = np.where(
        cur["burnable"] & (cur["p_burning_now"] < FIREBREAK_BURN_MAX) & (cur["p_new_60"] > 0.0),
        cur["p_new_60"] * (1.0 + 0.5 * cur["p_new_30"]) * (0.75 + 0.25 * cur["fuel_density"]),
        0.0,
    )
    cur["suppress_value"] = np.where(
        cur["burnable"] & (cur["p_burning_now"] >= SUPPRESS_BURN_THRESHOLD),
        0.15 * cur["p_burning_now"] * (0.75 + 0.25 * cur["fuel_density"]),
        0.0,
    )
    cur["is_firebreak"] = cur["firebreak_value"] >= cur["suppress_value"]
    cur["action"] = np.where(cur["is_firebreak"], "firebreak", "suppress")
    cur["threat_value"] = np.maximum(cur["firebreak_value"], cur["suppress_value"])
    return cur


def _plan_scenario(
    scenario: str,
    blind_df: pd.DataFrame,
    resources_df: pd.DataFrame,
    terrain_df: pd.DataFrame,
    strategy: str = "risk_priority",
) -> pd.DataFrame:
    if strategy not in ("risk_priority", "nearest_threat"):
        raise ValueError(f"Unknown strategy: {strategy}")

    unit_state: Dict[str, Dict[str, object]] = {}
    for _, u in resources_df.iterrows():
        unit_state[str(u["unit_id"])] = {
            "pos": str(u["start_cell"]),
            "speed": float(u["speed_m_per_min"]),
            "capacity": int(u["capacity_cells"]),
            "remaining": int(u["capacity_cells"]),
            "cooldown": float(u["cooldown_min"]),
            "cooldown_until": 0.0,
        }

    unit_ids = [str(u["unit_id"]) for _, u in resources_df.iterrows()]
    rows: List[Dict[str, object]] = []

    for step in CHECKPOINTS:
        minute = float(step * 10)
        cur = _prepare_checkpoint_df(blind_df, terrain_df, step)
        active_units = [uid for uid in unit_ids if int(unit_state[uid]["remaining"]) > 0]

        if strategy == "risk_priority":
            cands = (
                cur[(cur["burnable"]) & (cur["threat_value"] > 0.0)]
                .sort_values("threat_value", ascending=False)
                .head(THREAT_POOL_SIZE)
                .reset_index(drop=True)
            )
            if active_units and len(cands) >= len(active_units):
                score_mat = np.zeros((len(active_units), len(cands)), dtype=float)
                dist_mat = np.zeros_like(score_mat)
                eta_mat = np.zeros_like(score_mat)
                for ui, uid in enumerate(active_units):
                    st = unit_state[uid]
                    ready = max(minute, float(st["cooldown_until"]))
                    wait = ready - minute
                    for ci, crow in cands.iterrows():
                        d = _distance_m(str(st["pos"]), str(crow["cell_id"]))
                        eta = d / float(st["speed"])
                        dist_mat[ui, ci] = d
                        eta_mat[ui, ci] = eta
                        score_mat[ui, ci] = float(crow["threat_value"]) / (1.0 + (wait + eta) / ETA_SCALE_MIN)
                row_ind, col_ind = linear_sum_assignment(-score_mat)
                assigned = {active_units[ui]: (int(ci), float(score_mat[ui, ci]), float(dist_mat[ui, ci]), float(eta_mat[ui, ci])) for ui, ci in zip(row_ind, col_ind)}
            else:
                assigned = {}
        else:
            # Nearest-threat baseline: each available unit takes the closest qualifying threat cell.
            cands = cur[
                cur["burnable"]
                & ((cur["p_new_60"] >= NEAREST_MIN_P60) | (cur["p_burning_now"] >= SUPPRESS_BURN_THRESHOLD))
            ].reset_index(drop=True)
            taken = set()
            assigned = {}
            for uid in active_units:
                st = unit_state[uid]
                best = None
                for ci, crow in cands.iterrows():
                    if ci in taken:
                        continue
                    d = _distance_m(str(st["pos"]), str(crow["cell_id"]))
                    eta = d / float(st["speed"])
                    if best is None or d < best[2]:
                        best = (int(ci), float(crow["threat_value"]), d, eta)
                if best is not None:
                    taken.add(best[0])
                    assigned[uid] = best

        for uid in unit_ids:
            st = unit_state[uid]
            start_cell = str(st["pos"])
            if uid not in assigned:
                rows.append(
                    {
                        "scenario_id": scenario,
                        "checkpoint_step": int(step),
                        "checkpoint_minute": int(minute),
                        "unit_id": uid,
                        "start_cell": start_cell,
                        "target_cell": start_cell,
                        "action": "standby",
                        "distance_m": 0.0,
                        "eta_min": 0.0,
                        "arrival_min": round(max(minute, float(st["cooldown_until"])), 2),
                        "cooldown_until_min": round(float(st["cooldown_until"]), 2),
                        "remaining_capacity": int(st["remaining"]),
                        "p_burning_now": 0.0,
                        "p_affected_now": 0.0,
                        "p_new_30": 0.0,
                        "p_new_60": 0.0,
                        "priority_score": 0.0,
                        "rationale": "capacity_exhausted" if int(st["remaining"]) == 0 else "no_candidate",
                    }
                )
                continue

            ci, score, dist_m, eta_min = assigned[uid]
            crow = cands.iloc[ci]
            target_cell = str(crow["cell_id"])
            action = str(crow["action"])
            ready = max(minute, float(st["cooldown_until"]))
            arrival = ready + eta_min
            cd_until = arrival + float(st["cooldown"])
            st["pos"] = target_cell
            st["remaining"] = int(st["remaining"]) - 1
            st["cooldown_until"] = cd_until

            if action == "firebreak":
                rationale = (
                    f"intercept_spread(p_new_60={float(crow['p_new_60']):.3f},"
                    f"fuel={float(crow['fuel_density']):.2f},eta={eta_min:.1f}m)"
                )
            else:
                rationale = (
                    f"suppress_front(p_burning={float(crow['p_burning_now']):.3f},"
                    f"fuel={float(crow['fuel_density']):.2f},eta={eta_min:.1f}m)"
                )

            rows.append(
                {
                    "scenario_id": scenario,
                    "checkpoint_step": int(step),
                    "checkpoint_minute": int(minute),
                    "unit_id": uid,
                    "start_cell": start_cell,
                    "target_cell": target_cell,
                    "action": action,
                    "distance_m": round(dist_m, 1),
                    "eta_min": round(eta_min, 2),
                    "arrival_min": round(arrival, 2),
                    "cooldown_until_min": round(cd_until, 2),
                    "remaining_capacity": int(st["remaining"]),
                    "p_burning_now": round(float(crow["p_burning_now"]), 6),
                    "p_affected_now": round(float(crow["p_affected_now"]), 6),
                    "p_new_30": round(float(crow["p_new_30"]), 6),
                    "p_new_60": round(float(crow["p_new_60"]), 6),
                    "priority_score": round(score, 6),
                    "rationale": rationale,
                }
            )

    return pd.DataFrame(rows, columns=PLAN_COLS)


def _summarize(df: pd.DataFrame, strategy: str) -> Dict[str, object]:
    active = df[df["action"] != "standby"]
    return {
        "scenario_id": str(df["scenario_id"].iloc[0]),
        "strategy": strategy,
        "assignments": int(len(active)),
        "firebreaks": int((active["action"] == "firebreak").sum()),
        "suppress": int((active["action"] == "suppress").sum()),
        "sum_p_new_60_targeted": float(active["p_new_60"].sum()),
        "sum_p_new_30_targeted": float(active["p_new_30"].sum()),
        "mean_p_new_60_targeted": float(active["p_new_60"].mean()) if len(active) else 0.0,
        "total_distance_km": float(active["distance_m"].sum() / 1000.0),
        "mean_eta_min": float(active["eta_min"].mean()) if len(active) else 0.0,
    }


def generate_plan() -> Tuple[pd.DataFrame, pd.DataFrame]:
    resources_df = pd.read_csv(RESOURCES_PATH)
    terrain_df = load_terrain_features(TERRAIN_PATH)

    plan_parts: List[pd.DataFrame] = []
    summary_rows: List[Dict[str, object]] = []
    for scenario in SCENARIOS:
        blind_df = pd.read_csv(BLIND_DIR / f"{scenario}.csv")
        opt_df = _plan_scenario(scenario, blind_df, resources_df, terrain_df, strategy="risk_priority")
        base_df = _plan_scenario(scenario, blind_df, resources_df, terrain_df, strategy="nearest_threat")
        plan_parts.append(opt_df)
        summary_rows.append(_summarize(base_df, "nearest_threat"))
        summary_rows.append(_summarize(opt_df, "risk_priority"))

    plan_df = pd.concat(plan_parts, ignore_index=True)
    summary_df = pd.DataFrame(summary_rows)
    return plan_df, summary_df


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "|" + "|".join(["---"] * len(cols)) + "|",
    ]
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            vals.append(f"{v:.3f}" if isinstance(v, float) else str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    plan_df, summary_df = generate_plan()
    BLIND_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    plan_df.to_csv(PLAN_CSV, index=False)

    doc = [
        "# Blackout Containment Plan (Bonus)\n",
        "Deterministic checkpoint-by-checkpoint unit dispatch plan generated for `BLIND01` and `BLIND02` by `src/blackout/containment_plan.py`.\n",
        "## Inputs & no-leakage guarantee\n",
        "- Forecast probabilities: `outputs/blackout/BLIND01.csv` and `outputs/blackout/BLIND02.csv` (each checkpoint `c` uses strictly `checkpoint_step == c`, which itself uses only `available_step <= c`).\n",
        "- Fleet constraints: `data/raw/core_reference/resources.csv` (6 units `U1`–`U6` with exact `start_cell`, `speed_m_per_min`, `capacity_cells`, and `cooldown_min`).\n",
        "- Terrain mask & fuel density: `data/raw/core_reference/terrain.csv` (deduplicated; `rock` cells excluded; `-999` fuel density imputed with burnable median).\n",
        "\n## Method & constraints respected\n",
        "- At each checkpoint (`18, 30, 42, 54, 66`), scores the top 80 burnable threat cells by ahead-of-front **firebreak value** (`p_new_60 * (1 + 0.5 * p_new_30) * (0.75 + 0.25 * fuel_density)` when `p_burning_now < 0.25`) vs active-front **suppress value** (`0.15 * p_burning_now * (0.75 + 0.25 * fuel_density)` when `p_burning_now >= 0.35`).\n",
        "- Solves global 1-to-1 unit-to-cell assignment via `scipy.optimize.linear_sum_assignment` maximising `threat_value / (1 + (wait + eta_min) / 30)` — **no duplicate targets per checkpoint**.\n",
        "- Enforces travel distance (Euclidean metres at 100 m/cell), ETA (`distance_m / speed_m_per_min`), cooldown (`arrival_min + cooldown_min`), and per-unit `capacity_cells`.\n",
        "- Full dispatch table: `outputs/blackout/containment_plan.csv` (60 rows = 2 scenarios × 5 checkpoints × 6 units).\n",
        "\n## Comparison vs nearest-threat baseline\n",
        _md_table(summary_df),
        "\n## Sample plan (checkpoint 18)\n",
        _md_table(
            plan_df[plan_df["checkpoint_step"] == 18][
                ["scenario_id", "unit_id", "start_cell", "target_cell", "action", "eta_min", "p_new_30", "p_new_60", "priority_score"]
            ]
        ),
        "\n## Caveats\n",
        "- This is an offline decision-support dispatch plan derived from predicted probabilities; it is **not** evaluated inside the ground-truth blind simulator (truth is withheld).\n",
        "- Straight-line travel distance ignores routing around active fire cells.\n",
    ]
    REPORT_MD.write_text("\n".join(doc), encoding="utf-8")
    print(f"Wrote {PLAN_CSV.relative_to(ROOT)} ({len(plan_df)} rows) and {REPORT_MD.relative_to(ROOT)}")
    print("\nSUMMARY")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
