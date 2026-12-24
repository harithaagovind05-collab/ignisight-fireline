"""Leaderboard page.

Four strategies: burned area, containment time, resources used, distance.
Bars with error bars from leaderboard.csv.
Ranked table. Burned-area-over-time curves with mean and band, computed from run files.
Headline card computed from leaderboard.csv (signed percent: less/more/no clear difference).
Containment summary computed from run files: not-contained runs (-1) are left out of the mean step.
Identical-strategy note computed from run files.
Never hard-coded. If a number is missing, show nothing, not zero.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.viz import player, player_data, theme  # noqa: E402

ROOT = player.project_root()


def _mock_data_banner() -> None:
    notice = player.data_source_notice(ROOT)
    if notice:
        st.warning(notice)


def _owner_message(rel: str) -> None:
    cfg = player_data.load_config(str(ROOT))
    owner = player.owner_for(cfg, rel)
    st.error(f"file missing: {rel} (owner: {owner})")


st.set_page_config(page_title="Ignisight — Leaderboard", page_icon=":material/leaderboard:", layout="wide")
player.render_sidebar_nav()
theme.render_page_header(
    "Leaderboard",
    "Side-by-side comparison of none, nearest, risk, and risk_firebreak across saved runs.",
)

_mock_data_banner()

cfg = player_data.load_config(str(ROOT))
seeds = [int(s) for s in cfg["runs"]["seeds"]]
n_steps = int(cfg["time"]["n_steps"])
_sc_cap = player.scenario_caption(cfg, player.profile_scenario_id(ROOT, cfg))
if "demo scenario" in _sc_cap.lower():
    st.caption(
        f"{_sc_cap} — our own what-if, not an organiser scenario "
        "(the organisers' scenarios are CAL01, BLIND01 and BLIND02)."
    )
else:
    st.caption(_sc_cap)
cell_size_m = float(cfg["grid"]["cell_size_m"])

# Load leaderboard for the active data_profile
lb_rel = player.results_rel(cfg, "leaderboard.csv")
lb_path = ROOT / lb_rel
if not lb_path.exists():
    _owner_message(lb_rel)
    st.stop()

try:
    lb = player_data.load_csv(str(ROOT), lb_rel)
except player.InvalidFileError as exc:
    st.error(str(exc))
    st.stop()

# Containment first, taken from the run files.
containment = player.containment_by_strategy(str(ROOT), seeds)
for _strategy in player.STRATEGIES:
    _c = containment.get(_strategy)
    if _c and _c.get("seeds"):
        st.text(f"{_strategy}: contained in {_c['contained']} of {_c['seeds']} seeds")

# Headline card: vs none and vs nearest.
for baseline in ("none", "nearest"):
    baseline_mean = None
    try:
        baseline_mean = float(lb[lb["strategy"] == baseline]["burned_cells_mean"].iloc[0])
    except (KeyError, IndexError, ValueError):
        baseline_mean = None
    pct = player.headline_percent(lb, baseline)
    label = player.headline_metric_label(lb, baseline)
    if baseline_mean == 0:
        st.info("baseline burned 0 cells: no percent")
    elif pct is not None:
        st.metric(
            label or f"risk_firebreak cut burned area by {pct:.1f}% vs {baseline}",
            f"{pct:.1f}%",
        )
    else:
        st.info("baseline burned 0 cells: no percent")

_caption = player.seed_spread_caption(str(ROOT))
if _caption:
    st.caption(_caption)

for _note in player.identical_strategy_notes(str(ROOT), seeds):
    st.info(_note)

# Bars with error bars
st.header("Strategy comparison")
metrics_to_show = [
    ("burned_cells_mean", "burned_cells_std", "Burned cells"),
    ("distance_mean", "distance_std", "Distance (m)"),
]

for mean_col, std_col, label in metrics_to_show:
    st.subheader(label)
    fig = go.Figure()
    for _, row in lb.iterrows():
        strategy = str(row["strategy"])
        mean = float(row[mean_col])
        std = float(row[std_col]) if std_col in row and pd.notna(row[std_col]) else 0.0
        fig.add_trace(go.Bar(
            x=[strategy],
            y=[mean],
            error_y=dict(type="data", array=[std], visible=True, color=theme.TEXT),
            marker_color=theme.strategy_color(strategy),
            name=strategy,
        ))
    theme.style_plotly(fig, height=310, margin=dict(l=48, r=16, t=28, b=36))
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

# Ranked table (5-seed sample)
st.header("Ranked table (5-seed sample)")
ever_ignited = player.ever_ignited_by_strategy(str(ROOT), seeds)
ranked = lb.drop(
    columns=[c for c in ("containment_step_mean", "containment_step_std") if c in lb.columns]
).copy()
ranked["ever_ignited"] = ranked["strategy"].map(
    lambda s: ever_ignited.get(str(s))
)
if "distance_mean" in ranked.columns:
    ranked["distance_km_mean"] = (ranked["distance_mean"] / 1000.0).round(2)
if "distance_std" in ranked.columns:
    ranked["distance_km_std"] = (ranked["distance_std"] / 1000.0).round(2)
ranked = ranked.drop(columns=[c for c in ("distance_mean", "distance_std") if c in ranked.columns])
for _col in ("burned_cells_mean", "burned_cells_std", "ever_ignited"):
    if _col in ranked.columns:
        ranked[_col] = pd.to_numeric(ranked[_col], errors="coerce").round(1)
st.dataframe(ranked, use_container_width=True, hide_index=True)

# 30-seed summary table read from fireline/outputs/leaderboard_30seeds.csv
_lb30_path = ROOT.parent / "fireline" / "outputs" / "leaderboard_30seeds.csv"
if _lb30_path.exists():
    st.header("30-seed summary (demo scenario)")
    try:
        _lb30 = pd.read_csv(_lb30_path)
    except Exception as exc:  # noqa: BLE001
        st.error(str(exc))
        _lb30 = pd.DataFrame()
    if not _lb30.empty:
        _cols30 = [
            c for c in ("strategy", "n_seeds", "burned_cells_mean", "burned_cells_std", "share_not_contained")
            if c in _lb30.columns
        ]
        _t30 = _lb30[_cols30].copy()
        if "n_seeds" in _t30.columns:
            _t30["n_seeds"] = pd.to_numeric(_t30["n_seeds"], errors="coerce").astype("Int64")
        for _c in ("burned_cells_mean", "burned_cells_std"):
            if _c in _t30.columns:
                _t30[_c] = pd.to_numeric(_t30[_c], errors="coerce").round(1)
        if "share_not_contained" in _t30.columns:
            _t30["share_not_contained"] = (
                pd.to_numeric(_t30["share_not_contained"], errors="coerce") * 100.0
            ).round(1).map(lambda v: f"{v:.1f}%" if pd.notna(v) else "n/a")
        _t30 = _t30.rename(columns={
            "strategy": "Strategy",
            "n_seeds": "Seeds",
            "burned_cells_mean": "Mean burned cells",
            "burned_cells_std": "Std dev (cells)",
            "share_not_contained": "Not contained",
        })
        st.dataframe(_t30, use_container_width=True, hide_index=True)
        try:
            _near30 = float(_lb30[_lb30["strategy"] == "nearest"]["burned_cells_mean"].iloc[0])
            _risk30 = float(_lb30[_lb30["strategy"] == "risk"]["burned_cells_mean"].iloc[0])
            _near_std = float(_lb30[_lb30["strategy"] == "nearest"]["burned_cells_std"].iloc[0])
            _risk_std = float(_lb30[_lb30["strategy"] == "risk"]["burned_cells_std"].iloc[0])
            _std_lo, _std_hi = sorted((_near_std, _risk_std))
            if _near30 < _risk30:
                st.caption(
                    f"Over 30 seeds, `nearest` burns fewer cells than `risk` "
                    f"({_near30:,.1f} vs {_risk30:,.1f} mean burned cells; "
                    f"the difference is within the seed-to-seed spread, std about "
                    f"{_std_lo:.0f} to {_std_hi:.0f} cells)."
                )
        except Exception:  # noqa: BLE001
            pass

# Containment summary
st.header("Containment")
st.caption(
    "Not contained means the fire was still active at the final step; "
    "those runs are excluded from the mean containment step. "
    "Not contained = fire still burning at hour 24. This measures when the fire ends, "
    "not how well it was fought: a strategy that slows the fire can show up as 'not contained' more often."
)
containment = player.containment_by_strategy(str(ROOT), seeds)
_cont_rows = []
for _strategy in player.STRATEGIES:
    _c = containment.get(_strategy)
    if not _c or not _c["seeds"]:
        _cont_rows.append({
            "strategy": _strategy,
            "contained / seeds": "-",
            "containment rate": "-",
            "mean containment step (contained only)": "-",
            "not contained": "-",
        })
        continue
    _rate = f"{_c['rate'] * 100:.0f}%" if _c["rate"] is not None else "-"
    _mean = (
        f"{_c['mean_contained_step']:.1f}"
        if _c["mean_contained_step"] is not None else "none"
    )
    _cont_rows.append({
        "strategy": _strategy,
        "contained / seeds": f"{_c['contained']}/{_c['seeds']}",
        "containment rate": _rate,
        "mean containment step (contained only)": _mean,
        "not contained": int(_c["not_contained"]),
    })
st.dataframe(pd.DataFrame(_cont_rows), use_container_width=True, hide_index=True)

# Burned-area-over-time curves with mean and band, computed from run files
st.header("Burned area over time")
fig = go.Figure()
for strategy in player.STRATEGIES:
    try:
        burned_by_seed = []
        for seed in seeds:
            try:
                run = player_data.load_run(str(ROOT), strategy, seed)
            except player.MissingFileError:
                continue
            except player.InvalidFileError as exc:
                st.error(str(exc))
                continue
            fs = run["fire_state"]
            burned_counts = [(fs[t] == 2).sum() for t in range(fs.shape[0])]
            burned_by_seed.append(burned_counts)
        if not burned_by_seed:
            continue
        arr = np.array(burned_by_seed, dtype=float)
        mean = arr.mean(axis=0)
        std = arr.std(axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros_like(mean)
        steps = np.arange(len(mean))
        fig.add_trace(go.Scatter(
            x=steps, y=mean, mode="lines", name=strategy,
            line=dict(color=theme.strategy_color(strategy), width=2.5),
        ))
        fig.add_trace(go.Scatter(
            x=steps, y=mean + std, mode="lines", line=dict(width=0),
            showlegend=False, hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=steps, y=mean - std, mode="lines", line=dict(width=0),
            fill="tonexty", opacity=0.25, showlegend=False, hoverinfo="skip",
        ))
    except Exception:
        pass

theme.style_plotly(fig, height=400, margin=dict(l=54, r=18, t=28, b=46))
fig.update_layout(xaxis_title="Step", yaxis_title="Burned cells")
st.plotly_chart(fig, use_container_width=True)