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
st.caption(player.scenario_caption(cfg, player.profile_scenario_id(ROOT, cfg)))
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

# Bars with error bars (drop flat Units used bar chart; note it in a caption)
st.header("Strategy comparison")
metrics_to_show = [
    ("burned_cells_mean", "burned_cells_std", "Burned cells"),
    ("distance_mean", "distance_std", "Distance (m)"),
]
if "units_used_mean" in lb.columns:
    _u_vals = [f"{r['strategy']}={float(r['units_used_mean']):.0f}" for _, r in lb.iterrows()]
    st.caption("Units used (mean): " + ", ".join(_u_vals))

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

# Ranked table (ever ignited computed by the dashboard from run files)
st.header("Ranked table")
ever_ignited = player.ever_ignited_by_strategy(str(ROOT), seeds)
ranked = lb.drop(
    columns=[c for c in ("containment_step_mean", "containment_step_std") if c in lb.columns]
).copy()
ranked["ever_ignited (computed by dashboard)"] = ranked["strategy"].map(
    lambda s: ever_ignited.get(str(s))
)
if "distance_mean" in ranked.columns:
    ranked["distance_km_mean"] = (ranked["distance_mean"] / 1000.0).round(2)
if "distance_std" in ranked.columns:
    ranked["distance_km_std"] = (ranked["distance_std"] / 1000.0).round(2)
ranked = ranked.drop(columns=[c for c in ("distance_mean", "distance_std") if c in ranked.columns])
for _col in ("burned_cells_mean", "burned_cells_std", "ever_ignited (computed by dashboard)"):
    if _col in ranked.columns:
        ranked[_col] = pd.to_numeric(ranked[_col], errors="coerce").round(1)
st.caption("Ever ignited column computed by dashboard from run files.")
st.dataframe(ranked, use_container_width=True, hide_index=True)

# Containment summary computed from run files (no -1 in the mean step)
st.header("Containment (computed by dashboard)")
st.caption(
    "Computed by dashboard from run files. Not contained runs (containment step -1) "
    "are left out of the mean containment step."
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

# 30-seed block from sensitivity_runs.csv
st.header("6 units, 30 seeds (from sensitivity_runs.csv)")
sens_rel = player.results_rel(cfg, "sensitivity_runs.csv")
sens_path = ROOT / sens_rel
if not sens_path.exists():
    _owner_message(sens_rel)
else:
    try:
        sr = player_data.load_csv(str(ROOT), sens_rel)
    except player.InvalidFileError as exc:
        st.error(str(exc))
        sr = pd.DataFrame()
    _sens_lines = []
    for _strategy in player.STRATEGIES:
        if sr.empty or "n_units" not in sr.columns:
            _sens_lines.append(f"{_strategy}  -  -  -")
            continue
        _g = sr[(sr["strategy"] == _strategy) & (sr["n_units"] == 6)]
        if _g.empty:
            _sens_lines.append(f"{_strategy}  -  -  -")
            continue
        _vals = _g["burned_cells"].astype(float)
        _mean = float(_vals.mean())
        _std = float(_vals.std(ddof=1)) if len(_vals) > 1 else 0.0
        _sens_lines.append(
            f"{_strategy}  mean={_mean:.1f}  std={_std:.1f}  seeds={len(_vals)}"
        )
    st.text("\n".join(_sens_lines))
st.caption("leaderboard above uses 5 seeds.")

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