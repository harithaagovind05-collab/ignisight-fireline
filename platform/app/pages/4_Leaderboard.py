"""Leaderboard page.

Order: demo label, 30-seed headline cards / table / takeaway, then 5-seed sample details.
All numbers are read dynamically from exported files (never hard-coded).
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


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return f"rgba(148, 163, 184, {alpha})"
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r}, {g}, {b}, {alpha})"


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

# Slightly brighter captions on this page for projector legibility.
st.markdown(
    """
    <style>
      div[data-testid="stCaptionContainer"] p {
        color: #CBD5E1 !important;
        font-size: 13.5px !important;
        line-height: 1.48 !important;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

theme.render_page_header(
    "Leaderboard",
    "Side-by-side comparison of none, nearest, risk, and risk_firebreak across saved runs",
)

_mock_data_banner()

cfg = player_data.load_config(str(ROOT))
seeds = [int(s) for s in cfg["runs"]["seeds"]]
_sc_cap = player.scenario_caption(cfg, player.profile_scenario_id(ROOT, cfg))
if "demo scenario" in _sc_cap.lower():
    st.caption(
        f"{_sc_cap} — our own what-if, not an organiser scenario "
        "(the organisers' scenarios are CAL01, BLIND01 and BLIND02)."
    )
else:
    st.caption(_sc_cap)

# Load 5-seed sample leaderboard (required by active profile contract)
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

# --------------------------------------------------------------------------
# 1. 30-seed summary (cards, table, takeaway, and single "not contained" note)
# --------------------------------------------------------------------------
_lb30_path = ROOT.parent / "fireline" / "outputs" / "leaderboard_30seeds.csv"
_lb30 = pd.DataFrame()
if _lb30_path.exists():
    try:
        _lb30 = pd.read_csv(_lb30_path)
    except Exception as exc:  # noqa: BLE001
        st.error(str(exc))

if not _lb30.empty:
    st.header("30-seed summary (demo scenario)")

    # Two KPI cards read directly from the 30-seed file
    _k1, _k2 = st.columns(2)
    try:
        _min_burn_val = float(_lb30["burned_cells_mean"].min())
        _best_burn = _lb30[
            (_lb30["burned_cells_mean"] - _min_burn_val).abs() < 1e-9
        ]["strategy"].astype(str).tolist()
        _burn_names = " and ".join(_best_burn)
        _k1.metric(
            "Lowest mean burned cells (30 seeds)",
            f"{_min_burn_val:,.1f} cells",
            delta=_burn_names,
            delta_color="off",
        )
    except Exception:  # noqa: BLE001
        _k1.metric("Lowest mean burned cells (30 seeds)", "n/a")

    try:
        _min_nc_val = float(_lb30["share_not_contained"].min())
        _best_nc = _lb30[
            (_lb30["share_not_contained"] - _min_nc_val).abs() < 1e-9
        ]["strategy"].astype(str).tolist()
        _nc_names = " and ".join(_best_nc)
        _k2.metric(
            "Lowest not-contained share (30 seeds)",
            f"{_min_nc_val * 100.0:.1f}%",
            delta=_nc_names,
            delta_color="off",
        )
    except Exception:  # noqa: BLE001
        _k2.metric("Lowest not-contained share (30 seeds)", "n/a")

    _cols30 = [
        c for c in ("strategy", "n_seeds", "burned_cells_mean", "burned_cells_std", "share_not_contained")
        if c in _lb30.columns
    ]
    _t30 = _lb30[_cols30].copy()
    if "n_seeds" in _t30.columns:
        _t30["n_seeds"] = pd.to_numeric(_t30["n_seeds"], errors="coerce").astype("Int64")
    for _c in ("burned_cells_mean", "burned_cells_std"):
        if _c in _t30.columns:
            _t30[_c] = pd.to_numeric(_t30[_c], errors="coerce").map(
                lambda v: f"{v:,.1f}" if pd.notna(v) else "n/a"
            )
    if "share_not_contained" in _t30.columns:
        _t30["share_not_contained"] = (
            pd.to_numeric(_t30["share_not_contained"], errors="coerce") * 100.0
        ).map(lambda v: f"{v:.1f}%" if pd.notna(v) else "n/a")
    _t30 = _t30.rename(columns={
        "strategy": "Strategy",
        "n_seeds": "Seeds",
        "burned_cells_mean": "Mean burned cells",
        "burned_cells_std": "Std dev (cells)",
        "share_not_contained": "Not contained share",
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

    st.caption(
        "Not contained = fire still burning at hour 24. This measures when the fire ends, "
        "not how well it was fought: a strategy that slows the fire can show up as "
        "'not contained' more often."
    )

# --------------------------------------------------------------------------
# 2. 5-seed sample details
# --------------------------------------------------------------------------
st.divider()
st.header(f"{len(seeds)}-seed sample details")

_caption = player.seed_spread_caption(str(ROOT))
if _caption:
    st.caption(_caption)

for _note in player.identical_strategy_notes(str(ROOT), seeds):
    st.info(_note)

# Side-by-side bar charts: Burned cells & Distance (km)
_c_burn, _c_dist = st.columns(2)
_lb_plot = lb.copy()
if "distance_mean" in _lb_plot.columns:
    _lb_plot["distance_km_mean"] = pd.to_numeric(_lb_plot["distance_mean"], errors="coerce") / 1000.0
if "distance_std" in _lb_plot.columns:
    _lb_plot["distance_km_std"] = pd.to_numeric(_lb_plot["distance_std"], errors="coerce") / 1000.0

with _c_burn:
    st.subheader("Burned cells")
    fig_burn = go.Figure()
    for _, row in _lb_plot.iterrows():
        strategy = str(row["strategy"])
        mean = float(row["burned_cells_mean"])
        std = float(row["burned_cells_std"]) if "burned_cells_std" in row and pd.notna(row["burned_cells_std"]) else 0.0
        fig_burn.add_trace(go.Bar(
            x=[strategy],
            y=[mean],
            error_y=dict(type="data", array=[std], visible=True, color=theme.TEXT),
            marker_color=theme.strategy_color(strategy),
            name=strategy,
        ))
    theme.style_plotly(fig_burn, height=320, margin=dict(l=52, r=16, t=20, b=36))
    fig_burn.update_layout(showlegend=False, yaxis_title="Cells")
    st.plotly_chart(fig_burn, use_container_width=True)

with _c_dist:
    st.subheader("Distance travelled (km)")
    fig_dist = go.Figure()
    for _, row in _lb_plot.iterrows():
        strategy = str(row["strategy"])
        mean = float(row["distance_km_mean"]) if "distance_km_mean" in row and pd.notna(row["distance_km_mean"]) else 0.0
        std = float(row["distance_km_std"]) if "distance_km_std" in row and pd.notna(row["distance_km_std"]) else 0.0
        fig_dist.add_trace(go.Bar(
            x=[strategy],
            y=[mean],
            error_y=dict(type="data", array=[std], visible=True, color=theme.TEXT),
            marker_color=theme.strategy_color(strategy),
            name=strategy,
        ))
    theme.style_plotly(fig_dist, height=320, margin=dict(l=52, r=16, t=20, b=36))
    fig_dist.update_layout(showlegend=False, yaxis_title="Distance (km)")
    st.plotly_chart(fig_dist, use_container_width=True)

# Burned area over time: matching strategy colours, clear mean lines, ultra-faint bands
st.subheader("Burned area over time")
fig_time = go.Figure()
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
        col_hex = theme.strategy_color(strategy)
        fig_time.add_trace(go.Scatter(
            x=steps, y=mean + std, mode="lines", line=dict(width=0),
            showlegend=False, hoverinfo="skip",
        ))
        fig_time.add_trace(go.Scatter(
            x=steps, y=np.maximum(mean - std, 0.0), mode="lines", line=dict(width=0),
            fill="tonexty", fillcolor=_hex_to_rgba(col_hex, 0.07),
            showlegend=False, hoverinfo="skip",
        ))
        fig_time.add_trace(go.Scatter(
            x=steps, y=mean, mode="lines", name=strategy,
            line=dict(color=col_hex, width=2.8),
        ))
    except Exception:
        pass

theme.style_plotly(fig_time, height=380, margin=dict(l=54, r=18, t=20, b=46))
fig_time.update_layout(
    xaxis_title="Step (10 min per step)",
    yaxis_title="Burned cells",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
)
st.plotly_chart(fig_time, use_container_width=True)

# Ranked table (5-seed sample) with readable column names and km distance
st.subheader(f"Ranked table ({len(seeds)}-seed sample)")
ever_ignited = player.ever_ignited_by_strategy(str(ROOT), seeds)
ranked = lb.drop(
    columns=[c for c in ("containment_step_mean", "containment_step_std") if c in lb.columns]
).copy()
ranked["ever_ignited"] = ranked["strategy"].map(lambda s: ever_ignited.get(str(s)))
if "distance_mean" in ranked.columns:
    ranked["distance_km_mean"] = (pd.to_numeric(ranked["distance_mean"], errors="coerce") / 1000.0).round(2)
if "distance_std" in ranked.columns:
    ranked["distance_km_std"] = (pd.to_numeric(ranked["distance_std"], errors="coerce") / 1000.0).round(2)
ranked = ranked.drop(columns=[c for c in ("distance_mean", "distance_std") if c in ranked.columns])
for _col in ("burned_cells_mean", "burned_cells_std", "ever_ignited"):
    if _col in ranked.columns:
        ranked[_col] = pd.to_numeric(ranked[_col], errors="coerce").round(1)
if "units_used_mean" in ranked.columns:
    ranked["units_used_mean"] = pd.to_numeric(ranked["units_used_mean"], errors="coerce").round(1)
if "units_used_std" in ranked.columns:
    ranked["units_used_std"] = pd.to_numeric(ranked["units_used_std"], errors="coerce").round(1)
if "n_seeds" in ranked.columns:
    ranked["n_seeds"] = pd.to_numeric(ranked["n_seeds"], errors="coerce").astype("Int64")

_col_rename = {
    "strategy": "Strategy",
    "n_seeds": "Seeds",
    "burned_cells_mean": "Mean burned cells",
    "burned_cells_std": "Std dev (cells)",
    "ever_ignited": "Ever ignited (cells)",
    "distance_km_mean": "Distance mean (km)",
    "distance_km_std": "Distance std (km)",
    "units_used_mean": "Units used mean",
    "units_used_std": "Units used std",
    "share_not_contained": "Not contained share",
}
_ordered = [c for c in _col_rename if c in ranked.columns] + [c for c in ranked.columns if c not in _col_rename]
ranked = ranked[_ordered].rename(columns=_col_rename)
st.dataframe(ranked, use_container_width=True, hide_index=True)

# Containment breakdown (5-seed sample; no duplicate explanation)
st.subheader(f"Containment ({len(seeds)}-seed sample)")
containment = player.containment_by_strategy(str(ROOT), seeds)
_cont_rows = []
for _strategy in player.STRATEGIES:
    _c = containment.get(_strategy)
    if not _c or not _c["seeds"]:
        _cont_rows.append({
            "Strategy": _strategy,
            "Contained / seeds": "-",
            "Containment rate": "-",
            "Mean containment step": "-",
            "Not contained": "-",
        })
        continue
    _rate = f"{_c['rate'] * 100:.0f}%" if _c["rate"] is not None else "-"
    _mean = f"{_c['mean_contained_step']:.1f}" if _c["mean_contained_step"] is not None else "none"
    _cont_rows.append({
        "Strategy": _strategy,
        "Contained / seeds": f"{_c['contained']}/{_c['seeds']}",
        "Containment rate": _rate,
        "Mean containment step": _mean,
        "Not contained": int(_c["not_contained"]),
    })
st.dataframe(pd.DataFrame(_cont_rows), use_container_width=True, hide_index=True)
if _lb30.empty:
    st.caption(
        "Not contained = fire still burning at hour 24. This measures when the fire ends, "
        "not how well it was fought: a strategy that slows the fire can show up as "
        "'not contained' more often."
    )
