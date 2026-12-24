"""Ignisight — Mission 01: The Fireline & The Blackout dashboard home page."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.viz import player, player_data, theme  # noqa: E402

st.set_page_config(page_title="Ignisight", page_icon=":material/local_fire_department:", layout="wide")
player.render_sidebar_nav()

st.markdown(
    f'<div class="ign-hero">'
    f'<div class="ign-hero-left">'
    f'<div class="ign-hero-brand">{theme.LOGO_MARK_SVG}<span>Mission 01 — The Fireline and The Blackout</span></div>'
    f'<h1 class="ign-hero-title">{theme.APP_NAME}</h1>'
    f'<div class="ign-hero-tagline">{theme.APP_TAGLINE}</div>'
    f'<div class="ign-hero-pitch">'
    f'Offline wildfire risk mapping, calibrated spread simulation, partial-observability forecasting, '
    f'and firefighting dispatch on the 64×64 Nilgiris CORE grid'
    f'</div>'
    f'</div>'
    f'<div class="ign-hero-visual">{theme.terrain_contour_svg()}</div>'
    f'</div>',
    unsafe_allow_html=True,
)

root = player.project_root()
_notice = player.data_source_notice(root)
if _notice:
    st.warning(_notice)

try:
    cfg = player_data.load_config(str(root))
except player.MissingFileError:
    cfg = None

if cfg is not None:
    st.caption(player.scenario_caption(cfg, player.profile_scenario_id(root, cfg)))

# Read all summary numbers dynamically from exported files (never hard-coded).
metrics = None
lb30 = None
sens = None
cal01 = None

if cfg is not None:
    try:
        metrics = player_data.load_json(str(root), player.processed_rel(cfg, "model_metrics.json"))
    except Exception:
        metrics = None
    try:
        lb30_path = root.parent / "fireline" / "outputs" / "leaderboard_30seeds.csv"
        if lb30_path.exists():
            lb30 = pd.read_csv(lb30_path)
    except Exception:
        lb30 = None
    try:
        sens_runs_rel = player.results_rel(cfg, "sensitivity_runs.csv")
        if (root / sens_runs_rel).exists():
            sens = player_data.load_csv(str(root), sens_runs_rel)
    except Exception:
        sens = None
    try:
        cal01 = player_data.load_json(str(root), player.processed_rel(cfg, "validation_cal01.json"))
    except Exception:
        cal01 = None


def _burned_mean(df: pd.DataFrame, strategy: str) -> float | None:
    try:
        sub = df[df["strategy"] == strategy]["burned_cells_mean"]
        if sub.empty:
            return None
        return float(sub.iloc[0])
    except Exception:
        return None


def _compare_text(rf: float, base: float, name: str) -> tuple[str, str]:
    diff = rf - base
    pct = (diff / base) * 100.0 if base != 0 else 0.0
    if diff > 0:
        return (f"+{pct:.1f}% vs {name} (worse)", f"{abs(diff):.1f} more burned cells than {name}")
    if diff < 0:
        return (f"{pct:.1f}% vs {name} (better)", f"{abs(diff):.1f} fewer burned cells than {name}")
    return (f"0.0% vs {name} (tied)", f"same burned cells as {name}")


k1, k2, k3, k4 = st.columns(4)
if isinstance(metrics, dict) and metrics.get("roc_auc") is not None:
    k1.metric("CORE spread ROC-AUC", f"{float(metrics['roc_auc']):.3f}")
else:
    k1.metric("CORE spread ROC-AUC", "n/a")

rf_mean = _burned_mean(lb30, "risk_firebreak") if lb30 is not None else None
none_mean = _burned_mean(lb30, "none") if lb30 is not None else None
near_mean = _burned_mean(lb30, "nearest") if lb30 is not None else None

if rf_mean is not None and none_mean is not None and near_mean is not None:
    _, vs_none_desc = _compare_text(rf_mean, none_mean, "none")
    vs_near_val, vs_near_desc = _compare_text(rf_mean, near_mean, "nearest")
    k2.metric(
        "risk_firebreak (30 seeds, demo)",
        f"{((rf_mean - none_mean) / none_mean) * 100.0:+.1f}% vs none",
        delta=vs_near_val,
        delta_color="inverse" if rf_mean > near_mean else "normal",
    )
else:
    vs_none_desc = None
    vs_near_desc = None
    k2.metric("risk_firebreak vs none / nearest (30 seeds, demo scenario)", "n/a")

if sens is not None and not sens.empty and {"strategy", "n_units", "seed"}.issubset(sens.columns):
    _counts = sens.groupby(["strategy", "n_units"])["seed"].nunique()
    k3.metric("Sensitivity sweep", f"{int(_counts.min())} seeds/cell")
else:
    k3.metric("Sensitivity sweep", "n/a")

if isinstance(cal01, dict):
    leak = (cal01.get("blackout_leakage_tests") or {}).get("blind_future_packet_check") or {}
    if "pass" in leak:
        k4.metric(
            "Blackout leakage check",
            "Pass" if leak["pass"] else "Fail",
            delta=f"max_diff {float(leak.get('max_diff', 0.0)):.1e}",
            delta_color="off",
        )
    else:
        k4.metric("Blackout leakage check", "n/a")
else:
    k4.metric("Blackout leakage check", "n/a")

st.markdown(
    '<div class="ign-flow">'
    '<div class="ign-flow-card">'
    '<div class="ign-flow-step">01 Data</div>'
    '<div class="ign-flow-title">Terrain and weather</div>'
    '<div class="ign-flow-desc">Cleaned CORE terrain, fuel, moisture, and hourly wind on a 64×64 grid</div>'
    '</div>'
    '<div class="ign-flow-card">'
    '<div class="ign-flow-step">02 Predict</div>'
    '<div class="ign-flow-title">Spread and risk</div>'
    '<div class="ign-flow-desc">Logistic spread model and 6-hour Monte Carlo burn probability map</div>'
    '</div>'
    '<div class="ign-flow-card">'
    '<div class="ign-flow-step">03 Simulate</div>'
    '<div class="ign-flow-title">Strategy runs</div>'
    '<div class="ign-flow-desc">Step-by-step replay comparing none, nearest, risk, and risk_firebreak</div>'
    '</div>'
    '<div class="ign-flow-card">'
    '<div class="ign-flow-step">04 Respond</div>'
    '<div class="ign-flow-title">Blackout dispatch</div>'
    '<div class="ign-flow-desc">Offline partial-observability forecasts and 6-unit containment plan</div>'
    '</div>'
    '</div>',
    unsafe_allow_html=True,
)

# Quick-jump buttons to the main pages (quiet hairline style, monochrome bundled icons).
st.subheader("Open a view")
bcols = st.columns(5)
_quick_links = [
    ("pages/1_Data_and_Risk.py", "Data and Risk", ":material/map:"),
    ("pages/2_Simulation.py", "Simulation", ":material/local_fire_department:"),
    ("pages/4_Leaderboard.py", "Leaderboard", ":material/leaderboard:"),
    ("pages/6_Sensitivity.py", "Sensitivity", ":material/trending_up:"),
    ("pages/9_Blackout.py", "Blackout", ":material/radar:"),
]
for col, (rel_page, label, icon) in zip(bcols, _quick_links):
    with col:
        if st.button(label, icon=icon, key=f"home_go_{label}", use_container_width=True):
            try:
                st.switch_page(rel_page)
            except Exception:
                pass

if lb30 is not None and not lb30.empty:
    st.subheader("30 seeds, demo scenario — strategy summary")
    cols = [
        c for c in ("strategy", "n_seeds", "burned_cells_mean", "burned_cells_std", "share_not_contained")
        if c in lb30.columns
    ]
    summary = lb30[cols].copy()
    if "n_seeds" in summary.columns:
        summary["n_seeds"] = pd.to_numeric(summary["n_seeds"], errors="coerce").astype("Int64")
    for c in ("burned_cells_mean", "burned_cells_std"):
        if c in summary.columns:
            summary[c] = pd.to_numeric(summary[c], errors="coerce").map(
                lambda v: f"{v:,.1f}" if pd.notna(v) else "n/a"
            )
    if "share_not_contained" in summary.columns:
        summary["share_not_contained"] = (
            pd.to_numeric(summary["share_not_contained"], errors="coerce") * 100.0
        ).map(lambda v: f"{v:.1f}%" if pd.notna(v) else "n/a")
    summary = summary.rename(
        columns={
            "strategy": "Strategy",
            "n_seeds": "Seeds",
            "burned_cells_mean": "Mean burned cells",
            "burned_cells_std": "Std dev (cells)",
            "share_not_contained": "Not contained",
        }
    )
    st.dataframe(summary, use_container_width=True, hide_index=True)
    if vs_none_desc and vs_near_desc:
        st.caption(
            f"Plain comparison (30 seeds, demo scenario, from `fireline/outputs/leaderboard_30seeds.csv`): "
            f"`risk_firebreak` has **{vs_none_desc}**, and **{vs_near_desc}**."
        )
        if rf_mean is not None and near_mean is not None and rf_mean > near_mean:
            st.caption("On mean burned cells over 30 seeds, `risk_firebreak` is worse than `nearest`.")
