"""Methods page (Phase 4).

Offline summary of pipeline, data cleaning, model validation, simulation
assumptions, unit model, limitations, datasets and data sources/licences.
Missing docs show their path and owner role instead of a blank section.
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.viz import player, player_chart, player_data, theme  # noqa: E402

ROOT = player.project_root()

PIPELINE_TEXT = """Raw data (core + supplementary)
        |
        v
Cleaning and layers  ->  data/processed/*.npy, model_metrics.json
        |
        v
Risk model  ->  risk_map.npy, feature importance
        |
        v
Simulation engine  ->  wind_schedule.npy, results/{strategy}_{seed}.npz
        |
        v
Agents and strategies  ->  results/leaderboard.csv, results/sensitivity.csv
        |
        v
Dashboard  ->  pages 1-9 (offline Streamlit)
"""


def _owner_message(rel: str) -> None:
    cfg = player_data.load_config(str(ROOT))
    owner = player.owner_for(cfg, rel)
    st.error(f"file missing: {rel} (owner: {owner})")


def _render_doc(rel: str) -> None:
    try:
        text = player_data.load_text(str(ROOT), rel)
    except player.InvalidFileError as exc:
        st.error(str(exc))
        return
    if not text or not text.strip():
        _owner_message(rel)
    else:
        st.markdown(text)


st.set_page_config(page_title="Ignisight — Methods", page_icon=":material/menu_book:", layout="wide")
player.render_sidebar_nav()
theme.render_page_header(
    "Methods",
    "Offline pipeline, cleaning summary, model checks, assumptions, and audit logs.",
)

notice = player.data_source_notice(ROOT)
if notice:
    st.warning(notice)
_layer_notice = player.layer_source_notice(ROOT)
if _layer_notice:
    st.warning(_layer_notice)

try:
    cfg = player_data.load_config(str(ROOT))
except player.MissingFileError as exc:
    st.error(str(exc))
    st.stop()

# 1. Pipeline diagram (text, offline)
st.header("Pipeline")
st.code(PIPELINE_TEXT, language=None)

# 2. Data and cleaning summary
st.header("Data and cleaning summary")
st.subheader("Core data cleaning")
try:
    _core_txt = player_data.load_text(str(ROOT), "docs/cleaning_log_core.md")
except player.InvalidFileError as exc:
    st.error(str(exc))
    _core_txt = None
if not _core_txt or not _core_txt.strip():
    _owner_message("docs/cleaning_log_core.md")
else:
    # Drop duplicate leading H1 if present and keep a compact label.
    _clines = _core_txt.splitlines()
    if _clines and _clines[0].strip().lower() == "# core data cleaning":
        _core_txt = "\n".join(_clines[1:]).lstrip()
    st.markdown("**Core data cleaning summary:**\n\n" + _core_txt)
with st.expander("Audit logs (raw logs & legacy synthetic demo notes)", expanded=False):
    st.subheader("Earlier synthetic demo (not used for the dashboard results)")
    _render_doc("docs/cleaning_log.md")

# 3. Model and validation (numbers from model_metrics.json)
st.header("Model and validation")
metrics_rel = player.processed_rel(cfg, "model_metrics.json")
metrics_invalid = False
try:
    metrics = player_data.load_json(str(ROOT), metrics_rel)
except player.InvalidFileError as exc:
    st.error(str(exc))
    metrics = None
    metrics_invalid = True
if metrics_invalid:
    pass
elif not isinstance(metrics, dict):
    _owner_message(metrics_rel)
else:
    c1, c2, c3 = st.columns(3)
    for col, label, key in (
        (c1, "ROC-AUC", "roc_auc"),
        (c2, "Precision", "precision"),
        (c3, "Recall", "recall"),
    ):
        value = metrics.get(key)
        try:
            shown = f"{float(value):.3f}"
        except (TypeError, ValueError):
            shown = "n/a"
        col.metric(label, shown)
    if metrics.get("pr_auc") is not None or metrics.get("brier") is not None:
        c4, c5, _c6 = st.columns(3)
        if metrics.get("pr_auc") is not None:
            c4.metric("PR-AUC", f"{float(metrics['pr_auc']):.3f}")
        if metrics.get("brier") is not None:
            c5.metric("Brier", f"{float(metrics['brier']):.3f}")
    st.caption(player.MODEL_METRICS_SOURCE_SENTENCE)
    st.caption("See Data and Risk for the confusion matrix and feature importance chart.")

# 4. Simulation rules and assumptions
st.header("Simulation rules and assumptions")
with st.expander("Show simulation rules and assumptions", expanded=False):
    _render_doc("docs/assumptions.md")

# 5. Unit model and strategies
st.header("Unit model and strategies")
ucfg = cfg.get("units", {})
st.markdown(f"- Units: **{ucfg.get('n_units')}** (source: `{ucfg.get('source', 'config')}`)")
st.markdown(f"- Speed: **{ucfg.get('speed_cells_per_step')}** cells per step (Chebyshev distance)")
st.markdown(f"- Capacity: **{ucfg.get('capacity_cells_per_step')}** burning cells per suppress action")
st.markdown(f"- Cooldown: **{ucfg.get('cooldown_steps')}** steps between suppress and firebreak actions")
st.markdown(f"- Start position (row, col): **{ucfg.get('start_position')}**")
st.markdown("- Strategies: " + ", ".join(f"`{strategy}`" for strategy in player.STRATEGIES))
st.markdown(
    "`none` takes no action. `nearest` moves to the nearest burning cell. "
    "`risk` targets high-risk burning cells. `risk_firebreak` suppresses nearby "
    "fire or builds a firebreak ahead of the fire."
)

# 6. Limitations
st.header("Limitations")
with st.expander("Show limitations", expanded=False):
    _render_doc("docs/limitations.md")

# 7. Datasets used (core vs supplementary)
st.header("Datasets used")
with st.expander("Show datasets used", expanded=False):
    _render_doc("docs/datasets.md")

# 8. Data sources and licences (collapsed in Audit logs)
st.header("Data sources and licences")
with st.expander("Audit logs (practice data sources & licences)", expanded=False):
    _render_doc("docs/data_sources.md")

# 9. Core vs supplementary data & Known issues (collapsed in Audit logs)
st.header("Core vs supplementary data")
with st.expander("Audit logs (data source table)", expanded=False):
    table_rows = player.core_vs_supplementary_rows(ROOT)
    if not table_rows:
        st.caption("data_source.json missing or unreadable: run `python run_all.py --real` to write it.")
    else:
        lines = ["| Item | Source | Detail |", "|---|---|---|"]
        lines += [f"| {item} | {source} | {detail} |" for item, source, detail in table_rows]
        st.markdown("\n".join(lines))

st.header("Known issues")
with st.expander("Audit logs (checker findings & manual notes)", expanded=False):
    st.subheader("Manual notes")
    _render_doc("docs/known_issues_manual.md")
    st.subheader("Current checker findings")
    _generated_rel = "results_generated/known_issues_generated.md"
    try:
        _generated_text = player_data.load_text(str(ROOT), _generated_rel)
    except player.InvalidFileError as exc:
        st.error(str(exc))
        _generated_text = None
    if not _generated_text or not _generated_text.strip():
        st.caption("Missing generated file. run python run_all.py --real")
    else:
        st.markdown(_generated_text)
