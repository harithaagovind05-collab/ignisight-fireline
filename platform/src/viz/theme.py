"""Offline dark charcoal + fire-orange visual theme for Ignisight.

Zero external fonts, remote images, or network calls.
"""
from __future__ import annotations

import streamlit as st

APP_NAME = "Ignisight"
APP_TAGLINE = "See the fire. Predict the spread. Hold the line."

BG = "#0F1115"
CARD_BG = "#181C23"
SURFACE_ALT = "#202630"
BORDER = "#2B3240"
ACCENT = "#F97316"
ACCENT_SOFT = "#FB923C"
ACCENT_DIM = "rgba(249, 115, 22, 0.14)"
TEXT = "#F8FAFC"
MUTED = "#CBD5E1"
GRID_LINE = "#2A313E"

STRATEGY_COLORS: dict[str, str] = {
    "none": "#94A3B8",
    "nearest": "#38BDF8",
    "risk": "#FBBF24",
    "risk_firebreak": "#F97316",
}


def strategy_color(name: str) -> str:
    return STRATEGY_COLORS.get(str(name), ACCENT)


_CSS = f"""
<style>
  /* System font stack only — 100% offline */
  html, body, [class*="css"] {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  }}

  /* Tighten page width padding for crisp projector presentation */
  .block-container {{
    padding-top: 1.6rem;
    padding-bottom: 2.5rem;
  }}

  /* Sidebar brand block */
  .ign-brand {{
    padding: 0.7rem 0.8rem 0.65rem 0.8rem;
    margin-bottom: 0.6rem;
    border-radius: 10px;
    background: linear-gradient(135deg, {CARD_BG} 0%, #241711 100%);
    border: 1px solid {BORDER};
    border-left: 4px solid {ACCENT};
  }}
  .ign-brand-name {{
    font-size: 1.25rem;
    font-weight: 800;
    color: {TEXT};
    letter-spacing: 0.02em;
    line-height: 1.2;
  }}
  .ign-brand-tag {{
    font-size: 0.76rem;
    color: {ACCENT_SOFT};
    margin-top: 0.22rem;
    line-height: 1.3;
  }}

  /* Home hero banner */
  .ign-hero {{
    padding: 1.65rem 1.85rem;
    margin-bottom: 1.15rem;
    border-radius: 14px;
    background: linear-gradient(125deg, #161A22 0%, #1C1714 55%, #2B180E 100%);
    border: 1px solid {BORDER};
    border-left: 5px solid {ACCENT};
  }}
  .ign-kicker {{
    font-size: 0.78rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.14em;
    color: {ACCENT_SOFT};
    margin-bottom: 0.35rem;
  }}
  .ign-hero-title {{
    font-size: 2.45rem;
    font-weight: 800;
    color: {TEXT};
    line-height: 1.1;
    margin: 0;
  }}
  .ign-hero-tagline {{
    font-size: 1.22rem;
    font-weight: 600;
    color: {ACCENT_SOFT};
    margin-top: 0.4rem;
  }}
  .ign-hero-pitch {{
    font-size: 1.0rem;
    color: {MUTED};
    margin-top: 0.55rem;
    max-width: 68ch;
  }}

  /* Standard page header bar */
  .ign-header {{
    padding: 0.95rem 1.25rem;
    margin-bottom: 0.9rem;
    border-radius: 12px;
    background: linear-gradient(120deg, {CARD_BG} 0%, #231812 100%);
    border: 1px solid {BORDER};
    border-left: 4px solid {ACCENT};
  }}
  .ign-header-kicker {{
    font-size: 0.7rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.13em;
    color: {ACCENT_SOFT};
  }}
  .ign-header-title {{
    font-size: 1.75rem;
    font-weight: 800;
    color: {TEXT};
    margin: 0.12rem 0 0 0;
    line-height: 1.18;
  }}
  .ign-header-sub {{
    font-size: 0.95rem;
    color: {MUTED};
    margin-top: 0.28rem;
  }}

  /* KPI metric cards */
  div[data-testid="stMetric"] {{
    background: {CARD_BG};
    border: 1px solid {BORDER};
    border-top: 3px solid {ACCENT};
    border-radius: 12px;
    padding: 0.85rem 1rem;
  }}
  div[data-testid="stMetric"] label {{
    color: {MUTED} !important;
    font-size: 0.88rem !important;
    font-weight: 600 !important;
  }}
  div[data-testid="stMetricValue"] {{
    color: {TEXT} !important;
    font-size: 1.48rem !important;
    font-weight: 800 !important;
  }}

  /* 4-step mission flow strip on Home */
  .ign-flow {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 0.75rem;
    margin: 0.5rem 0 1.1rem 0;
  }}
  .ign-flow-card {{
    background: {CARD_BG};
    border: 1px solid {BORDER};
    border-radius: 10px;
    padding: 0.8rem 0.95rem;
  }}
  .ign-flow-step {{
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: {ACCENT_SOFT};
  }}
  .ign-flow-title {{
    font-size: 1.08rem;
    font-weight: 700;
    color: {TEXT};
    margin-top: 0.18rem;
  }}
  .ign-flow-desc {{
    font-size: 0.84rem;
    color: {MUTED};
    margin-top: 0.2rem;
    line-height: 1.3;
  }}

  /* High-contrast projector-friendly buttons */
  div.stButton > button {{
    font-weight: 700;
    border-radius: 10px;
    border: 1px solid {ACCENT};
    padding: 0.55rem 1rem;
  }}
  div.stButton > button[kind="primary"] {{
    background: {ACCENT};
    color: #0F1115;
  }}

  /* Emphasise Simulation clock / slider bar */
  .ign-sim-bar {{
    background: {CARD_BG};
    border: 1px solid {BORDER};
    border-radius: 12px;
    padding: 0.65rem 1rem;
    margin-bottom: 0.55rem;
  }}
  .ign-clock {{
    font-size: 1.9rem;
    font-weight: 800;
    color: {TEXT};
    line-height: 1.1;
  }}
  .ign-clock-sub {{
    font-size: 0.88rem;
    color: {ACCENT_SOFT};
    font-weight: 600;
  }}

  /* Clean sidebar page links */
  section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"] {{
    border-radius: 8px;
    margin-bottom: 0.12rem;
    color: {TEXT};
  }}
  section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"]:hover {{
    background: {ACCENT_DIM};
  }}

  /* Readable captions on dark charcoal */
  div[data-testid="stCaptionContainer"] p {{
    color: {MUTED} !important;
  }}

  @media (max-width: 900px) {{
    .ign-flow {{
      grid-template-columns: repeat(2, 1fr);
    }}
  }}
</style>
"""


def inject_css() -> None:
    """Inject offline Ignisight CSS once per page render."""
    st.markdown(_CSS, unsafe_allow_html=True)


def render_brand_sidebar() -> None:
    """Render the Ignisight name and tagline at the top of the sidebar."""
    with st.sidebar:
        st.markdown(
            f'<div class="ign-brand">'
            f'<div class="ign-brand-name">🔥 {APP_NAME}</div>'
            f'<div class="ign-brand-tag">{APP_TAGLINE}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )


def render_page_header(title: str, subtitle: str = "") -> None:
    """Render the consistent Ignisight page header banner."""
    inject_css()
    sub_html = f'<div class="ign-header-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f'<div class="ign-header">'
        f'<div class="ign-header-kicker">{APP_NAME} · Mission 01: The Fireline</div>'
        f'<div class="ign-header-title">{title}</div>'
        f'{sub_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def style_plotly(fig, height: int | None = None, margin: dict | None = None):
    """Apply consistent projector-legible dark styling to a Plotly figure."""
    layout_kwargs: dict = dict(
        paper_bgcolor=CARD_BG,
        plot_bgcolor=CARD_BG,
        font=dict(color=TEXT, size=13),
        xaxis=dict(gridcolor=GRID_LINE, zerolinecolor=BORDER, color=MUTED),
        yaxis=dict(gridcolor=GRID_LINE, zerolinecolor=BORDER, color=MUTED),
        legend=dict(font=dict(color=TEXT), bgcolor="rgba(0,0,0,0)"),
    )
    if height is not None:
        layout_kwargs["height"] = int(height)
    if margin is not None:
        layout_kwargs["margin"] = margin
    fig.update_layout(**layout_kwargs)
    return fig
