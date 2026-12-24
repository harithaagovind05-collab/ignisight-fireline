"""Offline graphite + ember-orange design system for Ignisight.

Visual rules informed by unslop, hallmark (tokens, focus states, sentence-case
labels, no tracked-caps eyebrows or middle-dot strings), and hairline
(single-stroke isometric contour figure, pure inline SVG). Zero external fonts,
remote images, or network calls.
"""
from __future__ import annotations

import streamlit as st

APP_NAME = "Ignisight"
APP_TAGLINE = "See the fire. Predict the spread. Hold the line"

# Graphite neutral ramp + single ember-orange signal
SIDEBAR_BG = "#0D0E11"
BG = "#111317"
CARD_BG = "#17191E"
SURFACE_ALT = "#20242C"
BORDER = "rgba(237, 237, 237, 0.08)"
BORDER_STRONG = "rgba(237, 237, 237, 0.14)"
ACCENT = "#F97316"
ACCENT_SOFT = "#FB923C"
ACCENT_DIM = "rgba(249, 115, 22, 0.12)"
TEXT = "#F8FAFC"
TEXT_SECONDARY = "#E2E8F0"
MUTED = "#CBD5E1"
GRID_LINE = "#252932"

STRATEGY_COLORS: dict[str, str] = {
    "none": "#8E929B",
    "nearest": "#38BDF8",
    "risk": "#FBBF24",
    "risk_firebreak": "#F97316",
}


def strategy_color(name: str) -> str:
    return STRATEGY_COLORS.get(str(name), ACCENT)


# Minimal geometric flame mark (pure inline SVG, no xmlns/URL for offline check)
LOGO_MARK_SVG = (
    '<svg class="ign-logo-mark" width="22" height="22" viewBox="0 0 24 24" '
    'fill="none" stroke="currentColor" stroke-width="1.75" '
    'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M12 3c1.5 3.2 4.8 5.2 4.8 9.2a4.8 4.8 0 0 1-9.6 0c0-1.9.9-3.6 2-4.8 '
    '.2 1.4 1.1 2.2 2 2.2-.2-2.4.2-4.6.8-6.6z"/>'
    '<path d="M12 18a2.2 2.2 0 0 0 2.2-2.2c0-1.2-.9-2-2.2-3.4-1.3 1.4-2.2 2.2-2.2 3.4'
    'A2.2 2.2 0 0 0 12 18z"/>'
    '</svg>'
)


def terrain_contour_svg() -> str:
    """Hairline-inspired isometric 64x64 contour grid emblem (pure inline SVG)."""
    lines: list[str] = []
    # Isometric wireframe diamond representing the 64x64 Nilgiris grid (9x9 sparse lines)
    n = 8
    ox, oy = 180.0, 22.0
    dx, dy = 18.0, 9.2

    def _height(i: int, j: int) -> float:
        # Smooth ridge peaking near ignition cell zone (upper-center ridge)
        d1 = ((i - 3.2) ** 2 + (j - 4.4) ** 2) / 5.2
        d2 = ((i - 5.2) ** 2 + (j - 2.6) ** 2) / 8.5
        return 26.0 * (2.71828 ** (-d1)) + 11.0 * (2.71828 ** (-d2))

    def _pt(i: float, j: float, z: float = 0.0) -> tuple[float, float]:
        x = ox + (i - j) * dx
        y = oy + (i + j) * dy - z
        return round(x, 1), round(y, 1)

    # Constant-i polylines (subtle graphite hairlines)
    for i in range(n + 1):
        pts = [_pt(i, j * 0.5, _height(i, j * 0.5)) for j in range(n * 2 + 1)]
        d = " ".join(f"{'M' if k == 0 else 'L'}{x},{y}" for k, (x, y) in enumerate(pts))
        stroke = "rgba(237,237,237,0.22)" if i in (0, n) else "rgba(237,237,237,0.12)"
        lines.append(f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="1"/>')

    # Constant-j polylines
    for j in range(n + 1):
        pts = [_pt(i * 0.5, j, _height(i * 0.5, j)) for i in range(n * 2 + 1)]
        d = " ".join(f"{'M' if k == 0 else 'L'}{x},{y}" for k, (x, y) in enumerate(pts))
        stroke = "rgba(237,237,237,0.22)" if j in (0, n) else "rgba(237,237,237,0.12)"
        lines.append(f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="1"/>')

    # Base skirt frame so the tile sits with physical weight
    b_left = _pt(0, n, 0)
    b_front = _pt(n, n, 0)
    b_right = _pt(n, 0, 0)
    t_left = _pt(0, n, _height(0, n))
    t_front = _pt(n, n, _height(n, n))
    t_right = _pt(n, 0, _height(n, 0))
    lines.append(
        f'<path d="M{t_left[0]},{t_left[1]} L{b_left[0]},{b_left[1]+10} '
        f'L{b_front[0]},{b_front[1]+10} L{b_right[0]},{b_right[1]+10} '
        f'L{t_right[0]},{t_right[1]}" fill="none" stroke="rgba(237,237,237,0.18)" stroke-width="1"/>'
    )
    lines.append(
        f'<line x1="{t_front[0]}" y1="{t_front[1]}" x2="{b_front[0]}" y2="{b_front[1]+10}" '
        'stroke="rgba(237,237,237,0.18)" stroke-width="1"/>'
    )

    # Single ember-orange ignition peak ring + center pin (the one bright element)
    px, py = _pt(3.2, 4.4, _height(3.2, 4.4))
    ring1 = _pt(3.2, 4.4, _height(3.2, 4.4) - 5.5)
    lines.append(
        f'<ellipse cx="{px}" cy="{py + 1.5}" rx="20" ry="10" fill="none" '
        f'stroke="rgba(249,115,22,0.42)" stroke-width="1.2"/>'
    )
    lines.append(
        f'<ellipse cx="{px}" cy="{py}" rx="9.5" ry="4.8" fill="rgba(249,115,22,0.18)" '
        f'stroke="{ACCENT}" stroke-width="1.35"/>'
    )
    lines.append(f'<circle cx="{ring1[0]}" cy="{py}" r="2.6" fill="{ACCENT}"/>')

    body = "".join(lines)
    return (
        '<svg class="ign-terrain-svg" viewBox="0 0 360 198" '
        'role="img" aria-label="Isometric 64 by 64 terrain grid with ignition ridge">'
        f"{body}</svg>"
    )


_CSS = f"""
<style>
  :root {{
    --ign-sidebar: {SIDEBAR_BG};
    --ign-bg: {BG};
    --ign-card: {CARD_BG};
    --ign-raised: {SURFACE_ALT};
    --ign-border: {BORDER};
    --ign-border-strong: {BORDER_STRONG};
    --ign-accent: {ACCENT};
    --ign-accent-soft: {ACCENT_SOFT};
    --ign-accent-dim: {ACCENT_DIM};
    --ign-text: {TEXT};
    --ign-text-2: {TEXT_SECONDARY};
    --ign-muted: {MUTED};
    --ign-grid: {GRID_LINE};
    --ign-ease: cubic-bezier(0.22, 1, 0.36, 1);
  }}

  html, body {{
    overflow-x: clip;
  }}

  /* One unified offline system font stack — tuned for high-visibility readability */
  html, body, [class*="css"],
  h1, h2, h3, h4, p, li, label, button,
  div[data-testid="stMarkdownContainer"] p,
  div[data-testid="stMarkdownContainer"] li,
  div[data-testid="stMarkdownContainer"] table,
  div[data-testid="stCaptionContainer"] p,
  .ign-brand, .ign-hero, .ign-header, .ign-sim-bar {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    -webkit-font-smoothing: antialiased;
    -moz-osx-font-smoothing: grayscale;
  }}

  html, body, [class*="css"] {{
    font-size: 17px;
    color: var(--ign-text);
  }}

  div[data-testid="stMarkdownContainer"] p,
  div[data-testid="stMarkdownContainer"] li {{
    font-size: 17px;
    font-weight: 450;
    color: var(--ign-text);
    line-height: 1.55;
  }}

  /* Markdown tables: legible 14px, wrap long paths, scroll horizontally if narrow */
  div[data-testid="stMarkdownContainer"] table {{
    display: block;
    width: 100%;
    max-width: 100%;
    overflow-x: auto;
    border-collapse: collapse;
    font-size: 14px;
    font-weight: 450;
    line-height: 1.45;
    color: var(--ign-text);
  }}
  div[data-testid="stMarkdownContainer"] th,
  div[data-testid="stMarkdownContainer"] td {{
    padding: 8px 12px;
    vertical-align: top;
    overflow-wrap: anywhere;
    word-break: break-word;
    min-width: 140px;
  }}
  div[data-testid="stMarkdownContainer"] table code {{
    white-space: normal !important;
    overflow-wrap: anywhere !important;
    font-size: 0.92em !important;
  }}

  /* Code blocks (e.g. Methods pipeline diagram) legible, no striped line background */
  pre,
  div[data-testid="stCode"] pre,
  div[data-testid="stCode"] code {{
    font-size: 14.5px !important;
    line-height: 1.5 !important;
    color: var(--ign-text) !important;
  }}
  pre code,
  div[data-testid="stCode"] code {{
    background: transparent !important;
    padding: 0 !important;
  }}

  /* Inline code in text and tables uses normal text colour and legible size */
  code,
  div[data-testid="stMarkdownContainer"] code,
  div[data-testid="stMarkdownContainer"] table code {{
    color: var(--ign-text) !important;
    background: var(--ign-raised) !important;
    font-size: 0.96em !important;
    font-weight: 500 !important;
  }}

  .block-container {{
    padding-top: 24px;
    padding-bottom: 48px;
    max-width: 1480px;
  }}

  /* Quiet focus-visible ring across controls */
  button:focus-visible,
  a:focus-visible,
  input:focus-visible,
  select:focus-visible {{
    outline: 2px solid var(--ign-accent) !important;
    outline-offset: 2px !important;
  }}

  /* Sidebar surface and navigation spacing */
  section[data-testid="stSidebar"] {{
    background-color: var(--ign-sidebar);
    border-right: 1px solid var(--ign-border);
  }}
  section[data-testid="stSidebar"] .block-container {{
    padding-top: 16px;
    padding-left: 16px;
    padding-right: 16px;
  }}

  .ign-brand {{
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 8px 8px 14px 8px;
    margin-bottom: 8px;
    border-bottom: 1px solid var(--ign-border);
  }}
  .ign-brand-mark {{
    color: var(--ign-accent);
    display: flex;
    align-items: center;
    flex-shrink: 0;
  }}
  .ign-brand-name {{
    font-size: 17px;
    font-weight: 600;
    color: var(--ign-text);
    line-height: 1.2;
  }}
  .ign-brand-tag {{
    font-size: 13px;
    font-weight: 500;
    color: var(--ign-text-2);
    margin-top: 2px;
    line-height: 1.3;
  }}

  section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"] {{
    border-radius: 8px;
    min-height: 36px;
    padding: 6px 10px;
    margin-bottom: 2px;
    color: var(--ign-text-2);
    font-size: 15px;
    font-weight: 500;
    transition: background-color 140ms var(--ign-ease), color 140ms var(--ign-ease);
  }}
  section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"]:hover {{
    background: var(--ign-raised);
    color: var(--ign-text);
  }}
  section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"][aria-current="page"] {{
    background: var(--ign-raised);
    color: var(--ign-text);
    font-weight: 500;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.08);
  }}

  /* Home hero: asymmetric split — calm copy left, hairline terrain contour right */
  .ign-hero {{
    display: grid;
    grid-template-columns: minmax(0, 1.35fr) minmax(240px, 1fr);
    align-items: center;
    gap: 24px;
    padding: 28px 32px;
    margin-bottom: 20px;
    border-radius: 16px;
    background: var(--ign-card);
    border: 1px solid var(--ign-border);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.05);
  }}
  .ign-hero-left {{
    min-width: 0;
  }}
  .ign-hero-brand {{
    display: inline-flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 8px;
    color: var(--ign-accent);
    font-size: 14px;
    font-weight: 500;
  }}
  .ign-hero-title {{
    font-size: 40px;
    font-weight: 500;
    letter-spacing: -0.025em;
    color: var(--ign-text);
    line-height: 1.08;
    margin: 0;
    overflow-wrap: break-word;
  }}
  .ign-hero-tagline {{
    font-size: 18px;
    font-weight: 400;
    color: var(--ign-text);
    margin-top: 8px;
    line-height: 1.35;
  }}
  .ign-hero-pitch {{
    font-size: 16px;
    font-weight: 450;
    color: var(--ign-text-2);
    margin-top: 12px;
    max-width: 56ch;
    line-height: 1.5;
  }}
  .ign-hero-visual {{
    display: flex;
    justify-content: flex-end;
    align-items: center;
    min-width: 0;
  }}
  .ign-terrain-svg {{
    width: 100%;
    max-width: 360px;
    height: auto;
    display: block;
  }}

  /* Standard page header — quiet hairline chrome, no gradient wash */
  .ign-header {{
    padding: 4px 0 16px 0;
    margin-bottom: 16px;
    border-bottom: 1px solid var(--ign-border);
  }}
  .ign-header-meta {{
    font-size: 13px;
    font-weight: 500;
    color: var(--ign-muted);
    margin-bottom: 4px;
  }}
  .ign-header-title {{
    font-size: 32px;
    font-weight: 600;
    letter-spacing: -0.015em;
    color: var(--ign-text);
    margin: 0;
    line-height: 1.2;
  }}
  .ign-header-sub {{
    font-size: 16px;
    font-weight: 450;
    color: var(--ign-text-2);
    margin-top: 4px;
    line-height: 1.45;
  }}

  /* Section titles — explicit px scale so 17px body never inflates rem headings */
  h2,
  div[data-testid="stHeadingWithActionElements"] h2 {{
    font-size: 23px !important;
    font-weight: 600 !important;
    line-height: 1.25 !important;
    letter-spacing: -0.01em;
    color: var(--ign-text);
  }}
  h3,
  div[data-testid="stHeadingWithActionElements"] h3 {{
    font-size: 19px !important;
    font-weight: 600 !important;
    line-height: 1.3 !important;
    letter-spacing: -0.005em;
    color: var(--ign-text);
  }}

  /* KPI cards: quiet surface step, hairline border, tabular figures */
  div[data-testid="stMetric"] {{
    background: var(--ign-card);
    border: 1px solid var(--ign-border);
    border-radius: 12px;
    padding: 16px 20px;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.04);
  }}
  div[data-testid="stMetric"] label,
  div[data-testid="stMetric"] label p {{
    color: var(--ign-text-2) !important;
    font-size: 14px !important;
    font-weight: 500 !important;
    white-space: normal !important;
    line-height: 1.25 !important;
  }}
  div[data-testid="stMetricValue"] {{
    color: var(--ign-text) !important;
    font-size: 28px !important;
    font-weight: 600 !important;
    font-variant-numeric: tabular-nums !important;
    letter-spacing: -0.015em;
  }}
  div[data-testid="stMetricDelta"] {{
    font-size: 14px !important;
    font-weight: 500 !important;
    font-variant-numeric: tabular-nums !important;
  }}

  /* 4-step workflow strip on Home */
  .ign-flow {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    margin: 8px 0 24px 0;
  }}
  .ign-flow-card {{
    background: var(--ign-card);
    border: 1px solid var(--ign-border);
    border-radius: 12px;
    padding: 16px 20px;
  }}
  .ign-flow-step {{
    font-size: 12px;
    font-weight: 400;
    color: var(--ign-muted);
    font-variant-numeric: tabular-nums;
  }}
  .ign-flow-title {{
    font-size: 15px;
    font-weight: 500;
    color: var(--ign-text);
    margin-top: 6px;
    line-height: 1.3;
  }}
  .ign-flow-desc {{
    font-size: 13px;
    font-weight: 400;
    color: var(--ign-text-2);
    margin-top: 4px;
    line-height: 1.4;
  }}

  /* Buttons: quiet hairline for secondary, high-contrast ember fill for primary */
  div.stButton > button {{
    font-size: 14px;
    font-weight: 500;
    border-radius: 8px;
    min-height: 40px;
    padding: 8px 16px;
    background: var(--ign-card);
    color: var(--ign-text);
    border: 1px solid var(--ign-border-strong);
    transition: background-color 140ms var(--ign-ease), border-color 140ms var(--ign-ease), transform 120ms var(--ign-ease);
  }}
  div.stButton > button:hover {{
    background: var(--ign-raised);
    border-color: rgba(237, 237, 237, 0.24);
    color: var(--ign-text);
  }}
  div.stButton > button:active {{
    transform: scale(0.98);
  }}
  div.stButton > button[kind="primary"] {{
    background: var(--ign-accent);
    border-color: var(--ign-accent);
    color: #0F1115;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.22);
  }}
  div.stButton > button[kind="primary"] p,
  div.stButton > button[kind="primary"] span {{
    color: #0F1115 !important;
    font-weight: 600 !important;
  }}
  div.stButton > button[kind="primary"]:hover {{
    background: var(--ign-accent-soft);
    border-color: var(--ign-accent-soft);
    color: #0F1115;
  }}

  /* Simulation control readout cards */
  .ign-sim-bar {{
    background: var(--ign-card);
    border: 1px solid var(--ign-border);
    border-radius: 10px;
    padding: 10px 16px;
    min-height: 64px;
    display: flex;
    flex-direction: column;
    justify-content: center;
  }}
  .ign-clock {{
    font-size: 24px;
    font-weight: 500;
    color: var(--ign-text);
    font-variant-numeric: tabular-nums;
    line-height: 1.15;
    letter-spacing: -0.015em;
  }}
  .ign-clock-sub {{
    font-size: 13.5px;
    font-weight: 500;
    color: var(--ign-text-2);
    margin-top: 2px;
  }}

  /* Consistent tabular figures in dataframes */
  div[data-testid="stDataFrame"] {{
    font-variant-numeric: tabular-nums;
    border-radius: 12px;
    overflow: hidden;
  }}

  /* Expander summaries clearly visible */
  div[data-testid="stExpander"] summary,
  div[data-testid="stExpander"] summary p {{
    font-size: 15px !important;
    font-weight: 500 !important;
    color: var(--ign-text) !important;
  }}

  /* Legible captions on all pages */
  div[data-testid="stCaptionContainer"] p {{
    color: #E2E8F0 !important;
    font-size: 14.5px !important;
    font-weight: 450 !important;
    line-height: 1.5 !important;
  }}

  @media (prefers-reduced-motion: reduce) {{
    *, *::before, *::after {{
      transition-duration: 0.01ms !important;
      animation-duration: 0.01ms !important;
    }}
  }}

  @media (max-width: 960px) {{
    .ign-hero {{
      grid-template-columns: 1fr;
      padding: 20px 24px;
    }}
    .ign-hero-visual {{
      justify-content: flex-start;
    }}
    .ign-hero-title {{
      font-size: 32px;
    }}
    .ign-flow {{
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }}
  }}
</style>
"""


def inject_css() -> None:
    """Inject offline Ignisight CSS once per page render."""
    st.markdown(_CSS, unsafe_allow_html=True)


def render_brand_sidebar() -> None:
    """Render the Ignisight mark, name, and tagline at the top of the sidebar."""
    with st.sidebar:
        st.markdown(
            f'<div class="ign-brand">'
            f'<div class="ign-brand-mark">{LOGO_MARK_SVG}</div>'
            f'<div>'
            f'<div class="ign-brand-name">{APP_NAME}</div>'
            f'<div class="ign-brand-tag">{APP_TAGLINE}</div>'
            f'</div>'
            f'</div>',
            unsafe_allow_html=True,
        )


def render_page_header(title: str, subtitle: str = "") -> None:
    """Render a quiet, consistent page header bar."""
    inject_css()
    clean_sub = subtitle.rstrip(".") if subtitle else ""
    sub_html = f'<div class="ign-header-sub">{clean_sub}</div>' if clean_sub else ""
    st.markdown(
        f'<div class="ign-header">'
        f'<div class="ign-header-meta">{APP_NAME} — Mission 01, The Fireline</div>'
        f'<div class="ign-header-title">{title}</div>'
        f'{sub_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def style_plotly(fig, height: int | None = None, margin: dict | None = None):
    """Apply consistent projector-legible dark graphite styling to a Plotly figure."""
    layout_kwargs: dict = dict(
        paper_bgcolor=CARD_BG,
        plot_bgcolor=CARD_BG,
        font=dict(color=TEXT, size=13),
        xaxis=dict(
            gridcolor=GRID_LINE,
            zerolinecolor=GRID_LINE,
            color=MUTED,
            tickfont=dict(size=13, color=MUTED),
            title=dict(font=dict(size=13, color=TEXT)),
        ),
        yaxis=dict(
            gridcolor=GRID_LINE,
            zerolinecolor=GRID_LINE,
            color=MUTED,
            tickfont=dict(size=13, color=MUTED),
            title=dict(font=dict(size=13, color=TEXT)),
        ),
        legend=dict(font=dict(color=TEXT_SECONDARY, size=13), bgcolor="rgba(0,0,0,0)"),
    )
    if height is not None:
        layout_kwargs["height"] = int(height)
    if margin is not None:
        layout_kwargs["margin"] = margin
    fig.update_layout(**layout_kwargs)
    fig.update_traces(
        colorbar=dict(
            title=dict(font=dict(size=13, color=TEXT)),
            tickfont=dict(size=13, color=TEXT_SECONDARY),
        ),
        selector=dict(type="heatmap"),
    )
    return fig
