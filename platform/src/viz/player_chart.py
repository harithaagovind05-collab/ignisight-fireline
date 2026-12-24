"""Plotly figures for the Phase 2 simulation player.

All figures use plotly only (bundled with Streamlit, offline, no external assets).
Grid axes use x = column and y = grid side - 1 - row, so north is up.
"""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from src.viz import player, theme


def build_grid_figure(
    *,
    frame: np.ndarray,
    risk_map: np.ndarray | None,
    wind_row,
    unit_positions_hist: np.ndarray | None,
    step: int,
    cooling_ids=(),
    show_risk: bool = False,
    risk_opacity: float = 0.0,
    show_wind: bool = False,
    show_paths: bool = False,
    show_firebreaks: bool = False,
    trail_steps: int = 0,
    wind_arrow_frac: float = 0.0,
    height_px: int = 600,
) -> go.Figure:
    """One grid at one step. Always shows the fixed 4-state legend."""
    frame = np.asarray(frame)
    size = int(frame.shape[0])
    step = int(step)
    coords = list(range(size))
    cooling = {int(k) for k in (cooling_ids or [])}

    fig = go.Figure()

    # 1. Fire state cells. Row 0 is at the top (flipud with y going up).
    fig.add_trace(go.Heatmap(
        z=np.flipud(frame),
        x=coords,
        y=coords,
        zmin=-0.5,
        zmax=3.5,
        colorscale=player.fire_colorscale(),
        showscale=False,
        hoverinfo="skip",
        name="fire_state",
    ))

    # 2. Risk overlay, only on unburnt cells, with the opacity slider value.
    if show_risk and risk_map is not None:
        risk = np.asarray(risk_map, dtype=np.float32)
        overlay = np.where(frame == 0, risk, np.nan)
        fig.add_trace(go.Heatmap(
            z=np.flipud(overlay),
            x=coords,
            y=coords,
            zmin=0.0,
            zmax=1.0,
            colorscale=player.RISK_COLORSCALE,
            opacity=float(risk_opacity),
            showscale=False,
            hoverinfo="skip",
            name="risk_overlay",
        ))

    # 3. Firebreak cells get a distinct outline.
    shapes = []
    if show_firebreaks:
        for r, c in np.argwhere(frame == 3):
            y = size - 1 - int(r)
            shapes.append(dict(
                type="rect",
                x0=int(c) - 0.5, x1=int(c) + 0.5,
                y0=y - 0.5, y1=y + 0.5,
                line=dict(color="#000000", width=1.5),
                fillcolor="rgba(0,0,0,0)",
                layer="above",
            ))

    # 4. Unit trailing paths.
    if show_paths and unit_positions_hist is not None:
        trails = player.unit_trails(unit_positions_hist, step, trail_steps)
        for k, trail in enumerate(trails):
            if len(trail) == 0:
                continue
            fig.add_trace(go.Scatter(
                x=trail[:, 1],
                y=(size - 1) - trail[:, 0],
                mode="lines+markers",
                line=dict(color=player.unit_color(k), width=2),
                marker=dict(size=3, color=player.unit_color(k)),
                opacity=0.75,
                showlegend=False,
                hoverinfo="skip",
                name=f"path_{k}",
            ))

    # 5. Unit markers at the current step. Cooling units use a diamond marker.
    if unit_positions_hist is not None and len(unit_positions_hist) > 0:
        hist = np.asarray(unit_positions_hist)
        cur_step = max(0, min(int(step), hist.shape[0] - 1))
        n_units = hist.shape[1]
        rows = hist[cur_step, :, 0].astype(float)
        cols = hist[cur_step, :, 1].astype(float)
        symbols = ["diamond" if k in cooling else "circle" for k in range(n_units)]
        colors = [player.unit_color(k) for k in range(n_units)]
        hover = [
            f"Unit {k} (cooling down)" if k in cooling else f"Unit {k}"
            for k in range(n_units)
        ]
        fig.add_trace(go.Scatter(
            x=cols,
            y=(size - 1) - rows,
            mode="markers+text",
            marker=dict(
                color=colors,
                symbol=symbols,
                size=11,
                line=dict(color="#0F1115", width=1.5),
            ),
            text=[str(k) for k in range(n_units)],
            textposition="top center",
            textfont=dict(color="#F8FAFC", size=10),
            hovertext=hover,
            hoverinfo="text",
            showlegend=False,
            name="units",
        ))

    # 6. One fixed legend: unburnt, burning, burnt, protected/firebreak.
    for item in player.fire_legend():
        edge = "#4B5563" if item["key"] == "unburnt" else "rgba(237,237,237,0.35)"
        fig.add_trace(go.Scatter(
            x=[None],
            y=[None],
            mode="markers",
            marker=dict(size=12, color=item["color"], symbol="square",
                        line=dict(color=edge, width=1)),
            name=item["label"],
            showlegend=True,
            hoverinfo="skip",
        ))

    # 7. Wind arrow at the current step (speed and direction from wind_schedule).
    annotations = []
    if show_wind and wind_row is not None:
        speed = float(wind_row[0])
        direction = float(wind_row[1])
        length = float(wind_arrow_frac) * max(size - 1, 0)
        if length > 0:
            margin = max(1.0, length * 0.25)
            cx = (size - 1) - length / 2.0 - margin
            cy = length / 2.0 + margin
            (x0, y0), (x1, y1) = player.wind_arrow_segment(direction, cx, cy, length)
            annotations.append(dict(
                x=x1, y=y1, ax=x0, ay=y0,
                xref="x", yref="y", axref="x", ayref="y",
                showarrow=True, arrowhead=3, arrowsize=1.2, arrowwidth=2.5, text="",
                arrowcolor="#38BDF8",
            ))
            annotations.append(dict(
                x=cx, y=max(cy - length / 2.0 - 0.8, 0.2),
                xref="x", yref="y", showarrow=False,
                text=f"{speed:.1f} km/h",
                font=dict(color="#38BDF8", size=11),
                bgcolor="rgba(17,19,23,0.82)",
                bordercolor="rgba(56,189,248,0.35)",
                borderwidth=1,
                borderpad=3,
            ))

    fig.update_layout(
        height=int(height_px),
        margin=dict(l=4, r=4, t=24, b=4),
        shapes=shapes,
        annotations=annotations,
        legend=dict(
            orientation="h",
            yanchor="bottom", y=1.01,
            xanchor="left", x=0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=13, color=theme.TEXT),
        ),
        paper_bgcolor=theme.CARD_BG,
        plot_bgcolor=theme.CARD_BG,
        font=dict(color=theme.TEXT),
        xaxis=dict(range=[-0.5, size - 0.5], showgrid=False, zeroline=False,
                   showticklabels=False, constrain="domain"),
        yaxis=dict(range=[-0.5, size - 0.5], showgrid=False, zeroline=False,
                   showticklabels=False, constrain="domain", scaleanchor="x", scaleratio=1),
    )
    return fig


def build_feature_importance_figure(metrics: dict | None) -> go.Figure | None:
    """Feature importance bar chart from model_metrics.json (None if missing)."""
    fi = (metrics or {}).get("feature_importance") or {}
    if not isinstance(fi, dict) or not fi:
        return None
    features = list(fi.keys())
    values = [float(fi[key]) for key in features]
    fig = go.Figure(go.Bar(x=features, y=values, marker_color=theme.ACCENT))
    fig.update_layout(
        height=320,
        margin=dict(l=64, r=20, t=35, b=50),
        paper_bgcolor=theme.CARD_BG,
        plot_bgcolor=theme.CARD_BG,
        font=dict(color=theme.TEXT, size=13),
        xaxis=dict(title="Feature", gridcolor=theme.GRID_LINE, color=theme.MUTED),
        yaxis=dict(title="Importance", gridcolor=theme.GRID_LINE, color=theme.MUTED),
    )
    return fig


def build_replan_timeline(events: list, n_steps: int, current_step: int, height_px: int = 70) -> go.Figure:
    """Mini timeline under the slider: replan markers plus the current step line."""
    n_steps = int(n_steps)
    current_step = max(0, min(int(current_step), n_steps))
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[0, n_steps],
        y=[0, 0],
        mode="lines",
        line=dict(color="#343A46", width=2),
        showlegend=False,
        hoverinfo="skip",
    ))
    options = player.replan_options(events)
    if options:
        fig.add_trace(go.Scatter(
            x=[o["step"] for o in options],
            y=[0] * len(options),
            mode="markers",
            marker=dict(symbol="diamond", size=10, color=theme.ACCENT,
                        line=dict(color=theme.TEXT, width=1)),
            hovertext=[o["label"] for o in options],
            hoverinfo="text",
            showlegend=False,
        ))
    fig.add_shape(
        type="line",
        x0=current_step, x1=current_step,
        y0=-0.55, y1=0.55,
        line=dict(color=theme.ACCENT, width=2.5),
    )
    fig.update_layout(
        height=int(height_px),
        margin=dict(l=4, r=4, t=4, b=4),
        paper_bgcolor=theme.CARD_BG,
        plot_bgcolor=theme.CARD_BG,
        showlegend=False,
        xaxis=dict(range=[-0.5, n_steps + 0.5], showgrid=False, zeroline=False,
                   showticklabels=False),
        yaxis=dict(range=[-0.8, 0.8], showgrid=False, zeroline=False,
                   showticklabels=False),
    )
    return fig
