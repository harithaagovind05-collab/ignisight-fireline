"""Wind sweep, risk handshake and pitch visuals for FIRELINE.

Runs NoOp over 30 seeds for the three real weather scenarios and writes:
    outputs/wind_risk_summary.json
    outputs/burn_prob_vs_risk.png
    outputs/burn_prob_maps_risk.png
    outputs/windy_noop.png
    outputs/windy_nearest_burning.png

Charts are raster PNGs written with the standard library (zlib), so
matplotlib is not needed.

Usage: python wind_risk_report.py
"""

from __future__ import annotations

import json
import math
import struct
import time
import zlib
from pathlib import Path

import numpy as np

from sim.config import apply_scenario, load_config
from sim.engine import simulate
from sim.realdata import _load_weather_series, weather_series_path
from sim.spread import NEIGHBOUR_OFFSETS, _spread_bearing_deg
from sim.state import BURNING, BURNT, make_state
from sim.strategy import NearestBurningStrategy, NoOpStrategy
from sim.weather import weather_at

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
SCENARIOS = ("calm", "windy_shift", "dry_multi_ignition")
SEEDS = 30
REFS = (10.0, 6.0, 4.0)
CHOSEN_REF = 4.0

# --- tiny 3x5 font and PNG canvas (no matplotlib / Pillow needed) ---------
FONT = {
    "A": ("010", "101", "111", "101", "101"),
    "B": ("110", "101", "110", "101", "110"),
    "C": ("011", "100", "100", "100", "011"),
    "D": ("110", "101", "101", "101", "110"),
    "E": ("111", "100", "110", "100", "111"),
    "F": ("111", "100", "110", "100", "100"),
    "G": ("011", "100", "101", "101", "011"),
    "H": ("101", "101", "111", "101", "101"),
    "I": ("111", "010", "010", "010", "111"),
    "J": ("001", "001", "001", "101", "010"),
    "K": ("101", "101", "110", "101", "101"),
    "L": ("100", "100", "100", "100", "111"),
    "M": ("101", "111", "111", "101", "101"),
    "N": ("110", "101", "101", "101", "101"),
    "O": ("010", "101", "101", "101", "010"),
    "P": ("110", "101", "110", "100", "100"),
    "Q": ("010", "101", "101", "110", "011"),
    "R": ("110", "101", "110", "101", "101"),
    "S": ("011", "100", "010", "001", "110"),
    "T": ("111", "010", "010", "010", "010"),
    "U": ("101", "101", "101", "101", "111"),
    "V": ("101", "101", "101", "101", "010"),
    "W": ("101", "101", "111", "111", "101"),
    "X": ("101", "101", "010", "101", "101"),
    "Y": ("101", "101", "010", "010", "010"),
    "Z": ("111", "001", "010", "100", "111"),
    "0": ("111", "101", "101", "101", "111"),
    "1": ("010", "110", "010", "010", "111"),
    "2": ("111", "001", "111", "100", "111"),
    "3": ("111", "001", "111", "001", "111"),
    "4": ("101", "101", "111", "001", "001"),
    "5": ("111", "100", "111", "001", "111"),
    "6": ("111", "100", "111", "101", "111"),
    "7": ("111", "001", "010", "010", "010"),
    "8": ("111", "101", "111", "101", "111"),
    "9": ("111", "101", "111", "001", "111"),
    " ": ("000", "000", "000", "000", "000"),
    ".": ("000", "000", "000", "000", "010"),
    ":": ("000", "010", "000", "010", "000"),
    "-": ("000", "000", "111", "000", "000"),
    "_": ("000", "000", "000", "000", "111"),
    "%": ("101", "001", "010", "100", "101"),
    "/": ("001", "001", "010", "100", "100"),
    "(": ("010", "100", "100", "100", "010"),
    ")": ("010", "001", "001", "001", "010"),
    "+": ("000", "010", "111", "010", "000"),
    ",": ("000", "000", "000", "010", "100"),
    "=": ("000", "111", "000", "111", "000"),
    "|": ("010", "010", "010", "010", "010"),
}


def write_png(path: Path, rgb: np.ndarray) -> None:
    """Write an (H, W, 3) uint8 array as a PNG file."""
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        body = tag + data
        return (
            struct.pack(">I", len(data)) + body
            + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
        )

    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 6))
        + chunk(b"IEND", b"")
    )
    path.write_bytes(png)


class Canvas:
    def __init__(self, w: int, h: int, bg=(255, 255, 255)):
        self.w, self.h = w, h
        self.a = np.empty((h, w, 3), dtype=np.uint8)
        self.a[:] = np.asarray(bg, dtype=np.uint8)

    def rect(self, x: int, y: int, w: int, h: int, color) -> None:
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(self.w, x + w), min(self.h, y + h)
        if x1 > x0 and y1 > y0:
            self.a[y0:y1, x0:x1] = np.asarray(color, dtype=np.uint8)

    def blit(self, img: np.ndarray, x: int, y: int) -> None:
        h, w, _ = img.shape
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(self.w, x + w), min(self.h, y + h)
        if x1 > x0 and y1 > y0:
            self.a[y0:y1, x0:x1] = img[y0 - y:y1 - y, x0 - x:x1 - x]

    def line(self, x0, y0, x1, y1, color, width=1) -> None:
        dx, dy = abs(x1 - x0), abs(y1 - y0)
        n = max(dx, dy, 1)
        for i in range(n + 1):
            x = int(round(x0 + (x1 - x0) * i / n))
            y = int(round(y0 + (y1 - y0) * i / n))
            self.rect(x, y, width, width, color)

    def text(self, x: int, y: int, s: str, color=(0, 0, 0), scale=2) -> int:
        cx = x
        for ch in str(s).upper():
            glyph = FONT.get(ch, FONT[" "])
            for ry, row in enumerate(glyph):
                for rx, bit in enumerate(row):
                    if bit == "1":
                        self.rect(cx + rx * scale, y + ry * scale, scale, scale, color)
            cx += 4 * scale
        return cx

    def text_center(self, x0: int, x1: int, y: int, s: str, color=(0, 0, 0), scale=2) -> None:
        width = len(str(s)) * 4 * scale
        self.text((x0 + x1 - width) // 2, y, s, color, scale)


def text_width(s: str, scale: int = 2) -> int:
    return len(str(s)) * 4 * scale


# --- simulation helpers ----------------------------------------------------
def window_wind_factor_stats(run_cfg: dict) -> dict:
    """Mean/max wind_factor actually applied on the most downwind offset."""
    wcfg = run_cfg["weather"]
    win = wcfg["scenarios_real"][wcfg["window"]]
    path = weather_series_path(run_cfg)
    s = _load_weather_series(path)
    start, length = int(win["start_step"]), int(win["length"])
    ws = s["wind_speed"][start:start + length]
    wd = s["wind_dir_deg"][start:start + length]
    strength = float(run_cfg["spread"]["wind_strength"])
    ref = float(run_cfg["spread"]["wind_speed_ref"])
    vals = []
    for t in range(length):
        down = (float(wd[t]) + 180.0) % 360.0
        best = max(
            math.exp(
                strength * (float(ws[t]) / ref)
                * math.cos(math.radians(_spread_bearing_deg(dr, dc) - down))
            )
            for dr, dc in NEIGHBOUR_OFFSETS
        )
        vals.append(best)
    vals = np.asarray(vals, dtype=np.float64)
    return {
        "wind_factor_downwind_mean": float(vals.mean()),
        "wind_factor_downwind_max": float(vals.max()),
        "wind_speed_mean": float(ws.mean()),
        "wind_speed_max": float(ws.max()),
    }


def mean_downwind_axis(res: dict) -> tuple[float, float]:
    """Unit (row, col) vector of the mean downwind direction of a run."""
    ww = res["weather_history"]
    wd = np.radians(np.array([x["wind_dir_deg"] for x in ww]) + 180.0)
    ar = float(np.mean(-np.cos(wd)))
    ac = float(np.mean(np.sin(wd)))
    norm = math.hypot(ar, ac) or 1.0
    return ar / norm, ac / norm


def shape_metrics(res: dict, ignition: tuple[int, int]) -> dict:
    """Burned-region extents at the final step.

    elongation_bbox: extent along downwind axis / extent across it.
    downwind_upwind: downwind reach from ignition / upwind reach.
    """
    final = res["fire_history"][-1]
    burned = (final == BURNT) | (final == BURNING)
    rows, cols = np.nonzero(burned)
    if rows.size < 3:
        return {"elongation_bbox": float("nan"), "downwind_upwind": float("nan")}
    ar, ac = mean_downwind_axis(res)
    r = rows - rows.mean()
    c = cols - cols.mean()
    along = r * ar + c * ac
    across = -r * ac + c * ar
    elong = float((along.max() - along.min()) / max(1e-9, across.max() - across.min()))
    ir, ic = ignition
    pr, pc = rows - ir, cols - ic
    reach = pr * ar + pc * ac
    updown = float(reach.max() / max(1e-9, -reach.min()))
    return {"elongation_bbox": elong, "downwind_upwind": updown}


def run_noop(cfg: dict, seed: int) -> tuple[dict, np.ndarray, float]:
    state = make_state(cfg, seed=seed)
    n_burnable = int((state["vegetation"] != 0).sum())
    res = simulate(state, NoOpStrategy(), seed=seed, cfg=cfg)
    hist = res["fire_history"]
    burned_mask = np.any((hist == BURNING) | (hist == BURNT), axis=0)
    return res, burned_mask, res["burned_area_cells"] / float(n_burnable)


# --- chart 1: burn probability vs risk -------------------------------------
SETTING_COLORS = {
    "0,0": (31, 119, 180),
    "default,0": (230, 126, 34),
    "0,default": (44, 160, 44),
    "default,default": (214, 39, 40),
}


def make_burn_prob_vs_risk(risk_bins: dict, path: Path) -> None:
    """Three scenario panels, x = mean risk in bin, y = mean burn probability."""
    W, H = 1280, 520
    cvs = Canvas(W, H)
    margin_l, margin_r, top, bottom = 70, 20, 80, 60
    gap = 26
    panel_w = (W - margin_l - margin_r - 2 * gap) // 3
    panel_h = H - top - bottom
    y_max = 1.0
    for panel, scen in enumerate(SCENARIOS):
        x0 = margin_l + panel * (panel_w + gap)
        x1 = x0 + panel_w
        y0 = top
        y1 = top + panel_h
        cvs.rect(x0, y0, panel_w, panel_h, (250, 250, 250))
        # axes and grid
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            yy = int(y1 - frac * panel_h)
            cvs.line(x0, yy, x1, yy, (215, 215, 215))
            cvs.text(x0 - 44, yy - 5, f"{frac:.1f}", (60, 60, 60), 1)
            xx = int(x0 + frac * panel_w)
            cvs.line(xx, y0, xx, y1, (215, 215, 215))
            cvs.text(xx - 10, y1 + 10, f"{frac:.1f}", (60, 60, 60), 1)
        cvs.line(x0, y0, x0, y1, (0, 0, 0), 2)
        cvs.line(x0, y1, x1, y1, (0, 0, 0), 2)
        cvs.text_center(x0, x1, y1 + 28, "RISK_MAP VALUE (10 BINS)", (0, 0, 0), 2)
        title = "WINDY" if scen == "windy_shift" else (
            "DRY MULTI IGNITION" if scen == "dry_multi_ignition" else scen.upper()
        )
        cvs.text_center(x0, x1, y0 - 28, title, (0, 0, 0), 2)
        for setting, color in SETTING_COLORS.items():
            rows = risk_bins[scen][setting]
            pts = []
            for b in rows:
                if b["count"] == 0:
                    continue
                px = int(x0 + b["mean_risk"] * panel_w)
                py = int(y1 - min(b["burn_prob"], y_max) / y_max * panel_h)
                pts.append((px, py))
            for (ax, ay), (bx, by) in zip(pts, pts[1:]):
                cvs.line(ax, ay, bx, by, color, 2)
            for px, py in pts:
                cvs.rect(px - 2, py - 2, 5, 5, color)
    cvs.text(20, 18, "BURN PROBABILITY PER CELL VS RISK_MAP (NOOP, 30 SEEDS)",
             (0, 0, 0), 2)
    cvs.text(20, 42, "MEAN BURN PROBABILITY", (0, 0, 0), 2)
    # legend
    lx = 430
    for setting, color in SETTING_COLORS.items():
        label = {
            "0,0": "ALPHA 0, BETA 0",
            "default,0": "ALPHA DEFAULT, BETA 0",
            "0,default": "ALPHA 0, BETA DEFAULT",
            "default,default": "ALPHA DEFAULT, BETA DEFAULT",
        }[setting]
        cvs.rect(lx, 42, 14, 14, color)
        cvs.text(lx + 20, 45, label, (0, 0, 0), 1)
        lx += text_width(label, 1) + 44
    write_png(path, cvs.a)


# --- chart 2: side-by-side burn probability maps ---------------------------
def _burn_color(p: float):
    stops = [
        (0.0, (8, 8, 24)),
        (0.25, (80, 20, 90)),
        (0.5, (200, 50, 40)),
        (0.75, (250, 160, 30)),
        (1.0, (255, 250, 200)),
    ]
    p = max(0.0, min(1.0, float(p)))
    for (p0, c0), (p1, c1) in zip(stops, stops[1:]):
        if p <= p1:
            t = (p - p0) / max(1e-9, p1 - p0)
            return tuple(int(c0[k] + t * (c1[k] - c0[k])) for k in range(3))
    return stops[-1][1]


def map_to_rgb(pmap: np.ndarray, scale: int = 4) -> np.ndarray:
    h, w = pmap.shape
    out = np.empty((h, w, 3), dtype=np.uint8)
    for r in range(h):
        for c in range(w):
            out[r, c] = _burn_color(pmap[r, c])
    return np.repeat(np.repeat(out, scale, axis=0), scale, axis=1)


def make_burn_prob_maps(pmaps: dict, path: Path) -> None:
    scale = 4
    cell = 64 * scale
    left, top, gap = 130, 70, 18
    W = left + 2 * cell + gap + 70
    H = top + 3 * cell + 2 * gap + 46
    cvs = Canvas(W, H)
    cvs.text(16, 16, "BURN PROBABILITY: WITHOUT RISK TERMS (ALPHA 0, BETA 0) VS WITH RISK AND PRIOR",
             (0, 0, 0), 2)
    cvs.text(left, 42, "WITHOUT RISK (0,0)", (0, 0, 0), 2)
    cvs.text(left + cell + gap, 42, "WITH RISK + PRIOR (DEFAULT)", (0, 0, 0), 2)
    for row, scen in enumerate(SCENARIOS):
        y = top + row * (cell + gap)
        label = "WINDY" if scen == "windy_shift" else (
            "DRY MULTI IGNITION" if scen == "dry_multi_ignition" else "CALM"
        )
        if len(label) > 10:
            cvs.text(14, y + cell // 2 - 12, label.split(" ")[0], (0, 0, 0), 2)
            cvs.text(14, y + cell // 2 + 8, " ".join(label.split(" ")[1:]), (0, 0, 0), 2)
        else:
            cvs.text(14, y + cell // 2 - 5, label, (0, 0, 0), 2)
        for col, setting in enumerate(("0,0", "default,default")):
            x = left + col * (cell + gap)
            cvs.blit(map_to_rgb(pmaps[scen][setting], scale), x, y)
            cvs.rect(x - 1, y - 1, cell + 2, 1, (0, 0, 0))
            cvs.rect(x - 1, y + cell, cell + 2, 1, (0, 0, 0))
            cvs.rect(x - 1, y - 1, 1, cell + 2, (0, 0, 0))
            cvs.rect(x + cell, y - 1, 1, cell + 2, (0, 0, 0))
    # colour bar
    bar_x = left + 2 * cell + gap + 18
    bar_h = 3 * cell + 2 * gap
    for i in range(bar_h):
        p = 1.0 - i / max(1, bar_h - 1)
        cvs.rect(bar_x, top + i, 20, 1, _burn_color(p))
    cvs.rect(bar_x - 1, top - 1, 22, 1, (0, 0, 0))
    cvs.rect(bar_x - 1, top + bar_h, 22, 1, (0, 0, 0))
    cvs.text(bar_x + 26, top - 4, "1.0", (0, 0, 0), 1)
    cvs.text(bar_x + 26, top + bar_h // 2 - 3, "0.5", (0, 0, 0), 1)
    cvs.text(bar_x + 26, top + bar_h - 4, "0.0", (0, 0, 0), 1)
    cvs.text(bar_x - 6, top + bar_h + 14, "PROB", (0, 0, 0), 1)
    write_png(path, cvs.a)


# --- generic fire-state panel strip (part 3) -------------------------------
UNIT_COLORS = [(255, 235, 0), (0, 235, 255), (255, 0, 235), (255, 255, 255)]


def state_to_rgb(state: dict, snap: np.ndarray, scale: int = 4) -> np.ndarray:
    n = snap.shape[0]
    out = np.empty((n, n, 3), dtype=np.uint8)
    veg = state["vegetation"]
    out[:] = np.asarray((46, 90, 50), dtype=np.uint8)
    out[veg == 0] = (72, 72, 72)
    out[snap == BURNING] = (255, 90, 20)
    out[snap == BURNT] = (42, 32, 30)
    out[snap == 3] = (60, 140, 220)
    return np.repeat(np.repeat(out, scale, axis=0), scale, axis=1)


def make_visual(cfg: dict, strategy, seed: int, out_path: Path, title: str) -> None:
    state = make_state(cfg, seed=seed)
    res = simulate(state, strategy, seed=seed, cfg=cfg)
    hist = res["fire_history"]
    pos = res["unit_positions"]
    T = hist.shape[0]
    scale = 4
    cell = 64 * scale
    steps = sorted(set(int(round(x)) for x in np.linspace(0, T - 1, 6)))
    while len(steps) < 6:
        steps.append(T - 1)
    cols, rows = 3, 2
    left, top, gap, gap_y = 18, 104, 14, 30
    W = left + cols * cell + (cols - 1) * gap + left
    H = top + rows * cell + (rows - 1) * gap_y + 18
    cvs = Canvas(W, H)
    cvs.text(14, 12, title, (0, 0, 0), 2)
    cvs.text(14, 34, f"SEED {seed}   BURNED FRACTION {res['burned_fraction']:.3f}   "
                      f"CONTAINMENT STEP {res['containment_step']}", (60, 60, 60), 1)
    # legend
    lx = 14
    legend = [
        ("UNBURNT", (46, 90, 50)), ("BARE", (72, 72, 72)),
        ("BURNING", (255, 90, 20)), ("BURNT", (42, 32, 30)),
        ("SUPPRESSED", (60, 140, 220)), ("UNIT", UNIT_COLORS[0]),
    ]
    for label, color in legend:
        cvs.rect(lx, 52, 12, 12, color)
        cvs.rect(lx, 52, 12, 1, (0, 0, 0))
        cvs.rect(lx, 63, 12, 1, (0, 0, 0))
        cvs.text(lx + 17, 55, label, (0, 0, 0), 1)
        lx += 17 + text_width(label, 1) + 18
    for i, t in enumerate(steps[:6]):
        r, c = divmod(i, cols)
        x = left + c * (cell + gap)
        y = top + r * (cell + gap_y)
        cvs.text(x, y - 18, f"STEP {t}", (0, 0, 0), 2)
        img = state_to_rgb(state, hist[t], scale)
        cvs.blit(img, x, y)
        cvs.rect(x - 1, y - 1, cell + 2, 1, (0, 0, 0))
        cvs.rect(x - 1, y + cell, cell + 2, 1, (0, 0, 0))
        cvs.rect(x - 1, y - 1, 1, cell + 2, (0, 0, 0))
        cvs.rect(x + cell, y - 1, 1, cell + 2, (0, 0, 0))
        if t < pos.shape[0]:
            for u in range(pos.shape[1]):
                ur, uc = int(pos[t, u, 0]), int(pos[t, u, 1])
                px = x + uc * scale + scale // 2
                py = y + ur * scale + scale // 2
                color = UNIT_COLORS[u % len(UNIT_COLORS)]
                cvs.rect(px - 5, py - 5, 11, 11, (0, 0, 0))
                cvs.rect(px - 4, py - 4, 9, 9, color)
                cvs.rect(px - 2, py - 2, 5, 5, (0, 0, 0))
    write_png(out_path, cvs.a)


# --- main analysis ---------------------------------------------------------
def main() -> None:
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    cfg = load_config(ROOT / "config.yaml")
    default_alpha = float(cfg["spread"]["risk_alpha"])
    default_beta = float(cfg["spread"]["prior_beta"])
    settings = [
        ("0,0", 0.0, 0.0),
        ("default,0", default_alpha, 0.0),
        ("0,default", 0.0, default_beta),
        ("default,default", default_alpha, default_beta),
    ]
    summary: dict = {
        "seeds": SEEDS,
        "refs": list(REFS),
        "chosen_ref": CHOSEN_REF,
        "default_risk_alpha": default_alpha,
        "default_prior_beta": default_beta,
        "wind_factor": {},
        "sweep": {},
        "calibration": {},
        "risk": {},
    }

    # 1a. wind_factor stats, before (ref 10) and after (ref 4)
    print("== wind_factor downwind stats ==", flush=True)
    for ref in (10.0, CHOSEN_REF):
        key = f"ref_{ref:g}"
        summary["wind_factor"][key] = {}
        for scen in SCENARIOS:
            run_cfg = apply_scenario(cfg, scen)
            run_cfg["spread"]["wind_speed_ref"] = ref
            st = window_wind_factor_stats(run_cfg)
            summary["wind_factor"][key][scen] = st
            print(f"  ref={ref:g} {scen:<20} mean={st['wind_factor_downwind_mean']:.4f} "
                  f"max={st['wind_factor_downwind_max']:.4f}", flush=True)

    # 1b. sweep over refs (risk terms left at default).  Store ref=4 runs for
    # calibration and for the default/default risk setting.
    print("== wind_speed_ref sweep (30 seeds x 3 scenarios) ==", flush=True)
    reuse_masks: dict = {s: [] for s in SCENARIOS}
    reuse_pmaps: dict = {s: np.zeros((64, 64)) for s in SCENARIOS}
    for ref in REFS:
        summary["sweep"][f"ref_{ref:g}"] = {}
        for scen in SCENARIOS:
            run_cfg = apply_scenario(cfg, scen)
            run_cfg["spread"]["wind_speed_ref"] = ref
            fracs, elongs, updowns, cont, masks = [], [], [], [], []
            ignition = tuple(run_cfg["ignition"][0])
            for seed in range(SEEDS):
                res, burned_mask, frac = run_noop(run_cfg, seed)
                fracs.append(frac)
                cont.append(
                    int(res["containment_step"])
                    if res["containment_step"] is not None
                    else int(run_cfg["max_steps"])
                )
                met = shape_metrics(res, ignition)
                elongs.append(met["elongation_bbox"])
                updowns.append(met["downwind_upwind"])
                if ref == CHOSEN_REF:
                    masks.append(burned_mask)
            row = {
                "burnable_fraction_mean": float(np.mean(fracs)),
                "burnable_fraction_std": float(np.std(fracs)),
                "burnable_fraction_min": float(np.min(fracs)),
                "burnable_fraction_max": float(np.max(fracs)),
                "elongation_bbox_mean": float(np.nanmean(elongs)),
                "downwind_upwind_mean": float(np.nanmean(updowns)),
                "containment_step_mean": float(np.mean(cont)),
                "contained_within_20": int(sum(1 for x in cont if x <= 20)),
            }
            summary["sweep"][f"ref_{ref:g}"][scen] = row
            print(f"  ref={ref:g} {scen:<20} frac={row['burnable_fraction_mean']:.3f}+/-"
                  f"{row['burnable_fraction_std']:.3f} elong={row['elongation_bbox_mean']:.3f} "
                  f"down/up={row['downwind_upwind_mean']:.3f}", flush=True)
            if ref == CHOSEN_REF:
                reuse_masks[scen] = masks
                pmap = np.zeros((64, 64), dtype=np.float64)
                for bm in masks:
                    pmap += bm
                reuse_pmaps[scen] = pmap / float(SEEDS)

    # calibration for the chosen ref: add NearestBurning
    print("== calibration (ref=4, NearestBurning 30 seeds) ==", flush=True)
    for scen in SCENARIOS:
        run_cfg = apply_scenario(cfg, scen)
        run_cfg["spread"]["wind_speed_ref"] = CHOSEN_REF
        nb_fracs = []
        for seed in range(SEEDS):
            state = make_state(run_cfg, seed=seed)
            nb = int((state["vegetation"] != 0).sum())
            res = simulate(state, NearestBurningStrategy(), seed=seed, cfg=run_cfg)
            nb_fracs.append(res["burned_area_cells"] / float(nb))
        base = dict(summary["sweep"][f"ref_{CHOSEN_REF:g}"][scen])
        base["nearest_burning_burnable_fraction_mean"] = float(np.mean(nb_fracs))
        base["wind_factor"] = summary["wind_factor"][f"ref_{CHOSEN_REF:g}"][scen]
        summary["calibration"][scen] = base
        print(f"  {scen:<20} NoOp={base['burnable_fraction_mean']:.3f} "
              f"(min {base['burnable_fraction_min']:.3f}, max {base['burnable_fraction_max']:.3f}) "
              f"NB={base['nearest_burning_burnable_fraction_mean']:.3f} "
              f"contained<=20={base['contained_within_20']}/{SEEDS}", flush=True)

    # 2. risk handshake: four (risk_alpha, prior_beta) settings
    print("== risk handshake (4 settings x 3 scenarios x 30 seeds) ==", flush=True)
    ref_cfg = apply_scenario(cfg, SCENARIOS[0])
    ref_cfg["spread"]["wind_speed_ref"] = CHOSEN_REF
    ref_state = make_state(ref_cfg, seed=0)
    risk = np.asarray(ref_state["risk_map"], dtype=np.float64)
    burnable = np.asarray(ref_state["vegetation"]) != 0
    q25, q75 = np.quantile(risk[burnable], [0.25, 0.75])
    top_mask = burnable & (risk >= q75)
    bottom_mask = burnable & (risk <= q25)
    n_top, n_bottom = int(top_mask.sum()), int(bottom_mask.sum())
    bin_edges = np.linspace(0.0, 1.0, 11)
    summary["risk"]["quartile_thresholds"] = {"q25": float(q25), "q75": float(q75)}
    summary["risk"]["top_cells"] = n_top
    summary["risk"]["bottom_cells"] = n_bottom
    risk_bins: dict = {}
    full_pmaps: dict = {}
    for scen in SCENARIOS:
        summary["risk"][scen] = {}
        risk_bins[scen] = {}
        pmaps_scen = {}
        full_pmaps[scen] = {}
        for setting, alpha, beta in settings:
            if setting == "default,default":
                pmap = reuse_pmaps[scen]
                masks = reuse_masks[scen]
                top_fracs = [float(bm[top_mask].sum()) / n_top for bm in masks]
                bot_fracs = [float(bm[bottom_mask].sum()) / n_bottom for bm in masks]
            else:
                run_cfg = apply_scenario(cfg, scen)
                run_cfg["spread"]["wind_speed_ref"] = CHOSEN_REF
                run_cfg["spread"]["risk_alpha"] = alpha
                run_cfg["spread"]["risk_weight_alpha"] = alpha
                run_cfg["spread"]["prior_beta"] = beta
                pmap = np.zeros((64, 64), dtype=np.float64)
                top_fracs, bot_fracs = [], []
                for seed in range(SEEDS):
                    _, bm, _ = run_noop(run_cfg, seed)
                    pmap += bm
                    top_fracs.append(float(bm[top_mask].sum()) / n_top)
                    bot_fracs.append(float(bm[bottom_mask].sum()) / n_bottom)
                pmap /= float(SEEDS)
            pmaps_scen[setting] = pmap
            full_pmaps[scen][setting] = pmap
            rows = []
            for i in range(10):
                lo, hi = bin_edges[i], bin_edges[i + 1]
                if i == 9:
                    sel = burnable & (risk >= lo) & (risk <= hi)
                else:
                    sel = burnable & (risk >= lo) & (risk < hi)
                cnt = int(sel.sum())
                rows.append({
                    "bin": i,
                    "risk_lo": float(lo),
                    "risk_hi": float(hi),
                    "count": cnt,
                    "mean_risk": float(risk[sel].mean()) if cnt else 0.0,
                    "burn_prob": float(pmap[sel].mean()) if cnt else 0.0,
                })
            risk_bins[scen][setting] = rows
            summary["risk"][scen][setting] = {
                "risk_alpha": alpha,
                "prior_beta": beta,
                "top_quartile_burned_fraction_mean": float(np.mean(top_fracs)),
                "bottom_quartile_burned_fraction_mean": float(np.mean(bot_fracs)),
                "top_quartile_burned_fraction_std": float(np.std(top_fracs)),
                "bottom_quartile_burned_fraction_std": float(np.std(bot_fracs)),
                "burn_prob_bins": rows,
            }
            print(f"  {scen:<20} ({alpha:g},{beta:g}) top={np.mean(top_fracs):.3f} "
                  f"bottom={np.mean(bot_fracs):.3f}", flush=True)

    # save charts
    print("== writing charts ==", flush=True)
    make_burn_prob_vs_risk(risk_bins, OUT / "burn_prob_vs_risk.png")
    print("  wrote outputs/burn_prob_vs_risk.png", flush=True)
    make_burn_prob_maps(full_pmaps, OUT / "burn_prob_maps_risk.png")
    print("  wrote outputs/burn_prob_maps_risk.png", flush=True)

    # 3. pitch visuals: one windy NoOp run and one NearestBurning run
    print("== writing visuals ==", flush=True)
    vis_cfg = apply_scenario(cfg, "windy_shift")
    vis_cfg["spread"]["wind_speed_ref"] = CHOSEN_REF
    make_visual(vis_cfg, NoOpStrategy(), 0, OUT / "windy_noop.png",
                "WINDY WINDOW - NOOP - FIRE STATE OVER TIME")
    make_visual(vis_cfg, NearestBurningStrategy(), 0,
                OUT / "windy_nearest_burning.png",
                "WINDY WINDOW - NEAREST BURNING - FIRE STATE OVER TIME")
    print("  wrote outputs/windy_noop.png", flush=True)
    print("  wrote outputs/windy_nearest_burning.png", flush=True)

    summary["runtime_seconds"] = float(time.time() - t0)
    with open(OUT / "wind_risk_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"wrote outputs/wind_risk_summary.json ({summary['runtime_seconds']:.1f}s)",
          flush=True)


if __name__ == "__main__":
    main()
