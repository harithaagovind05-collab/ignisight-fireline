"""Print diagnostics for FIRELINE on the real Nilgiris repo data.

Usage:
    python diagnose_real.py [config.yaml] [--scenario NAME]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from sim.config import apply_scenario, load_config
from sim.engine import simulate
from sim.realdata import load_repo_layers
from sim.spread import NEIGHBOUR_OFFSETS, _fuel_spread_lookup, slope_factor, wind_factor
from sim.state import make_state
from sim.strategy import NoOpStrategy
from sim.weather import weather_at


def _ignition_prob_mean(state: dict, cfg: dict, t: int = 0) -> float:
    """Mean per-neighbour ignition probability over burnable cells at step t."""
    ws, wd, ms = state["weather"]["wind_speed"], state["weather"]["wind_dir_deg"], state["weather"]["moisture_scale"]
    sp = cfg["spread"]
    base = float(sp.get("base_prob", 0.1))
    mw = float(sp.get("moisture_weight", 0.0))
    ra = float(sp.get("risk_alpha", sp.get("risk_weight_alpha", 0.0)))
    pb = float(sp.get("prior_beta", 0.0))
    veg = np.asarray(state["vegetation"])
    fuel_lookup = _fuel_spread_lookup(cfg)
    fuel_sf = fuel_lookup[np.clip(veg, 0, len(fuel_lookup) - 1)]
    moist_eff = np.clip(np.asarray(state["moisture"]) * ms, 0.0, 1.0)
    cell_factor = (
        fuel_sf
        * np.clip(1.0 - mw * moist_eff, 0.0, 1.0)
        * (1.0 + ra * np.asarray(state["risk_map"]))
        * (1.0 + pb * np.asarray(state.get("spread_prior", 0.0)))
    )
    burnable = veg != 0
    total = np.zeros(veg.shape, dtype=np.float64)
    for dr, dc in NEIGHBOUR_OFFSETS:
        wf = wind_factor(state, cfg, ws, wd, dr, dc)
        sf = slope_factor(state, cfg, dr, dc)
        p = np.clip(base * cell_factor * wf * sf, 0.0, 1.0)
        total += p
    return float(total[burnable].mean() / len(NEIGHBOUR_OFFSETS))


def main() -> None:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", nargs="?", default=str(root / "config.yaml"))
    parser.add_argument("--scenario", default=None)
    args = parser.parse_args()

    cfg = apply_scenario(load_config(args.config), args.scenario)
    layers = load_repo_layers(cfg)
    if layers is None:
        print("repo_data is disabled; no real layers to diagnose.")
        return

    veg = layers["vegetation"]
    burnable = veg != 0
    n_burnable = int(burnable.sum())
    print(f"scenario                     : {args.scenario or 'default'}")
    print(f"burnable cells (fuel != 0)   : {n_burnable} of {veg.size}")
    print("fuel class distribution      :")
    for cls in range(5):
        cnt = int((veg == cls).sum())
        print(f"  class {cls}: {cnt}")

    n_steps = int(cfg["max_steps"])
    ws = np.array([weather_at(t, cfg)[0] for t in range(n_steps)])
    scales = np.array([weather_at(t, cfg)[2] for t in range(n_steps)])
    m_field = layers["moisture"]
    m_eff = m_field[None, :, :] * scales[:, None, None]
    prior = layers["spread_prior"]
    risk = layers["risk_map"]
    print(f"weather window used          : {cfg['weather'].get('window') or 'full series'}")
    print(f"moisture field min/mean/max  : {m_field.min():.4f} / {m_field.mean():.4f} / {m_field.max():.4f}")
    print(f"moisture_effective min/mean/max: {m_eff.min():.4f} / {m_eff.mean():.4f} / {m_eff.max():.4f}")
    print(f"wind_speed (window) min/mean/max: {ws.min():.4f} / {ws.mean():.4f} / {ws.max():.4f}")
    print(f"spread_prior min/mean/max    : {prior.min():.4f} / {prior.mean():.4f} / {prior.max():.4f}")
    print(f"risk_map min/mean/max        : {risk.min():.4f} / {risk.mean():.4f} / {risk.max():.4f}")

    state = make_state(cfg, seed=0)
    p_mean = _ignition_prob_mean(state, cfg)
    print(f"mean per-neighbour ignition p (burnable, t=0): {p_mean:.5f}")

    fractions = []
    burn_fracs = []
    contained = []
    for seed in range(30):
        st = make_state(cfg, seed=seed)
        res = simulate(st, NoOpStrategy(), seed=seed, cfg=cfg)
        fractions.append(res["burned_fraction"])
        burn_fracs.append(res["burned_area_cells"] / max(1, int((st["vegetation"] != 0).sum())))
        contained.append(
            int(res["containment_step"])
            if res["containment_step"] is not None
            else int(cfg["max_steps"])
        )
    f = np.asarray(burn_fracs)
    print("NoOp over 30 seeds (fraction of burnable cells):")
    print(f"  mean={f.mean():.4f} min={f.min():.4f} max={f.max():.4f} std={f.std():.4f}")
    print(f"  fraction of whole grid mean={np.mean(fractions):.4f}")
    print(f"  containment_step mean={np.mean(contained):.1f}")


if __name__ == "__main__":
    main()
