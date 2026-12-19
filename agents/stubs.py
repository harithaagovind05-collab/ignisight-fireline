"""Stub layers and stub fire simulator for Role 3 (agents & optimisation).

Use these until the real data/ML layers and the real simulator exist.
Swap-in: set `agents.use_stub: false` in config.yaml and plug the real
simulator into run_experiments.get_simulator().

Agreed interface contract
-------------------------
Grid: 64x64, row = y, col = x. Cell = (row, col).
Layers dict (from agents.layers.load_layers or make_stub_layers):
    risk_map, elevation, slope, vegetation, moisture -> float arrays (64, 64)
Fire state dict:
    "fire"      : (64, 64) bool   - cells burning now
    "burned"    : (64, 64) bool   - cells burned at least once
    "firebreak" : (64, 64) bool   - cells that cannot burn
    "step"      : int             - steps done so far
    "wind"      : {"speed": float, "dr": float, "dc": float} - downwind unit vector
Action: {"unit_id": int, "type": "move_to"|"suppress"|"build_firebreak", "cell": (row, col)}
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter

from agents.layers import spread_threat, validate_layers
from agents.units import make_action, make_units

_NEIGHBOURS_8 = np.ones((3, 3), dtype=bool)


def make_stub_layers(config: dict, seed: int = 0) -> dict:
    """Fake smooth-noise layers with the real names, shapes and ranges."""
    a = config["agents"]
    grid = int(a["grid_size"])
    sigma = float(a["stub"]["smooth_sigma"])
    rng = np.random.default_rng(seed)

    def smooth(lo: float, hi: float) -> np.ndarray:
        field = gaussian_filter(rng.standard_normal((grid, grid)), sigma=sigma, mode="wrap")
        field = (field - field.min()) / (field.max() - field.min() + 1e-12)
        return lo + (hi - lo) * field

    elevation = smooth(0.0, 1500.0)
    slope = smooth(0.0, 45.0)
    vegetation = smooth(0.0, 1.0)
    moisture = smooth(0.0, 1.0)
    risk_map = np.clip(
        0.5 * vegetation + 0.3 * (1.0 - moisture) + 0.2 * (slope / 45.0),
        0.0,
        1.0,
    )
    layers = {
        "risk_map": risk_map,
        "elevation": elevation,
        "slope": slope,
        "vegetation": vegetation,
        "moisture": moisture,
    }
    return validate_layers(layers, grid)


def make_initial_state(config: dict, layers: dict) -> dict:
    """Fire state at step 0: a small circle of fire at the grid centre."""
    a = config["agents"]
    grid = int(a["grid_size"])
    centre = grid // 2
    radius = int(a["stub"]["initial_fire_radius"])

    rows, cols = np.ogrid[:grid, :grid]
    inside = (rows - centre) ** 2 + (cols - centre) ** 2 <= radius ** 2
    fire = inside.astype(bool)
    burned = fire.copy()

    dr, dc = float(a["stub"]["wind_dr"]), float(a["stub"]["wind_dc"])
    norm = float(np.hypot(dr, dc))
    if norm > 0:
        dr, dc = dr / norm, dc / norm
    else:
        dr, dc = 0.0, 0.0
    wind = {"speed": float(a["stub"]["wind_speed"]), "dr": dr, "dc": dc}

    return {
        "fire": fire,
        "burned": burned,
        "firebreak": np.zeros((grid, grid), dtype=bool),
        "step": 0,
        "wind": wind,
    }


def apply_actions(state: dict, actions: list[dict], units: list, config: dict) -> dict:
    """Reference effect handler: move units, suppress fire, build firebreaks.

    Returns counts: moves (cells travelled), suppress, firebreak, water_used.
    """
    a = config["agents"]
    grid = int(a["grid_size"])
    radius = int(a["suppress_radius"])
    stats = {"moves": 0.0, "suppress": 0, "firebreak": 0, "water_used": 0}
    by_id = {unit.unit_id: unit for unit in units}

    for action in actions:
        action_type = action.get("type")
        unit_id = action.get("unit_id")
        if unit_id not in by_id:
            raise ValueError(f"Action for unknown unit_id: {unit_id!r}")
        unit = by_id[unit_id]
        row, col = (int(action["cell"][0]), int(action["cell"][1]))

        if action_type == "move_to":
            stats["moves"] += unit.move_toward((row, col), grid)
        elif action_type == "suppress":
            if not (0 <= row < grid and 0 <= col < grid):
                continue
            if not unit.can_suppress():
                continue
            if unit.chebyshev_to((row, col)) > radius:
                continue
            if not state["fire"][row, col] or state["firebreak"][row, col]:
                continue
            state["fire"][row, col] = False
            unit.start_suppress(config)
            stats["suppress"] += 1
            stats["water_used"] += int(a["suppress_cost"])
        elif action_type == "build_firebreak":
            if not (0 <= row < grid and 0 <= col < grid):
                continue
            if unit.water < int(a["firebreak_cost"]):
                continue
            if unit.position != (row, col):
                continue
            if state["firebreak"][row, col] or state["burned"][row, col]:
                continue
            state["firebreak"][row, col] = True
            unit.start_firebreak(config)
            stats["firebreak"] += 1
            stats["water_used"] += int(a["firebreak_cost"])
        else:
            raise ValueError(f"Unknown action type: {action_type!r}")
    return stats


def step_fire(state: dict, layers: dict, rng: np.random.Generator, config: dict) -> int:
    """Grow the fire one step: a noisy circle around the front, pushed downwind.

    Returns the number of cells that ignited.
    """
    a = config["agents"]
    stub = a["stub"]
    fire = state["fire"]
    if not fire.any():
        state["step"] += 1
        return 0

    # Cells next to a burning cell that are not burned, burning or firebreak.
    candidates = (
        binary_dilation(fire, structure=_NEIGHBOURS_8)
        & ~fire
        & ~state["firebreak"]
        & ~state["burned"]
    )

    prob = float(stub["spread_prob"]) * layers["risk_map"] * (0.5 + 0.5 * spread_threat(layers))

    # Downwind bias: cells one wind step from a burning cell burn more easily.
    wind = state["wind"]
    shift_r = int(round(wind["dr"]))
    shift_c = int(round(wind["dc"]))
    if shift_r or shift_c:
        downwind = np.zeros_like(fire)
        downwind[max(shift_r, 0):, max(shift_c, 0):] = state["fire"][
            max(-shift_r, 0):fire.shape[0] - max(shift_r, 0),
            max(-shift_c, 0):fire.shape[1] - max(shift_c, 0),
        ]
        prob = prob * (1.0 + wind["speed"] * downwind)

    ignite = candidates & (rng.random(fire.shape) < np.clip(prob, 0.0, 1.0))
    state["fire"] = fire | ignite
    state["burned"] = state["burned"] | ignite
    state["step"] += 1
    return int(ignite.sum())


def run_episode(strategy, layers: dict, config: dict, seed: int) -> dict:
    """Run one episode on the stub simulator and return metrics."""
    a = config["agents"]
    max_steps = int(a["max_steps"])
    rng = np.random.default_rng(seed)
    state = make_initial_state(config, layers)
    units = make_units(config)
    strategy.reset()

    totals = {"distance_travelled": 0.0, "suppress": 0, "firebreak": 0}
    contained = False
    containment_time = max_steps

    if not state["fire"].any():
        contained, containment_time = True, 0

    for step in range(1, max_steps + 1):
        if contained:
            break
        actions = strategy.act(state, units, layers)
        stats = apply_actions(state, actions, units, config)
        totals["distance_travelled"] += stats["moves"]
        totals["suppress"] += stats["suppress"]
        totals["firebreak"] += stats["firebreak"]
        for unit in units:
            unit.end_step(config)
        step_fire(state, layers, rng, config)
        if not state["fire"].any():
            contained, containment_time = True, step
            break

    return {
        "burned_area": int(state["burned"].sum()),
        "containment_time": int(containment_time),
        "contained": bool(contained),
        "resources_used": int(totals["suppress"] + totals["firebreak"]),
        "distance_travelled": round(float(totals["distance_travelled"]), 3),
    }
