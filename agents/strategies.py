"""Dispatch strategies for suppression units (Role 3).

Deterministic given a seed: all randomness comes from the simulator.
Baseline: each idle unit goes to the nearest burning cell and suppresses it.
Optimised (each stage can be toggled from config / function flags):
    a) priority    - risk-priority dispatch via linear_sum_assignment
    b) firebreaks  - build firebreaks downwind of the front on high-risk,
                     high-slope, high-fuel cells
    c) replanning  - refresh targets every replan_interval steps; units keep
                     their targets between replans
Commitment and hysteresis (config agents.commitment / hysteresis /
replan_margin): a unit with a valid target keeps it unless the target is no
longer burning / needed, or (hysteresis) a new cell scores above
replan_margin * the current cell's score.
"""
from __future__ import annotations

import math
import numpy as np
from scipy.ndimage import binary_dilation
from scipy.optimize import linear_sum_assignment

from agents.layers import spread_threat
from agents.units import make_action

_NEIGHBOURS_8 = np.ones((3, 3), dtype=bool)


def _front_cells(state: dict) -> list[tuple[int, int]]:
    """Burning cells that touch at least one unburned, non-firebreak cell."""
    fire = state["fire"]
    free = ~fire & ~state["firebreak"]
    front = fire & binary_dilation(free, structure=_NEIGHBOURS_8)
    if not front.any():
        front = fire
    return [(int(r), int(c)) for r, c in np.argwhere(front)]


def _target_valid(target, state: dict) -> bool:
    """True if the target still needs the unit's action."""
    if target is None:
        return False
    kind, (row, col) = target
    if kind == "suppress":
        return bool(state["fire"][row, col])
    if kind == "firebreak":
        return not (
            state["firebreak"][row, col]
            or state["burned"][row, col]
            or state["fire"][row, col]
        )
    return False


def _nearest_burning_cell(state: dict, unit, exclude=None):
    """Closest burning cell, skipping excluded cells; ties by row, then col."""
    burning = np.argwhere(state["fire"])
    if len(burning) == 0:
        return None
    if exclude:
        keep = np.array([(int(r), int(c)) not in exclude for r, c in burning], dtype=bool)
        burning = burning[keep]
        if len(burning) == 0:
            return None
    dist = np.hypot(burning[:, 0] - unit.position[0], burning[:, 1] - unit.position[1])
    idx = int(np.lexsort((burning[:, 1], burning[:, 0], dist))[0])
    return (int(burning[idx, 0]), int(burning[idx, 1]))


class BaselineStrategy:
    """Nearest-burning-cell dispatch, re-decided every step."""

    name = "baseline"

    def __init__(self, config: dict):
        self.config = config

    def reset(self) -> None:
        pass

    def act(self, state: dict, units: list, layers: dict) -> list[dict]:
        radius = int(self.config["agents"]["suppress_radius"])
        actions = []
        for unit in units:
            if not unit.can_suppress():
                continue
            cell = _nearest_burning_cell(state, unit)
            if cell is None:
                continue
            if unit.chebyshev_to(cell) <= radius:
                actions.append(make_action(unit.unit_id, "suppress", cell))
            else:
                actions.append(make_action(unit.unit_id, "move_to", cell))
        return actions


def _firebreak_candidates(state: dict, layers: dict, config: dict,
                          exclude=None) -> list[tuple[tuple[int, int], float]]:
    """Unburned cells downwind of the front that are worth a firebreak.

    Returns (cell, score) sorted by score (high first), ties by row, col.
    Score = risk_map * (slope / max slope) * vegetation.
    """
    a = config["agents"]
    grid = int(a["grid_size"])
    wind = state.get("wind", {})
    dr, dc = float(wind.get("dr", 0.0)), float(wind.get("dc", 0.0))
    norm = math.hypot(dr, dc)
    if norm == 0:
        return []
    ur, uc = dr / norm, dc / norm
    dist = float(a["firebreak_distance"])

    fire, burned, firebreak = state["fire"], state["burned"], state["firebreak"]
    risk, slope, vegetation = layers["risk_map"], layers["slope"], layers["vegetation"]
    min_risk = float(a["firebreak_min_risk"])
    min_slope = float(a["firebreak_min_slope_deg"])
    min_veg = float(a["firebreak_min_vegetation"])
    slope_norm = slope / max(float(slope.max()), 1e-9)
    exclude = exclude or set()

    cells = set()
    for row, col in _front_cells(state):
        tr = int(round(row + dist * ur))
        tc = int(round(col + dist * uc))
        if not (0 <= tr < grid and 0 <= tc < grid):
            continue
        if (tr, tc) in exclude:
            continue
        if fire[tr, tc] or burned[tr, tc] or firebreak[tr, tc]:
            continue
        if risk[tr, tc] < min_risk or slope[tr, tc] < min_slope or vegetation[tr, tc] < min_veg:
            continue
        cells.add((tr, tc))

    scored = [
        (float(risk[cell] * slope_norm[cell] * vegetation[cell]), cell)
        for cell in cells
    ]
    scored.sort(key=lambda item: (-item[0], item[1][0], item[1][1]))
    return [(cell, score) for score, cell in scored]


class OptimisedStrategy:
    """Toggleable stages: priority dispatch, firebreaks, periodic replanning."""

    name = "optimised"

    def __init__(self, config: dict, priority: bool = False,
                 firebreaks: bool = False, replanning: bool = False):
        self.config = config
        self.priority = bool(priority)
        self.firebreaks = bool(firebreaks)
        self.replanning = bool(replanning)
        self.targets: dict[int, tuple[str, tuple[int, int]]] = {}
        self.last_plan_step = None

    def reset(self) -> None:
        self.targets = {}
        self.last_plan_step = None

    def act(self, state: dict, units: list, layers: dict) -> list[dict]:
        a = self.config["agents"]
        interval = int(a["replan_interval"]) if self.replanning else 1
        step = int(state["step"])
        need_plan = (
            interval <= 1
            or self.last_plan_step is None
            or step - self.last_plan_step >= interval
        )
        if need_plan:
            self.targets = self._plan(state, units, layers)
            self.last_plan_step = step

        # Fill units with no valid target: idle units, or units whose target
        # became invalid (gone or extinguished). Moving/suppressing units with
        # a valid target keep it. On non-replan steps nothing else is changed.
        targets = dict(self.targets)
        for unit in units:
            current = targets.get(unit.unit_id)
            if current is not None and _target_valid(current, state):
                continue
            targets[unit.unit_id] = None
            if not unit.can_suppress():
                continue
            cell = _nearest_burning_cell(state, unit)
            if cell is not None:
                targets[unit.unit_id] = ("suppress", cell)
        return self._actions_for_targets(state, units, targets)

    # -- planning --------------------------------------------------------
    def _plan(self, state: dict, units: list, layers: dict) -> dict:
        a = self.config["agents"]
        commitment = bool(a["commitment"])
        hysteresis = bool(a["hysteresis"])
        margin = float(a["replan_margin"])

        available = [unit for unit in units if unit.water > 0]
        fire_cells = _front_cells(state)
        risk = layers["risk_map"]
        threat = spread_threat(layers)

        # 1) Fresh proposal for every available unit. Free units take it;
        #    committed units use it only for the hysteresis check.
        proposal: dict[int, tuple[int, int]] = {}
        if fire_cells and available:
            if self.priority:
                proposal = self._hungarian(available, risk, threat, fire_cells)
            else:
                for unit in available:
                    cell = _nearest_burning_cell(state, unit)
                    if cell is not None:
                        proposal[unit.unit_id] = cell

        # 2) Keep valid burning-cell targets (commitment), unless hysteresis
        #    lets the unit switch. Firebreak targets are not burning cells, so
        #    they are re-decided on each plan and never lock a unit.
        targets: dict[int, tuple[str, tuple[int, int]]] = {}
        free_units = []
        locked_suppress: set[tuple[int, int]] = set()
        locked_firebreak: set[tuple[int, int]] = set()
        for unit in available:
            current = self.targets.get(unit.unit_id)
            if (not commitment or not _target_valid(current, state)
                    or current[0] != "suppress"):
                free_units.append(unit)
                continue
            kind, cell = current
            switch = False
            if hysteresis:
                proposed = proposal.get(unit.unit_id)
                if proposed is not None and proposed != cell:
                    current_score = risk[cell] * threat[cell] / unit.travel_time(cell)
                    new_score = (
                        risk[proposed] * threat[proposed] / unit.travel_time(proposed)
                    )
                    switch = new_score > margin * current_score
            if switch:
                free_units.append(unit)
            else:
                targets[unit.unit_id] = current
                locked_suppress.add(cell)

        # 3) Assign fresh targets to free units on cells not already locked.
        free_cells = [cell for cell in fire_cells if cell not in locked_suppress]
        still_free = []
        if free_cells and free_units:
            if self.priority:
                still_free = self._assign_priority(
                    free_units, risk, threat, free_cells, targets
                )
            else:
                assigned_ids = set()
                assigned_cells = set(locked_suppress)
                for unit in free_units:
                    cell = _nearest_burning_cell(state, unit, exclude=assigned_cells)
                    if cell is not None:
                        targets[unit.unit_id] = ("suppress", cell)
                        assigned_cells.add(cell)
                        assigned_ids.add(unit.unit_id)
                still_free = [u for u in free_units if u.unit_id not in assigned_ids]
        else:
            still_free = free_units

        # 4) Units not needed for suppression can build firebreaks.
        if self.firebreaks and still_free:
            self._assign_firebreaks(
                state, still_free, layers, targets, exclude=locked_firebreak
            )
        return targets

    @staticmethod
    def _hungarian(units: list, risk: np.ndarray, threat: np.ndarray,
                   fire_cells: list[tuple[int, int]]) -> dict[int, tuple[int, int]]:
        """score = risk_map * spread_threat / travel_time; one cell per unit."""
        score = np.zeros((len(units), len(fire_cells)), dtype=float)
        for i, unit in enumerate(units):
            for j, cell in enumerate(fire_cells):
                score[i, j] = risk[cell] * threat[cell] / unit.travel_time(cell)
        rows, cols = linear_sum_assignment(-score)
        return {units[i].unit_id: fire_cells[j] for i, j in zip(rows, cols)}

    def _assign_priority(self, units: list, risk: np.ndarray, threat: np.ndarray,
                         fire_cells: list[tuple[int, int]], targets: dict) -> list:
        """Assign free units; return the units that got no cell."""
        if not units:
            return []
        assigned = self._hungarian(units, risk, threat, fire_cells)
        for uid, cell in assigned.items():
            targets[uid] = ("suppress", cell)
        return [unit for unit in units if unit.unit_id not in assigned]

    def _assign_firebreaks(self, state: dict, units: list, layers: dict,
                           targets: dict, exclude=None) -> list:
        """Assign up to firebreaks_per_step units to the best downwind cells."""
        a = self.config["agents"]
        candidates = _firebreak_candidates(state, layers, self.config, exclude=exclude)
        if not candidates:
            return units
        count = min(int(a["firebreaks_per_step"]), len(candidates), len(units))
        chosen = [cell for cell, _ in candidates[:count]]
        cost = np.array(
            [[unit.distance_to(cell) for cell in chosen] for unit in units],
            dtype=float,
        )
        rows, cols = linear_sum_assignment(cost)
        used = set()
        for i, j in zip(rows, cols):
            targets[units[i].unit_id] = ("firebreak", chosen[j])
            used.add(units[i].unit_id)
        return [unit for unit in units if unit.unit_id not in used]

    # -- acting on the current targets -----------------------------------
    def _actions_for_targets(self, state: dict, units: list,
                             targets: dict | None = None) -> list[dict]:
        a = self.config["agents"]
        radius = int(a["suppress_radius"])
        firebreak_cost = int(a["firebreak_cost"])
        targets = self.targets if targets is None else targets
        actions = []
        for unit in units:
            target = targets.get(unit.unit_id)
            if target is None:
                continue
            kind, cell = target
            row, col = cell
            if kind == "suppress":
                if not state["fire"][row, col] or not unit.can_suppress():
                    continue
                if unit.chebyshev_to(cell) <= radius:
                    actions.append(make_action(unit.unit_id, "suppress", cell))
                else:
                    actions.append(make_action(unit.unit_id, "move_to", cell))
            elif kind == "firebreak":
                if (state["firebreak"][row, col] or state["burned"][row, col]
                        or state["fire"][row, col] or unit.water < firebreak_cost):
                    continue
                if unit.position == cell:
                    actions.append(make_action(unit.unit_id, "build_firebreak", cell))
                else:
                    actions.append(make_action(unit.unit_id, "move_to", cell))
        return actions


def make_strategy(config: dict, priority: bool = False,
                  firebreaks: bool = False, replanning: bool = False):
    """Baseline if no stage is enabled, else the optimised strategy."""
    if not (priority or firebreaks or replanning):
        return BaselineStrategy(config)
    return OptimisedStrategy(
        config, priority=priority, firebreaks=firebreaks, replanning=replanning
    )
