"""Firefighting units: path finding, movement, cooldown and actions.

The engine calls :func:`execute_units` once per step. Strategies only send
orders; this module validates them and moves/acts for each unit.
"""

from __future__ import annotations

import heapq
import math

import numpy as np

from .state import BURNING, SUPPRESSED, UNBURNT

_NEIGHBOURS8 = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1),
)
_SQRT2 = math.sqrt(2.0)
VALID_ACTIONS = ("suppress", "firebreak", "hold")


def _octile(r: int, c: int, tr: int, tc: int) -> float:
    dr = abs(r - tr)
    dc = abs(c - tc)
    return min(dr, dc) * _SQRT2 + (max(dr, dc) - min(dr, dc))


def _reconstruct(parent: dict, goal: tuple, start: tuple) -> list[tuple]:
    path = [goal]
    cur = goal
    while cur != start:
        cur = parent[cur]
        path.append(cur)
    path.reverse()
    return path


def _find_path(start: tuple, target: tuple, fire_state: np.ndarray):
    """A* path (8-connected, diagonal cost sqrt(2)) avoiding burning cells.

    Goal is ``target`` if it is not burning, else any non-burning cell
    within one cell (Chebyshev) of ``target``. Returns list of cells from
    start to goal, or None if no path exists.
    """
    n0, n1 = fire_state.shape
    tr, tc = target
    blocked = fire_state == BURNING
    goal_is_target = not bool(blocked[tr, tc])
    sr, sc = start

    if goal_is_target and start == target:
        return [start]
    if not goal_is_target and max(abs(sr - tr), abs(sc - tc)) <= 1:
        return [start]

    g = np.full((n0, n1), np.inf, dtype=np.float64)
    parent: dict = {}
    g[sr, sc] = 0.0
    heap = [(_octile(sr, sc, tr, tc), 0.0, sr, sc)]

    while heap:
        _f, cost, r, c = heapq.heappop(heap)
        if cost > g[r, c]:
            continue
        if goal_is_target:
            if (r, c) == (tr, tc):
                return _reconstruct(parent, (r, c), start)
        else:
            if not blocked[r, c] and max(abs(r - tr), abs(c - tc)) <= 1:
                return _reconstruct(parent, (r, c), start)

        for dr, dc in _NEIGHBOURS8:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < n0 and 0 <= nc < n1):
                continue
            if blocked[nr, nc]:
                continue
            step = _SQRT2 if (dr != 0 and dc != 0) else 1.0
            ng = cost + step
            if ng < g[nr, nc]:
                g[nr, nc] = ng
                parent[(nr, nc)] = (r, c)
                heapq.heappush(heap, (ng + _octile(nr, nc, tr, tc), ng, nr, nc))
    return None


def _move_toward(pos: tuple, target: tuple, fire_state: np.ndarray,
                 speed: float) -> tuple[tuple, float]:
    """Move up to ``speed`` path cells toward target. Returns (new_pos, dist)."""
    if max(abs(pos[0] - target[0]), abs(pos[1] - target[1])) <= 1:
        return pos, 0.0
    budget = int(math.floor(speed + 1e-9))
    if budget <= 0:
        return pos, 0.0
    path = _find_path(pos, target, fire_state)
    if path is None or len(path) < 2:
        return pos, 0.0
    moved = min(budget, len(path) - 1)
    dist = 0.0
    prev = pos
    for i in range(1, moved + 1):
        nr, nc = path[i]
        dist += math.hypot(nr - prev[0], nc - prev[1])
        prev = (nr, nc)
    return prev, dist


def _execute_suppress(fire_state, burn_timer, target, radius, capacity) -> int:
    if capacity <= 0:
        return 0
    rr, cc = np.nonzero(fire_state == BURNING)
    if rr.size == 0:
        return 0
    d = np.hypot(rr - target[0], cc - target[1])
    within = np.nonzero(d <= radius)[0]
    if within.size == 0:
        return 0
    order = within[np.argsort(d[within], kind="stable")]
    chosen = order[:capacity]
    rows, cols = rr[chosen], cc[chosen]
    fire_state[rows, cols] = SUPPRESSED
    burn_timer[rows, cols] = 0
    return int(chosen.size)


def _execute_firebreak(fire_state, burn_timer, target, wind_dir_deg,
                       length, capacity) -> int:
    if capacity <= 0 or length <= 0:
        return 0
    n0, n1 = fire_state.shape
    downwind = (float(wind_dir_deg) + 180.0) % 360.0
    perp = math.radians(downwind + 90.0)
    step_r = -math.cos(perp)
    step_c = math.sin(perp)
    tr, tc = target

    line: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for k in range(0, int(length) + 3):
        ks = (0,) if k == 0 else (k, -k)
        for kk in ks:
            rr = int(round(tr + kk * step_r))
            cc = int(round(tc + kk * step_c))
            if 0 <= rr < n0 and 0 <= cc < n1 and (rr, cc) not in seen:
                seen.add((rr, cc))
                line.append((rr, cc))
                if len(line) >= length:
                    break
        if len(line) >= length:
            break

    treated = 0
    for rr, cc in line:
        if treated >= capacity:
            break
        if fire_state[rr, cc] == UNBURNT:
            fire_state[rr, cc] = SUPPRESSED
            burn_timer[rr, cc] = 0
            treated += 1
    return treated


def execute_units(state: dict, cfg: dict, action: dict, weather: dict) -> dict:
    """Execute one step of unit cooldown, movement and actions.

    Order rules per unit:
      a) cooldown_remaining > 0 -> decrement, stay, no action.
      b) else move along a shortest path (8-connected, diagonals sqrt(2)),
         at most ``speed`` cells, never entering a burning cell.
      c) if within 1 cell (Chebyshev) of target and action != hold, execute
         the action and set the cooldown.

    Invalid orders (unknown unit, out-of-bounds target, unknown action) are
    ignored and returned in ``rejected_orders``.

    Args:
        state: Working state dict (modified: units and fire_state).
        cfg: Config dict.
        action: Raw strategy action dict (uses key ``"orders"``).
        weather: Weather dict at this step (for wind direction).

    Returns:
        {"rejected_orders": [...], "events": [...]}

    ``events`` has one dict per unit per call (same order as ``units``):
    ``unit_id``, ``kind`` ("move", "suppress", "firebreak" or "idle"),
    ``from``, ``to``, ``target`` ([row, col] or None), ``distance_cells`` and
    ``cells_treated``. A unit can move and act in the same step; then ``kind``
    is the action and ``from`` != ``to``.
    """
    fire_state = state["fire_state"]
    burn_timer = state["burn_timer"]
    n0, n1 = fire_state.shape
    actions_cfg = cfg.get("actions", {}) or {}
    suppress_radius = float(actions_cfg.get("suppress_radius", 1.5))
    firebreak_length = int(actions_cfg.get("firebreak_length", 9))
    fb_extra = int(actions_cfg.get("firebreak_cooldown_extra", 0))
    wind_dir = float(weather.get("wind_dir_deg", 0.0))

    units = state.get("units", []) or []
    unit_by_id = {u["id"]: u for u in units}
    rejected: list[dict] = []
    order_map: dict = {}

    raw_orders = action.get("orders", []) if isinstance(action, dict) else []
    for order in raw_orders or []:
        if not isinstance(order, dict):
            rejected.append({"order": order, "reason": "order is not a dict"})
            continue
        uid = order.get("unit_id")
        if uid not in unit_by_id:
            rejected.append({"order": order, "reason": "unknown unit_id"})
            continue
        target = order.get("target")
        if not isinstance(target, (list, tuple)) or len(target) != 2:
            rejected.append({"order": order, "reason": "invalid target"})
            continue
        try:
            tr, tc = int(target[0]), int(target[1])
        except (TypeError, ValueError):
            rejected.append({"order": order, "reason": "invalid target"})
            continue
        if not (0 <= tr < n0 and 0 <= tc < n1):
            rejected.append({"order": order, "reason": "target out of bounds"})
            continue
        act = order.get("action", "hold")
        if act not in VALID_ACTIONS:
            rejected.append({"order": order, "reason": "unknown action"})
            continue
        order_map[uid] = {"target": (tr, tc), "action": act}

    events: list[dict] = []
    for unit in units:
        start = (int(unit["pos"][0]), int(unit["pos"][1]))

        def _event(kind: str, target=None, distance_cells: float = 0.0,
                   cells_treated: int = 0) -> None:
            events.append({
                "unit_id": unit["id"],
                "kind": kind,
                "from": [start[0], start[1]],
                "to": [int(unit["pos"][0]), int(unit["pos"][1])],
                "target": None if target is None else [int(target[0]), int(target[1])],
                "distance_cells": float(distance_cells),
                "cells_treated": int(cells_treated),
            })

        if unit["cooldown_remaining"] > 0:
            unit["cooldown_remaining"] -= 1
            _event("idle")
            continue
        order = order_map.get(unit["id"])
        if order is None:
            _event("idle")
            continue
        target = order["target"]
        act = order["action"]
        new_pos, moved = _move_toward(
            tuple(unit["pos"]), target, fire_state, float(unit["speed"])
        )
        unit["pos"] = (int(new_pos[0]), int(new_pos[1]))
        unit["distance_travelled"] += float(moved)
        kind = "move" if moved > 0.0 else "idle"
        treated = 0
        if act != "hold" and max(
            abs(unit["pos"][0] - target[0]), abs(unit["pos"][1] - target[1])
        ) <= 1:
            if act == "suppress":
                treated = _execute_suppress(
                    fire_state, burn_timer, target, suppress_radius, int(unit["capacity"])
                )
                unit["resources_used"] += treated
                unit["cooldown_remaining"] = int(unit["cooldown"])
                kind = "suppress"
            elif act == "firebreak":
                treated = _execute_firebreak(
                    fire_state, burn_timer, target, wind_dir,
                    firebreak_length, int(unit["capacity"]),
                )
                unit["resources_used"] += treated
                unit["cooldown_remaining"] = int(unit["cooldown"]) + fb_extra
                kind = "firebreak"
        _event(kind, target=target, distance_cells=float(moved), cells_treated=treated)

    return {"rejected_orders": rejected, "events": events}

    return {"rejected_orders": rejected}
