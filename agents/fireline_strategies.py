"""Strategies for the real FIRELINE simulator (Role 3).

A strategy takes the simulator config in its constructor. ``act(state, t)``
only reads ``state`` and returns orders in the FIRELINE format::

    {"orders": [{"unit_id": "u1", "target": (r, c), "action": "suppress"}]}

The simulator owns movement, cooldown and action effects.
"""
from __future__ import annotations

import numpy as np

from fireline.sim.state import BURNING
from fireline.sim.strategy import BaseStrategy


class BaselineFirelineStrategy(BaseStrategy):
    """Nearest-burning-cell baseline for the FIRELINE simulator.

    Each ready unit goes to its nearest burning cell (fire_state == 1) that
    no other unit has claimed this step. Units with cooldown get a hold order
    with no target. Targets are chosen deterministically: ties break by
    distance, then row, then col.
    """

    name = "baseline"

    def __init__(self, cfg: dict, suppress_radius: float | None = None):
        self.cfg = cfg
        if suppress_radius is None:
            actions = cfg.get("actions") or {}
            agents = cfg.get("agents") or {}
            suppress_radius = actions.get(
                "suppress_radius", agents.get("suppress_radius", 1.5)
            )
        self.suppress_radius = float(suppress_radius)

    def reset(self) -> None:
        pass

    @staticmethod
    def _nearest_burning(fire_state, pos, taken):
        """Nearest untaken cell with code 1; ties by (distance, row, col)."""
        rows, cols = np.nonzero(fire_state == BURNING)
        if rows.size == 0:
            return None
        keep = np.array(
            [(int(r), int(c)) not in taken for r, c in zip(rows, cols)],
            dtype=bool,
        )
        if not keep.any():
            return None
        rows, cols = rows[keep], cols[keep]
        pr, pc = int(pos[0]), int(pos[1])
        dist = np.hypot(rows - pr, cols - pc)
        idx = int(np.lexsort((cols, rows, dist))[0])
        return (int(rows[idx]), int(cols[idx]))

    def act(self, state: dict, t: int) -> dict:
        fire_state = state["fire_state"]
        units = state.get("units", []) or []
        orders = []
        taken: set[tuple[int, int]] = set()

        for unit in units:
            uid = unit["id"]
            if int(unit.get("cooldown_remaining", 0)) > 0:
                orders.append({"unit_id": uid, "target": None, "action": "hold"})
                continue

            pos = (int(unit["pos"][0]), int(unit["pos"][1]))
            cell = self._nearest_burning(fire_state, pos, taken)
            if cell is None:
                orders.append({"unit_id": uid, "target": None, "action": "hold"})
                continue

            taken.add(cell)
            row, col = cell
            in_range = max(abs(pos[0] - row), abs(pos[1] - col)) <= self.suppress_radius
            action = "suppress" if in_range else "hold"
            orders.append({"unit_id": uid, "target": cell, "action": action})

        return {"orders": orders}
