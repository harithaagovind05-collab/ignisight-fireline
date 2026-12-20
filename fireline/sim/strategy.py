"""Strategy hook: objects that decide firefighting orders each step."""

from __future__ import annotations

import numpy as np

from .state import BURNING


class BaseStrategy:
    """Base class for firefighting strategies.

    Subclass this and override :meth:`act`. The engine calls :meth:`act`
    once per step with a deep copy of the state (safe to read, useless to
    change) and the current step number ``t``.

    The engine executes all movement, cooldown and actions. The strategy
    only returns orders in this format::

        {
            "orders": [
                {"unit_id": "u1", "target": (r, c), "action": "suppress"},
                {"unit_id": "u2", "target": (r, c), "action": "firebreak"},
                {"unit_id": "u3", "target": (r, c), "action": "hold"},
            ],
            "debug": ...,   # optional, passed through to actions_log
        }

    ``action`` is ``"suppress"``, ``"firebreak"`` or ``"hold"``.
    """

    def act(self, state: dict, t: int) -> dict:
        """Return orders for step ``t`` (empty orders = all units stay)."""
        return {"orders": []}


class NoOpStrategy(BaseStrategy):
    """Strategy that gives no orders. Good for tests and baseline runs."""

    def act(self, state: dict, t: int) -> dict:
        return {"orders": []}


class NearestBurningStrategy(BaseStrategy):
    """Reference strategy: each unit targets its nearest burning cell to suppress.

    This is a test fixture only; the Agents lead writes the real strategies.
    """

    def act(self, state: dict, t: int) -> dict:
        burning = np.argwhere(state["fire_state"] == BURNING)
        orders = []
        if burning.size > 0:
            for unit in state.get("units", []) or []:
                ur, uc = unit["pos"]
                d2 = (burning[:, 0] - ur) ** 2 + (burning[:, 1] - uc) ** 2
                idx = int(np.argmin(d2))  # argwhere is row-major -> ties deterministic
                r, c = int(burning[idx, 0]), int(burning[idx, 1])
                orders.append(
                    {"unit_id": unit["id"], "target": (r, c), "action": "suppress"}
                )
        return {"orders": orders}
