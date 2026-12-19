"""Unit model and action request helpers (Role 3).

Grid convention: row = y, col = x. Cell = (row, col) tuple of ints.
Actions are plain dicts:
    {"unit_id": int, "type": "move_to" | "suppress" | "build_firebreak", "cell": (row, col)}
Units never edit the fire state. They only return action requests.
The simulator applies requests through apply_actions(state, actions, ...).
"""
from __future__ import annotations

import math

STATUSES = ("idle", "moving", "suppressing", "refilling")
ACTION_TYPES = ("move_to", "suppress", "build_firebreak")


def make_action(unit_id: int, action_type: str, cell) -> dict:
    """Build one action request dict."""
    if action_type not in ACTION_TYPES:
        raise ValueError(f"Unknown action type: {action_type!r}. Allowed: {ACTION_TYPES}")
    row, col = int(cell[0]), int(cell[1])
    return {"unit_id": int(unit_id), "type": action_type, "cell": (row, col)}


def unit_start_cells(config: dict) -> list[tuple[int, int]]:
    """Starting cells from config: a vertical line from unit_start_base."""
    a = config["agents"]
    base_r, base_c = a["unit_start_base"]
    spacing = int(a["unit_start_spacing"])
    grid = int(a["grid_size"])
    cells = []
    for i in range(int(a["unit_count"])):
        row = min(max(int(base_r) + spacing * i, 0), grid - 1)
        col = min(max(int(base_c), 0), grid - 1)
        cells.append((row, col))
    return cells


def make_units(config: dict) -> list["Unit"]:
    """Create the configured number of units at their starting cells."""
    a = config["agents"]
    return [
        Unit(i, cell, a["speed_cells_per_step"], a["water_capacity"])
        for i, cell in enumerate(unit_start_cells(config))
    ]


class Unit:
    """One suppression unit. Its position always stays inside the grid."""

    def __init__(self, unit_id: int, position, speed: int, capacity: int):
        self.unit_id = int(unit_id)
        self.position = (int(position[0]), int(position[1]))
        self.speed = int(speed)
        self.capacity = int(capacity)
        self.water = int(capacity)
        self.cooldown = 0
        self.status = "idle"

    # -- queries ---------------------------------------------------------
    def can_suppress(self) -> bool:
        return self.water > 0 and self.cooldown == 0

    def distance_to(self, cell) -> float:
        return math.hypot(cell[0] - self.position[0], cell[1] - self.position[1])

    def travel_time(self, cell) -> float:
        """Estimated steps to reach a cell (never zero)."""
        return max(1.0, self.distance_to(cell)) / max(self.speed, 1)

    def chebyshev_to(self, cell) -> int:
        """Grid distance in cells (diagonal move counts as one cell)."""
        return max(abs(cell[0] - self.position[0]), abs(cell[1] - self.position[1]))

    # -- effects applied by the simulator --------------------------------
    def move_toward(self, cell, grid_size: int) -> float:
        """Move up to speed cells toward cell, clamped to the grid. Returns distance moved."""
        target = (min(max(int(cell[0]), 0), grid_size - 1),
                  min(max(int(cell[1]), 0), grid_size - 1))
        row, col = self.position
        dr, dc = target[0] - row, target[1] - col
        steps = max(abs(dr), abs(dc))
        if steps == 0:
            self.status = "idle"
            return 0.0
        if steps <= self.speed:
            new_row, new_col = target
        else:
            new_row = row + int(round(self.speed * dr / steps))
            new_col = col + int(round(self.speed * dc / steps))
            if (new_row, new_col) == (row, col):
                # Step at least one cell along the longer axis.
                if abs(dr) >= abs(dc) and dr != 0:
                    new_row += 1 if dr > 0 else -1
                else:
                    new_col += 1 if dc > 0 else -1
        new_row = min(max(new_row, 0), grid_size - 1)
        new_col = min(max(new_col, 0), grid_size - 1)
        moved = math.hypot(new_row - row, new_col - col)
        self.position = (new_row, new_col)
        self.status = "moving" if self.position != target else "idle"
        return moved

    def start_suppress(self, config: dict) -> None:
        """Spend water and start the cooldown timer."""
        a = config["agents"]
        self.water -= int(a["suppress_cost"])
        # +1 so that cooldown_steps full steps are blocked after the decrement in end_step.
        self.cooldown = int(a["cooldown_steps"]) + 1
        self.status = "suppressing"

    def start_firebreak(self, config: dict) -> None:
        """Spend water to build a firebreak. No cooldown."""
        a = config["agents"]
        self.water -= int(a["firebreak_cost"])
        self.status = "suppressing"

    def end_step(self, config: dict) -> None:
        """Tick cooldown, refill water when not acting, and refresh idle status."""
        a = config["agents"]
        if self.cooldown > 0:
            self.cooldown -= 1
        if self.status == "suppressing":
            self.status = "refilling" if self.water <= 0 else "idle"
        if self.status != "suppressing" and self.water < self.capacity:
            self.water = min(self.capacity, self.water + int(a["refill_per_step"]))
            if self.water < self.capacity:
                self.status = "refilling"
        if self.status == "refilling" and self.water >= self.capacity:
            self.status = "idle"
