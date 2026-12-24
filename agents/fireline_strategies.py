"""Strategies for the real FIRELINE simulator (Role 3).

A strategy takes the simulator config in its constructor. ``act(state, t)``
only reads ``state`` and returns orders in the FIRELINE format::

    {"orders": [{"unit_id": "u1", "target": (r, c), "action": "suppress"}]}

The simulator owns movement, cooldown and action effects.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import binary_dilation
from scipy.optimize import linear_sum_assignment

from agents.layers import load_spread_prior
from fireline.sim.spread import NEIGHBOUR_OFFSETS, slope_factor, wind_factor
from fireline.sim.state import BURNING, UNBURNT
from fireline.sim.strategy import BaseStrategy

#: Axis 0 order of models/spread_prior.npy (see src/ml/spread_prior.py).
PRIOR_DIRECTION_NAMES = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")

#: Compass direction name -> (dr, dc) spread offset in (row, col) space.
SPREAD_DIRECTION_OFFSETS = {
    "N": (-1, 0),
    "NE": (-1, 1),
    "E": (0, 1),
    "SE": (1, 1),
    "S": (1, 0),
    "SW": (1, -1),
    "W": (0, -1),
    "NW": (-1, -1),
}


def downwind_bearing(wind_dir_deg: float) -> float:
    """Bearing the fire is pushed toward (wind direction is FROM)."""
    return (float(wind_dir_deg) + 180.0) % 360.0


def spread_prior_by_offset(prior_3d) -> dict[tuple[int, int], np.ndarray]:
    """Map (8, n, n) prior axis 0 to NEIGHBOUR_OFFSETS by direction name."""
    arr = np.asarray(prior_3d, dtype=float)
    if arr.ndim != 3 or arr.shape[0] != 8:
        raise ValueError(f"spread_prior must have shape (8, n, n), got {arr.shape}")
    index_by_name = {name: i for i, name in enumerate(PRIOR_DIRECTION_NAMES)}
    offset_to_name = {offset: name for name, offset in SPREAD_DIRECTION_OFFSETS.items()}
    return {
        offset: arr[index_by_name[offset_to_name[offset]]]
        for offset in NEIGHBOUR_OFFSETS
    }


def _front_burning_cells(fire_state) -> list[tuple[int, int]]:
    """Burning cells (code 1) that touch an unburnt cell; fallback all burning."""
    burning = fire_state == BURNING
    if not burning.any():
        return []
    unburnt = fire_state == UNBURNT
    near_unburnt = binary_dilation(unburnt, structure=np.ones((3, 3), dtype=bool))
    front = burning & near_unburnt
    if not front.any():
        front = burning
    return [(int(r), int(c)) for r, c in np.argwhere(front)]


def _fuel_factor(state: dict, cfg: dict, shape) -> np.ndarray:
    """Normalised fuel spread factor from state vegetation via fuel_table.

    State vegetation can be fuel class 0-4 (int, or integer-valued floats > 1)
    or vegetation density 0-1 (float). Density is converted to fuel class
    first; raw density is never used as a fuel class.
    """
    veg = np.asarray(state.get("vegetation", np.zeros(shape, dtype=int)))
    if np.issubdtype(veg.dtype, np.integer):
        fuel_classes = veg.astype(int)
    else:
        vegf = veg.astype(float)
        integer_values = np.isfinite(vegf).all() and np.allclose(vegf, np.round(vegf))
        if integer_values and (vegf.size == 0 or float(vegf.max()) > 1.0):
            fuel_classes = np.rint(vegf).astype(int)
        else:
            density = np.clip(vegf, 0.0, 1.0)
            fuel_classes = np.zeros(density.shape, dtype=int)
            fuel_classes[(density >= 0.10) & (density < 0.50)] = 4
            fuel_classes[(density >= 0.50) & (density < 0.70)] = 1
            fuel_classes[(density >= 0.70) & (density < 0.95)] = 3
            fuel_classes[density >= 0.95] = 2

    table = cfg.get("fuel_table") or {}
    if not table:
        return np.where(fuel_classes != 0, 1.0, 0.0).astype(float)
    max_cls = max(int(k) for k in table)
    lookup = np.zeros(max_cls + 1, dtype=float)
    for cls, row in table.items():
        lookup[int(cls)] = float(row.get("spread_factor", 0.0))
    raw = lookup[np.clip(fuel_classes, 0, max_cls)]
    max_value = float(lookup.max())
    if max_value <= 0.0:
        return np.zeros_like(raw)
    return np.clip(raw / max_value, 0.0, 1.0)


class BaselineFirelineStrategy(BaseStrategy):
    """Nearest-burning-cell baseline for the FIRELINE simulator.

    Each ready unit gets its nearest burning cell (fire_state == 1). Repeats
    are allowed: multiple units can target the same cell. This is the same
    target rule as ``NearestBurningStrategy`` (row-major tie-break). Orders
    always use action ``suppress``: the simulator moves the unit and acts in
    the same step when it reaches the target. Units with cooldown get a hold
    order with no target.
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
    def _nearest_burning(fire_state, pos):
        """Nearest cell with code 1; row-major tie-break like the fixture."""
        burning = np.argwhere(fire_state == BURNING)
        if burning.size == 0:
            return None
        pr, pc = int(pos[0]), int(pos[1])
        dist2 = (burning[:, 0] - pr) ** 2 + (burning[:, 1] - pc) ** 2
        idx = int(np.argmin(dist2))
        return (int(burning[idx, 0]), int(burning[idx, 1]))

    def act(self, state: dict, t: int) -> dict:
        fire_state = state["fire_state"]
        units = state.get("units", []) or []
        orders = []

        for unit in units:
            uid = unit["id"]
            if int(unit.get("cooldown_remaining", 0)) > 0:
                # No order for cooldown units. The engine's actual idle path
                # works when no order is submitted for a unit (order is None),
                # not when a hold order with target=None is submitted.
                continue

            pos = (int(unit["pos"][0]), int(unit["pos"][1]))
            cell = self._nearest_burning(fire_state, pos)
            if cell is None:
                # No order for units with no target this step.
                continue

            orders.append({"unit_id": uid, "target": cell, "action": "suppress"})

        return {"orders": orders}


class PriorityFirelineStrategy(BaseStrategy):
    """Risk-priority dispatch for the FIRELINE simulator.

    Fire-front cells (code 1) are scored by:

        risk_map[cell] * spread_threat[cell] / max(travel_time, 1)

    with ``travel_time = ceil(distance / unit speed)``. Ready units are
    assigned to cells with scipy ``linear_sum_assignment``, so targets are
    unique and no unit ever targets code 3. Supports optional firebreak and
    replanning stages.

    ``scoring="fuelslope"`` keeps the same dispatch logic but changes the
    scores:

        threat = clip(0.50*fuel + 0.30*slope_norm + 0.10*dry
                      + 0.05*plain_prior + 0.05*prior_dir, 0, 1)
        score  = sqrt(risk_map[cell]) * threat[cell] / max(travel_time, 1)

    with wind ignored (wind_max = 1, dir prior uses slope only).
    """

    name = "priority"

    def __init__(
        self,
        cfg: dict,
        use_firebreaks: bool | None = None,
        use_replanning: bool | None = None,
        risk_map=None,
        allow_duplicate_targets: bool | None = None,
        scoring: str | None = None,
    ):
        self.cfg = cfg
        if scoring is None:
            scoring = (cfg.get("agents") or {}).get(
                "scoring", cfg.get("scoring", "priority")
            )
        if scoring not in ("priority", "fuelslope"):
            raise ValueError(f"Unknown scoring mode {scoring!r}")
        self.scoring = str(scoring)
        if allow_duplicate_targets is None:
            allow_duplicate_targets = (cfg.get("agents") or {}).get(
                "allow_duplicate_targets",
                cfg.get("allow_duplicate_targets", False),
            )
        self.allow_duplicate_targets = bool(allow_duplicate_targets)
        # Strategy-owned risk map. If not given, copy state["risk_map"] at t=0.
        self._custom_risk_map = risk_map is not None
        self.risk_map = (
            None
            if risk_map is None
            else np.array(risk_map, dtype=float, copy=True)
        )
        actions = cfg.get("actions") or {}
        agents = cfg.get("agents") or {}
        suppress_radius = actions.get(
            "suppress_radius", agents.get("suppress_radius", 1.5)
        )
        self.suppress_radius = float(suppress_radius)
        if use_firebreaks is None:
            use_firebreaks = agents.get(
                "use_firebreaks", cfg.get("use_firebreaks", False)
            )
        self.use_firebreaks = bool(use_firebreaks)
        self.max_firebreak_units = int(
            agents.get("max_firebreak_units", cfg.get("max_firebreak_units", 2))
        )
        self.firebreak_distance = float(
            agents.get("firebreak_distance", cfg.get("firebreak_distance", 2.0))
        )
        if use_replanning is None:
            use_replanning = agents.get(
                "use_replanning", cfg.get("use_replanning", False)
            )
        self.use_replanning = bool(use_replanning)
        self.replan_every_n_steps = max(
            1,
            int(
                agents.get(
                    "replan_every_n_steps",
                    cfg.get(
                        "replan_every_n_steps",
                        agents.get(
                            "replan_interval", cfg.get("replan_interval", 4)
                        ),
                    ),
                )
            ),
        )
        self.replan_margin = float(
            agents.get("replan_margin", cfg.get("replan_margin", 1.0))
        )
        self.commitment = bool(
            agents.get("commitment", cfg.get("commitment", True))
        )
        self.hysteresis = bool(
            agents.get("hysteresis", cfg.get("hysteresis", True))
        )
        # 0 means off: no limit on units that may act in one step.
        self.max_acting_units_per_step = int(
            agents.get(
                "max_acting_units_per_step",
                cfg.get("max_acting_units_per_step", 0),
            )
            or 0
        )
        # Load the 8-direction prior once; state may supply a 3D or 2D prior.
        self.prior_3d = load_spread_prior()
        self.prior_by_offset = spread_prior_by_offset(self.prior_3d)
        # Wind-shift replan event log: (step, reason) pairs for the contract,
        # plus details for reports. Only filled when use_replanning is true
        # and a real target change follows a large wind direction jump.
        self.replan_events: list[tuple[int, str]] = []
        self.replan_event_details: list[dict] = []
        self.replan_wind_event_threshold_deg = float(
            agents.get(
                "replan_wind_event_threshold_deg",
                cfg.get("replan_wind_event_threshold_deg", 30.0),
            )
        )
        self._last_wind_dir: float | None = None
        self._wind_jump_pending: dict | None = None
        self.targets: dict[str, tuple[str, tuple[int, int]]] = {}
        self.target_changes: dict[str, int] = {}
        self.forced_changes: dict[str, int] = {}
        self.voluntary_switches: dict[str, int] = {}

    def reset(self) -> None:
        """Clear target memory and per-unit change counts for a new episode."""
        self.targets = {}
        self.target_changes = {}
        self.forced_changes = {}
        self.voluntary_switches = {}
        self.replan_events = []
        self.replan_event_details = []
        self._last_wind_dir = None
        self._wind_jump_pending = None

    def spread_threat(self, state: dict) -> np.ndarray:
        """Per-cell threat from real layers, fuel_table, wind/slope and prior."""
        fire_state = state["fire_state"]
        n0, n1 = fire_state.shape
        shape = (n0, n1)

        # Local copies let sim helpers read defaults without editing state/cfg.
        calc_state = dict(state)
        calc_state.setdefault("elevation", np.zeros(shape, dtype=float))
        calc_cfg = dict(self.cfg)
        calc_cfg.setdefault("spread", {})

        fuel = _fuel_factor(state, self.cfg, shape)
        moisture = np.asarray(
            state.get("moisture", np.zeros(shape, dtype=float)), dtype=float
        )
        weather = state.get("weather") or {}
        weather_cfg = self.cfg.get("weather") or {}
        wind_speed = float(
            weather.get("wind_speed", weather_cfg.get("wind_speed_base", 0.0))
        )
        wind_dir = float(
            weather.get("wind_dir_deg", weather_cfg.get("wind_dir_base_deg", 0.0))
        )
        moisture_scale = float(weather.get("moisture_scale", 1.0))
        dry = 1.0 - np.clip(moisture * moisture_scale, 0.0, 1.0)

        # Use the simulator's own slope_factor and wind_factor formulas.
        slope_stack = np.stack(
            [slope_factor(calc_state, calc_cfg, dr, dc) for dr, dc in NEIGHBOUR_OFFSETS]
        )
        slope_max = slope_stack.max(axis=0)
        max_slope_factor = float(
            (calc_cfg.get("spread") or {}).get("max_slope_factor", 4.0)
        )
        slope_norm = np.clip(slope_max / max(max_slope_factor, 1e-9), 0.0, 1.0)

        wind_ignored = self.scoring == "fuelslope"
        if wind_ignored:
            wind_max = 1.0
        else:
            wind_by_offset = {
                offset: wind_factor(calc_state, calc_cfg, wind_speed, wind_dir, *offset)
                for offset in NEIGHBOUR_OFFSETS
            }
            wind_max = max(wind_by_offset.values()) if wind_by_offset else 1.0

        state_prior = state.get("spread_prior")
        plain_prior = None
        prior_offsets = self.prior_by_offset
        if state_prior is not None:
            arr = np.asarray(state_prior)
            if arr.ndim == 3:
                prior_offsets = spread_prior_by_offset(arr)
            elif arr.ndim == 2:
                plain_prior = np.clip(arr.astype(float), 0.0, 1.0)

        # Directional prior weighted by wind and slope in each spread direction.
        # fuelslope mode ignores wind, so it weights by slope only.
        dir_score = np.zeros(shape, dtype=float)
        for sdr, sdc in NEIGHBOUR_OFFSETS:
            # Sim offset for spread in direction (sdr, sdc) is (-sdr, -sdc).
            sf = slope_factor(calc_state, calc_cfg, -sdr, -sdc)
            if wind_ignored:
                dir_score += prior_offsets[(sdr, sdc)] * sf
            else:
                wf = wind_factor(calc_state, calc_cfg, wind_speed, wind_dir, -sdr, -sdc)
                dir_score += prior_offsets[(sdr, sdc)] * wf * sf
        dir_score /= float(len(NEIGHBOUR_OFFSETS))
        dir_max = float(dir_score.max()) if dir_score.size else 0.0
        prior_dir_norm = dir_score / dir_max if dir_max > 0.0 else np.zeros(shape)

        plain_term = (
            plain_prior if plain_prior is not None else np.zeros(shape, dtype=float)
        )
        if wind_ignored:
            threat = (
                0.50 * fuel
                + 0.30 * slope_norm
                + 0.10 * dry
                + 0.05 * plain_term
                + 0.05 * np.clip(prior_dir_norm, 0.0, 1.0)
            )
        else:
            threat = (
                0.35 * fuel
                + 0.20 * slope_norm
                + 0.15 * dry
                + 0.15 * plain_term
                + 0.15 * np.clip(prior_dir_norm, 0.0, 1.0)
            )
        return np.clip(threat * wind_max, 0.0, 1.0)

    def _firebreak_candidates(self, state: dict, occupied: set) -> list[tuple[int, int]]:
        """Unburnt cells ahead of the front downwind, best fuel/slope first."""
        fire_state = state["fire_state"]
        n0, n1 = fire_state.shape
        front = _front_burning_cells(fire_state)
        if not front:
            return []

        weather = state.get("weather") or {}
        weather_cfg = self.cfg.get("weather") or {}
        wind_dir = float(
            weather.get("wind_dir_deg", weather_cfg.get("wind_dir_base_deg", 0.0))
        )
        bearing = math.radians(downwind_bearing(wind_dir))
        down_r = -math.cos(bearing)
        down_c = math.sin(bearing)
        distance = float(self.firebreak_distance)

        cells: set[tuple[int, int]] = set()
        for row, col in front:
            tr = int(round(row + distance * down_r))
            tc = int(round(col + distance * down_c))
            if not (0 <= tr < n0 and 0 <= tc < n1):
                continue
            if (tr, tc) in occupied:
                continue
            if fire_state[tr, tc] != UNBURNT:
                continue
            cells.add((tr, tc))
        if not cells:
            return []

        fuel = _fuel_factor(state, self.cfg, (n0, n1))
        calc_state = dict(state)
        calc_state.setdefault("elevation", np.zeros((n0, n1), dtype=float))
        calc_cfg = dict(self.cfg)
        calc_cfg.setdefault("spread", {})
        slope_layer = np.asarray(
            state.get("slope", np.zeros((n0, n1), dtype=float)), dtype=float
        )
        if slope_layer.size and float(slope_layer.max()) > 0.0:
            slope_metric = slope_layer / max(float(slope_layer.max()), 1e-9)
        else:
            slope_stack = np.stack(
                [
                    slope_factor(calc_state, calc_cfg, dr, dc)
                    for dr, dc in NEIGHBOUR_OFFSETS
                ]
            )
            slope_max = slope_stack.max(axis=0)
            max_slope_factor = float(
                (calc_cfg.get("spread") or {}).get("max_slope_factor", 4.0)
            )
            slope_metric = np.clip(
                slope_max / max(max_slope_factor, 1e-9), 0.0, 1.0
            )
        risk = np.asarray(self.risk_map, dtype=float)

        scored = []
        for cell in cells:
            row, col = cell
            score = float(fuel[row, col]) * float(slope_metric[row, col])
            scored.append((score, float(risk[row, col]), cell))
        scored.sort(key=lambda item: (-item[0], -item[1], item[2][0], item[2][1]))
        return [cell for _, _, cell in scored]

    def act(self, state: dict, t: int) -> dict:
        t = int(t)
        if t == 0:
            self.reset()
        if t == 0 and not self._custom_risk_map:
            self.risk_map = np.array(state["risk_map"], dtype=float, copy=True)
        elif self.risk_map is None:
            self.risk_map = np.array(state["risk_map"], dtype=float, copy=True)

        fire_state = state["fire_state"]
        n0, n1 = fire_state.shape
        units = state.get("units", []) or []
        unit_by_id = {unit["id"]: unit for unit in units}
        for unit in units:
            self.target_changes.setdefault(unit["id"], 0)
            self.forced_changes.setdefault(unit["id"], 0)
            self.voluntary_switches.setdefault(unit["id"], 0)
        ready = [
            unit
            for unit in units
            if int(unit.get("cooldown_remaining", 0)) <= 0
        ]
        ready_ids = {unit["id"] for unit in ready}

        front_cells = _front_burning_cells(fire_state)
        front_set = set(front_cells)
        # Validate last targets. Commitment keeps a target while it is still
        # valid: suppress target must be a burning front cell (code 1),
        # firebreak target must be unburnt (code 0).
        valid_old: dict[str, tuple[str, tuple[int, int]]] = {}
        if self.use_replanning and self.commitment:
            for uid, (kind, cell) in self.targets.items():
                if uid not in unit_by_id:
                    continue
                row, col = cell
                if not (0 <= row < n0 and 0 <= col < n1):
                    continue
                if kind == "suppress" and cell in front_set:
                    valid_old[uid] = (kind, cell)
                elif kind == "firebreak" and fire_state[row, col] == UNBURNT:
                    valid_old[uid] = (kind, cell)

        reserved_cells = {cell for _, cell in valid_old.values()}
        threat = None
        risk = None
        if ready and front_cells:
            threat = self.spread_threat(state)
            risk = np.asarray(self.risk_map, dtype=float)

        def travel_time(unit: dict, cell: tuple[int, int]) -> int:
            pr, pc = int(unit["pos"][0]), int(unit["pos"][1])
            speed = float(unit.get("speed", 1.0))
            if speed <= 0.0:
                speed = 1e-9
            row, col = cell
            distance = math.hypot(row - pr, col - pc)
            return int(math.ceil(distance / speed))

        use_sqrt_risk = self.scoring == "fuelslope"

        def suppress_score(unit: dict, cell: tuple[int, int]) -> float:
            row, col = cell
            denom = max(float(travel_time(unit, cell)), 1.0)
            risk_term = float(risk[row, col])
            if use_sqrt_risk:
                risk_term = math.sqrt(max(risk_term, 0.0))
            return risk_term * float(threat[row, col]) / denom

        margin = self.replan_margin if self.hysteresis else 1.0
        open_ids: set[str] = set()
        voluntary_ids: set[str] = set()
        old_scores: dict[str, float] = {}
        old_travel: dict[str, int] = {}

        # Replan a ready unit at once when its old target is gone, or when
        # another front cell is much better or much nearer (every step).
        if self.use_replanning and self.commitment and threat is not None:
            available_for_change = [
                cell for cell in front_cells if cell not in reserved_cells
            ]
            for uid in ready_ids:
                if uid not in valid_old:
                    continue
                kind, old_cell = valid_old[uid]
                if kind != "suppress" or not available_for_change:
                    continue
                unit = unit_by_id[uid]
                old_score = suppress_score(unit, old_cell)
                old_scores[uid] = old_score
                old_tt = max(travel_time(unit, old_cell), 1)
                old_travel[uid] = old_tt
                best_alt = max(
                    suppress_score(unit, cell) for cell in available_for_change
                )
                best_alt_tt = min(
                    max(travel_time(unit, cell), 1)
                    for cell in available_for_change
                )
                if best_alt > old_score * margin or old_tt > best_alt_tt * margin:
                    open_ids.add(uid)

        new_units = [
            unit
            for unit in ready
            if unit["id"] not in valid_old or unit["id"] in open_ids
        ]
        available_suppress = [
            cell for cell in front_cells if cell not in reserved_cells
        ]
        new_targets: dict[str, tuple[str, tuple[int, int]]] = dict(valid_old)

        if new_units and available_suppress and threat is not None:
            if self.allow_duplicate_targets:
                # Each ready unit picks its own best cell; units may share a cell.
                for unit in new_units:
                    uid = unit["id"]
                    cell = max(
                        available_suppress,
                        key=lambda c: (
                            suppress_score(unit, c),
                            -c[0],
                            -c[1],
                        ),
                    )
                    if uid in open_ids:
                        new_score = suppress_score(unit, cell)
                        new_tt = max(travel_time(unit, cell), 1)
                        if (
                            new_score > old_scores[uid] * margin
                            or old_travel[uid] > new_tt * margin
                        ):
                            new_targets[uid] = ("suppress", cell)
                            voluntary_ids.add(uid)
                        # else keep the old target already in new_targets
                    else:
                        new_targets[uid] = ("suppress", cell)
            else:
                scores = np.zeros(
                    (len(new_units), len(available_suppress)), dtype=float
                )
                for i, unit in enumerate(new_units):
                    for j, cell in enumerate(available_suppress):
                        scores[i, j] = suppress_score(unit, cell)
                rows, cols = linear_sum_assignment(-scores)
                for i, j in zip(rows, cols):
                    uid = new_units[int(i)]["id"]
                    cell = available_suppress[int(j)]
                    if uid in open_ids:
                        new_score = float(scores[int(i), int(j)])
                        new_tt = max(travel_time(new_units[int(i)], cell), 1)
                        if (
                            new_score > old_scores[uid] * margin
                            or old_travel[uid] > new_tt * margin
                        ):
                            new_targets[uid] = ("suppress", cell)
                            voluntary_ids.add(uid)
                        # else keep the old target already in new_targets
                    else:
                        new_targets[uid] = ("suppress", cell)

        occupied = {cell for _, cell in new_targets.values()}
        if self.use_firebreaks and self.max_firebreak_units > 0:
            free_units = [unit for unit in ready if unit["id"] not in new_targets]
            if free_units:
                candidates = self._firebreak_candidates(state, occupied)
                count = min(
                    len(free_units),
                    len(candidates),
                    self.max_firebreak_units,
                )
                if count > 0:
                    chosen = candidates[:count]
                    costs = np.array(
                        [
                            [
                                math.hypot(
                                    unit["pos"][0] - row, unit["pos"][1] - col
                                )
                                for row, col in chosen
                            ]
                            for unit in free_units
                        ],
                        dtype=float,
                    )
                    rows, cols = linear_sum_assignment(costs)
                    for i, j in zip(rows, cols):
                        uid = free_units[int(i)]["id"]
                        new_targets[uid] = ("firebreak", chosen[int(j)])
        else:
            # Spare units reuse the best-scored burning cell.
            free_units = [unit for unit in ready if unit["id"] not in new_targets]
            if free_units and threat is not None and front_cells:
                for unit in free_units:
                    best_cell = max(
                        front_cells,
                        key=lambda cell: (
                            suppress_score(unit, cell),
                            -cell[0],
                            -cell[1],
                        ),
                    )
                    new_targets[unit["id"]] = ("suppress", best_cell)

        new_targets = {
            uid: target for uid, target in new_targets.items() if uid in unit_by_id
        }
        # Cooldown units keep their last target in memory, never None.
        for unit in units:
            uid = unit["id"]
            if (
                int(unit.get("cooldown_remaining", 0)) > 0
                and uid not in new_targets
                and uid in self.targets
            ):
                new_targets[uid] = self.targets[uid]
        for unit in units:
            uid = unit["id"]
            old_target = self.targets.get(uid)
            new_target = new_targets.get(uid)
            self.target_changes.setdefault(uid, 0)
            self.forced_changes.setdefault(uid, 0)
            self.voluntary_switches.setdefault(uid, 0)
            if old_target is not None and new_target is not None and new_target != old_target:
                old_kind, old_cell = old_target
                old_row, old_col = old_cell
                old_valid = (
                    old_kind == "suppress" and old_cell in front_set
                ) or (
                    old_kind == "firebreak"
                    and fire_state[old_row, old_col] == UNBURNT
                )
                if not old_valid:
                    self.forced_changes[uid] += 1
                else:
                    self.voluntary_switches[uid] += 1
                self.target_changes[uid] += 1
        # Log a replan event only when a large wind direction jump has
        # happened and the targets actually changed after it.
        if self.use_replanning:
            weather = state.get("weather") or {}
            if weather.get("wind_dir_deg") is not None:
                cur_wind = float(weather["wind_dir_deg"])
                if self._last_wind_dir is not None:
                    jump = abs(
                        ((cur_wind - self._last_wind_dir + 180.0) % 360.0) - 180.0
                    )
                    if jump >= self.replan_wind_event_threshold_deg:
                        self._wind_jump_pending = {
                            "from_deg": self._last_wind_dir,
                            "to_deg": cur_wind,
                            "jump_step": t,
                        }
                self._last_wind_dir = cur_wind
                old_targets = self.targets
                changed = sorted(
                    uid
                    for uid in set(old_targets) | set(new_targets)
                    if old_targets.get(uid) != new_targets.get(uid)
                )
                if self._wind_jump_pending is not None and changed:
                    self.replan_events.append((int(t), "wind_shift"))
                    self.replan_event_details.append({
                        "step": int(t),
                        "reason": "wind_shift",
                        "wind_dir_from_deg": self._wind_jump_pending["from_deg"],
                        "wind_dir_to_deg": self._wind_jump_pending["to_deg"],
                        "jump_step": int(self._wind_jump_pending["jump_step"]),
                        "units_changed": changed,
                    })
                    self._wind_jump_pending = None
        self.targets = new_targets

        orders = []
        acting_count = 0
        cap = self.max_acting_units_per_step
        for unit in units:
            uid = unit["id"]
            if int(unit.get("cooldown_remaining", 0)) > 0:
                # No order is submitted for cooldown units. The engine's actual
                # idle path only works when no order is submitted for a unit
                # (order is None), not when a hold order with target=None is
                # submitted.
                continue
            target = new_targets.get(uid)
            if target is None:
                # No order is submitted for units with no target this step.
                continue
            kind, cell = target
            action = "firebreak" if kind == "firebreak" else "suppress"
            if cap > 0 and acting_count >= cap:
                # Move toward the target but do not act this step.
                orders.append({"unit_id": uid, "target": cell, "action": "hold"})
                continue
            acting_count += 1
            orders.append({"unit_id": uid, "target": cell, "action": action})
        return {"orders": orders}
