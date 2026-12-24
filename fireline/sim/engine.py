"""Simulation engine: drives weather, layers, strategy, units, spread, ageing."""

from __future__ import annotations

import time

import numpy as np

from .spread import step_fire
from .state import (
    BURNING,
    BURNT,
    SUPPRESSED,
    UNBURNT,
    copy_state,
    make_units,
)
from .units import execute_units
from .weather import weather_at

_PRINTED_DATA_SOURCES: set[str] = set()


def _fuel_value_lookup(cfg: dict, key: str) -> np.ndarray:
    """Return array indexed by fuel class -> value (e.g. burn_steps)."""
    table = cfg["fuel_table"]
    max_cls = max(int(k) for k in table)
    lookup = np.zeros(max_cls + 1, dtype=np.int32)
    for cls, row in table.items():
        lookup[int(cls)] = int(row.get(key, 0))
    return lookup


def fitted_burn_steps_at(cfg: dict, t: int) -> int | None:
    """Burn duration for the fitted model at step ``t``.

    Returns ``burn_steps + burn_steps_slope * t`` rounded, at least 1, or
    ``None`` when the fitted model / burn_steps is not configured.
    """
    spread_cfg = cfg.get("spread", {}) or {}
    if str(spread_cfg.get("model", "legacy")).strip().lower() != "fitted":
        return None
    fitted_cfg = spread_cfg.get("fitted") or {}
    base = fitted_cfg.get("burn_steps")
    if base is None:
        return None
    slope = float(fitted_cfg.get("burn_steps_slope", 0.0))
    return max(1, int(round(float(base) + slope * float(t))))


def _weather_changed(last: dict | None, cur: dict, rcfg: dict) -> bool:
    """True if current weather moved beyond refresh thresholds since last."""
    if last is None:
        return True
    dir_diff = abs(((cur["wind_dir_deg"] - last["wind_dir_deg"] + 180.0) % 360.0) - 180.0)
    moist_diff = abs(cur["moisture_scale"] - last["moisture_scale"])
    return (
        dir_diff >= float(rcfg.get("wind_change_threshold_deg", 20.0))
        or moist_diff >= float(rcfg.get("moisture_change_threshold", 0.05))
    )


def simulate(state: dict, strategy, seed, cfg: dict, refresh_layers=None,
             start_t: int = 0, max_steps: int | None = None) -> dict:
    """Run the wildfire simulation.

    Each step, in this exact order:
        1. update weather (and write it to state["weather"])
        2. optional layer refresh (``refresh_layers``) when enabled and the
           weather changed beyond thresholds
        3. ``strategy.act(state_copy, t)`` (skipped while ``t`` is before
           ``units.dispatch_after_step``)
        4. units move / act / cooldown (and legacy direct-cell keys)
        5. fire spreads (probabilistic, seeded)
        6. age burning cells (burn_timer -= 1; at 0 -> fire_state = 2)
        7. record snapshot and metrics
        8. stop when no cell is burning (containment_step) or max_steps reached

    Initial ignition is applied at t=0 only when ``start_t == 0``.

    The input ``state`` is never modified. Same state + strategy + seed gives
    identical output (one ``np.random.default_rng(seed)`` passed down).

    Args:
        state: State dict from :func:`sim.state.make_state`.
        strategy: Object with ``act(state, t) -> dict``.
        seed: RNG seed. ``None`` -> ``cfg["rng_default_seed"]``.
        cfg: Config dict.
        refresh_layers: Optional callable(state, weather, t) -> dict of
            updated layer arrays. Used only if layers_refresh.enabled.
        start_t: First simulation step number (for resuming mid-fire).
        max_steps: Number of steps to run. ``None`` -> ``cfg["max_steps"]``.

    Returns:
        dict with fire_history, burning_cells_per_step, burned_area_cells,
        burned_fraction, containment_step, weather_history, unit_positions,
        distance_travelled_total, distance_travelled_per_unit,
        resources_used_total, resources_used_per_unit, actions_log,
        runtime_seconds.
    """
    t_wall = time.perf_counter()
    rd = cfg.get("repo_data") or {}
    if rd.get("enabled", False):
        from .realdata import data_source_report

        report = data_source_report(cfg)
        if report not in _PRINTED_DATA_SOURCES:
            print(report)
            _PRINTED_DATA_SOURCES.add(report)
    if seed is None:
        seed = int(cfg.get("rng_default_seed", 0))
    rng = np.random.default_rng(seed)

    st = copy_state(state)
    n = int(cfg["grid_size"])
    start_t = int(start_t)
    n_steps = int(cfg["max_steps"]) if max_steps is None else int(max_steps)

    if "units" not in st:
        st["units"] = make_units(cfg)
    raw_units = cfg.get("units")
    if isinstance(raw_units, dict):
        raw_dispatch = raw_units.get("dispatch_after_step", 0)
    else:
        raw_dispatch = (cfg.get("units_options") or {}).get(
            "dispatch_after_step", cfg.get("units_dispatch_after_step", 0)
        )
    dispatch_after_step = max(0, int(raw_dispatch or 0))
    if "weather" not in st:
        ws, wd, ms = weather_at(start_t, cfg)
        st["weather"] = {
            "t": start_t,
            "wind_speed": float(ws),
            "wind_dir_deg": float(wd),
            "moisture_scale": float(ms),
        }

    burn_steps_lookup = _fuel_value_lookup(cfg, "burn_steps")
    # The fitted core model uses one global burn duration when configured.
    # Optional time-varying duration: K(t) = burn_steps + burn_steps_slope * t.
    spread_cfg = cfg.get("spread", {}) or {}
    fitted_cfg = spread_cfg.get("fitted") or {}
    fitted_burn_slope = 0.0
    if str(spread_cfg.get("model", "legacy")).strip().lower() == "fitted":
        fitted_burn = fitted_cfg.get("burn_steps")
        fitted_burn_slope = float(fitted_cfg.get("burn_steps_slope", 0.0))
        if fitted_burn is not None:
            burn_steps_lookup = np.full_like(
                burn_steps_lookup, max(1, int(fitted_burn))
            )

    # Initial ignition at t=0 before the first step.
    if start_t == 0:
        for row, col in cfg.get("ignition", []) or []:
            r, c = int(row), int(col)
            if not (0 <= r < n and 0 <= c < n):
                continue
            if st["fire_state"][r, c] != UNBURNT:
                continue
            fuel = int(st["vegetation"][r, c])
            if fuel == 0 or fuel >= len(burn_steps_lookup):
                continue
            st["fire_state"][r, c] = BURNING
            st["burn_timer"][r, c] = burn_steps_lookup[fuel]

    initial_fire_state = st["fire_state"].copy()
    initial_unit_positions = np.asarray(
        [[int(u["pos"][0]), int(u["pos"][1])] for u in st["units"]],
        dtype=np.int32,
    ).reshape(len(st["units"]), 2)
    ignition_cells = [
        [int(row), int(col)]
        for row, col in (cfg.get("ignition", []) or [])
        if 0 <= int(row) < n and 0 <= int(col) < n
    ] if start_t == 0 else []

    history: list[np.ndarray] = []
    burning_per_step: list[int] = []
    weather_history: list[dict] = []
    weather_used: list[dict] = []
    actions_log: list[dict] = []
    unit_positions: list[list[list[int]]] = []
    unit_events: list[dict] = []
    containment_step: int | None = None

    refresh_cfg = cfg.get("layers_refresh", {}) or {}
    last_refresh_weather: dict | None = None

    for k in range(n_steps):
        t = start_t + k

        # 1. Weather
        ws, wd, ms = weather_at(t, cfg, rng=rng)
        weather = {
            "t": t,
            "wind_speed": float(ws),
            "wind_dir_deg": float(wd),
            "moisture_scale": float(ms),
        }
        st["weather"] = dict(weather)
        weather_history.append(dict(weather))
        weather_used.append({
            "t": t,
            "wind_speed": float(ws),
            "wind_dir_from_deg": float(wd),
            "moisture_scale": float(ms),
        })

        # 2. Optional layer refresh
        if (
            refresh_layers is not None
            and refresh_cfg.get("enabled", False)
            and _weather_changed(last_refresh_weather, weather, refresh_cfg)
        ):
            updated = refresh_layers(copy_state(st), dict(weather), t)
            if updated:
                for key, val in updated.items():
                    arr = np.asarray(val)
                    if arr.shape != (n, n):
                        raise ValueError(
                            f"Refreshed layer {key!r} has shape {arr.shape}, expected {(n, n)}."
                        )
                    if key in st and isinstance(st[key], np.ndarray):
                        st[key] = arr.astype(st[key].dtype)
                    else:
                        st[key] = arr.copy()
            last_refresh_weather = dict(weather)

        # 3. Strategy (no orders and all units stay before dispatch_after_step)
        if t < dispatch_after_step:
            action = {"orders": []}
        else:
            action = strategy.act(copy_state(st), t)
            if not isinstance(action, dict):
                action = {}

        # 4. Units (plus legacy direct-cell keys for old fixtures)
        for key in ("suppress", "firebreaks"):
            for cell in action.get(key, []) or []:
                r, c = int(cell[0]), int(cell[1])
                if 0 <= r < n and 0 <= c < n:
                    st["fire_state"][r, c] = SUPPRESSED
                    st["burn_timer"][r, c] = 0
        unit_result = execute_units(st, cfg, action, weather)
        for ev in unit_result.get("events", []):
            ev = dict(ev)
            ev["step"] = t
            unit_events.append(ev)
        log_entry = dict(action)
        log_entry["rejected_orders"] = unit_result["rejected_orders"]
        actions_log.append(log_entry)

        # 5. Spread
        old_fire = st["fire_state"]
        new_fire = step_fire(st, cfg, rng, t)
        newly_burning = (new_fire == BURNING) & (old_fire == UNBURNT)
        if newly_burning.any():
            fuel = np.clip(st["vegetation"], 0, len(burn_steps_lookup) - 1)
            if fitted_burn_slope != 0.0:
                st["burn_timer"][newly_burning] = fitted_burn_steps_at(cfg, t)
            else:
                st["burn_timer"][newly_burning] = burn_steps_lookup[fuel][newly_burning]
        st["fire_state"] = new_fire

        # 6. Age burning cells
        burning = st["fire_state"] == BURNING
        st["burn_timer"][burning] -= 1
        extinguished = burning & (st["burn_timer"] <= 0)
        st["fire_state"][extinguished] = BURNT

        # 7. Record snapshot and metrics
        history.append(st["fire_state"].copy())
        burning_count = int((st["fire_state"] == BURNING).sum())
        burning_per_step.append(burning_count)
        unit_positions.append(
            [[int(u["pos"][0]), int(u["pos"][1])] for u in st["units"]]
        )

        # 8. Stop on containment or max steps
        if burning_count == 0:
            if containment_step is None:
                containment_step = t
            break

    n_units = len(st["units"])
    t_len = len(history)
    history_arr = (
        np.asarray(history, dtype=np.int8)
        if history
        else np.empty((0, n, n), dtype=np.int8)
    )
    if unit_positions:
        unit_pos_arr = np.asarray(unit_positions, dtype=np.int32)
    else:
        unit_pos_arr = np.empty((0, n_units, 2), dtype=np.int32)

    burned_cells = int((st["fire_state"] == BURNT).sum())
    dist_per_unit = {u["id"]: float(u["distance_travelled"]) for u in st["units"]}
    res_per_unit = {u["id"]: int(u["resources_used"]) for u in st["units"]}

    return {
        "fire_history": history_arr,
        "burning_cells_per_step": burning_per_step,
        "burned_area_cells": burned_cells,
        "burned_fraction": float(burned_cells) / float(n * n),
        "containment_step": containment_step,
        "weather_history": weather_history,
        "unit_positions": unit_pos_arr,
        "distance_travelled_total": float(sum(dist_per_unit.values())),
        "distance_travelled_per_unit": dist_per_unit,
        "resources_used_total": int(sum(res_per_unit.values())),
        "resources_used_per_unit": res_per_unit,
        "actions_log": actions_log,
        "runtime_seconds": float(time.perf_counter() - t_wall),
        # Added for the contract exporter (existing keys unchanged).
        "initial_fire_state": initial_fire_state,
        "initial_unit_positions": initial_unit_positions,
        "unit_events": unit_events,
        "weather_used": weather_used,
        "ignition_cells": ignition_cells,
        "scenario": cfg.get("_scenario_name"),
        # Strategy-recorded replan events (empty when the strategy has none).
        "replan_events": list(getattr(strategy, "replan_events", []) or []),
    }
