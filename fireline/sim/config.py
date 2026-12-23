"""Load the simulation config from a YAML file."""

from __future__ import annotations

import copy
from pathlib import Path

import yaml


def apply_active_units(units: list[dict], active) -> list[dict]:
    """Select active units from ``units`` in resources.csv order.

    ``active``: None = all units, an int N = first N units, or a list of unit
    ids. The order of ``units`` is kept, so the result is in resources.csv
    order. Unknown ids raise ValueError.
    """
    units = list(units or [])
    if active is None:
        return units
    if isinstance(active, bool):
        raise ValueError(f"units.active={active!r} must be a count or a list of ids")
    if isinstance(active, int):
        if active < 0:
            raise ValueError(f"units.active={active} must be >= 0")
        return units[:active]
    if isinstance(active, (list, tuple)):
        wanted = [str(x) for x in active]
        known = {str(u.get("id")) for u in units}
        missing = [x for x in wanted if x not in known]
        if missing:
            raise ValueError(f"units.active has unknown unit id(s): {missing}")
        keep = set(wanted)
        return [u for u in units if str(u.get("id")) in keep]
    raise ValueError(f"units.active={active!r} must be a count or a list of ids")


def load_config(path: str | Path = "config.yaml") -> dict:
    """Read ``path`` and return the config as a dict.

    Fuel table keys are converted to ``int`` so code can index by fuel class.
    Missing optional sections get empty defaults, so a minimal config still
    runs. ``risk_alpha`` and the old name ``risk_weight_alpha`` are kept as
    aliases.
    """
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    if not isinstance(cfg, dict):
        raise ValueError(f"Config at {path} must be a mapping.")

    # Base directory for relative layer / repo_data paths.
    cfg["_config_dir"] = str(Path(path).resolve().parent)
    cfg.setdefault("repo_data", {"enabled": False})
    if isinstance(cfg["repo_data"], dict):
        cfg["repo_data"].setdefault("source", "core")
        source = str(cfg["repo_data"].get("source", "core")).strip().lower()
        if source not in ("core", "legacy_public"):
            raise ValueError(
                f"repo_data.source={cfg['repo_data'].get('source')!r} "
                "must be 'core' or 'legacy_public'"
            )
        cfg["repo_data"]["source"] = source
    cfg.setdefault("grid_size", 64)
    cfg.setdefault("cell_size_m", 100)
    cfg.setdefault("time_step_minutes", 10)
    cfg.setdefault("max_steps", 144)
    cfg.setdefault("ignition", [])
    cfg.setdefault("layers", {}) or {}
    cfg.setdefault("rng_default_seed", 0)
    cfg.setdefault("moisture_base", 0.35)
    cfg.setdefault("scenarios", {})
    cfg.setdefault("weather", {})
    cfg.setdefault("spread", {})
    cfg.setdefault("units", [])
    cfg.setdefault("actions", {})
    cfg.setdefault("layers_refresh", {})

    fuel = cfg.get("fuel_table", {})
    cfg["fuel_table"] = {int(k): dict(v) for k, v in fuel.items()}

    spread = cfg["spread"]
    if "risk_alpha" not in spread and "risk_weight_alpha" in spread:
        spread["risk_alpha"] = spread["risk_weight_alpha"]
    spread.setdefault("risk_alpha", 0.0)
    spread.setdefault("risk_weight_alpha", spread["risk_alpha"])
    spread.setdefault("prior_beta", 0.0)
    spread.setdefault("model", "fitted")
    spread.setdefault("fitted", {})

    # Units: either a plain list or a mapping with source/resources_file/items.
    raw_units = cfg.get("units")
    cfg["units_options"] = {"source": "list"}
    if isinstance(raw_units, dict):
        source = str(raw_units.get("source", "resources_csv")).strip().lower()
        cfg["units_options"] = {
            k: v for k, v in raw_units.items() if k != "items"
        }
        cfg["units_options"]["source"] = source
        if source == "resources_csv":
            from .coredata import resolve_core_reference_file, units_from_resources

            rel = raw_units.get(
                "resources_file", "../data/core/core_reference/resources.csv"
            )
            path = Path(rel)
            if not path.is_absolute():
                path = Path(cfg["_config_dir"]) / path
            path = resolve_core_reference_file(path.name, path)
            cfg["units"] = units_from_resources(
                path,
                time_step_minutes=float(cfg.get("time_step_minutes", 10)),
                cell_size_m=float(cfg.get("cell_size_m", 100)),
                orientation="engine",
            )
        else:
            cfg["units"] = copy.deepcopy(raw_units.get("items", []) or [])
    else:
        cfg["units"] = raw_units or []

    # Units.active: null = all, int N = first N, list = ids in CSV order.
    active = raw_units.get("active") if isinstance(raw_units, dict) else None
    cfg["units_options"]["active"] = copy.deepcopy(active)
    if active is not None:
        cfg["units"] = apply_active_units(cfg["units"], active)

    # Units stay at their start cells and strategies get no orders while
    # t < units.dispatch_after_step. Default 0 = dispatch at step 0.
    if isinstance(raw_units, dict):
        raw_dispatch = raw_units.get("dispatch_after_step", 0)
    else:
        raw_dispatch = cfg.get("units_dispatch_after_step", 0)
    try:
        dispatch_after = int(raw_dispatch or 0)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"units.dispatch_after_step={raw_dispatch!r} must be a non-negative integer"
        ) from exc
    if dispatch_after < 0:
        raise ValueError(
            f"units.dispatch_after_step={dispatch_after} must be >= 0"
        )
    cfg["units_options"]["dispatch_after_step"] = dispatch_after

    actions = cfg["actions"]
    actions.setdefault("suppress_radius", 1.5)
    actions.setdefault("firebreak_length", 9)
    actions.setdefault("firebreak_cooldown_extra", 0)

    refresh = cfg["layers_refresh"]
    refresh.setdefault("enabled", False)
    refresh.setdefault("moisture_change_threshold", 0.05)
    refresh.setdefault("wind_change_threshold_deg", 20)

    cfg["weather"].setdefault("wind_shifts_enabled", True)
    cfg["weather"].setdefault("source", "weather_10min")
    # Snapshot of the default wind settings. weather_at uses the real repo
    # weather series only while these settings are unchanged (a scenario or
    # test that overrides the wind gets the config-driven weather instead).
    cfg["_weather_snapshot"] = {
        k: copy.deepcopy(cfg["weather"].get(k))
        for k in (
            "wind_speed_base",
            "wind_dir_base_deg",
            "wind_shifts",
            "wind_shifts_enabled",
            "moisture_daily_amplitude",
            "gust_std",
        )
    }

    return cfg


def apply_scenario(cfg: dict, name: str | None = None) -> dict:
    """Return a deep copy of ``cfg`` with scenario ``name`` overrides applied.

    ``name=None`` returns a plain deep copy of ``cfg``. Scenario overrides:
    ``ignition``, ``wind_dir_base_deg``, ``wind_speed_base``,
    ``wind_shifts``, optional ``wind_shifts_enabled``, ``moisture``,
    ``weather_window``, ``weather_source``, ``weather_scenario_id``,
    ``available_step_cutoff``, ``n_steps``, ``active_units`` and
    ``num_units`` (use only the first N units from ``cfg["units"]``).
    """
    out = copy.deepcopy(cfg)
    if name is None:
        return out
    scenarios = cfg.get("scenarios", {}) or {}
    resolved = name
    if resolved not in scenarios and name is not None:
        # Platform scenario names are aliases of the fireline scenario names
        # (weather.scenario_aliases: fireline name -> platform name).
        aliases = (cfg.get("weather", {}) or {}).get("scenario_aliases") or {}
        for key, alias in aliases.items():
            if alias == name and key in scenarios:
                resolved = key
                break
        else:
            if name in aliases and aliases[name] in scenarios:
                resolved = aliases[name]
    if resolved not in scenarios:
        raise KeyError(f"Unknown scenario {name!r}; known: {sorted(scenarios)}")
    sc = scenarios[resolved] or {}
    out["_scenario_name"] = resolved
    aliases = (out.get("weather", {}) or {}).get("scenario_aliases") or {}
    out["_weather_scenario"] = aliases.get(resolved, resolved)

    if "ignition" in sc:
        out["ignition"] = [[int(r), int(c)] for r, c in sc["ignition"]]
    weather = out.setdefault("weather", {})
    for key in (
        "wind_dir_base_deg",
        "wind_speed_base",
        "wind_shifts",
        "wind_shifts_enabled",
    ):
        if key in sc:
            weather[key] = copy.deepcopy(sc[key])
    if "moisture" in sc:
        out["moisture_base"] = float(sc["moisture"])
        out["_moisture_override"] = float(sc["moisture"])
    if any(k in sc for k in ("wind_dir_base_deg", "wind_speed_base", "wind_shifts")):
        # Explicit scenario wind settings replace the repo weather window.
        out["_wind_override"] = True
    if "weather_window" in sc:
        weather["window"] = sc["weather_window"]
    if "weather_source" in sc:
        weather["source"] = str(sc["weather_source"])
    if "weather_scenario_id" in sc:
        weather["scenario_id"] = str(sc["weather_scenario_id"])
    if "available_step_cutoff" in sc:
        cutoff = sc["available_step_cutoff"]
        weather["available_step_cutoff"] = None if cutoff is None else int(cutoff)
    if "n_steps" in sc:
        n_steps = int(sc["n_steps"])
        if n_steps not in (72, 144):
            raise ValueError(
                f"scenario {resolved!r} n_steps={sc.get('n_steps')!r} must be 72 or 144"
            )
        out["max_steps"] = n_steps
    if "active_units" in sc:
        out["units"] = apply_active_units(out.get("units") or [], sc["active_units"])
    if "num_units" in sc:
        count = max(0, int(sc["num_units"]))
        out["units"] = copy.deepcopy((out.get("units") or [])[:count])
    return out
