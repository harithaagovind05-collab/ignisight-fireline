"""Time-varying weather (offline, config driven)."""

from __future__ import annotations

import math


def weather_at(t: int, cfg: dict, rng=None) -> tuple[float, float, float]:
    """Return weather at simulation step ``t``, plus any ``wind_override``.

    Optional top-level config key ``wind_override``::

        {"shift_step": 72, "shift_deg": 90.0}

    rotates the wind FROM direction by ``shift_deg`` at every step
    ``t >= shift_step`` (mod 360). Speed and moisture are unchanged. It is
    off when the key is absent or ``shift_step`` is None, so the default
    weather is unchanged.
    """
    ws, wd, ms = _weather_at_base(t, cfg, rng)
    ov = cfg.get("wind_override")
    if isinstance(ov, dict) and ov.get("shift_step") is not None:
        if int(t) >= int(ov["shift_step"]):
            wd = (float(wd) + float(ov.get("shift_deg", 90.0))) % 360.0
    return ws, wd, ms


def _weather_at_base(t: int, cfg: dict, rng=None) -> tuple[float, float, float]:
    """Return weather at simulation step ``t``.

    Wind direction is the direction the wind blows FROM (meteorological,
    0 = north, 90 = east). It is ``wind_dir_base_deg``, overridden by the
    last entry in ``wind_shifts`` whose ``t_step <= t``. A shift can also
    set ``new_speed``. Optional gust noise (``weather.gust_std``) is drawn
    from ``rng`` when given.

    ``moisture_scale`` follows a daily cycle: 1.0 at the daily mean, lower
    (drier) in the afternoon near 15:00, amplitude
    ``weather.moisture_daily_amplitude``. One day is 1440 / time_step_minutes
    steps.

    Args:
        t: Simulation step number.
        cfg: Config dict.
        rng: Optional numpy Generator for gust noise.

    Returns:
        (wind_speed_m_per_s, wind_dir_deg, moisture_scale)
    """
    w = cfg.get("weather", {}) or {}
    speed = float(w.get("wind_speed_base", 0.0))
    direction = float(w.get("wind_dir_base_deg", 0.0))

    # Platform scenario npz weather (opt-in: weather.source='scenario_npz').
    if str(w.get("source", "weather_10min")) == "scenario_npz" and not cfg.get("_wind_override", False):
        from .realdata import scenario_npz_path, scenario_weather_at

        return scenario_weather_at(t, scenario_npz_path(cfg))

    # CORE weather packets (opt-in: weather.source='core_packets').
    # Speed is m/s, direction is the FROM direction; moisture scale is 1.0
    # because core moisture is absolute fuel moisture.
    if str(w.get("source", "weather_10min")) == "core_packets" and not cfg.get("_wind_override", False):
        from .coredata import weather_for_config

        ws, wd = weather_for_config(cfg, t)
        return float(ws), float(wd), 1.0

    # Repo weather (off when the wind settings differ from the defaults,
    # e.g. a scenario or test override).
    # With repo_data.source: core, the dashboard-facing scenarios use the
    # SAME wind as the dashboard: core wind_hourly.npz (weather.source
    # 'core_hourly'; 'weather_10min' is also routed to core here because the
    # 10-minute windows are only for repo_data.source: legacy_public).
    # Under legacy_public the weather_10min.npz series/window is used.
    snap = cfg.get("_weather_snapshot")
    if snap is not None and not cfg.get("_wind_override", False):
        unchanged = all(w.get(k) == v for k, v in snap.items())
        if unchanged:
            rd = cfg.get("repo_data") or {}
            source = str(rd.get("source", "core")).strip().lower()
            wsource = str(w.get("source", "core_hourly")).strip().lower()
            if (rd.get("enabled", False) and source == "core"
                    and wsource in ("weather_10min", "core_hourly")):
                from .realdata import core_weather_at

                ws, wd = core_weather_at(t, cfg)
                return float(ws), float(wd), 1.0
            from .realdata import series_weather_at, weather_series_path

            series = weather_series_path(cfg)
            if series is not None:
                window = None
                name = w.get("window")
                if name:
                    window = (w.get("scenarios_real") or {}).get(name)
                return series_weather_at(t, series, window=window)

    if w.get("wind_shifts_enabled", True):
        for shift in w.get("wind_shifts", []) or []:
            if t >= int(shift["t_step"]):
                direction = float(shift["new_dir_deg"])
                if shift.get("new_speed") is not None:
                    speed = float(shift["new_speed"])

    gust_std = float(w.get("gust_std", 0.0))
    if gust_std > 0.0 and rng is not None:
        speed = max(0.0, speed + float(rng.normal(0.0, gust_std)))

    step_min = float(cfg.get("time_step_minutes", 10) or 10)
    steps_per_day = max(1.0, 1440.0 / step_min)
    amplitude = float(w.get("moisture_daily_amplitude", 0.0))
    afternoon_step = steps_per_day * (15.0 / 24.0)
    moisture_scale = 1.0 - amplitude * math.cos(
        2.0 * math.pi * (t - afternoon_step) / steps_per_day
    )

    return speed, direction, float(moisture_scale)
