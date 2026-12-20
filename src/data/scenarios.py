"""Pick 3 candidate 24-hour weather scenarios from the 10-minute public series.

Usage:
    python -m src.data.scenarios [--config config.yaml]

Reads data/processed/public/weather_10min.npz and saves three 144-step
(24 hour) windows to data/processed/public/scenarios/ as .npz files:

  windy_dry.npz      highest mean wind speed among windows with below-median humidity
  wind_shift.npz     largest single-step wind direction change (smoothed, circular)
  calm_baseline.npz  lowest mean wind speed

Each .npz has the keys: time, wind_speed, wind_direction, wind_u, wind_v,
temperature, relative_humidity, moisture.

Moisture series: computed per step with the same weights as the moisture proxy
in build_public_layers.py. It varies over time but NOT in space (one value per
time step, uniform over the 64x64 grid). That is a modelling assumption: the
weather comes from a single point for the box.

Wind direction is meteorological (the direction the wind comes FROM, 0 = north,
90 = east). Direction differences use circular differences, so a change from
350 to 10 degrees counts as +20 degrees, not -340 degrees.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

SCENARIO_NAMES = ['windy_dry', 'wind_shift', 'calm_baseline']
REQUIRED_WEATHER_KEYS = [
    'time', 'wind_speed', 'wind_direction', 'wind_u', 'wind_v',
    'temperature', 'relative_humidity', 'precipitation',
]


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def scenario_names_for_factor(stress_factor: float) -> dict:
    """Map base scenario name -> scenario label/file name; '_stress' suffix when factor != 1.0."""
    factor = float(stress_factor)
    if factor != 1.0:
        return {name: f'{name}_stress' for name in SCENARIO_NAMES}
    return {name: name for name in SCENARIO_NAMES}


def circular_difference(new_deg, old_deg):
    """Signed smallest rotation from old to new in (-180, 180] degrees."""
    new = np.asarray(new_deg, dtype=float)
    old = np.asarray(old_deg, dtype=float)
    return ((new - old + 180.0) % 360.0) - 180.0


def smooth_direction(direction_deg, window: int = 5) -> np.ndarray:
    """Circular moving average of a wind direction series (degrees)."""
    direction = np.asarray(direction_deg, dtype=float)
    if window <= 1:
        return direction % 360.0
    rad = np.radians(direction)
    n = len(direction)
    half = window // 2
    # Edge-aware normalisation: divide by the number of valid taps near the ends
    counts = np.array([
        max(1, min(n, i + half + 1) - max(0, i - half)) for i in range(n)
    ], dtype=float)
    pad = window // 2
    cos_pad = np.pad(np.cos(rad), pad, mode='constant', constant_values=0.0)
    sin_pad = np.pad(np.sin(rad), pad, mode='constant', constant_values=0.0)
    kernel = np.ones(window) / window
    cos_mean = np.convolve(cos_pad, kernel, mode='valid') * window / counts
    sin_mean = np.convolve(sin_pad, kernel, mode='valid') * window / counts
    return (np.degrees(np.arctan2(sin_mean, cos_mean)) % 360.0)


def compute_moisture_series(weather: dict, config: dict) -> np.ndarray:
    """Per-step moisture series using the same weights as the moisture proxy."""
    cfg = config.get('public_data', {}).get('moisture_proxy', {})
    w_hum = float(cfg.get('humidity_weight', 0.6))
    w_temp = float(cfg.get('temperature_weight', 0.25))
    w_precip = float(cfg.get('precipitation_weight', 0.15))

    humidity = np.asarray(weather['relative_humidity'], dtype=float)
    temperature = np.asarray(weather['temperature'], dtype=float)
    precipitation = np.asarray(weather.get('precipitation', np.zeros_like(humidity)), dtype=float)

    humidity_term = np.clip(humidity / 100.0, 0.0, 1.0)
    temperature_term = 1.0 - np.clip(temperature / 45.0, 0.0, 1.0)
    precipitation_term = (precipitation > 0).astype(float)
    moisture = (w_hum * humidity_term
                + w_temp * temperature_term
                + w_precip * precipitation_term)
    return np.clip(moisture, 0.0, 1.0).astype(np.float32)


def daytime_mask(time_strings, timezone_name: str = 'Asia/Calcutta',
                 start_hour: int = 10, end_hour: int = 17) -> np.ndarray:
    """Boolean mask for daytime steps (start_hour:00 to end_hour:00 local, both inclusive)."""
    times = pd.to_datetime(pd.Series(time_strings))
    if times.dt.tz is None:
        times = times.dt.tz_localize('UTC')
    local = times.dt.tz_convert(timezone_name)
    minutes = (local.dt.hour * 60 + local.dt.minute).to_numpy()
    return (minutes >= int(start_hour) * 60) & (minutes <= int(end_hour) * 60)


def _window_stats(weather: dict, start: int, window_steps: int,
                  span_delta: np.ndarray, span_valid: np.ndarray, span_steps: int,
                  moisture_series: np.ndarray, day_mask: np.ndarray,
                  shift_override: dict = None) -> dict:
    """Summary statistics for one window starting at `start`."""
    end = start + window_steps
    all_speed = np.asarray(weather['wind_speed'], dtype=float)
    speed = all_speed[start:end]
    humidity = np.asarray(weather['relative_humidity'][start:end], dtype=float)
    day = day_mask[start:end]
    daytime_mean = float(humidity[day].mean()) if day.any() else float('nan')

    if shift_override is not None:
        signed = float(shift_override['wind_shift_degrees'])
        local_step = int(shift_override['wind_shift_step_index'])
        global_step = int(shift_override['wind_shift_global_index'])
        wind_before = float(shift_override['wind_before'])
        wind_after = float(shift_override['wind_after'])
    else:
        candidates = [
            i for i in range(start, end - span_steps + 1)
            if 0 <= i < len(span_delta) and span_valid[i]
        ]
        if candidates:
            scores = np.abs(span_delta[candidates])
            best_i = int(candidates[int(np.argmax(scores))])
            signed = float(span_delta[best_i])
            local_step = best_i - start
            global_step = best_i
            wind_before = float(all_speed[best_i])
            wind_after = float(all_speed[best_i + span_steps])
        else:
            signed, local_step, global_step = 0.0, 0, start
            wind_before = wind_after = float('nan')

    return {
        'start_index': int(start),
        'end_index': int(end),
        'start_time': str(weather['time'][start]),
        'mean_wind_speed': float(speed.mean()),
        'max_wind_speed': float(speed.max()),
        'mean_humidity': float(humidity.mean()),
        'min_humidity': float(humidity.min()),
        'daytime_mean_humidity': daytime_mean,
        'min_moisture': float(np.asarray(moisture_series[start:end], dtype=float).min()),
        'wind_shift_degrees': signed,
        'wind_shift_abs_degrees': abs(signed),
        'wind_shift_span_steps': int(span_steps),
        'wind_shift_step_index': int(local_step),
        'wind_shift_end_step_index': int(local_step + span_steps),
        'wind_shift_global_index': int(global_step),
        'wind_shift_end_global_index': int(global_step + span_steps),
        'wind_shift_time': str(weather['time'][min(global_step, len(weather['time']) - 1)]),
        'wind_shift_end_time': str(weather['time'][min(global_step + span_steps, len(weather['time']) - 1)]),
        'wind_before': wind_before,
        'wind_after': wind_after,
    }


def select_windows(weather: dict, config: dict,
                   moisture_series: np.ndarray = None) -> dict:
    """
    Choose the three scenario windows from the weather series.

    Returns a dict with keys 'windy_dry', 'wind_shift', 'calm_baseline', plus
    'window_steps', 'windy_dry_min_humidity_percentile' and
    'windy_dry_min_humidity_threshold'.
    """
    cfg = config.get('public_data', {})
    scen = config.get('scenarios', {})
    step_minutes = int(cfg.get('weather_step_minutes', 10))
    window_hours = float(cfg.get('scenario_window_hours', 24))
    window_steps = int(round(window_hours * 60.0 / step_minutes))
    smooth_steps = int(cfg.get('scenario_direction_smooth_steps', 5))
    percentile = float(scen.get('windy_dry_min_humidity_percentile', 25))
    tz_name = str(scen.get('local_timezone', 'Asia/Calcutta'))
    day_start = int(scen.get('daytime_start_hour', 10))
    day_end = int(scen.get('daytime_end_hour', 17))
    span_steps = int(scen.get('wind_shift_span_steps', 6))
    min_speed = float(scen.get('wind_shift_min_speed', 1.5))
    fallback_min_speed = float(scen.get('wind_shift_fallback_min_speed', 0.5))
    hum_percentile = float(scen.get('wind_shift_humidity_percentile', 50))
    hum_fallback_percentile = float(scen.get('wind_shift_humidity_fallback_percentile', 75))

    n = len(weather['time'])
    if n < window_steps:
        raise ValueError(
            f"Weather series has {n} steps, fewer than one {window_steps}-step window"
        )
    if moisture_series is None:
        moisture_series = compute_moisture_series(weather, config)
    day_mask = daytime_mask(weather['time'], tz_name, day_start, day_end)

    speed = np.asarray(weather['wind_speed'], dtype=float)
    humidity = np.asarray(weather['relative_humidity'], dtype=float)
    direction = np.asarray(weather['wind_direction'], dtype=float)

    starts = list(range(0, n - window_steps + 1))
    mean_speed = np.array([speed[s:s + window_steps].mean() for s in starts])
    min_humidity = np.array([humidity[s:s + window_steps].min() for s in starts])

    # 1. windy_dry: highest mean wind among windows whose minimum humidity is in
    #    the lowest `percentile` percent of all windows.
    humidity_threshold = float(np.percentile(min_humidity, percentile))
    below = min_humidity <= humidity_threshold
    candidate_idx = np.where(below)[0]
    windy_idx = candidate_idx[int(np.argmax(mean_speed[candidate_idx]))]
    windy_start = starts[int(windy_idx)]

    # 2. wind_shift: circular direction change over a span_steps (1 hour) span of
    #    the smoothed direction, only where wind speed >= min_speed at both ends.
    #    Choose the largest absolute change, centre the window on it, and fall
    #    back to fallback_min_speed (0.5 m/s) if no span passes the limit.
    smoothed = smooth_direction(direction, smooth_steps)
    n_spans = max(n - span_steps, 0)
    if n_spans > 0:
        span_delta = circular_difference(smoothed[span_steps:], smoothed[:n_spans])
    else:
        span_delta = np.zeros(0, dtype=float)

    def _valid_spans(min_spd: float) -> np.ndarray:
        if n_spans <= 0:
            return np.zeros(0, dtype=bool)
        return (speed[:n_spans] >= min_spd) & (speed[span_steps:] >= min_spd)

    span_valid = _valid_spans(min_speed)
    fallback_used = False
    threshold_used = min_speed
    if not span_valid.any():
        fallback_used = True
        threshold_used = fallback_min_speed
        span_valid = _valid_spans(fallback_min_speed)
    if not span_valid.any() and n_spans > 0:
        # Last resort for a nearly calm series: allow every span
        threshold_used = 0.0
        span_valid = np.ones(n_spans, dtype=bool)
    if n_spans <= 0:
        raise ValueError(f"Weather series has {n} steps, too short for a {span_steps}-step wind span")

    # Humidity filter for wind_shift: the 144-step window centred on a span
    # must have its minimum humidity in the lowest `hum_percentile`% of all
    # windows. If no speed-qualified span passes, relax to 75%, then to no limit.
    span_window_starts = np.clip(
        np.round(np.arange(n_spans) + span_steps / 2.0 - window_steps / 2.0).astype(int),
        0, n - window_steps,
    )
    span_window_min_humidity = min_humidity[span_window_starts]
    speed_valid_idx = np.where(span_valid)[0]
    hum_percentile_used = None
    hum_threshold_used = float('nan')
    hum_fallback_used = False
    candidates = None
    for pct in (hum_percentile, hum_fallback_percentile, None):
        if pct is None:
            candidates = speed_valid_idx
            hum_percentile_used = None
            hum_threshold_used = float('nan')
            hum_fallback_used = True
            break
        threshold = float(np.percentile(min_humidity, pct))
        subset = speed_valid_idx[span_window_min_humidity[speed_valid_idx] <= threshold]
        if subset.size:
            candidates = subset
            hum_percentile_used = float(pct)
            hum_threshold_used = threshold
            hum_fallback_used = (float(pct) != hum_percentile)
            break
    best_span = int(candidates[int(np.argmax(np.abs(span_delta[candidates])))])
    event_centre = best_span + span_steps / 2.0
    shift_start = int(np.clip(round(event_centre - window_steps / 2.0),
                              0, n - window_steps))
    shift_event = {
        'wind_shift_degrees': float(span_delta[best_span]),
        'wind_shift_step_index': int(best_span - shift_start),
        'wind_shift_global_index': int(best_span),
        'wind_before': float(speed[best_span]),
        'wind_after': float(speed[best_span + span_steps]),
    }

    # 3. calm_baseline: lowest mean wind speed
    calm_start = starts[int(np.argmin(mean_speed))]

    result = {
        'window_steps': int(window_steps),
        'step_minutes': step_minutes,
        'smooth_steps': smooth_steps,
        'windy_dry_min_humidity_percentile': percentile,
        'windy_dry_min_humidity_threshold': humidity_threshold,
        'timezone': tz_name,
        'daytime_start_hour': day_start,
        'daytime_end_hour': day_end,
        'wind_shift_span_steps': span_steps,
        'wind_shift_min_speed': min_speed,
        'wind_shift_fallback_min_speed': fallback_min_speed,
        'wind_shift_fallback_used': bool(fallback_used),
        'wind_shift_speed_threshold_used': float(threshold_used),
        'wind_shift_humidity_percentile': hum_percentile,
        'wind_shift_humidity_fallback_percentile': hum_fallback_percentile,
        'wind_shift_humidity_percentile_used': hum_percentile_used,
        'wind_shift_humidity_threshold_used': hum_threshold_used,
        'wind_shift_humidity_fallback_used': bool(hum_fallback_used),
        'windy_dry': _window_stats(weather, windy_start, window_steps, span_delta,
                                   span_valid, span_steps, moisture_series, day_mask),
        'wind_shift': _window_stats(weather, shift_start, window_steps, span_delta,
                                    span_valid, span_steps, moisture_series, day_mask,
                                    shift_override=shift_event),
        'calm_baseline': _window_stats(weather, calm_start, window_steps, span_delta,
                                       span_valid, span_steps, moisture_series, day_mask),
    }
    return result


def save_scenario_files(weather: dict, selection: dict, config: dict,
                        scenarios_dir: Path, moisture_series: np.ndarray) -> dict:
    """Save one .npz per scenario and return the saved paths."""
    scenarios_dir = Path(scenarios_dir)
    scenarios_dir.mkdir(parents=True, exist_ok=True)
    window_steps = int(selection['window_steps'])
    saved = {}
    names = selection.get('scenario_names', scenario_names_for_factor(1.0))
    stress_factor = float(selection.get('stress_wind_factor', 1.0))
    for name in SCENARIO_NAMES:
        info = selection[name]
        start = info['start_index']
        end = start + window_steps
        label = names[name]
        path = scenarios_dir / f'{label}.npz'
        np.savez(
            path,
            time=np.asarray(weather['time'][start:end]),
            wind_speed=np.asarray(weather['wind_speed'][start:end], dtype=np.float32),
            wind_direction=np.asarray(weather['wind_direction'][start:end], dtype=np.float32),
            wind_u=np.asarray(weather['wind_u'][start:end], dtype=np.float32),
            wind_v=np.asarray(weather['wind_v'][start:end], dtype=np.float32),
            temperature=np.asarray(weather['temperature'][start:end], dtype=np.float32),
            relative_humidity=np.asarray(weather['relative_humidity'][start:end], dtype=np.float32),
            moisture=np.asarray(moisture_series[start:end], dtype=np.float32),
            stress_wind_factor=np.float32(stress_factor),
        )
        saved[name] = str(path)
    return saved


def write_scenarios_report(selection: dict, saved_paths: dict,
                           report_path: Path, config: dict) -> str:
    """Write docs/scenarios.md with the scenario table and notes."""
    cfg = config.get('public_data', {})
    step_minutes = selection['step_minutes']
    lines = [
        "# Weather scenarios",
        "",
        f"Source: `weather_10min.npz` ({step_minutes}-minute steps). Each scenario is a "
        f"{selection['window_steps']}-step ({selection['window_steps'] * step_minutes // 60} hour) window.",
        "",
        f"| Scenario | Start time | Mean wind (m/s) | Max wind (m/s) | Mean humidity (%) | "
        f"Min humidity (%) | Daytime mean humidity (%) | Min moisture | "
        f"Wind-shift size ({selection['wind_shift_span_steps']}-step span, deg) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    names = selection.get('scenario_names', scenario_names_for_factor(1.0))
    stress_factor = float(selection.get('stress_wind_factor', 1.0))
    for name in SCENARIO_NAMES:
        info = selection[name]
        shift_text = f"{info['wind_shift_degrees']:+.1f} at local steps {info['wind_shift_step_index']}-{info['wind_shift_end_step_index']}"
        if not np.isfinite(info['wind_before']) or not np.isfinite(info['wind_after']):
            shift_text = "no span above speed limit"
        lines.append(
            f"| {names[name]} | {info['start_time']} | {info['mean_wind_speed']:.2f} | "
            f"{info['max_wind_speed']:.2f} | {info['mean_humidity']:.1f} | "
            f"{info['min_humidity']:.1f} | {info['daytime_mean_humidity']:.1f} | "
            f"{info['min_moisture']:.3f} | {shift_text} |"
        )
    lines.append("")

    shift = selection['wind_shift']
    if selection['wind_shift_fallback_used']:
        fallback_text = (
            f"Fallback used: no {selection['wind_shift_span_steps']}-step span met the "
            f"{selection['wind_shift_min_speed']:g} m/s limit at both ends, so spans with wind "
            f"speed >= {selection['wind_shift_fallback_min_speed']:g} m/s at both ends were used"
            if selection['wind_shift_speed_threshold_used'] == selection['wind_shift_fallback_min_speed']
            else (
                f"Fallback used: no {selection['wind_shift_span_steps']}-step span met the "
                f"{selection['wind_shift_min_speed']:g} m/s or "
                f"{selection['wind_shift_fallback_min_speed']:g} m/s limit at both ends, so all "
                f"spans were allowed"
            )
        ) + "."
    else:
        fallback_text = (
            f"No fallback needed: every selected span endpoint has wind speed >= "
            f"{selection['wind_shift_min_speed']:g} m/s."
        )
    hum_used = selection['wind_shift_humidity_percentile_used']
    if not selection['wind_shift_humidity_fallback_used'] and hum_used is not None:
        humidity_text = (
            f"Humidity filter used: {hum_used:g}% (window minimum humidity threshold = "
            f"{selection['wind_shift_humidity_threshold_used']:.1f}%)."
        )
    elif hum_used is not None:
        humidity_text = (
            f"Humidity fallback used: no speed-qualified span had its window minimum humidity in "
            f"the lowest {selection['wind_shift_humidity_percentile']:g}% of all windows; fell back "
            f"to the lowest {hum_used:g}% (threshold = "
            f"{selection['wind_shift_humidity_threshold_used']:.1f}%)."
        )
    else:
        humidity_text = (
            f"Humidity limit removed: no speed-qualified span had its window minimum humidity in "
            f"the lowest {selection['wind_shift_humidity_percentile']:g}% or "
            f"{selection['wind_shift_humidity_fallback_percentile']:g}% of all windows; no humidity "
            f"limit was applied."
        )
    lines.extend([
        "## Scenario details",
        "",
        f"- **Humidity and moisture columns**: minimum humidity is the lowest relative humidity "
        f"in the window. Daytime mean humidity uses 10:00 to 17:00 local time "
        f"({selection['timezone']}), inclusive of both ends. Minimum moisture is the lowest "
        f"per-step moisture value in the window.",
        (
            f"- **Wind stress factor**: {stress_factor:g} (what-if run, NOT observed weather). "
            f"`wind_speed`, `wind_u` and `wind_v` in the saved `*_stress.npz` files and in the "
            f"wind columns of this table are multiplied by {stress_factor:g}; wind direction is "
            f"unchanged. Scenario selection used the unscaled weather. Each .npz stores the "
            f"`stress_wind_factor` value."
            if stress_factor != 1.0 else
            "- **Wind stress factor**: 1.0 (default). No wind scaling was applied."
        ),
        f"- **windy_dry selection**: highest mean wind speed among windows whose minimum "
        f"humidity is in the lowest {selection['windy_dry_min_humidity_percentile']:g}% of all "
        f"windows. Percentile used: {selection['windy_dry_min_humidity_percentile']:g}% "
        f"(minimum-humidity threshold = {selection['windy_dry_min_humidity_threshold']:.1f}%).",
        f"- **wind_shift humidity filter**: {humidity_text}",
        "",
        "1. **windy_dry**: highest mean wind speed among windows whose minimum humidity is in the "
        f"lowest {selection['windy_dry_min_humidity_percentile']:g}% of the box's candidate windows.",
        "2. **wind_shift**: smooth the wind direction (circular moving average, "
        f"window {selection['smooth_steps']} steps), measure the circular direction change "
        f"over a {selection['wind_shift_span_steps']}-step span, keep spans with wind speed "
        f">= {selection['wind_shift_min_speed']:g} m/s at both ends, and choose the largest "
        f"absolute change. Only spans whose centred {selection['window_steps']}-step window has "
        f"minimum humidity in the lowest {selection['wind_shift_humidity_percentile']:g}% of all "
        f"windows are used (fallback: lowest "
        f"{selection['wind_shift_humidity_fallback_percentile']:g}%, then no humidity limit). "
        f"Event: {shift['wind_shift_degrees']:+.1f} degrees from local step "
        f"{shift['wind_shift_step_index']} to step {shift['wind_shift_end_step_index']} "
        f"({shift['wind_shift_time']} to {shift['wind_shift_end_time']}), wind speed before "
        f"{shift['wind_before']:.2f} m/s and after {shift['wind_after']:.2f} m/s. "
        f"Chosen window minimum humidity {shift['min_humidity']:.1f}% and minimum moisture "
        f"{shift['min_moisture']:.3f}. "
        "Circular differences are used, so wrap-around at 0/360 degrees is handled correctly. "
        + fallback_text + " " + humidity_text,
        "3. **calm_baseline**: lowest mean wind speed.",
        "",
        "Saved files: " + ", ".join(f"`{Path(p).name}`" for p in saved_paths.values()),
        "",
        "## Moisture modelling assumption",
        "",
        "The per-step `moisture` array in each scenario file uses the same weights as the "
        "moisture proxy layer (`humidity_weight`, `temperature_weight`, `precipitation_weight` "
        "under `public_data.moisture_proxy` in `config.yaml`). Moisture varies over time but "
        "**not in space**: there is one value per time step, applied uniformly to all 64x64 "
        "cells. This is a modelling assumption, because the weather data comes from a single "
        "Open-Meteo point for the whole 6.4 km box. A spatial moisture layer would need "
        "gridded weather or soil data.",
        "",
    ])
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines))
    return str(report_path)


def plot_scenarios(weather: dict, selection: dict, plot_path: Path) -> str:
    """Plot wind speed and direction for each scenario (3 rows x 2 columns)."""
    window_steps = int(selection['window_steps'])
    step_minutes = selection['step_minutes']
    smooth_steps = selection['smooth_steps']
    hours = np.arange(window_steps) * step_minutes / 60.0

    names = selection.get('scenario_names', scenario_names_for_factor(1.0))
    stress_factor = float(selection.get('stress_wind_factor', 1.0))
    fig, axes = plt.subplots(3, 2, figsize=(14, 11))
    for row, name in enumerate(SCENARIO_NAMES):
        info = selection[name]
        label = names[name]
        start = info['start_index']
        end = start + window_steps
        speed = np.asarray(weather['wind_speed'][start:end], dtype=float)
        direction = np.asarray(weather['wind_direction'][start:end], dtype=float)
        smoothed = smooth_direction(direction, smooth_steps)

        ax_speed = axes[row, 0]
        ax_speed.plot(hours, speed, color='#2E86AB', lw=1.8)
        ax_speed.set_title(f"{label}: wind speed (start {info['start_time']})")
        ax_speed.set_ylabel('Wind speed (m/s)')
        ax_speed.grid(alpha=0.3)
        ax_speed.text(
            0.02, 0.98,
            f"mean {info['mean_wind_speed']:.2f} / max {info['max_wind_speed']:.2f} m/s\n"
            f"humidity mean {info['mean_humidity']:.1f}%, min {info['min_humidity']:.1f}%, "
            f"daytime 10-17 {info['daytime_mean_humidity']:.1f}%\n"
            f"min moisture {info['min_moisture']:.3f}",
            transform=ax_speed.transAxes, va='top', ha='left', fontsize=8,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.85, edgecolor='#cccccc'),
        )

        ax_dir = axes[row, 1]
        ax_dir.plot(hours, direction, color='#f39c12', lw=1.0, alpha=0.7, label='10-min direction')
        ax_dir.plot(hours, smoothed, color='#2c3e50', lw=1.8, label=f'smoothed ({smooth_steps} steps)')
        ax_dir.set_ylim(0, 360)
        ax_dir.set_yticks([0, 90, 180, 270, 360])
        ax_dir.set_ylabel('Wind direction (deg, from)')
        ax_dir.set_title(f"{label}: wind direction")
        ax_dir.grid(alpha=0.3)
        ax_dir.legend(fontsize=8, loc='best')

        if name == 'wind_shift':
            event_hours = info['wind_shift_step_index'] * step_minutes / 60.0
            end_hours = info['wind_shift_end_step_index'] * step_minutes / 60.0
            ax_dir.axvspan(event_hours, end_hours, color='#c0392b', alpha=0.15)
            ax_dir.axvline(event_hours, color='#c0392b', ls='--', lw=1.5)
            ax_dir.annotate(
                f"{info['wind_shift_degrees']:+.1f}° over "
                f"{info['wind_shift_span_steps']} steps\n"
                f"wind {info['wind_before']:.1f} → {info['wind_after']:.1f} m/s\n"
                f"min RH {info['min_humidity']:.0f}%, min moisture {info['min_moisture']:.2f}",
                xy=(end_hours, 0.5), xycoords=('data', 'axes fraction'),
                xytext=(6, 0), textcoords='offset points', color='#c0392b', fontsize=8,
            )
            ax_speed.axvspan(event_hours, end_hours, color='#c0392b', alpha=0.12)

    for col in range(2):
        axes[2, col].set_xlabel('Hours from window start')
    title = 'Candidate 24-hour weather scenarios (north-up grid weather)'
    if stress_factor != 1.0:
        title += f' — wind stress x{stress_factor:g} (what-if)'
    fig.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout(rect=(0, 0, 1, 0.96))
    plot_path = Path(plot_path)
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(plot_path, dpi=150, facecolor='white')
    plt.close(fig)
    return str(plot_path)


def run_scenarios(config_path: str = "config.yaml") -> dict:
    """Load weather_10min.npz, pick and save the 3 scenarios, report and plot."""
    config = load_config(config_path)
    cfg = config.get('public_data', {})
    layers_dir = Path(cfg.get('layers_dir', 'data/processed/public'))
    weather_path = layers_dir / 'weather_10min.npz'
    if not weather_path.exists():
        raise FileNotFoundError(
            f"Missing weather series: {weather_path}. Run: python -m src.data.build_public_layers"
        )
    scenarios_dir = Path(cfg.get('scenarios_dir', str(layers_dir / 'scenarios')))
    report_path = Path(cfg.get('scenarios_report_path', 'docs/scenarios.md'))
    plot_path = Path(cfg.get('scenarios_plot_path', 'docs/scenarios.png'))

    raw = np.load(weather_path, allow_pickle=False)
    weather = {key: raw[key] for key in raw.files}
    missing = [key for key in REQUIRED_WEATHER_KEYS if key not in weather]
    if missing:
        raise ValueError(f"Weather file {weather_path} is missing arrays: {missing}")

    stress_factor = float(config.get('scenarios', {}).get('stress_wind_factor', 1.0))
    if not np.isfinite(stress_factor) or stress_factor <= 0:
        raise ValueError(
            f"scenarios.stress_wind_factor must be a positive number, got {stress_factor}"
        )

    moisture_series = compute_moisture_series(weather, config)
    selection = select_windows(weather, config, moisture_series=moisture_series)
    names = scenario_names_for_factor(stress_factor)
    selection['stress_wind_factor'] = stress_factor
    selection['scenario_names'] = names
    if stress_factor != 1.0:
        # Optional what-if stress: applied AFTER window selection. Scale wind
        # fields only; direction, humidity, temperature and moisture are unchanged.
        for base_name in SCENARIO_NAMES:
            info = selection[base_name]
            for field in ['mean_wind_speed', 'max_wind_speed', 'wind_before', 'wind_after']:
                if np.isfinite(info[field]):
                    info[field] = float(info[field]) * stress_factor
        save_weather = dict(weather)
        for key in ['wind_speed', 'wind_u', 'wind_v']:
            save_weather[key] = (np.asarray(weather[key], dtype=np.float32) * stress_factor).astype(np.float32)
    else:
        save_weather = weather

    saved = save_scenario_files(save_weather, selection, config, scenarios_dir, moisture_series)
    write_scenarios_report(selection, saved, report_path, config)
    plot_scenarios(save_weather, selection, plot_path)

    print(f"Scenario window: {selection['window_steps']} steps "
          f"({selection['window_steps'] * selection['step_minutes'] // 60} hours)")
    if stress_factor != 1.0:
        print(f"Stress factor: {stress_factor:g} — wind_speed, wind_u, wind_v scaled; "
              f"scenario labels get '_stress' suffix (what-if, not observed weather)")
    else:
        print("Stress factor: 1.0 (no wind scaling)")
    print(f"windy_dry humidity percentile used: {selection['windy_dry_min_humidity_percentile']:g}% "
          f"(min-humidity threshold {selection['windy_dry_min_humidity_threshold']:.1f}%)")
    for name in SCENARIO_NAMES:
        info = selection[name]
        print(
            f"  {names[name]}: start={info['start_time']}, "
            f"mean wind={info['mean_wind_speed']:.2f} m/s, max={info['max_wind_speed']:.2f} m/s, "
            f"mean humidity={info['mean_humidity']:.1f}%, "
            f"min humidity={info['min_humidity']:.1f}%, "
            f"daytime mean humidity={info['daytime_mean_humidity']:.1f}%, "
            f"min moisture={info['min_moisture']:.3f}, "
            f"wind shift={info['wind_shift_degrees']:+.1f} deg over "
            f"{info['wind_shift_span_steps']} steps from local step "
            f"{info['wind_shift_step_index']} to {info['wind_shift_end_step_index']} "
            f"({info['wind_shift_time']}), wind before={info['wind_before']:.2f} m/s, "
            f"after={info['wind_after']:.2f} m/s"
        )
        print(f"    saved {saved[name]}")
    if selection['wind_shift_fallback_used']:
        print(f"  wind_shift fallback used: speed threshold {selection['wind_shift_speed_threshold_used']:g} m/s "
              f"(limit was {selection['wind_shift_min_speed']:g} m/s at both span ends)")
    else:
        print(f"  wind_shift: no fallback needed (speed limit {selection['wind_shift_min_speed']:g} m/s met at both ends)")
    hum_used = selection['wind_shift_humidity_percentile_used']
    if not selection['wind_shift_humidity_fallback_used'] and hum_used is not None:
        print(f"  wind_shift humidity filter used: {hum_used:g}% "
              f"(threshold {selection['wind_shift_humidity_threshold_used']:.1f}%)")
    elif hum_used is not None:
        print(f"  wind_shift humidity fallback used: {hum_used:g}% "
              f"(threshold {selection['wind_shift_humidity_threshold_used']:.1f}%)")
    else:
        print("  wind_shift humidity limit removed: no humidity filter applied")
    print(f"Report saved to {report_path}")
    print(f"Plot saved to {plot_path}")

    return {'selection': selection, 'saved': saved,
            'report': str(report_path), 'plot': str(plot_path)}


def main():
    parser = argparse.ArgumentParser(
        description='Pick 3 candidate 24-hour weather scenarios from weather_10min.npz'
    )
    parser.add_argument('--config', default='config.yaml', help='Config file path')
    args = parser.parse_args()
    run_scenarios(args.config)


if __name__ == '__main__':
    main()
