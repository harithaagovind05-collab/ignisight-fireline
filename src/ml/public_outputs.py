"""Public-data outputs for the Nilgiris test area.

Builds the outputs the simulator needs from the public layers in
data/processed/public/:

    risk_map           (64, 64) float32, 0 to 1
    vulnerability_map  (64, 64) float32, 0 to 1
    spread_prior       (8, 64, 64) float32, probability to each neighbour in one
                       10-minute step (axis 0 order: N, NE, E, SE, S, SW, W, NW)

Risk source (config `risk.source`):
    "heuristic" (default)
        normalised(vegetation x (1 - moisture) x (1 + slope_factor)),
        slope_factor = slope_weight * slope_deg / slope_reference_deg
        Coefficients live in config.yaml under `risk.heuristic`.
        NOT TRAINED, no fire labels for this area.
    "model"
        Calibrated best model (random_forest) trained on synthetic data.
        All 21 training features are built from the public layers, the
        scenario weather and the scenario timestamps. The public area has no
        fire labels, so treat the output as a synthetic-trained reference only.

Cells with vegetation == 0 are non-burnable: risk is 0 there and no spread
prior points into them.

Usage:
    python -m src.ml.public_outputs --scenario windy_dry
    python -m src.ml.public_outputs --scenario windy_dry --step 12
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.ml.spread_prior import (
    DEFAULT_PARAMS,
    DIRECTIONS,
    DIRECTION_NAMES,
    compute_spread_prior as _core_spread_prior,
)
from src.ml.vulnerability import compute_vulnerability

HEURISTIC_LABEL = "not trained, no fire labels for this area"
MODEL_LABEL = "trained on synthetic data; no fire labels for this area"
REPORT_MARKER_START = "<!-- public_outputs:start -->"
REPORT_MARKER_END = "<!-- public_outputs:end -->"


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def _layers_dir(config: dict) -> Path:
    return Path(config.get('public_data', {}).get('layers_dir', 'data/processed/public'))


def _scenarios_dir(config: dict) -> Path:
    return Path(config.get('public_data', {}).get('scenarios_dir', 'data/processed/public/scenarios'))


def load_public_layers(config_path: str = "config.yaml") -> dict:
    """Load the 64x64 public layers and the layers metadata."""
    config = load_config(config_path)
    folder = _layers_dir(config)
    names = ['elevation', 'slope', 'vegetation', 'moisture', 'wind_u', 'wind_v']
    layers = {}
    for name in names:
        path = folder / f'{name}.npy'
        if not path.exists():
            raise FileNotFoundError(f"Missing public layer: {path}")
        layers[name] = np.load(path).astype(np.float32)
    meta_path = folder / 'layers_meta.json'
    layers['meta'] = json.loads(meta_path.read_text(encoding='utf-8')) if meta_path.exists() else {}
    return layers


def _to_series(value) -> np.ndarray:
    arr = np.asarray(value)
    if arr.ndim == 0:
        return arr.reshape(1)
    return arr.reshape(-1)


def load_scenario(scenario_name_or_weather, config_path: str = "config.yaml") -> tuple:
    """Load a scenario .npz by name, or accept a weather dict.

    Returns:
        (name, weather) where weather maps keys to 1D arrays (scalar inputs are
        stored as length-1 arrays).
    """
    if isinstance(scenario_name_or_weather, str):
        config = load_config(config_path)
        path = _scenarios_dir(config) / f"{scenario_name_or_weather}.npz"
        if not path.exists():
            raise FileNotFoundError(
                f"Scenario not found: {path}. Run python -m src.data.scenarios first."
            )
        data = np.load(path, allow_pickle=True)
        weather = {k: _to_series(data[k]) for k in data.files}
        return scenario_name_or_weather, weather
    if isinstance(scenario_name_or_weather, dict):
        weather = {k: _to_series(v) for k, v in scenario_name_or_weather.items()
                   if k not in ('name', 'scenario')}
        name = str(scenario_name_or_weather.get('name', 'custom'))
        return name, weather
    raise TypeError("scenario_name_or_weather must be a scenario name or a dictionary")


def _at_step(weather: dict, key: str, step: int, default=None):
    if key not in weather:
        if default is None:
            raise KeyError(f"Weather key missing: {key}")
        return default
    arr = _to_series(weather[key])
    if arr.size == 1:
        return arr[0]
    return arr[step]


def _burnable_mask(vegetation: np.ndarray) -> np.ndarray:
    return np.asarray(vegetation, dtype=np.float64) > 0.0


def _shift_neighbour(arr: np.ndarray, drow: int, dcol: int) -> np.ndarray:
    """Neighbour value at offset (drow, dcol) for every cell, edge padding."""
    padded = np.pad(arr, 1, mode='edge')
    h, w = arr.shape
    return padded[1 + drow:1 + drow + h, 1 + dcol:1 + dcol + w]


def compute_heuristic_risk(vegetation: np.ndarray,
                           moisture,
                           slope: np.ndarray,
                           config_path: str = "config.yaml",
                           config: dict = None) -> np.ndarray:
    """Physics-style risk prior, documented and NOT trained.

    raw = vegetation x (1 - moisture) x (1 + slope_factor)
    slope_factor = slope_weight * slope_deg / slope_reference_deg

    Min-max normalised over burnable cells (vegetation > 0) to [0, 1].
    Non-burnable cells (vegetation == 0) get exactly 0.

    Returns:
        float32 array (H, W) in [0, 1]
    """
    if config is None:
        config = load_config(config_path)
    h = config.get('risk', {}).get('heuristic', {})
    slope_weight = float(h.get('slope_weight', 1.0))
    slope_reference = float(h.get('slope_reference_deg', 30.0))

    veg = np.asarray(vegetation, dtype=np.float64)
    slope_deg = np.clip(np.asarray(slope, dtype=np.float64), 0.0, None)
    moisture_arr = np.broadcast_to(np.asarray(moisture, dtype=np.float64), veg.shape)
    moisture_arr = np.clip(moisture_arr, 0.0, 1.0)

    slope_factor = slope_weight * slope_deg / slope_reference
    raw = veg * (1.0 - moisture_arr) * (1.0 + slope_factor)

    burnable = veg > 0.0
    risk = np.zeros(veg.shape, dtype=np.float64)
    if burnable.any():
        values = raw[burnable]
        lo = float(values.min())
        hi = float(values.max())
        if hi - lo > 1e-12:
            risk[burnable] = np.clip((values - lo) / (hi - lo), 0.0, 1.0)
    risk[~burnable] = 0.0
    return risk.astype(np.float32)


def compute_spread_prior(layers: dict,
                         moisture,
                         wind_u,
                         wind_v,
                         config_path: str = "config.yaml",
                         params: dict = None) -> np.ndarray:
    """Spread prior for one 10-minute step on the public grid.

    Uses the public elevation surface (the `slope` argument of
    src.ml.spread_prior.compute_spread_prior is the elevation surface in
    metres), public vegetation, the moisture at the step and the wind at the
    step. Fully vectorised, no model is loaded. Probability into a
    non-burnable destination cell (vegetation == 0) is set to 0.

    Returns:
        float32 array (8, H, W) in [0, 1]
    """
    elevation = np.asarray(layers['elevation'], dtype=np.float64)
    vegetation = np.asarray(layers['vegetation'], dtype=np.float64)
    if params is None:
        # Load the coefficients once here, then call the vectorised core
        config = load_config(config_path)
        params = {**DEFAULT_PARAMS, **config.get('spread_prior', {})}
    prior = _core_spread_prior(
        elevation, vegetation, moisture, wind_u, wind_v,
        config_path=None, params=params,
    )

    burnable = _burnable_mask(vegetation)
    out = prior.astype(np.float32, copy=True)
    for k, (_, dx, dy) in enumerate(DIRECTIONS):
        target_burnable = _shift_neighbour(burnable, int(dy), int(dx))
        out[k][~target_burnable] = 0.0
    return out


def _met_wind_direction(u: float, v: float) -> float:
    """Meteorological wind direction (degrees from north, clockwise)."""
    return float((90.0 - np.degrees(np.arctan2(v, u))) % 360.0)


def _dryness_over_weather_series(config: dict, config_path: str) -> tuple:
    """Compute the dryness index over the full public weather series.

    features.compute_dryness_index normalises with the min and max of its input.
    A single step has one temperature/humidity/wind value for the whole grid, so
    the index is computed over the full 10-minute series and then looked up by
    timestamp.

    Returns:
        (times, dryness) or (None, None) if the weather file is missing.
    """
    from src.ml.features import compute_dryness_index

    weather_path = _layers_dir(config) / 'weather_10min.npz'
    if not weather_path.exists():
        return None, None
    weather = np.load(weather_path, allow_pickle=True)
    times = np.asarray(weather['time']).astype(str)
    dryness = compute_dryness_index(
        np.asarray(weather['temperature'], dtype=float),
        np.asarray(weather['relative_humidity'], dtype=float),
        np.asarray(weather['wind_speed'], dtype=float),
    )
    return times, dryness


def _compute_model_risk(layers: dict,
                        weather: dict,
                        step: int,
                        config_path: str = "config.yaml",
                        config: dict = None) -> np.ndarray:
    """Risk map from the calibrated best model, using the 21 training features.

    Feature sources:
      elevation, slope, vegetation  public layers
      wind_u, wind_v, wind_speed, wind_direction, temperature, humidity
                                    scenario weather at the step (uniform grid)
      month/day sine/cosine, fire_season, month_num, day_num
                                    scenario timestamp at the step
      veg_density, temp_humidity_ratio, wind_dryness, elev_band
                                    derived with the formulas in src/ml/features.py
      dryness_index                 normalised over the full weather series
    Non-burnable cells (vegetation == 0) get exactly 0.
    """
    from src.ml.api import _load_cached_model
    from src.ml.features import compute_vegetation_density
    from src.ml.predict import _get_expected_features

    if config is None:
        config = load_config(config_path)
    vegetation = np.asarray(layers['vegetation'], dtype=np.float64)
    elevation = np.asarray(layers['elevation'], dtype=np.float64)
    slope = np.asarray(layers['slope'], dtype=np.float64)
    h, w = vegetation.shape
    n = h * w

    wind_u = float(np.asarray(_at_step(weather, 'wind_u', step)).mean())
    wind_v = float(np.asarray(_at_step(weather, 'wind_v', step)).mean())
    wind_speed = float(np.hypot(wind_u, wind_v))
    wind_direction = _met_wind_direction(wind_u, wind_v)
    temperature = float(_at_step(weather, 'temperature', step))
    humidity_key = 'relative_humidity' if 'relative_humidity' in weather else 'humidity'
    humidity = float(_at_step(weather, humidity_key, step))

    time_raw = weather.get('time')
    if time_raw is None:
        raise KeyError("Weather dict needs 'time' for the model risk source")
    times = _to_series(time_raw).astype(str)
    time_str = str(times[0] if times.size == 1 else times[step])
    ts = pd.Timestamp(time_str)

    month_num = int(ts.month)
    day_num = int(ts.dayofweek)  # Monday=0 .. Sunday=6, same as features.compute_temporal_features
    month_sin = float(np.sin(2 * np.pi * month_num / 12))
    month_cos = float(np.cos(2 * np.pi * month_num / 12))
    day_sin = float(np.sin(2 * np.pi * day_num / 7))
    day_cos = float(np.cos(2 * np.pi * day_num / 7))
    fire_season = float(month_num in (6, 7, 8))

    weather_times, weather_dryness = _dryness_over_weather_series(config, config_path)
    if weather_times is not None:
        idx = int(np.searchsorted(weather_times, time_str))
        if idx < len(weather_times) and weather_times[idx] == time_str:
            dryness_index = float(weather_dryness[idx])
        else:
            dryness_index = 0.0
    else:
        dryness_index = 0.0

    neighbour_radius = float(config.get('features', {}).get('neighbor_radius', 1.0))
    x_flat = np.tile(np.arange(w, dtype=float), h)
    y_flat = np.repeat(np.arange(h, dtype=float), w)
    veg_density = compute_vegetation_density(
        vegetation.ravel(), x_flat, y_flat, radius=neighbour_radius
    ).reshape(h, w)
    elev_band = pd.cut(elevation.ravel(), bins=5, labels=False).astype(float)

    df = pd.DataFrame({
        'elevation': elevation.ravel(),
        'temperature': np.full(n, temperature),
        'humidity': np.full(n, humidity),
        'wind_speed': np.full(n, wind_speed),
        'wind_direction': np.full(n, wind_direction),
        'vegetation': vegetation.ravel(),
        'month_num': np.full(n, month_num),
        'day_num': np.full(n, day_num),
        'month_sin': np.full(n, month_sin),
        'month_cos': np.full(n, month_cos),
        'day_sin': np.full(n, day_sin),
        'day_cos': np.full(n, day_cos),
        'fire_season': np.full(n, fire_season),
        'slope': slope.ravel(),
        'wind_u': np.full(n, wind_u),
        'wind_v': np.full(n, wind_v),
        'dryness_index': np.full(n, dryness_index),
        'veg_density': veg_density.ravel(),
        'temp_humidity_ratio': np.full(n, temperature / (humidity + 1e-6)),
        'wind_dryness': np.full(n, wind_speed * dryness_index),
        'elev_band': elev_band,
    })

    model_name, model, scaler = _load_cached_model(config_path)
    expected = _get_expected_features(model)
    X = df[expected] if expected is not None else df.select_dtypes(include=[np.number])
    if model_name == 'logistic_regression' and not hasattr(model, 'calibrated_classifiers_'):
        if scaler is None:
            raise FileNotFoundError("Scaler not found for logistic regression")
        probs = model.predict_proba(scaler.transform(X))[:, 1]
    else:
        probs = model.predict_proba(X)[:, 1]

    risk = probs.reshape(h, w).astype(np.float32)
    risk[~_burnable_mask(vegetation)] = 0.0
    return risk


def compute_risk_map(layers: dict,
                     moisture,
                     weather: dict = None,
                     step: int = 0,
                     config_path: str = "config.yaml",
                     config: dict = None) -> tuple:
    """Return (risk_map, risk_source, label)."""
    if config is None:
        config = load_config(config_path)
    risk_cfg = config.get('risk', {})
    source = str(risk_cfg.get('source', 'heuristic')).lower()
    vegetation = layers['vegetation']
    if source == 'heuristic':
        risk = compute_heuristic_risk(
            vegetation, moisture, layers['slope'], config_path=config_path, config=config
        )
        return risk, 'heuristic', HEURISTIC_LABEL
    if source == 'model':
        if weather is None:
            raise ValueError("risk.source='model' needs the scenario weather")
        risk = _compute_model_risk(layers, weather, step, config_path=config_path, config=config)
        return risk, 'model', MODEL_LABEL
    raise ValueError(f"Unknown risk.source: {source!r}. Use 'heuristic' or 'model'.")


def compute_vulnerability_map(risk_map: np.ndarray,
                              layers: dict,
                              wind_u,
                              wind_v,
                              config_path: str = "config.yaml",
                              config: dict = None) -> np.ndarray:
    """Vulnerability from the risk map, public vegetation and wind at the step."""
    if config is None:
        config = load_config(config_path)
    v = config.get('vulnerability', {})
    vuln = compute_vulnerability(
        risk_map,
        layers['vegetation'],
        layers['slope'],
        wind_u,
        wind_v,
        kernel_size=int(v.get('kernel_size', 7)),
        sigma_along=float(v.get('sigma_along', 2.0)),
        sigma_across=float(v.get('sigma_across', 1.0)),
        fuel_threshold=float(v.get('fuel_threshold', 0.5)),
    )
    vuln = np.asarray(vuln, dtype=np.float32)
    vuln[~_burnable_mask(layers['vegetation'])] = 0.0
    return vuln


def build_public_outputs(scenario_name_or_weather,
                         step: int = 0,
                         config_path: str = "config.yaml",
                         layers: dict = None,
                         params: dict = None) -> dict:
    """Build risk, vulnerability and spread prior for one step of a scenario.

    Args:
        scenario_name_or_weather: scenario name (e.g. 'windy_dry') or weather dict
            with keys moisture, wind_u, wind_v (and temperature,
            relative_humidity, time when risk.source == 'model').
        step: step index into the scenario time series.
        config_path: config.yaml path.
        layers: Optional pre-loaded public layers (to avoid re-reading files).
        params: Optional spread_prior coefficient overrides.

    Returns:
        dict with:
            'risk_map'          float32 (64, 64)
            'vulnerability_map' float32 (64, 64)
            'spread_prior'      float32 (8, 64, 64)
            'risk_source'       'heuristic' or 'model'
            'risk_label'        label text
            'scenario', 'step', 'wind_u', 'wind_v', 'wind_speed', 'moisture'
            'spread_prior_ms'   time of the spread-prior call alone, in ms
    """
    config = load_config(config_path)
    if layers is None:
        layers = load_public_layers(config_path)
    name, weather = load_scenario(scenario_name_or_weather, config_path)
    step = int(step)

    moisture = float(np.asarray(_at_step(weather, 'moisture', step)).mean())
    wind_u = float(np.asarray(_at_step(weather, 'wind_u', step)).mean())
    wind_v = float(np.asarray(_at_step(weather, 'wind_v', step)).mean())

    risk, source, label = compute_risk_map(
        layers, moisture, weather=weather, step=step,
        config_path=config_path, config=config,
    )

    vuln = compute_vulnerability_map(
        risk, layers, wind_u, wind_v, config_path=config_path, config=config
    )

    # Time the spread-prior call alone (fully vectorised; no model loading)
    if params is None:
        params = {**DEFAULT_PARAMS, **config.get('spread_prior', {})}
    t0 = time.perf_counter()
    spread = compute_spread_prior(
        layers, moisture, wind_u, wind_v, config_path=config_path, params=params
    )
    spread_ms = (time.perf_counter() - t0) * 1000.0

    spread = np.asarray(spread, dtype=np.float32)
    print(f"Spread prior, one step: {spread_ms:.2f} ms")

    return {
        'risk_map': np.asarray(risk, dtype=np.float32),
        'vulnerability_map': np.asarray(vuln, dtype=np.float32),
        'spread_prior': spread,
        'risk_source': source,
        'risk_label': label,
        'scenario': name,
        'step': step,
        'wind_u': wind_u,
        'wind_v': wind_v,
        'wind_speed': float(np.hypot(wind_u, wind_v)),
        'moisture': moisture,
        'spread_prior_ms': spread_ms,
    }


def update_model_report(config_path: str = "config.yaml",
                        report_path: str = None) -> str:
    """Write the public-outputs section in docs/model_report.md."""
    config = load_config(config_path)
    if report_path is None:
        report_path = config.get('prediction', {}).get(
            'report_path', 'docs/model_report.md'
        )
    risk_cfg = config.get('risk', {})
    source = str(risk_cfg.get('source', 'heuristic')).lower()
    heur = risk_cfg.get('heuristic', {})
    if source == 'heuristic':
        source_line = (
            f"- Risk source used: `heuristic` (config `risk.source: heuristic`)\n"
            f"- Label: **{HEURISTIC_LABEL}**\n"
        )
    else:
        source_line = (
            f"- Risk source used: `model` (config `risk.source: model`)\n"
            f"- Label: **{MODEL_LABEL}**\n"
        )
    section = (
        f"{REPORT_MARKER_START}\n"
        "## Public outputs (Nilgiris test area)\n\n"
        f"{source_line}"
        "- Heuristic formula: `normalised(vegetation x (1 - moisture) x (1 + slope_factor))` "
        f"with `slope_factor = slope_weight * slope_deg / slope_reference_deg` "
        f"(config `risk.heuristic`: slope_weight={heur.get('slope_weight', 1.0)}, "
        f"slope_reference_deg={heur.get('slope_reference_deg', 30.0)}). "
        "It is a documented physics-style prior, **not trained, no fire labels for this area**.\n"
        "- Cells with `vegetation == 0` are non-burnable: risk = 0 and no spread prior points into them.\n"
        "- `model` option: the calibrated `random_forest` model (trained on synthetic data) expects 21 features. "
        "All 21 can be built from the public layers, scenario weather and scenario timestamps "
        "(temperature, humidity, wind speed and wind direction are one value per step for the whole grid; "
        "`dryness_index` is normalised over the full weather series; `elev_band` uses bins relative to the "
        "public elevation range). No fire labels exist for this area, so the model output is a "
        f"synthetic-trained reference only ({MODEL_LABEL}).\n"
        "- Output files per scenario: `data/processed/public/outputs/<scenario>/risk_map_<source>.npy`, "
        "`vulnerability_map_<source>.npy`, `spread_prior_example_step.npy`, plus `outputs_meta.json`. "
        "The source-stamped file names record which source was used.\n"
        f"{REPORT_MARKER_END}\n"
    )

    path = Path(report_path)
    existing = path.read_text(encoding='utf-8') if path.exists() else "# Wildfire risk model report\n"
    if REPORT_MARKER_START in existing and REPORT_MARKER_END in existing:
        before = existing.split(REPORT_MARKER_START)[0]
        after = existing.split(REPORT_MARKER_END, 1)[1]
        updated = before + section + after
    else:
        updated = existing.rstrip() + "\n\n" + section
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(updated, encoding='utf-8')
    return str(path)


def _mean_scenario_weather(name: str, weather: dict) -> dict:
    """Collapse a scenario time series into a single mean-weather dict."""
    mean_weather = {}
    for key, value in weather.items():
        if key == 'time':
            times = _to_series(value).astype(str)
            mean_weather['time'] = np.array([times[len(times) // 2]])
        elif key == 'stress_wind_factor':
            mean_weather[key] = np.asarray(value)
        else:
            arr = _to_series(value).astype(float)
            mean_weather[key] = np.array([float(arr.mean())])
    mean_weather['name'] = name
    return mean_weather


def save_scenario_outputs(config_path: str = "config.yaml",
                          scenarios: list = None) -> dict:
    """Save static outputs for each scenario to data/processed/public/outputs/<scenario>/.

    Files per scenario (all float32):
      risk_map_<source>.npy, vulnerability_map_<source>.npy  (64, 64), built at the
          scenario mean wind (and scenario mean moisture for the risk map)
      risk_map.npy, vulnerability_map.npy  copies of the source-stamped files
      spread_prior_example_step.npy         (8, 64, 64), step = outputs.example_step
      outputs_meta.json                     risk source, label, mean wind, files

    Spread priors for every step are NOT saved (they would be tens of MB).
    The simulator should call compute_spread_prior each step, or only when the
    wind changes by more than outputs.wind_change_threshold_mps.
    """
    config = load_config(config_path)
    layers = load_public_layers(config_path)
    out_cfg = config.get('outputs', {})
    outputs_root = Path(out_cfg.get('dir', 'data/processed/public/outputs'))
    example_step = int(out_cfg.get('example_step', 0))

    if scenarios is None:
        scenarios = sorted(p.stem for p in _scenarios_dir(config).glob('*.npz'))
    if not scenarios:
        raise FileNotFoundError(
            f"No scenario .npz files in {_scenarios_dir(config)}. Run python -m src.data.scenarios first."
        )

    spread_params = {**DEFAULT_PARAMS, **config.get('spread_prior', {})}
    results = {}
    for scenario in scenarios:
        _, weather = load_scenario(scenario, config_path)
        mean_weather = _mean_scenario_weather(scenario, weather)
        mean_u = float(mean_weather['wind_u'][0])
        mean_v = float(mean_weather['wind_v'][0])
        mean_moisture = float(mean_weather['moisture'][0])
        mean_speed = float(np.hypot(mean_u, mean_v))

        risk, source, label = compute_risk_map(
            layers, mean_moisture, weather=mean_weather, step=0,
            config_path=config_path, config=config,
        )
        vuln = compute_vulnerability_map(
            risk, layers, mean_u, mean_v, config_path=config_path, config=config
        )

        # One example spread-prior step, timed on its own
        ex_moisture = float(np.asarray(_at_step(weather, 'moisture', example_step)).mean())
        ex_u = float(np.asarray(_at_step(weather, 'wind_u', example_step)).mean())
        ex_v = float(np.asarray(_at_step(weather, 'wind_v', example_step)).mean())
        t0 = time.perf_counter()
        spread = compute_spread_prior(
            layers, ex_moisture, ex_u, ex_v, config_path=config_path,
            params=spread_params,
        )
        spread_ms = (time.perf_counter() - t0) * 1000.0

        risk = np.asarray(risk, dtype=np.float32)
        vuln = np.asarray(vuln, dtype=np.float32)
        spread = np.asarray(spread, dtype=np.float32)

        folder = outputs_root / scenario
        folder.mkdir(parents=True, exist_ok=True)
        risk_name = f"risk_map_{source}.npy"
        vuln_name = f"vulnerability_map_{source}.npy"
        spread_name = "spread_prior_example_step.npy"
        np.save(folder / risk_name, risk)
        np.save(folder / vuln_name, vuln)
        np.save(folder / spread_name, spread)
        np.save(folder / "risk_map.npy", risk)
        np.save(folder / "vulnerability_map.npy", vuln)

        meta = {
            'scenario': scenario,
            'risk_source': source,
            'risk_label': label,
            'risk_file': risk_name,
            'vulnerability_file': vuln_name,
            'spread_prior_file': spread_name,
            'mean_wind_u': mean_u,
            'mean_wind_v': mean_v,
            'mean_wind_speed': mean_speed,
            'mean_moisture': mean_moisture,
            'example_step': example_step,
            'example_moisture': ex_moisture,
            'example_wind_u': ex_u,
            'example_wind_v': ex_v,
            'spread_prior_ms': spread_ms,
            'shapes': {
                'risk_map': list(risk.shape),
                'vulnerability_map': list(vuln.shape),
                'spread_prior': list(spread.shape),
            },
            'dtype': 'float32',
        }
        (folder / 'outputs_meta.json').write_text(
            json.dumps(meta, indent=2) + "\n", encoding='utf-8'
        )

        print(f"Scenario {scenario}: source={source} ({label})")
        print(f"  mean wind u={mean_u:.3f}, v={mean_v:.3f} (speed {mean_speed:.3f} m/s), "
              f"mean moisture={mean_moisture:.3f}")
        print(f"  risk_map: shape={risk.shape}, dtype={risk.dtype}, "
              f"min={float(risk.min()):.4f}, max={float(risk.max()):.4f}, "
              f"mean={float(risk.mean()):.4f}")
        print(f"  vulnerability_map: shape={vuln.shape}, dtype={vuln.dtype}, "
              f"min={float(vuln.min()):.4f}, max={float(vuln.max()):.4f}, "
              f"mean={float(vuln.mean()):.4f}")
        print(f"  spread_prior step {example_step}: shape={spread.shape}, dtype={spread.dtype}, "
              f"min={float(spread.min()):.4f}, max={float(spread.max()):.4f}, "
              f"mean={float(spread.mean()):.4f}, call time={spread_ms:.2f} ms")
        print(f"  saved to {folder}")
        results[scenario] = meta

    report = update_model_report(config_path)
    print(f"Report updated: {report}")
    plot_scenario = 'windy_dry' if 'windy_dry' in scenarios else scenarios[0]
    plot_public_outputs(config_path, scenario=plot_scenario)
    return results


def plot_public_outputs(config_path: str = "config.yaml",
                        output_path: str = "docs/public_outputs.png",
                        scenario: str = "windy_dry") -> str:
    """Plot risk, vulnerability and a spread-prior direction summary.

    Reads the saved per-scenario outputs in data/processed/public/outputs.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    config = load_config(config_path)
    out_cfg = config.get('outputs', {})
    outputs_root = Path(out_cfg.get('dir', 'data/processed/public/outputs'))
    folder = outputs_root / scenario
    risk_path = folder / 'risk_map.npy'
    vuln_path = folder / 'vulnerability_map.npy'
    spread_path = folder / 'spread_prior_example_step.npy'
    if not (risk_path.exists() and vuln_path.exists() and spread_path.exists()):
        raise FileNotFoundError(
            f"Outputs for scenario '{scenario}' not found in {folder}. "
            "Run python -m src.ml.public_outputs first."
        )
    risk = np.load(risk_path)
    vuln = np.load(vuln_path)
    spread = np.load(spread_path)
    meta_file = folder / 'outputs_meta.json'
    meta = (json.loads(meta_file.read_text(encoding='utf-8'))
            if meta_file.exists() else {})
    source = meta.get('risk_source', str(config.get('risk', {}).get('source', 'heuristic')))
    label = meta.get('risk_label', HEURISTIC_LABEL if source == 'heuristic' else MODEL_LABEL)
    step = meta.get('example_step', int(out_cfg.get('example_step', 0)))

    box_km = float(config.get('public_data', {}).get('box_km', 6.4))
    extent = [0, box_km, 0, box_km]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6), constrained_layout=True)

    ax = axes[0]
    im = ax.imshow(risk, origin='lower', extent=extent, cmap='YlOrRd', vmin=0, vmax=1)
    ax.set_title(f'Risk map ({source})')
    ax.set_xlabel('east (km)')
    ax.set_ylabel('north (km)')
    fig.colorbar(im, ax=ax, shrink=0.85, label='risk (0 to 1)')

    ax = axes[1]
    im = ax.imshow(vuln, origin='lower', extent=extent, cmap='magma', vmin=0, vmax=1)
    ax.set_title(f'Vulnerability map ({scenario}, mean wind)')
    ax.set_xlabel('east (km)')
    fig.colorbar(im, ax=ax, shrink=0.85, label='vulnerability (0 to 1)')

    ax = axes[2]
    mean_prior = np.asarray(spread, dtype=float).mean(axis=(1, 2))
    colors = ['#b2182b' if name in ('N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW') and
              i == int(np.argmax(mean_prior)) else '#4d4d4d'
              for i, name in enumerate(DIRECTION_NAMES)]
    ax.bar(range(len(DIRECTION_NAMES)), mean_prior, color=colors)
    ax.set_xticks(range(len(DIRECTION_NAMES)))
    ax.set_xticklabels(DIRECTION_NAMES)
    ax.set_xlabel('neighbour direction (toward)')
    ax.set_ylabel('mean spread probability per step')
    ax.set_title(f'Spread-prior direction summary ({scenario}, step {step})')
    for i, value in enumerate(mean_prior):
        ax.text(i, value, f'{value:.3f}', ha='center', va='bottom', fontsize=8)

    fig.suptitle(
        f"Public outputs - Nilgiris test area | risk source: {source} | {label}",
        fontsize=12,
    )
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, facecolor='white')
    plt.close(fig)
    print(f"Plot saved to {output_path}")
    return str(output_path)


def _print_outputs(name: str, out: dict) -> None:
    print(f"Scenario: {name}  step: {out['step']}  risk source: {out['risk_source']} "
          f"({out['risk_label']})")
    print(f"  wind_u={out['wind_u']:.3f}, wind_v={out['wind_v']:.3f} "
          f"(speed {out['wind_speed']:.3f} m/s), moisture={out['moisture']:.3f}")
    for key in ('risk_map', 'vulnerability_map', 'spread_prior'):
        arr = out[key]
        print(f"  {key}: shape={arr.shape}, dtype={arr.dtype}, "
              f"min={float(arr.min()):.4f}, max={float(arr.max()):.4f}, "
              f"mean={float(arr.mean()):.4f}")
    print(f"  spread_prior call time: {out['spread_prior_ms']:.2f} ms")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Build public-data risk, vulnerability and spread-prior outputs'
    )
    parser.add_argument('--config', default='config.yaml', help='Config file path')
    parser.add_argument('--scenario', default=None,
                        help='Scenario name in data/processed/public/scenarios (e.g. windy_dry)')
    parser.add_argument('--step', type=int, default=0, help='Step index inside the scenario')
    parser.add_argument('--save', action='store_true',
                        help='Save per-scenario static outputs (default when --scenario is omitted)')
    args = parser.parse_args(argv)

    if args.scenario is None or args.save:
        scenarios = [args.scenario] if args.scenario else None
        save_scenario_outputs(args.config, scenarios=scenarios)
        return

    config = load_config(args.config)
    layers = load_public_layers(args.config)
    out = build_public_outputs(
        args.scenario, args.step, config_path=args.config, layers=layers
    )
    _print_outputs(out['scenario'], out)
    report = update_model_report(args.config)
    print(f"Report updated: {report}")


if __name__ == "__main__":
    main()
