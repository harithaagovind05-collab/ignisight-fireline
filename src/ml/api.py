"""Re-callable prediction interface for the wildfire simulator.

predict_all(features_or_layers, weather) recomputes the three maps quickly:

    {
        'risk_map':           float32 (64, 64),
        'vulnerability_map':  float32 (64, 64),
        'spread_prior':       float32 (8, 64, 64),
    }

Inputs
------
features_or_layers:
  - pandas DataFrame with the engineered grid features (columns from
    predict.engineer_grid_features), or a raw grid DataFrame (it is engineered
    once). When the weather changes, the simulator only needs to call this
    again with a new `weather` dict.
  - or a dict of 2D layers:
    {'risk_map': (64,64), 'vegetation': (64,64), 'elevation': (64,64) or
     'slope': (64,64), 'wind_u': (64,64) or scalar, 'wind_v': (64,64) or
     scalar, optional 'moisture': (64,64)}.
    This path does not load a model, so it is very fast.
weather:
  Optional dict. Keys can be 'wind_u', 'wind_v', 'wind_speed',
  'wind_direction', 'temperature', 'humidity', 'moisture'. Values can be
  scalars or flattened arrays.

The model is loaded once and cached in memory, so a call after a wind change
does not read joblib files again.
"""
import time
import joblib
import numpy as np
import pandas as pd
import yaml
from pathlib import Path

from src.ml.vulnerability import compute_vulnerability
from src.ml.spread_prior import compute_spread_prior

_MODEL_CACHE = {}


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def _load_cached_model(config_path: str):
    """Load the calibrated (or plain) model and scaler, cached by path and mtime."""
    from src.ml.predict import resolve_model_name, load_model

    config = load_config(config_path)
    model_path = config.get('prediction', {}).get('model_path', 'models/')
    model_name = resolve_model_name(config)

    calibrated_path = Path(model_path) / f"{model_name}_calibrated.joblib"
    plain_path = Path(model_path) / f"{model_name}.joblib"
    model_file = calibrated_path if calibrated_path.exists() else plain_path
    if not model_file.exists():
        raise FileNotFoundError(f"Model not found: {model_file}")

    key = (str(model_file.resolve()), model_file.stat().st_mtime_ns)
    if key not in _MODEL_CACHE:
        model = load_model(model_name, model_path)
        scaler_path = Path(model_path) / 'scaler.joblib'
        scaler = joblib.load(scaler_path) if scaler_path.exists() else None
        _MODEL_CACHE.clear()
        _MODEL_CACHE[key] = (model_name, model, scaler)
    return _MODEL_CACHE[key]


def _field(value, n: int) -> np.ndarray:
    """Turn a scalar or array-like weather value into a 1D array of length n."""
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0:
        return np.full(n, float(arr))
    return arr.reshape(n)


def _apply_weather_to_grid(grid_df: pd.DataFrame, weather: dict) -> pd.DataFrame:
    """Update grid feature columns from a weather dict (wind, temperature, humidity)."""
    from src.ml.features import compute_wind_components, compute_dryness_index

    df = grid_df.copy()
    n = len(df)
    weather = weather or {}

    wind_changed = False
    if 'wind_u' in weather or 'wind_v' in weather:
        if 'wind_u' in weather:
            df['wind_u'] = _field(weather['wind_u'], n)
        if 'wind_v' in weather:
            df['wind_v'] = _field(weather['wind_v'], n)
        wind_changed = True
    elif 'wind_speed' in weather and 'wind_direction' in weather:
        u, v = compute_wind_components(
            _field(weather['wind_speed'], n), _field(weather['wind_direction'], n)
        )
        df['wind_u'], df['wind_v'] = u, v
        df['wind_speed'] = _field(weather['wind_speed'], n)
        df['wind_direction'] = _field(weather['wind_direction'], n)
        wind_changed = True

    if wind_changed and 'wind_u' in df.columns and 'wind_v' in df.columns:
        df['wind_speed'] = np.hypot(df['wind_u'].to_numpy(), df['wind_v'].to_numpy())
        df['wind_direction'] = (
            90.0 - np.degrees(np.arctan2(df['wind_v'].to_numpy(), df['wind_u'].to_numpy()))
        ) % 360.0

    thermo_changed = False
    if 'temperature' in weather:
        df['temperature'] = _field(weather['temperature'], n)
        thermo_changed = True
    if 'humidity' in weather:
        df['humidity'] = _field(weather['humidity'], n)
        thermo_changed = True

    if thermo_changed and all(c in df.columns for c in ('temperature', 'humidity', 'wind_speed')):
        df['dryness_index'] = compute_dryness_index(
            df['temperature'].to_numpy(), df['humidity'].to_numpy(), df['wind_speed'].to_numpy()
        )
        if 'temp_humidity_ratio' in df.columns:
            df['temp_humidity_ratio'] = df['temperature'] / (df['humidity'] + 1e-6)

    if 'wind_dryness' in df.columns and 'dryness_index' in df.columns:
        df['wind_dryness'] = df['wind_speed'] * df['dryness_index']

    return df


def _predict_risk_from_grid(grid_df: pd.DataFrame, config_path: str) -> np.ndarray:
    """Predict the risk map from an engineered grid DataFrame using the cached model."""
    from src.ml.predict import _get_expected_features

    config = load_config(config_path)
    grid_size = config.get('prediction', {}).get('grid_size', 64)
    model_name, model, scaler = _load_cached_model(config_path)
    is_calibrated = hasattr(model, 'calibrated_classifiers_')

    expected = _get_expected_features(model)
    if expected is not None:
        X = grid_df[expected]
    else:
        X = grid_df.select_dtypes(include=[np.number])

    if model_name == 'logistic_regression' and not is_calibrated:
        if scaler is None:
            raise FileNotFoundError("Scaler not found for logistic regression")
        probs = model.predict_proba(scaler.transform(X))[:, 1]
    else:
        probs = model.predict_proba(X)[:, 1]

    return probs.reshape(grid_size, grid_size).astype(np.float32)


def predict_all(features_or_layers, weather: dict = None,
                config_path: str = "config.yaml") -> dict:
    """
    Recompute risk_map, vulnerability_map and spread_prior for the simulator.

    Args:
        features_or_layers: Engineered grid DataFrame, or dict of 2D layers
            (see module docstring).
        weather: Optional weather overrides (wind, temperature, humidity).
        config_path: Path to config.yaml

    Returns:
        dict with 'risk_map' (64,64 float32), 'vulnerability_map' (64,64 float32)
        and 'spread_prior' (8,64,64 float32).
    """
    config = load_config(config_path)
    weather = weather or {}
    vuln_cfg = config.get('vulnerability', {})

    if isinstance(features_or_layers, pd.DataFrame):
        grid_df = features_or_layers
        if 'wind_u' not in grid_df.columns or 'dryness_index' not in grid_df.columns:
            from src.ml.predict import engineer_grid_features
            grid_df = engineer_grid_features(grid_df, config_path)
        grid_df = _apply_weather_to_grid(grid_df, weather)

        risk_map = _predict_risk_from_grid(grid_df, config_path)

        grid_size = int(round(np.sqrt(len(grid_df))))
        def layer(col):
            return grid_df[col].to_numpy(dtype=np.float64).reshape(grid_size, grid_size)

        vegetation = layer('vegetation')
        slope = layer('slope')
        elevation = layer('elevation')
        wind_u = layer('wind_u')
        wind_v = layer('wind_v')
        moisture = 1.0 - np.clip(layer('dryness_index'), 0.0, 1.0)
    elif isinstance(features_or_layers, dict):
        layers = features_or_layers
        if 'risk_map' not in layers:
            raise ValueError("Layer dict must contain 'risk_map'")
        risk_map = np.asarray(layers['risk_map'], dtype=np.float32)
        shape = risk_map.shape
        vegetation = np.asarray(layers['vegetation'], dtype=np.float64)
        elevation = np.asarray(
            layers.get('elevation', layers.get('slope', np.zeros(shape))), dtype=np.float64
        )
        slope = elevation
        wind_u = np.broadcast_to(
            np.asarray(layers.get('wind_u', 0.0), dtype=np.float64), shape
        ).copy()
        wind_v = np.broadcast_to(
            np.asarray(layers.get('wind_v', 0.0), dtype=np.float64), shape
        ).copy()
        moisture = np.asarray(
            layers.get('moisture', np.full(shape, 0.3)), dtype=np.float64
        )

        if 'wind_u' in weather:
            wind_u = _field(weather['wind_u'], shape[0] * shape[1]).reshape(shape)
        if 'wind_v' in weather:
            wind_v = _field(weather['wind_v'], shape[0] * shape[1]).reshape(shape)
        if 'moisture' in weather:
            moisture = _field(weather['moisture'], shape[0] * shape[1]).reshape(shape)
    else:
        raise TypeError("features_or_layers must be a DataFrame or a dict of layers")

    vuln = compute_vulnerability(
        risk_map, vegetation, slope, wind_u, wind_v,
        kernel_size=vuln_cfg.get('kernel_size', 7),
        sigma_along=vuln_cfg.get('sigma_along', 2.0),
        sigma_across=vuln_cfg.get('sigma_across', 1.0),
        fuel_threshold=vuln_cfg.get('fuel_threshold', 0.5),
    )

    spread = compute_spread_prior(
        elevation, vegetation, moisture, wind_u, wind_v,
        config_path=config_path,
    )

    return {
        'risk_map': np.asarray(risk_map, dtype=np.float32),
        'vulnerability_map': np.asarray(vuln, dtype=np.float32),
        'spread_prior': np.asarray(spread, dtype=np.float32),
    }


def main():
    """Build the 64x64 grid once, call predict_all, time it, and print results."""
    from src.ml.predict import create_prediction_grid, engineer_grid_features

    config_path = "config.yaml"
    config = load_config(config_path)
    pred_cfg = config.get('prediction', {})
    grid_size = pred_cfg.get('grid_size', 64)
    bounds = tuple(pred_cfg.get('bounds', (0, 100, 0, 100)))

    print(f"Building {grid_size}x{grid_size} grid once...")
    grid_df = create_prediction_grid(grid_size, bounds, config_path)
    grid_df = engineer_grid_features(grid_df, config_path)

    # First call (loads and caches the model)
    t0 = time.perf_counter()
    out = predict_all(grid_df, {'wind_speed': 10.0, 'wind_direction': 225.0}, config_path)
    t_first = time.perf_counter() - t0

    # Second call after a wind change (model already cached)
    t0 = time.perf_counter()
    out2 = predict_all(grid_df, {'wind_u': 8.0, 'wind_v': 0.0}, config_path)
    t_second = time.perf_counter() - t0

    print(f"predict_all first call:  {t_first:.3f} s")
    print(f"predict_all wind change: {t_second:.3f} s")
    for key, value in out2.items():
        print(f"  {key}: shape={value.shape}, dtype={value.dtype}, "
              f"min={value.min():.4f}, max={value.max():.4f}")


if __name__ == "__main__":
    main()
