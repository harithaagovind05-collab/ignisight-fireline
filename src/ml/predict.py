"""Prediction module for wildfire risk model."""
import json
import numpy as np
import pandas as pd
import joblib
import yaml
from pathlib import Path
from typing import Tuple, Optional, Dict, Any
import warnings
warnings.filterwarnings('ignore')


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def resolve_model_name(config: dict, model_name: Optional[str] = None) -> str:
    """Pick the model to use: explicit arg, config, or best from training results."""
    if model_name:
        return model_name
    configured = config.get('prediction', {}).get('model_name')
    if configured:
        return configured
    results_file = Path("docs/training_results.json")
    if results_file.exists():
        with open(results_file) as f:
            data = json.load(f)
        if data.get('best_model'):
            return data['best_model']
        cv_results = data.get('cv_results', {})
        if cv_results:
            from src.ml.train import select_best_model_name
            sel = data.get('selection', {})
            return select_best_model_name(
                cv_results,
                primary=sel.get('primary', 'pr_auc_mean'),
                tiebreaker=sel.get('tiebreaker', 'roc_auc_mean'),
            )
    return 'random_forest'


def load_model(model_name: str, model_path: str = "models/") -> Any:
    """Load a trained model from disk. Prefer the calibrated version if it exists."""
    calibrated_path = Path(model_path) / f"{model_name}_calibrated.joblib"
    filepath = Path(model_path) / f"{model_name}.joblib"
    if calibrated_path.exists():
        return joblib.load(calibrated_path)
    if not filepath.exists():
        raise FileNotFoundError(f"Model not found: {filepath}")
    return joblib.load(filepath)


def load_scaler(model_path: str = "models/") -> Any:
    """Load the feature scaler."""
    filepath = Path(model_path) / "scaler.joblib"
    if not filepath.exists():
        raise FileNotFoundError(f"Scaler not found: {filepath}")
    return joblib.load(filepath)


def create_prediction_grid(grid_size: int = 64,
                           bounds: Tuple[float, float, float, float] = (0, 100, 0, 100),
                           config_path: str = "config.yaml") -> pd.DataFrame:
    """
    Create a regular grid for prediction.

    Args:
        grid_size: Size of grid (grid_size x grid_size)
        bounds: (xmin, xmax, ymin, ymax) bounds for the grid
        config_path: Path to config file

    Returns:
        DataFrame with grid coordinates and base features
    """
    config = load_config(config_path)
    xmin, xmax, ymin, ymax = bounds

    # Create regular grid
    x_coords = np.linspace(xmin, xmax, grid_size)
    y_coords = np.linspace(ymin, ymax, grid_size)
    X_grid, Y_grid = np.meshgrid(x_coords, y_coords)

    # Flatten for DataFrame
    x_flat = X_grid.flatten()
    y_flat = Y_grid.flatten()

    # Create base features for the grid
    n_points = len(x_flat)

    # Generate realistic base features for the grid
    # In practice, these would come from DEM, weather data, etc.
    np.random.seed(42)

    # Elevation: create some terrain variation
    elevation = 500 + 300 * np.sin(x_flat / 20) * np.cos(y_flat / 15) + \
                200 * np.sin(x_flat / 10) * np.sin(y_flat / 10) + \
                np.random.normal(0, 50, n_points)
    elevation = np.clip(elevation, 0, 2000)

    # Temperature: varies with elevation and position
    temperature = 25 - 0.0065 * elevation + \
                  5 * np.sin(x_flat / 30) + \
                  np.random.normal(0, 2, n_points)
    temperature = np.clip(temperature, -10, 45)

    # Humidity: inverse relationship with temperature
    humidity = 80 - 0.5 * (temperature + 10) + \
               10 * np.cos(y_flat / 25) + \
               np.random.normal(0, 5, n_points)
    humidity = np.clip(humidity, 10, 100)

    # Wind: somewhat uniform with local variation
    wind_speed = 5 + 2 * np.sin(x_flat / 20) + np.random.normal(0, 1, n_points)
    wind_speed = np.clip(wind_speed, 0, 25)

    wind_direction = 225 + 30 * np.sin(y_flat / 15) + np.random.normal(0, 10, n_points)
    wind_direction = wind_direction % 360

    # Vegetation: varies spatially
    vegetation = 0.3 + 0.4 * np.sin(x_flat / 15) * np.cos(y_flat / 20) + \
                 0.2 * np.random.random(n_points)
    vegetation = np.clip(vegetation, 0, 1)

    # Month/day (use peak fire season)
    month = 'jul'
    day = 'wed'

    df = pd.DataFrame({
        'x': x_flat,
        'y': y_flat,
        'elevation': elevation,
        'temperature': temperature,
        'humidity': humidity,
        'wind_speed': wind_speed,
        'wind_direction': wind_direction,
        'vegetation': vegetation,
        'month': month,
        'day': day
    })

    return df


def engineer_grid_features(grid_df: pd.DataFrame, config_path: str = "config.yaml") -> pd.DataFrame:
    """
    Apply feature engineering to grid data.

    Args:
        grid_df: DataFrame with base grid features
        config_path: Path to config file

    Returns:
        DataFrame with engineered features
    """
    from src.ml.features import build_features

    config = load_config(config_path)
    use_burning_neighbors = bool(config.get('features', {}).get('use_burning_neighbors', False))

    # Build features. burning_neighbors_frac only exists when enabled in config.
    df = build_features(grid_df, config_path, use_burning_neighbors=use_burning_neighbors)

    # Drop target-dependent features if they were created
    target_features = ['burning_neighbors_frac', 'fire']
    for col in target_features:
        if col in df.columns:
            df = df.drop(columns=[col])

    # The grid has no fire history; use zero exposure when the feature is enabled
    if use_burning_neighbors:
        df['burning_neighbors_frac'] = 0.0

    return df


def _get_expected_features(model: Any) -> Optional[list]:
    """Get the feature names a model was trained with, if available."""
    if hasattr(model, 'feature_names_in_'):
        return list(model.feature_names_in_)
    if hasattr(model, 'calibrated_classifiers_') and model.calibrated_classifiers_:
        inner = model.calibrated_classifiers_[0].estimator
        return _get_expected_features(inner)
    if hasattr(model, 'get_booster'):
        names = model.get_booster().feature_names
        if names:
            return list(names)
    return None


def predict_risk(grid_features: pd.DataFrame,
                 model_name: Optional[str] = None,
                 model_path: str = "models/",
                 config_path: str = "config.yaml") -> np.ndarray:
    """
    Predict fire risk for a grid of features.

    Uses the calibrated model if one was saved, otherwise the plain model.

    Args:
        grid_features: DataFrame with engineered features for prediction grid
        model_name: Name of model to use ('logistic_regression', 'random_forest', 'xgboost').
            If None, resolve from config or training results.
        model_path: Path to saved models
        config_path: Path to config file

    Returns:
        2D array of risk probabilities (grid_size x grid_size)
    """
    config = load_config(config_path)
    grid_size = config.get('prediction', {}).get('grid_size', 64)
    model_name = resolve_model_name(config, model_name)

    # Load model (calibrated variant preferred)
    model = load_model(model_name, model_path)
    is_calibrated = hasattr(model, 'calibrated_classifiers_')

    # Prepare features (same as training)
    from src.ml.features import prepare_features_for_training
    X, _ = prepare_features_for_training(grid_features)

    # Ensure feature order matches training (critical for XGBoost)
    expected_features = _get_expected_features(model)
    if expected_features is not None:
        X = X[expected_features]

    # Scale features for the plain logistic regression model.
    # The calibrated logistic model already contains its own scaler.
    if model_name == 'logistic_regression' and not is_calibrated:
        scaler = load_scaler(model_path)
        X_scaled = scaler.transform(X)
        probs = model.predict_proba(X_scaled)[:, 1]
    else:
        probs = model.predict_proba(X)[:, 1]

    # Reshape to grid and store as float32
    risk_map = probs.reshape(grid_size, grid_size).astype(np.float32)

    return risk_map


def save_risk_map(risk_map: np.ndarray, output_path: str = "models/risk_map.npy") -> None:
    """Save risk map to numpy file as float32."""
    risk_map = np.asarray(risk_map, dtype=np.float32)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, risk_map)
    print(f"Risk map saved to {output_path}")
    print(f"Shape: {risk_map.shape}")
    print(f"Min: {risk_map.min():.4f}, Max: {risk_map.max():.4f}, Mean: {risk_map.mean():.4f}")


def load_risk_map(input_path: str = "models/risk_map.npy") -> np.ndarray:
    """Load risk map from numpy file."""
    return np.load(input_path)


def predict_from_model(model_name: Optional[str] = None,
                       grid_size: int = 64,
                       bounds: Tuple[float, float, float, float] = (0, 100, 0, 100),
                       model_path: str = "models/",
                       output_path: str = "models/risk_map.npy",
                       config_path: str = "config.yaml") -> np.ndarray:
    """
    Complete prediction pipeline: create grid, engineer features, predict, save.

    Args:
        model_name: Model to use for prediction
        grid_size: Size of prediction grid
        bounds: Spatial bounds for grid
        model_path: Path to saved models
        output_path: Path to save risk map
        config_path: Path to config file

    Returns:
        2D risk map array
    """
    print(f"Creating prediction grid ({grid_size}x{grid_size})...")
    grid_df = create_prediction_grid(grid_size, bounds, config_path)

    print("Engineering features...")
    grid_df = engineer_grid_features(grid_df, config_path)

    print(f"Predicting with {model_name}...")
    risk_map = predict_risk(grid_df, model_name, model_path, config_path)

    print("Saving risk map...")
    save_risk_map(risk_map, output_path)

    return risk_map


def get_training_fire_rate(config_path: str = "config.yaml",
                           df: Optional[pd.DataFrame] = None) -> Optional[float]:
    """Get the fire rate (mean of the target) from the training data."""
    if df is not None and 'fire' in df.columns:
        return float(df['fire'].mean())
    candidates = []
    try:
        from src.ml.clean_data import get_source_dir
        folder = get_source_dir(config_path=config_path)
        candidates.extend([folder / 'features.csv', folder / 'cleaned_data.csv'])
    except Exception:
        pass
    candidates.extend([Path("data/processed/features.csv"),
                       Path("data/processed/cleaned_data.csv")])
    for path in candidates:
        if path.exists():
            data = pd.read_csv(path, usecols=['fire'])
            return float(data['fire'].mean())
    return None


def check_base_rate(risk_map: np.ndarray, training_fire_rate: Optional[float],
                    max_factor: float = 2.0,
                    verbose: bool = True) -> Optional[Dict[str, Any]]:
    """
    Compare the mean of the risk map with the fire rate in the training data.

    Warns when they differ by more than max_factor (in either direction).
    """
    if training_fire_rate is None or training_fire_rate <= 0:
        if verbose:
            print("\nBase-rate check skipped: training fire rate not available")
        return None

    map_mean = float(np.mean(risk_map))
    ratio = map_mean / training_fire_rate
    warning = (ratio > max_factor) or (ratio < 1.0 / max_factor)

    if verbose:
        print("\nBase-rate check:")
        print(f"  Mean of risk map:         {map_mean:.4f}")
        print(f"  Training fire rate:       {training_fire_rate:.4f}")
        print(f"  Ratio (map mean / rate):  {ratio:.2f} (limit: {1.0/max_factor:.2f} to {max_factor:.2f})")
        if warning:
            print("  ⚠️  WARNING: risk map mean differs from the training fire rate by "
                  f"more than a factor of {max_factor:g}. Treat the map as a rank, "
                  "not as raw probabilities.")
        else:
            print("  ✅ Risk map mean is within the base-rate tolerance")

    return {
        'map_mean': map_mean,
        'training_fire_rate': float(training_fire_rate),
        'ratio': float(ratio),
        'max_factor': float(max_factor),
        'warning': bool(warning),
    }


def get_risk_statistics(risk_map: np.ndarray) -> Dict[str, float]:
    """Get statistics from risk map."""
    return {
        'min': float(risk_map.min()),
        'max': float(risk_map.max()),
        'mean': float(risk_map.mean()),
        'std': float(risk_map.std()),
        'median': float(np.median(risk_map)),
        'p90': float(np.percentile(risk_map, 90)),
        'p95': float(np.percentile(risk_map, 95)),
        'p99': float(np.percentile(risk_map, 99)),
        'high_risk_fraction': float((risk_map > 0.5).mean()),
        'very_high_risk_fraction': float((risk_map > 0.8).mean())
    }


def main(config_path: str = "config.yaml") -> np.ndarray:
    """Main prediction pipeline."""
    config = load_config(config_path)

    pred_config = config.get('prediction', {})
    grid_size = pred_config.get('grid_size', 64)
    output_path = pred_config.get('output_path', 'models/risk_map.npy')
    model_path = pred_config.get('model_path', 'models/')

    # Use best model from training results (or config override)
    model_name = resolve_model_name(config)
    calibrated_file = Path(model_path) / f"{model_name}_calibrated.joblib"
    model_label = f"{model_name} (calibrated)" if calibrated_file.exists() else model_name

    print("="*50)
    print("WILDFIRE RISK PREDICTION")
    print("="*50)
    print(f"Model: {model_label}")

    risk_map = predict_from_model(
        model_name=model_name,
        grid_size=grid_size,
        model_path=model_path,
        output_path=output_path,
        config_path=config_path
    )

    max_factor = pred_config.get('base_rate_max_factor', 2.0)
    check_base_rate(risk_map, get_training_fire_rate(config_path), max_factor=max_factor)

    stats = get_risk_statistics(risk_map)
    print("\nRisk Map Statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value:.4f}")

    return risk_map


if __name__ == "__main__":
    main()