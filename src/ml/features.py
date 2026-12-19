"""Feature engineering module for wildfire risk model."""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, List, Optional
import yaml
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def compute_slope(elevation: np.ndarray, x: np.ndarray, y: np.ndarray,
                  window: int = 3) -> np.ndarray:
    """
    Compute slope from elevation data using finite differences.

    Args:
        elevation: Elevation values
        x: X coordinates
        y: Y coordinates
        window: Window size for gradient computation

    Returns:
        Slope values in degrees
    """
    # Create a grid for interpolation
    xi = np.linspace(x.min(), x.max(), 100)
    yi = np.linspace(y.min(), y.max(), 100)
    Xi, Yi = np.meshgrid(xi, yi)

    # Interpolate elevation onto regular grid
    from scipy.interpolate import griddata
    elev_grid = griddata((x, y), elevation, (Xi, Yi), method='linear', fill_value=np.nan)

    # Fill NaN values with nearest neighbor
    elev_grid = pd.DataFrame(elev_grid).ffill().bfill().values

    # Compute gradients
    dy, dx = np.gradient(elev_grid, xi[1] - xi[0], yi[1] - yi[0])

    # Slope in degrees
    slope_grid = np.degrees(np.arctan(np.sqrt(dx**2 + dy**2)))

    # Interpolate back to original points
    slope = griddata((Xi.flatten(), Yi.flatten()), slope_grid.flatten(),
                     (x, y), method='linear', fill_value=0)

    return slope


def compute_wind_components(wind_speed: np.ndarray, wind_direction: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute wind U (east-west) and V (north-south) components.

    Args:
        wind_speed: Wind speed in m/s
        wind_direction: Wind direction in degrees (meteorological convention: 0=N, 90=E)

    Returns:
        Tuple of (u_component, v_component) where u is eastward, v is northward
    """
    # Convert meteorological direction to mathematical convention
    # Meteorological: 0° = North, 90° = East
    # Mathematical: 0° = East, 90° = North
    # So: math_angle = 90 - met_angle
    math_angle = np.radians(90 - wind_direction)

    u = wind_speed * np.cos(math_angle)  # Eastward component
    v = wind_speed * np.sin(math_angle)  # Northward component

    return u, v


def compute_dryness_index(temperature: np.ndarray, humidity: np.ndarray,
                          wind_speed: np.ndarray) -> np.ndarray:
    """
    Compute a dryness/moisture index (simplified Canadian FWI-like index).

    Higher values = drier conditions = higher fire risk.

    Args:
        temperature: Temperature in Celsius
        humidity: Relative humidity in %
        wind_speed: Wind speed in m/s

    Returns:
        Dryness index (higher = drier)
    """
    # Simplified Fine Fuel Moisture Code (FFMC) inspired calculation
    # Based on temperature, humidity, and wind

    # Equilibrium moisture content
    emc = 0.03229 + 0.281073 * humidity - 0.000578 * humidity * temperature

    # Drying rate influenced by temperature and wind
    drying_rate = np.exp(0.0693 * temperature) * (1 + wind_speed / 10)

    # Dryness index (inverse of moisture)
    dryness = drying_rate / (emc + 1e-6)

    # Normalize to 0-1 range for interpretability
    dryness = (dryness - dryness.min()) / (dryness.max() - dryness.min() + 1e-6)

    return dryness


def compute_vegetation_density(vegetation: np.ndarray, x: np.ndarray, y: np.ndarray,
                               radius: float = 1.0) -> np.ndarray:
    """
    Compute local vegetation density using spatial smoothing.

    Args:
        vegetation: Vegetation index values (0-1)
        x: X coordinates
        y: Y coordinates
        radius: Smoothing radius

    Returns:
        Smoothed vegetation density
    """
    # Use Gaussian smoothing on a grid
    xi = np.linspace(x.min(), x.max(), 100)
    yi = np.linspace(y.min(), y.max(), 100)
    Xi, Yi = np.meshgrid(xi, yi)

    from scipy.interpolate import griddata
    veg_grid = griddata((x, y), vegetation, (Xi, Yi), method='linear', fill_value=0)

    # Apply Gaussian filter
    sigma = radius / (xi[1] - xi[0])  # Convert radius (coordinate units) to grid cells
    veg_smooth = gaussian_filter(veg_grid, sigma=sigma)

    # Interpolate back
    veg_density = griddata((Xi.flatten(), Yi.flatten()), veg_smooth.flatten(),
                           (x, y), method='linear', fill_value=0)

    return veg_density


def compute_burning_neighbors(x: np.ndarray, y: np.ndarray, fire: np.ndarray,
                              radius: float = 2.0) -> np.ndarray:
    """
    Compute fraction of burning neighbors within radius.

    Args:
        x: X coordinates
        y: Y coordinates
        fire: Binary fire indicator (0 or 1)
        radius: Neighborhood radius

    Returns:
        Fraction of burning neighbors for each point
    """
    # Build KD-tree for efficient neighbor search
    coords = np.column_stack([x, y])
    tree = cKDTree(coords)

    burning_fraction = np.zeros(len(x))

    for i in range(len(x)):
        # Find neighbors within radius
        indices = tree.query_ball_point(coords[i], r=radius)
        # Remove self
        indices = [j for j in indices if j != i]
        if len(indices) > 0:
            burning_fraction[i] = fire[indices].mean()
        else:
            burning_fraction[i] = 0.0

    return burning_fraction


def compute_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add temporal features from month/day columns.

    Args:
        df: DataFrame with 'month' and 'day' columns

    Returns:
        DataFrame with additional temporal features
    """
    df = df.copy()

    # Month to numeric (1-12)
    month_map = {'jan': 1, 'feb': 2, 'mar': 3, 'apr': 4, 'may': 5, 'jun': 6,
                 'jul': 7, 'aug': 8, 'sep': 9, 'oct': 10, 'nov': 11, 'dec': 12}
    df['month_num'] = df['month'].map(month_map)

    # Day of week to numeric (0-6)
    day_map = {'mon': 0, 'tue': 1, 'wed': 2, 'thu': 3, 'fri': 4, 'sat': 5, 'sun': 6}
    df['day_num'] = df['day'].map(day_map)

    # Cyclical encoding for month
    df['month_sin'] = np.sin(2 * np.pi * df['month_num'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month_num'] / 12)

    # Cyclical encoding for day of week
    df['day_sin'] = np.sin(2 * np.pi * df['day_num'] / 7)
    df['day_cos'] = np.cos(2 * np.pi * df['day_num'] / 7)

    # Fire season indicator (peak: June-August in northern hemisphere)
    df['fire_season'] = df['month_num'].isin([6, 7, 8]).astype(int)

    return df


def build_features(df: pd.DataFrame, config_path: str = "config.yaml",
                   use_burning_neighbors: Optional[bool] = None) -> pd.DataFrame:
    """
    Build all features for the wildfire risk model.

    Args:
        df: Cleaned dataframe with raw features
        config_path: Path to config.yaml
        use_burning_neighbors: Override for features.use_burning_neighbors in config.
            burning_neighbors_frac uses the target labels of neighbours, so it leaks
            the target; it is off by default.

    Returns:
        DataFrame with engineered features
    """
    config = load_config(config_path)
    feat_config = config.get('features', {})

    slope_window = feat_config.get('slope_window', 3)
    neighbor_radius = feat_config.get('neighbor_radius', 1.0)
    if use_burning_neighbors is None:
        use_burning_neighbors = bool(feat_config.get('use_burning_neighbors', False))

    df = df.copy()
    original_cols = df.columns.tolist()

    print("Building features...")

    # 1. Temporal features
    if 'month' in df.columns and 'day' in df.columns:
        df = compute_temporal_features(df)
        print("  - Added temporal features")

    # 2. Slope from elevation
    if all(c in df.columns for c in ['elevation', 'x', 'y']):
        df['slope'] = compute_slope(df['elevation'].values, df['x'].values,
                                     df['y'].values, window=slope_window)
        print("  - Added slope feature")

    # 3. Wind components
    if all(c in df.columns for c in ['wind_speed', 'wind_direction']):
        u, v = compute_wind_components(df['wind_speed'].values, df['wind_direction'].values)
        df['wind_u'] = u
        df['wind_v'] = v
        print("  - Added wind U/V components")

    # 4. Dryness/moisture index
    if all(c in df.columns for c in ['temperature', 'humidity', 'wind_speed']):
        df['dryness_index'] = compute_dryness_index(
            df['temperature'].values, df['humidity'].values, df['wind_speed'].values)
        print("  - Added dryness index")

    # 5. Vegetation density (spatially smoothed)
    if all(c in df.columns for c in ['vegetation', 'x', 'y']):
        df['veg_density'] = compute_vegetation_density(
            df['vegetation'].values, df['x'].values, df['y'].values,
            radius=neighbor_radius)
        print("  - Added vegetation density")

    # 6. Burning neighbors (optional, off by default because it leaks the target)
    if use_burning_neighbors and 'fire' in df.columns:
        df['burning_neighbors_frac'] = compute_burning_neighbors(
            df['x'].values, df['y'].values, df['fire'].values,
            radius=neighbor_radius * 2)
        print("  - Added burning neighbors fraction")

    # 7. Interaction features
    if 'temperature' in df.columns and 'humidity' in df.columns:
        df['temp_humidity_ratio'] = df['temperature'] / (df['humidity'] + 1e-6)
        print("  - Added temperature/humidity ratio")

    if 'wind_speed' in df.columns and 'dryness_index' in df.columns:
        df['wind_dryness'] = df['wind_speed'] * df['dryness_index']
        print("  - Added wind-dryness interaction")

    # 8. Elevation bands (categorical)
    if 'elevation' in df.columns:
        df['elev_band'] = pd.cut(df['elevation'], bins=5, labels=['very_low', 'low', 'mid', 'high', 'very_high'])
        df['elev_band'] = df['elev_band'].cat.codes  # Convert to numeric
        print("  - Added elevation bands")

    new_features = [c for c in df.columns if c not in original_cols]
    print(f"\nTotal new features created: {len(new_features)}")
    print(f"New features: {new_features}")

    return df


def prepare_features_for_training(df: pd.DataFrame, target_col: str = 'fire') -> Tuple[pd.DataFrame, pd.Series]:
    """
    Prepare feature matrix and target for training.

    Args:
        df: DataFrame with engineered features
        target_col: Name of target column

    Returns:
        Tuple of (X, y)
    """
    # Select numeric features only (is_numeric_dtype also keeps int8 codes like elev_band,
    # so saved-CSV round trips produce the same feature list as in-memory data)
    exclude_cols = [target_col, 'month', 'day', 'x', 'y']  # Exclude raw coords and categoricals
    feature_cols = [c for c in df.columns if c not in exclude_cols
                    and pd.api.types.is_numeric_dtype(df[c])]

    X = df[feature_cols].copy()
    y = df[target_col].copy() if target_col in df.columns else None

    # Handle any remaining NaN
    X = X.fillna(X.median())

    return X, y


if __name__ == "__main__":
    from src.ml.clean_data import load_and_clean

    df = load_and_clean()
    df = build_features(df)
    print(f"\nFinal shape: {df.shape}")
    print(df.head())