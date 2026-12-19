"""Data cleaning module for wildfire risk model."""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, List
import yaml
import logging

# Setup logging
log_path = Path("docs/data_issues_log.md")
log_path.parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_path, mode='a'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def log_issue(message: str) -> None:
    """Log an issue to the data issues log file."""
    logger.info(message)
    with open(log_path, 'a') as f:
        f.write(f"- {message}\n")


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the input dataframe by handling missing values, duplicates,
    inconsistent units, and mixed formats.

    Args:
        df: Input dataframe with wildfire data

    Returns:
        Cleaned dataframe
    """
    original_shape = df.shape
    log_issue(f"Starting data cleaning. Original shape: {original_shape}")

    df = df.copy()

    # 1. Handle duplicate rows
    duplicates = df.duplicated().sum()
    if duplicates > 0:
        df = df.drop_duplicates()
        log_issue(f"Removed {duplicates} duplicate row(s). Shape after: {df.shape}")

    # 2. Handle missing values
    missing_before = df.isnull().sum().sum()
    if missing_before > 0:
        # Log missing values per column
        for col in df.columns:
            missing = df[col].isnull().sum()
            if missing > 0:
                log_issue(f"Column '{col}' has {missing} missing values")

        # For numeric columns, fill with median
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if df[col].isnull().any():
                median_val = df[col].median()
                df[col] = df[col].fillna(median_val)
                log_issue(f"Filled missing values in '{col}' with median: {median_val:.4f}")

        # For categorical columns, fill with mode
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns
        for col in categorical_cols:
            if df[col].isnull().any():
                mode_val = df[col].mode()[0] if not df[col].mode().empty else "unknown"
                df[col] = df[col].fillna(mode_val)
                log_issue(f"Filled missing values in '{col}' with mode: {mode_val}")

    missing_after = df.isnull().sum().sum()
    log_issue(f"Missing values: {missing_before} -> {missing_after}")

    # 3. Handle inconsistent units and mixed formats
    # Standardize column names (lowercase, underscores)
    original_columns = df.columns.tolist()
    df.columns = [col.lower().replace(' ', '_').replace('-', '_') for col in df.columns]
    if original_columns != df.columns.tolist():
        log_issue(f"Standardized column names: {original_columns} -> {df.columns.tolist()}")

    # 4. Handle specific column unit conversions
    # Temperature: ensure Celsius (if Fahrenheit detected, convert)
    if 'temperature' in df.columns:
        temp_max = df['temperature'].max()
        if temp_max > 60:  # Likely Fahrenheit
            df['temperature'] = (df['temperature'] - 32) * 5/9
            log_issue(f"Converted temperature from Fahrenheit to Celsius (max was {temp_max:.1f})")

    # Wind speed: ensure m/s (if km/h detected, convert)
    if 'wind_speed' in df.columns:
        wind_max = df['wind_speed'].max()
        if wind_max > 50:  # Likely km/h
            df['wind_speed'] = df['wind_speed'] / 3.6
            log_issue(f"Converted wind_speed from km/h to m/s (max was {wind_max:.1f})")

    # Elevation: ensure meters (if feet detected, convert)
    if 'elevation' in df.columns:
        elev_max = df['elevation'].max()
        if elev_max > 5000:  # Likely feet
            df['elevation'] = df['elevation'] * 0.3048
            log_issue(f"Converted elevation from feet to meters (max was {elev_max:.1f})")

    # Humidity: ensure 0-100 range
    if 'humidity' in df.columns:
        hum_max = df['humidity'].max()
        if hum_max <= 1.0:  # Likely 0-1 range
            df['humidity'] = df['humidity'] * 100
            log_issue(f"Converted humidity from 0-1 to 0-100 scale (max was {hum_max:.3f})")
        # Clip to valid range
        out_of_range = ((df['humidity'] < 0) | (df['humidity'] > 100)).sum()
        if out_of_range > 0:
            df['humidity'] = df['humidity'].clip(0, 100)
            log_issue(f"Clipped {out_of_range} humidity values to [0, 100] range")

    # 5. Remove infinite values
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    inf_count = np.isinf(df[numeric_cols]).sum().sum()
    if inf_count > 0:
        df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)
        # Re-fill with median
        for col in numeric_cols:
            if df[col].isnull().any():
                median_val = df[col].median()
                df[col] = df[col].fillna(median_val)
        log_issue(f"Replaced {inf_count} infinite values with NaN and filled with median")

    # 6. Validate target column if present
    if 'fire' in df.columns or 'burned' in df.columns or 'target' in df.columns:
        target_col = [c for c in ['fire', 'burned', 'target'] if c in df.columns][0]
        unique_vals = df[target_col].unique()
        log_issue(f"Target column '{target_col}' unique values: {unique_vals}")
        # Ensure binary 0/1
        if set(unique_vals) != {0, 1}:
            df[target_col] = (df[target_col] > 0).astype(int)
            log_issue(f"Binarized target column '{target_col}' to 0/1")

    df = df.reset_index(drop=True)
    log_issue(f"Data cleaning complete. Final shape: {df.shape}")
    return df


VALID_DATA_SOURCES = ('synthetic', 'public', 'core')


def get_active_source(config: dict = None, config_path: str = "config.yaml") -> str:
    """Return the active data.source from config (synthetic, public or core)."""
    if config is None:
        with open(config_path) as f:
            config = yaml.safe_load(f)
    source = str(config.get('data', {}).get('source', 'synthetic')).lower()
    if source not in VALID_DATA_SOURCES:
        raise ValueError(
            f"Unknown data.source '{source}'. Valid values: {VALID_DATA_SOURCES}"
        )
    return source


def get_source_dir(config: dict = None, config_path: str = "config.yaml") -> Path:
    """Return the processed-data folder that matches the active data.source."""
    if config is None:
        with open(config_path) as f:
            config = yaml.safe_load(f)
    source = get_active_source(config)
    dirs = config.get('data', {}).get('processed_dirs', {}) or {}
    return Path(dirs.get(source, f"data/processed/{source}"))


def load_and_clean(config_path: str = "config.yaml") -> pd.DataFrame:
    """
    Load data from the active source folder and clean it.

    - synthetic: generate the placeholder dataset (fixed seed).
    - public / core: read cleaned_data.csv from the matching processed folder
      (data.processed_dirs[source]). The file must contain the 'fire' target
      column and the raw feature columns.
    """
    with open(config_path) as f:
        config = yaml.safe_load(f)

    data_config = config.get('data', {})
    source = get_active_source(config)

    if source == 'synthetic':
        df = generate_synthetic_data(data_config)
        log_issue(f"Generated synthetic dataset with {len(df)} samples")
    else:
        folder = get_source_dir(config)
        table_path = folder / 'cleaned_data.csv'
        if not table_path.exists():
            raise FileNotFoundError(
                f"Data source is '{source}' but {table_path} does not exist. "
                f"Put the cleaned table (with the 'fire' target column and the raw "
                f"feature columns) in {folder}/, or set data.source to 'synthetic' "
                f"in config.yaml."
            )
        df = pd.read_csv(table_path)
        log_issue(f"Loaded '{source}' data from {table_path} ({len(df)} rows)")

    return clean_data(df)


def generate_synthetic_data(config: dict) -> pd.DataFrame:
    """Generate synthetic wildfire data for testing."""
    np.random.seed(config.get('random_seed', 42))
    n_samples = config.get('n_samples', 5000)

    # Generate spatial coordinates
    x = np.random.uniform(0, 100, n_samples)
    y = np.random.uniform(0, 100, n_samples)

    # Elevation (meters)
    elevation = np.random.uniform(0, 2000, n_samples)

    # Weather features
    temperature = np.random.uniform(-5, 40, n_samples)  # Celsius
    humidity = np.random.uniform(10, 100, n_samples)  # %
    wind_speed = np.random.uniform(0, 20, n_samples)  # m/s
    wind_direction = np.random.uniform(0, 360, n_samples)  # degrees

    # Vegetation density (0-1)
    vegetation = np.random.beta(2, 2, n_samples)

    # Month and day
    month = np.random.choice(['jan', 'feb', 'mar', 'apr', 'may', 'jun',
                               'jul', 'aug', 'sep', 'oct', 'nov', 'dec'], n_samples)
    day = np.random.choice(['mon', 'tue', 'wed', 'thu', 'fri', 'sat', 'sun'], n_samples)

    # Create fire risk based on features (more realistic)
    # High temp, low humidity, high wind, high vegetation = higher risk
    fire_prob = (
        0.3 * (temperature - temperature.min()) / (temperature.max() - temperature.min()) +
        0.3 * (1 - (humidity - humidity.min()) / (humidity.max() - humidity.min())) +
        0.2 * (wind_speed - wind_speed.min()) / (wind_speed.max() - wind_speed.min()) +
        0.2 * vegetation
    )
    # Add some noise
    fire_prob = fire_prob + np.random.normal(0, 0.1, n_samples)
    fire_prob = np.clip(fire_prob, 0, 1)

    # Binary target with class imbalance (~10% fire)
    fire = (fire_prob > np.percentile(fire_prob, 90)).astype(int)

    df = pd.DataFrame({
        'x': x,
        'y': y,
        'elevation': elevation,
        'temperature': temperature,
        'humidity': humidity,
        'wind_speed': wind_speed,
        'wind_direction': wind_direction,
        'vegetation': vegetation,
        'month': month,
        'day': day,
        'fire': fire
    })

    # Introduce some data quality issues for testing
    # Missing values
    missing_idx = np.random.choice(n_samples, int(n_samples * 0.02), replace=False)
    df.loc[missing_idx, 'humidity'] = np.nan

    missing_idx = np.random.choice(n_samples, int(n_samples * 0.01), replace=False)
    df.loc[missing_idx, 'wind_speed'] = np.nan

    # Duplicates
    dup_idx = np.random.choice(n_samples, int(n_samples * 0.01), replace=False)
    df = pd.concat([df, df.iloc[dup_idx]], ignore_index=True)

    # Inconsistent units (some temperature in Fahrenheit)
    fahr_idx = np.random.choice(len(df), int(len(df) * 0.05), replace=False)
    df.loc[fahr_idx, 'temperature'] = df.loc[fahr_idx, 'temperature'] * 9/5 + 32

    # Some wind speed in km/h
    kmh_idx = np.random.choice(len(df), int(len(df) * 0.03), replace=False)
    df.loc[kmh_idx, 'wind_speed'] = df.loc[kmh_idx, 'wind_speed'] * 3.6

    return df


if __name__ == "__main__":
    # Test the cleaning
    df = load_and_clean()
    print(f"Cleaned data shape: {df.shape}")
    print(df.head())
    print("\nData types:")
    print(df.dtypes)
    print("\nMissing values:")
    print(df.isnull().sum())