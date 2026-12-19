"""Gridding helpers for the 64x64 wildfire grid and layer validation.

Shared by the public-data layer builder (src/data/build_public_layers.py) and
the model pipeline. All spatial layers follow the data contract: float32
arrays of shape (grid_size, grid_size), default 64 x 64.
"""
from typing import Optional, Tuple

import numpy as np
import pandas as pd

DEFAULT_GRID_SIZE = 64
KM_PER_DEG_LAT = 111.32


def validate_grid(layer, name: str = "layer",
                  expected_shape: Tuple[int, int] = (DEFAULT_GRID_SIZE, DEFAULT_GRID_SIZE),
                  min_value: Optional[float] = None,
                  max_value: Optional[float] = None,
                  require_finite: bool = True,
                  as_float32: bool = True) -> np.ndarray:
    """
    Validate one spatial layer and return it as float32.

    Checks shape, finiteness, and optional value range. Raises ValueError with
    a clear message when a check fails.
    """
    arr = np.asarray(layer)
    if arr.ndim != 2:
        raise ValueError(f"{name}: expected a 2D array, got shape {arr.shape}")
    if tuple(arr.shape) != tuple(expected_shape):
        raise ValueError(
            f"{name}: expected shape {tuple(expected_shape)}, got {tuple(arr.shape)}"
        )
    if as_float32:
        arr = arr.astype(np.float32)
    if require_finite and not np.isfinite(arr).all():
        raise ValueError(f"{name}: contains NaN or infinite values")
    if arr.size:
        if min_value is not None and float(arr.min()) < float(min_value):
            raise ValueError(
                f"{name}: minimum {float(arr.min()):.6g} is below the allowed {min_value}"
            )
        if max_value is not None and float(arr.max()) > float(max_value):
            raise ValueError(
                f"{name}: maximum {float(arr.max()):.6g} is above the allowed {max_value}"
            )
    return arr


def box_bounds(lat: float, lon: float, box_km: float) -> Tuple[float, float, float, float]:
    """
    Convert a centre point and box side length (km) to lat/lon bounds.

    Uses a local flat-earth approximation, good for boxes of a few km.
    Returns (west, south, east, north) in degrees.
    """
    half_lat = (box_km / 2.0) / KM_PER_DEG_LAT
    half_lon = (box_km / 2.0) / (KM_PER_DEG_LAT * max(np.cos(np.radians(lat)), 1e-6))
    return lon - half_lon, lat - half_lat, lon + half_lon, lat + half_lat


def sample_lat_lon(west: float, south: float, east: float, north: float,
                   n: int = 16) -> Tuple[np.ndarray, np.ndarray]:
    """Flattened sample points (lats, lons) on an n x n grid inside the box."""
    lons = np.linspace(west, east, n)
    lats = np.linspace(south, north, n)
    grid_lon, grid_lat = np.meshgrid(lons, lats)
    return grid_lat.ravel(), grid_lon.ravel()


def grid_centres(west: float, south: float, east: float, north: float,
                 grid_size: int = DEFAULT_GRID_SIZE) -> Tuple[np.ndarray, np.ndarray]:
    """Cell-centre coordinates (lons, lats) for a grid_size x grid_size grid."""
    dlon = (east - west) / grid_size
    dlat = (north - south) / grid_size
    lons = np.linspace(west, east, grid_size, endpoint=False) + dlon / 2.0
    lats = np.linspace(south, north, grid_size, endpoint=False) + dlat / 2.0
    return lons, lats


def grid_points_to_grid(lats, lons, values, bounds,
                        grid_size: int = DEFAULT_GRID_SIZE,
                        method: str = 'linear') -> np.ndarray:
    """
    Interpolate sample points onto the 64x64 grid.

    method='linear' uses linear griddata interpolation inside the point cloud
    and nearest-neighbour fill outside it. method='cubic' uses a cubic spline
    (RectBivariateSpline) when the samples form a full regular grid, and falls
    back to cubic griddata otherwise. Returns float32 (grid_size, grid_size).
    """
    from scipy.interpolate import griddata

    west, south, east, north = bounds
    lons_grid, lats_grid = grid_centres(west, south, east, north, grid_size)
    lon_mesh, lat_mesh = np.meshgrid(lons_grid, lats_grid)

    lats_arr = np.asarray(lats, dtype=float)
    lons_arr = np.asarray(lons, dtype=float)
    vals = np.asarray(values, dtype=float)
    points = np.column_stack([lons_arr, lats_arr])

    if method == 'cubic':
        from scipy.interpolate import RectBivariateSpline
        lat_u = np.unique(lats_arr)
        lon_u = np.unique(lons_arr)
        if (len(lat_u) >= 4 and len(lon_u) >= 4
                and len(lat_u) * len(lon_u) == len(vals)):
            z = np.full((len(lat_u), len(lon_u)), np.nan, dtype=float)
            z[np.searchsorted(lat_u, lats_arr), np.searchsorted(lon_u, lons_arr)] = vals
            if np.isfinite(z).all():
                spline = RectBivariateSpline(lat_u, lon_u, z, kx=3, ky=3, s=0)
                out = spline.ev(lat_mesh.ravel(), lon_mesh.ravel()).reshape(lat_mesh.shape)
                return out.astype(np.float32)
        out = griddata(points, vals, (lon_mesh, lat_mesh), method='cubic')
        missing = ~np.isfinite(out)
        if missing.any():
            linear = griddata(points, vals, (lon_mesh, lat_mesh), method='linear')
            out[missing] = linear[missing]
            still_missing = ~np.isfinite(out)
            if still_missing.any():
                nearest = griddata(points, vals, (lon_mesh, lat_mesh), method='nearest')
                out[still_missing] = nearest[still_missing]
        return out.astype(np.float32)

    out = griddata(points, vals, (lon_mesh, lat_mesh), method='linear')
    missing = ~np.isfinite(out)
    if missing.any():
        nearest = griddata(points, vals, (lon_mesh, lat_mesh), method='nearest')
        out[missing] = nearest[missing]
    return out.astype(np.float32)


def grid_raster_to_grid(data: np.ndarray, transform, crs, bounds,
                        grid_size: int = DEFAULT_GRID_SIZE,
                        resampling: str = 'bilinear',
                        nodata=None) -> np.ndarray:
    """
    Reproject / resample a raster window onto the 64x64 grid.

    Args:
        data: 2D raster array
        transform: rasterio Affine transform of data
        crs: raster CRS (can be None; then assumed to be EPSG:4326)
        bounds: (west, south, east, north) in EPSG:4326 degrees
        grid_size: output grid side
        resampling: 'bilinear', 'cubic', 'average' or 'nearest'
        nodata: source nodata value (masked out before resampling)

    Returns:
        float32 array (grid_size, grid_size)
    """
    from rasterio.crs import CRS
    from rasterio.transform import from_bounds
    from rasterio.warp import Resampling, reproject

    west, south, east, north = bounds
    src_crs = CRS.from_epsg(4326) if crs is None else CRS.from_user_input(crs)
    dst_crs = CRS.from_epsg(4326)
    dst_transform = from_bounds(west, south, east, north, grid_size, grid_size)

    arr = np.asarray(data, dtype=np.float64)
    if nodata is not None:
        arr = np.where(arr == nodata, np.nan, arr)
    elif not np.isfinite(arr).all():
        pass

    resampling_map = {
        'nearest': Resampling.nearest,
        'bilinear': Resampling.bilinear,
        'cubic': Resampling.cubic,
        'average': Resampling.average,
    }
    resampling_enum = resampling_map.get(resampling, Resampling.bilinear)
    destination = np.full((grid_size, grid_size), np.nan, dtype=np.float64)
    reproject(
        source=arr,
        destination=destination,
        src_transform=transform,
        src_crs=src_crs,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        resampling=resampling_enum,
        src_nodata=np.nan if nodata is not None else None,
        dst_nodata=np.nan,
    )
    if not np.isfinite(destination).all():
        # Fill gaps with nearest-neighbour pass
        filled = np.full((grid_size, grid_size), np.nan, dtype=np.float64)
        reproject(
            source=arr,
            destination=filled,
            src_transform=transform,
            src_crs=src_crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            resampling=Resampling.nearest,
            src_nodata=np.nan,
            dst_nodata=np.nan,
        )
        mask = ~np.isfinite(destination)
        destination[mask] = filled[mask]
    if not np.isfinite(destination).all():
        # Last resort: fill any remaining gaps with the finite mean (0 if none)
        finite = destination[np.isfinite(destination)]
        fill_value = float(finite.mean()) if finite.size else 0.0
        destination = np.where(np.isfinite(destination), destination, fill_value)
    return destination.astype(np.float32)


def compute_slope_grid(elevation: np.ndarray, cell_size_m: float = 100.0) -> np.ndarray:
    """Slope in degrees from an elevation grid (metres) using central differences."""
    elev = np.asarray(elevation, dtype=np.float64)
    dz_dy, dz_dx = np.gradient(elev, cell_size_m)
    slope_deg = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy)))
    return slope_deg.astype(np.float32)


def wind_from_meteorological(speed, direction_deg):
    """
    Convert wind speed and meteorological direction to u (east) and v (north).

    Meteorological convention: direction is where the wind comes FROM
    (0 = from north, 90 = from east). The wind blows TOWARD direction + 180:
        u = -speed * sin(direction)
        v = -speed * cos(direction)
    Works for scalars and arrays.
    """
    speed = np.asarray(speed, dtype=float)
    direction = np.radians(np.asarray(direction_deg, dtype=float))
    u = -speed * np.sin(direction)
    v = -speed * np.cos(direction)
    return u, v


def interpolate_to_10min(times, values, step_minutes: int = 10):
    """
    Linearly interpolate an hourly series onto a 10-minute time index.

    Args:
        times: array-like of hourly timestamps (ISO strings or datetimes)
        values: array-like of values at those times
        step_minutes: target spacing (10 minutes)

    Returns:
        (new_times, new_values) as pandas DatetimeIndex and numpy array
    """
    index = pd.to_datetime(pd.Series(times))
    series = pd.Series(np.asarray(values, dtype=float), index=index)
    # Drop duplicate timestamps so resampling is well defined
    series = series[~series.index.duplicated(keep='first')].sort_index()
    new_index = pd.date_range(series.index.min(), series.index.max(),
                              freq=f'{step_minutes}min')
    resampled = series.resample(f'{step_minutes}min').mean()
    resampled = resampled.reindex(new_index).interpolate(method='time')
    resampled = resampled.ffill().bfill()
    return new_index, resampled.to_numpy(dtype=float)
