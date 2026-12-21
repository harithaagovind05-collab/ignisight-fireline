"""Plot the public-data layers and 10-minute wind speed, and check sanity.

Usage:
    python -m src.data.plot_public_layers

Saves docs/public_layers.png: a 2x3 panel figure with

  1. elevation            4. humidity and moisture proxy time series (first week, UTC)
  2. slope                5. wind quiver plot (mean wind, north up, 6x6 arrows, reference arrow)
  3. vegetation           6. 10-minute wind speed time series

It also prints the burnable / non-burnable share of the box and warns when
something looks wrong (elevation outside the Nilgiris range, too many
non-burnable cells, constant layers, wind speed outside 0-25 m/s).

Orientation note (north-up):
    Data files in data/processed/public/ (elevation, slope, vegetation, moisture,
    wind_u, wind_v) use row 0 = NORTH (northernmost row), row 63 = south, and
    column 0 = west, east = +col. This was checked against the source rasters
    (public elevation matches a north-up reprojection with correlation 0.9995;
    mapped WorldCover vegetation matches north-up exactly). The fireline exports
    in data/processed/public/fireline_inputs/ use the same orientation. All map
    panels use imshow(..., origin='upper'), so row 0 is at the top of the figure
    (north-up). Quiver arrows use east = +x (columns) and north = +y (up).
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

LAYER_NAMES = ['elevation', 'slope', 'vegetation', 'moisture', 'wind_u', 'wind_v']
NILGIRIS_ELEVATION_RANGE = (900.0, 2600.0)
MAX_NON_BURNABLE_FRACTION = 0.60
WIND_SPEED_RANGE = (0.0, 25.0)


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def compute_burnable_fraction(vegetation: np.ndarray) -> tuple:
    """Return (burnable_fraction, non_burnable_fraction); vegetation > 0 is burnable."""
    veg = np.asarray(vegetation)
    burnable = float((veg > 0).mean())
    return burnable, 1.0 - burnable


def compute_moisture_proxy_series(weather: dict, config: dict) -> np.ndarray:
    """Time-step moisture proxy in [0, 1] from the weather series (same weights as layer build)."""
    cfg = config.get('public_data', {}).get('moisture_proxy', {})
    w_hum = float(cfg.get('humidity_weight', 0.6))
    w_temp = float(cfg.get('temperature_weight', 0.25))
    w_precip = float(cfg.get('precipitation_weight', 0.15))
    humidity = np.asarray(weather['relative_humidity'], dtype=float)
    temperature = np.asarray(weather['temperature'], dtype=float)
    precipitation = np.asarray(weather['precipitation'], dtype=float)
    humidity_term = np.clip(humidity / 100.0, 0.0, 1.0)
    temperature_term = 1.0 - np.clip(temperature / 45.0, 0.0, 1.0)
    precipitation_term = (precipitation > 0).astype(float)
    moisture = (w_hum * humidity_term
                + w_temp * temperature_term
                + w_precip * precipitation_term)
    return np.clip(moisture, 0.0, 1.0)


def check_public_layer_warnings(layers: dict, wind_speed: np.ndarray = None) -> list:
    """Return a list of warning strings for suspicious public layer values."""
    warnings = []

    elevation = np.asarray(layers['elevation'], dtype=float)
    emin, emax = float(elevation.min()), float(elevation.max())
    low, high = NILGIRIS_ELEVATION_RANGE
    if emin < low or emax > high:
        warnings.append(
            f"Elevation range {emin:.1f}-{emax:.1f} m is outside the plausible "
            f"Nilgiris range ({low:.0f}-{high:.0f} m)"
        )

    _, non_burnable = compute_burnable_fraction(layers['vegetation'])
    if non_burnable > MAX_NON_BURNABLE_FRACTION:
        warnings.append(
            f"{non_burnable * 100:.1f}% of the box is non-burnable (vegetation = 0); "
            f"more than {MAX_NON_BURNABLE_FRACTION * 100:.0f}% looks wrong"
        )

    for name in LAYER_NAMES:
        if name not in layers:
            continue
        arr = np.asarray(layers[name], dtype=float)
        if arr.size and float(arr.std()) < 1e-12:
            warnings.append(f"Layer '{name}' is constant (value {float(arr.flat[0]):.4g})")

    if wind_speed is not None:
        ws = np.asarray(wind_speed, dtype=float)
        if ws.size and (float(ws.min()) < WIND_SPEED_RANGE[0]
                        or float(ws.max()) > WIND_SPEED_RANGE[1]):
            warnings.append(
                f"Wind speed range {float(ws.min()):.2f}-{float(ws.max()):.2f} m/s "
                f"is outside {WIND_SPEED_RANGE[0]:.0f}-{WIND_SPEED_RANGE[1]:.0f} m/s"
            )

    return warnings


def draw_layer(ax, arr, extent, cmap, vmin=None, vmax=None):
    """Draw a spatial layer with row 0 = north at the top of the axes."""
    return ax.imshow(arr, origin='upper', extent=extent, cmap=cmap,
                     vmin=vmin, vmax=vmax)


def plot_public_layers(config_path: str = "config.yaml",
                       output_path: str = "docs/public_layers.png") -> str:
    """Build the 2x3 figure from data/processed/public and save it."""
    config = load_config(config_path)
    cfg = config.get('public_data', {})
    layers_dir = Path(cfg.get('layers_dir', 'data/processed/public'))
    grid_size = int(config.get('prediction', {}).get('grid_size', 64))
    box_km = float(cfg.get('box_km', 6.4))
    extent = [0, box_km, 0, box_km]

    layers = {}
    for name in LAYER_NAMES:
        path = layers_dir / f'{name}.npy'
        if not path.exists():
            raise FileNotFoundError(f"Missing layer: {path}. Run python -m src.data.build_public_layers")
        layers[name] = np.load(path)

    weather_path = layers_dir / 'weather_10min.npz'
    if not weather_path.exists():
        raise FileNotFoundError(f"Missing weather series: {weather_path}")
    weather = np.load(weather_path, allow_pickle=False)

    # Burnable vs non-burnable cells
    burnable, non_burnable = compute_burnable_fraction(layers['vegetation'])
    print(f"Burnable cells (vegetation > 0):     {burnable * 100:.1f}%")
    print(f"Non-burnable cells (vegetation = 0): {non_burnable * 100:.1f}%")

    # Warnings (step 5 checks)
    warnings = check_public_layer_warnings(layers, weather['wind_speed'])
    print("\nSanity warnings:")
    if warnings:
        for warning in warnings:
            print(f"  WARNING: {warning}")
    else:
        print("  none")

    fig, axes = plt.subplots(2, 3, figsize=(18, 10), constrained_layout=True)

    # 1. Elevation
    ax = axes[0, 0]
    im = draw_layer(ax, layers['elevation'], extent, 'terrain')
    ax.set_title('Elevation (m)')
    fig.colorbar(im, ax=ax, shrink=0.85)

    # 2. Slope
    ax = axes[0, 1]
    im = draw_layer(ax, layers['slope'], extent, 'magma')
    ax.set_title('Slope (deg)')
    fig.colorbar(im, ax=ax, shrink=0.85)

    # 3. Vegetation
    ax = axes[0, 2]
    im = draw_layer(ax, layers['vegetation'], extent, 'Greens', vmin=0, vmax=1)
    ax.set_title('Vegetation (0-1)')
    fig.colorbar(im, ax=ax, shrink=0.85)

    # 4. Relative humidity and moisture proxy over the first week (UTC)
    ax = axes[1, 0]
    times = pd.to_datetime(pd.Series(weather['time']))
    week = (times < times.min() + pd.Timedelta(days=7)).to_numpy()
    moisture_series = compute_moisture_proxy_series(weather, config)
    humidity = np.asarray(weather['relative_humidity'], dtype=float)

    ax.plot(times[week], humidity[week], color='#2E86AB', lw=1.1,
            label='Relative humidity (%)')
    ax.set_ylabel('Relative humidity (%)', color='#2E86AB')
    ax.tick_params(axis='y', labelcolor='#2E86AB')
    ax.set_ylim(0, 100)
    ax.set_xlabel('Time (UTC)')
    ax.set_title('Humidity and moisture (UTC)')
    ax.grid(alpha=0.3)

    ax_m = ax.twinx()
    ax_m.plot(times[week], moisture_series[week], color='#7a4b12', lw=1.4,
              label='Moisture proxy (0-1)')
    ax_m.set_ylim(0, 1)
    ax_m.set_ylabel('Moisture proxy (0-1)', color='#7a4b12')
    ax_m.tick_params(axis='y', labelcolor='#7a4b12')

    lines = ax.get_lines() + ax_m.get_lines()
    ax.legend(lines, [line.get_label() for line in lines], loc='lower right',
              fontsize=8, framealpha=0.9)
    ax.text(0.02, 0.97, 'Moisture proxy is uniform in space.', transform=ax.transAxes,
            fontsize=8, va='top', ha='left',
            bbox=dict(facecolor='white', alpha=0.85, edgecolor='none', pad=1.5))

    # 5. Mean wind quiver plot (north up)
    ax = axes[1, 1]
    mean_u = float(np.mean(layers['wind_u']))
    mean_v = float(np.mean(layers['wind_v']))
    speed = float(np.hypot(mean_u, mean_v))
    # Wind direction the wind comes FROM (meteorological, 0 = north, 90 = east)
    from_dir = float(np.degrees(np.arctan2(-mean_u, -mean_v)) % 360.0)
    to_dir = float((from_dir + 180.0) % 360.0)

    # 6 x 6 arrows at cell centres (about every 10th cell of the 64x64 grid).
    cell_km = box_km / grid_size
    every = max(grid_size // 6, 1)
    cells = np.arange(every // 2 if every > 1 else 0, grid_size, every)[:6]
    centres = (cells + 0.5) * cell_km
    qx, qy = np.meshgrid(centres, centres)
    arrow_km_per_ms = 0.8  # arrow length scale: 1 m/s -> 0.8 km
    ax.quiver(qx, qy, np.full_like(qx, mean_u), np.full_like(qy, mean_v),
              angles='xy', scale_units='xy', scale=1.0 / arrow_km_per_ms,
              color='#1f4e79', width=0.006, headwidth=4.5, headlength=5.5,
              headaxislength=4.5, pivot='middle', zorder=2)
    # Reference arrow: 1 m/s in the mean-wind direction, same scale as arrows.
    if speed > 0:
        ref_dir = np.array([mean_u, mean_v]) / speed
    else:
        ref_dir = np.array([1.0, 0.0])
    ref_x, ref_y = box_km * 0.22, box_km * 0.16
    ax.annotate(
        '', xy=(ref_x + ref_dir[0] * arrow_km_per_ms,
               ref_y + ref_dir[1] * arrow_km_per_ms),
        xytext=(ref_x, ref_y), zorder=6,
        arrowprops=dict(arrowstyle='-|>', color='#c0392b', lw=2.2, mutation_scale=16),
    )
    ax.text(ref_x, ref_y - 0.30, 'ref: 1 m/s', fontsize=9, color='#c0392b',
            ha='left', va='top', zorder=6,
            bbox=dict(facecolor='white', alpha=0.9, edgecolor='none', pad=1.5))
    ax.text(box_km * 0.03, box_km * 0.97,
            f"Mean wind {speed:.2f} m/s\nfrom {from_dir:.0f}° (0=N, 90=E)\n"
            f"blowing toward {to_dir:.0f}°",
            fontsize=9, color='#c0392b', zorder=6, ha='left', va='top',
            bbox=dict(facecolor='white', alpha=0.9, edgecolor='none', pad=2.0))
    ax.annotate('N', xy=(box_km * 0.94, box_km * 0.96), xytext=(box_km * 0.94, box_km * 0.84),
                ha='center', va='center', fontsize=11, fontweight='bold', zorder=6,
                bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=1.0),
                arrowprops=dict(arrowstyle='-|>', color='black', lw=1.5, mutation_scale=14))
    ax.set_xlim(0, box_km)
    ax.set_ylim(0, box_km)
    ax.set_aspect('equal')
    ax.set_title('Mean wind')
    ax.set_xlabel('x / east (km)')
    ax.set_ylabel('y / north (km)')

    # 6. 10-minute wind speed time series
    ax = axes[1, 2]
    ax.plot(times, weather['wind_speed'], color='#2E86AB', lw=1.0)
    ax.set_title('Wind speed (UTC)')
    ax.set_xlabel('Time (UTC)')
    ax.set_ylabel('Wind speed (m/s)')
    ax.grid(alpha=0.3)

    for time_ax in (axes[1, 0], axes[1, 2]):
        time_ax.tick_params(axis='x', labelrotation=30)
        for label in time_ax.get_xticklabels():
            label.set_horizontalalignment('right')

    # Common labels for the map panels (north-up explanation lives in the docstring)
    for ax in axes.flat[:3]:
        ax.set_xlabel('x / east (km)')
        ax.set_ylabel('y / north (km)')

    fig.suptitle(
        'Public layers — Nilgiris box (64x64, 100 m cells) — north up',
        fontsize=14, fontweight='bold',
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, facecolor='white')
    plt.close(fig)
    print(f"Saved {output_path}")
    return str(output_path)


def plot_worldcover_source(config_path: str = "config.yaml",
                           output_path: str = "docs/worldcover_source.png") -> str:
    """Plot the WorldCover source window and the 64x64 vegetation layer, north up.

    Both panels use extent [0, box_km, 0, box_km] and origin='upper' so row 0
    (north) is at the top. Also prints the share of 64x64 cells that match a
    nearest resample of the source raster.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import rasterio
    from src.ml.gridding import grid_raster_to_grid
    from src.data.build_public_layers import DEFAULT_VEGETATION_CLASSES
    from src.data.export_for_fireline import get_bounds

    config = load_config(config_path)
    cfg = config.get('public_data', {})
    source_dir = Path(cfg.get('output_dir', 'data/supplementary'))
    layers_dir = Path(cfg.get('layers_dir', 'data/processed/public'))
    grid_size = int(config.get('prediction', {}).get('grid_size', 64))
    box_km = float(cfg.get('box_km', 6.4))
    extent = [0, box_km, 0, box_km]

    tif = source_dir / 'landcover_worldcover.tif'
    if not tif.exists():
        raise FileNotFoundError(f"Missing land cover file: {tif}. Run python -m src.data.fetch_public first.")
    with rasterio.open(tif) as src:
        band = src.read(1)
        transform = src.transform
        crs = src.crs
        nodata = src.nodata

    mapping_raw = cfg.get('vegetation_classes', DEFAULT_VEGETATION_CLASSES) or DEFAULT_VEGETATION_CLASSES
    mapping = {int(k): float(v) for k, v in mapping_raw.items()}
    default = float(cfg.get('vegetation_default', 0.0))

    source_codes = np.rint(band).astype(int)
    source_veg = np.full(source_codes.shape, default, dtype=float)
    for code, value in mapping.items():
        source_veg[source_codes == code] = value

    resampled_codes = np.rint(grid_raster_to_grid(
        band, transform, crs, get_bounds(config), grid_size,
        resampling='nearest', nodata=nodata)).astype(int)
    resampled_veg = np.full(resampled_codes.shape, default, dtype=float)
    for code, value in mapping.items():
        resampled_veg[resampled_codes == code] = value

    veg_path = layers_dir / 'vegetation.npy'
    public_veg = np.load(veg_path) if veg_path.exists() else resampled_veg
    match_pct = float(np.mean(np.isclose(public_veg, resampled_veg)))
    flipped_pct = float(np.mean(np.isclose(public_veg, resampled_veg[::-1])))
    print(f"WorldCover nearest resample matches public vegetation on "
          f"{match_pct * 100:.1f}% of cells (flipped: {flipped_pct * 100:.1f}%)")

    fig, axes = plt.subplots(1, 2, figsize=(12, 6), constrained_layout=True)
    ax = axes[0]
    im = draw_layer(ax, source_veg, extent, 'Greens', vmin=0, vmax=1)
    ax.set_title('WorldCover source window (row 0 = north, top)')
    fig.colorbar(im, ax=ax, shrink=0.85)
    ax = axes[1]
    im = draw_layer(ax, public_veg, extent, 'Greens', vmin=0, vmax=1)
    ax.set_title('Public vegetation layer, 64x64 (row 0 = north, top)')
    fig.colorbar(im, ax=ax, shrink=0.85)
    for ax in axes:
        ax.set_xlabel('x / east (km)')
        ax.set_ylabel('y / north (km)')
    fig.suptitle(
        'WorldCover vegetation orientation check - match as-is '
        f'{match_pct * 100:.1f}%, flipped {flipped_pct * 100:.1f}%',
        fontsize=12, fontweight='bold',
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, facecolor='white')
    plt.close(fig)
    print(f"Saved {output_path}")
    return str(output_path)


def main():
    parser = argparse.ArgumentParser(description='Plot public-data layers and check sanity')
    parser.add_argument('--config', default='config.yaml', help='Config file path')
    parser.add_argument('--output', default='docs/public_layers.png', help='Output figure path')
    parser.add_argument('--worldcover-output', default='docs/worldcover_source.png',
                        help='WorldCover source comparison figure path')
    args = parser.parse_args()
    plot_public_layers(args.config, args.output)
    plot_worldcover_source(args.config, args.worldcover_output)


if __name__ == '__main__':
    main()
