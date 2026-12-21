"""Tests for src.data.plot_public_layers sanity checks (no files needed)."""
import numpy as np
import pytest

from src.data.plot_public_layers import (
    check_public_layer_warnings,
    compute_burnable_fraction,
    compute_moisture_proxy_series,
)


def _layers(shape=(64, 64)):
    rng = np.random.default_rng(0)
    return {
        'elevation': np.linspace(1000, 2000, shape[0] * shape[1], dtype=np.float32).reshape(shape),
        'slope': rng.uniform(0, 30, shape).astype(np.float32),
        'vegetation': rng.uniform(0.3, 1.0, shape).astype(np.float32),
        'moisture': rng.uniform(0.3, 0.8, shape).astype(np.float32),
        'wind_u': rng.uniform(-2, -1, shape).astype(np.float32),
        'wind_v': rng.uniform(-1, 1, shape).astype(np.float32),
    }


def test_moisture_proxy_series_matches_weights():
    weather = {
        'relative_humidity': np.array([100.0, 0.0, 50.0, 50.0]),
        'temperature': np.array([0.0, 45.0, 45.0, 0.0]),
        'precipitation': np.array([0.0, 0.0, 1.0, 2.0]),
    }
    config = {'public_data': {'moisture_proxy': {
        'humidity_weight': 0.6, 'temperature_weight': 0.25, 'precipitation_weight': 0.15,
    }}}
    values = compute_moisture_proxy_series(weather, config)
    assert values[0] == pytest.approx(0.85)  # 0.6*1 + 0.25*1
    assert values[1] == pytest.approx(0.0)  # 0.6*0 + 0.25*0
    assert values[2] == pytest.approx(0.6 * 0.5 + 0.15)
    assert values[3] == pytest.approx(0.6 * 0.5 + 0.25 + 0.15)
    assert np.all((values >= 0.0) & (values <= 1.0))


def test_burnable_fraction():
    veg = np.zeros((64, 64), dtype=np.float32)
    veg[:48, :] = 1.0  # 75% burnable
    burnable, non_burnable = compute_burnable_fraction(veg)
    assert burnable == 0.75
    assert non_burnable == 0.25


def test_good_layers_have_no_warnings():
    layers = _layers()
    wind_speed = np.array([0.5, 5.0, 12.0, 24.0])
    assert check_public_layer_warnings(layers, wind_speed) == []


def test_elevation_outside_nilgiris_range_warns():
    layers = _layers()
    layers['elevation'] = layers['elevation'] - 900.0  # 100-1100 m
    warnings = check_public_layer_warnings(layers, np.array([1.0]))
    assert any('outside the plausible Nilgiris range' in w for w in warnings)

    layers['elevation'] = layers['elevation'] + 2500.0  # 2600-3600 m
    warnings = check_public_layer_warnings(layers, np.array([1.0]))
    assert any('outside the plausible Nilgiris range' in w for w in warnings)


def test_too_many_non_burnable_cells_warns():
    layers = _layers()
    layers['vegetation'] = np.zeros((64, 64), dtype=np.float32)
    layers['vegetation'][:10, :] = 1.0  # 84% non-burnable
    warnings = check_public_layer_warnings(layers, np.array([1.0]))
    assert any('non-burnable' in w for w in warnings)


def test_constant_layer_warns():
    layers = _layers()
    layers['moisture'] = np.full((64, 64), 0.63, dtype=np.float32)
    warnings = check_public_layer_warnings(layers, np.array([1.0]))
    assert any("'moisture' is constant" in w for w in warnings)


def test_wind_speed_outside_range_warns():
    layers = _layers()
    warnings = check_public_layer_warnings(layers, np.array([0.0, 30.0]))
    assert any('outside 0-25 m/s' in w for w in warnings)
    warnings_low = check_public_layer_warnings(layers, np.array([-1.0, 5.0]))
    assert any('outside 0-25 m/s' in w for w in warnings_low)


def test_north_rising_plane_is_plotted_high_at_top():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from src.data.plot_public_layers import draw_layer

    # Plane rising towards the north: row 0 (north) is 1.0, row 63 is 0.0.
    plane = np.repeat(((63.0 - np.arange(64.0)) / 63.0)[:, None], 64, axis=1)
    fig = plt.figure(figsize=(4, 4))
    ax = fig.add_axes([0, 0, 1, 1])
    im = draw_layer(ax, plane, [0, 6.4, 0, 6.4], 'viridis', vmin=0.0, vmax=1.0)
    assert im.origin == 'upper'
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].astype(float)
    plt.close(fig)

    brightness = rgba.mean(axis=2)
    top = float(brightness[: brightness.shape[0] // 2].mean())
    bottom = float(brightness[brightness.shape[0] // 2:].mean())
    # High values (bright yellow) must be at the top (north) of the figure.
    assert top > bottom
