"""Tests for src.data.scenarios using a hand-made weather series with known windows."""
import numpy as np
import pandas as pd
import yaml

from src.data.scenarios import (
    SCENARIO_NAMES,
    circular_difference,
    compute_moisture_series,
    run_scenarios,
    select_windows,
    smooth_direction,
    write_scenarios_report,
)
from src.ml.gridding import wind_from_meteorological

WINDOW = 144  # 24 hours at 10-minute steps


def _config(tmp_path=None):
    cfg = {
        'public_data': {
            'weather_step_minutes': 10,
            'scenario_window_hours': 24,
            'scenario_direction_smooth_steps': 5,
            'moisture_proxy': {
                'humidity_weight': 0.6,
                'temperature_weight': 0.25,
                'precipitation_weight': 0.15,
            },
        },
        'scenarios': {
            'windy_dry_min_humidity_percentile': 25,
            'local_timezone': 'Asia/Calcutta',
            'daytime_start_hour': 10,
            'daytime_end_hour': 17,
            'wind_shift_span_steps': 6,
            'wind_shift_min_speed': 1.5,
            'wind_shift_fallback_min_speed': 0.5,
            'wind_shift_humidity_percentile': 50,
            'wind_shift_humidity_fallback_percentile': 75,
            'stress_wind_factor': 1.0,
        },
    }
    if tmp_path is not None:
        cfg['public_data'].update({
            'layers_dir': str(tmp_path / 'public'),
            'scenarios_dir': str(tmp_path / 'public' / 'scenarios'),
            'scenarios_report_path': str(tmp_path / 'scenarios.md'),
            'scenarios_plot_path': str(tmp_path / 'scenarios.png'),
        })
    return cfg


def _handmade_weather():
    """
    4 blocks of 144 steps (576 steps total):
      block 0 (0..143):   calm (wind 1 m/s), humid (80%), direction flips randomly
      block 1 (144..287): windy, dry (wind 10 m/s, humidity 20%, direction 90 deg)
      block 2 (288..431): moderate (wind 2 m/s, humidity 30%, direction 90 deg)
      block 3 (432..575): moderate, dry (wind 2 m/s, humidity 20%, direction 300 deg)
    The real direction change is at step 432: 90 -> 300 deg, which is -150 deg
    circularly (a naive difference would say +210 deg). The calm block 0 flips
    direction randomly, but its wind speed (1 m/s) is below the 1.5 m/s limit,
    so it must NOT be chosen as the wind shift.
    """
    rng = np.random.default_rng(7)
    n = 4 * WINDOW
    speed = np.empty(n)
    humidity = np.empty(n)
    direction = np.empty(n)
    speed[0:144] = 1.0
    speed[144:288] = 10.0
    speed[288:432] = 2.0
    speed[432:576] = 2.0
    humidity[0:144] = 80.0
    humidity[144:288] = 20.0
    humidity[288:432] = 30.0
    humidity[432:576] = 20.0
    direction[0:144] = rng.choice([0.0, 90.0, 180.0, 270.0], size=144)
    direction[144:432] = 90.0
    direction[432:576] = 300.0
    temperature = np.full(n, 30.0)
    precipitation = np.zeros(n)
    u, v = wind_from_meteorological(speed, direction)
    times = pd.date_range('2026-02-01T00:00:00', periods=n, freq='10min')
    return {
        'time': np.array([t.strftime('%Y-%m-%dT%H:%M:%S') for t in times]),
        'wind_speed': speed.astype(np.float32),
        'wind_direction': direction.astype(np.float32),
        'wind_u': u.astype(np.float32),
        'wind_v': v.astype(np.float32),
        'temperature': temperature.astype(np.float32),
        'relative_humidity': humidity.astype(np.float32),
        'precipitation': precipitation.astype(np.float32),
    }


def test_circular_difference_handles_wrap_around():
    assert circular_difference(10, 350) == 20
    assert circular_difference(350, 10) == -20
    assert circular_difference(60, 300) == 120
    assert circular_difference(300, 60) == -120
    assert abs(circular_difference(180, 0)) == 180
    assert circular_difference(90, 90) == 0


def test_smooth_direction_wraps_across_north():
    direction = np.array([350.0, 355.0, 0.0, 5.0, 10.0])
    smoothed = smooth_direction(direction, window=3)
    # Circular mean near north must stay near 0/360, not near 180
    for value in smoothed:
        assert value > 330 or value < 30
    constant = smooth_direction(np.full(20, 123.0), window=5)
    assert np.allclose(constant, 123.0)


def test_known_windows_from_handmade_series():
    weather = _handmade_weather()
    selection = select_windows(weather, _config())

    # windy_dry: exact block 1 (mean wind 10; min humidity 20 is in the lowest 25%)
    windy = selection['windy_dry']
    assert windy['start_index'] == 144
    assert abs(windy['mean_wind_speed'] - 10.0) < 1e-6
    assert abs(windy['mean_humidity'] - 20.0) < 1e-6
    assert selection['windy_dry_min_humidity_percentile'] == 25.0
    assert abs(selection['windy_dry_min_humidity_threshold'] - 20.0) < 1e-6
    assert windy['min_humidity'] <= selection['windy_dry_min_humidity_threshold']
    # new humidity / moisture stats
    assert abs(windy['min_humidity'] - 20.0) < 1e-6
    assert abs(windy['daytime_mean_humidity'] - 20.0) < 1e-6
    temp_term = 1.0 - 30.0 / 45.0
    assert abs(windy['min_moisture'] - (0.6 * 0.20 + 0.25 * temp_term)) < 1e-5

    # calm_baseline: exact block 0 (mean wind 1; tie with block 3 broken by earliest start)
    calm = selection['calm_baseline']
    assert calm['start_index'] == 0
    assert abs(calm['mean_wind_speed'] - 1.0) < 1e-6
    assert abs(calm['min_humidity'] - 80.0) < 1e-6
    assert abs(calm['daytime_mean_humidity'] - 80.0) < 1e-6
    assert abs(calm['min_moisture'] - (0.6 * 0.80 + 0.25 * temp_term)) < 1e-5

    # wind_shift: 6-step span around the 90 -> 300 deg jump at step 432.
    # Circularly the change is negative (a naive 90 -> 300 would be +210).
    # The random-flip calm block (speed 1 m/s) must NOT be chosen.
    shift = selection['wind_shift']
    assert selection['wind_shift_fallback_used'] is False
    assert selection['wind_shift_speed_threshold_used'] == 1.5
    assert shift['wind_shift_degrees'] < 0
    assert 60.0 < abs(shift['wind_shift_degrees']) <= 150.0
    assert 420 <= shift['wind_shift_global_index'] <= 436
    assert shift['wind_shift_global_index'] > 400  # not in the calm random-flip block
    assert shift['wind_before'] >= 1.5 and shift['wind_after'] >= 1.5
    assert abs(shift['wind_before'] - 2.0) < 1e-6
    assert abs(shift['wind_after'] - 2.0) < 1e-6
    assert shift['wind_shift_span_steps'] == 6
    # The chosen window is centred on the 6-step span (clipped to the series).
    n_steps = len(weather['time'])
    event_centre = shift['wind_shift_global_index'] + 6 / 2.0
    expected_start = round(event_centre - WINDOW / 2.0)
    expected_start = max(0, min(expected_start, n_steps - WINDOW))
    assert shift['start_index'] == expected_start
    assert shift['wind_shift_step_index'] == shift['wind_shift_global_index'] - shift['start_index']
    assert shift['wind_shift_end_step_index'] == shift['wind_shift_step_index'] + 6
    assert 60 <= shift['wind_shift_step_index'] <= 85


def test_moisture_series_matches_proxy_weights_and_varies_over_time():
    weather = _handmade_weather()
    config = _config()
    moisture = compute_moisture_series(weather, config)
    assert moisture.shape == weather['time'].shape
    assert moisture.min() >= 0.0 and moisture.max() <= 1.0

    # T=30 -> temperature term = 1 - 30/45 = 1/3; no precipitation.
    expected_dry = 0.6 * 0.20 + 0.25 * (1.0 - 30.0 / 45.0)
    expected_wet = 0.6 * 0.80 + 0.25 * (1.0 - 30.0 / 45.0)
    assert abs(float(moisture[144]) - expected_dry) < 1e-5
    assert abs(float(moisture[0]) - expected_wet) < 1e-5
    assert float(moisture[0]) > float(moisture[144])  # varies over time


def test_run_scenarios_saves_files_report_and_plot(tmp_path):
    weather = _handmade_weather()
    config = _config(tmp_path)
    public_dir = tmp_path / 'public'
    public_dir.mkdir(parents=True)
    np.savez(public_dir / 'weather_10min.npz', **weather)
    config_path = tmp_path / 'config.yaml'
    config_path.write_text(yaml.safe_dump(config))

    result = run_scenarios(str(config_path))

    array_keys = {
        'time', 'wind_speed', 'wind_direction', 'wind_u', 'wind_v',
        'temperature', 'relative_humidity', 'moisture',
    }
    expected_keys = array_keys | {'stress_wind_factor'}
    for name in SCENARIO_NAMES:
        path = tmp_path / 'public' / 'scenarios' / f'{name}.npz'
        assert path.exists()
        data = np.load(path, allow_pickle=False)
        assert set(data.files) == expected_keys
        for key in array_keys:
            assert data[key].shape == (WINDOW,)
        assert data['stress_wind_factor'].shape == ()
        assert float(data['stress_wind_factor']) == 1.0
        assert data['time'][0] == result['selection'][name]['start_time']
        # moisture is uniform in space: a single 1-D series per step
        assert data['moisture'].ndim == 1

    report = (tmp_path / 'scenarios.md').read_text()
    for name in SCENARIO_NAMES:
        assert name in report
    assert 'not in space' in report
    assert 'modelling assumption' in report
    assert 'Start time' in report and 'Wind-shift size' in report
    assert 'Min humidity' in report and 'Daytime mean humidity' in report and 'Min moisture' in report
    assert 'Percentile used: 25%' in report
    assert 'wind speed before' in report and 'No fallback needed' in report
    assert (tmp_path / 'scenarios.png').exists()


def _fallback_weather():
    """All wind speeds are 1.0 m/s (< 1.5, >= 0.5) with one direction shift."""
    n = 3 * WINDOW
    speed = np.full(n, 1.0)
    humidity = np.full(n, 50.0)
    direction = np.full(n, 90.0)
    direction[2 * WINDOW:] = 300.0
    temperature = np.full(n, 30.0)
    precipitation = np.zeros(n)
    u, v = wind_from_meteorological(speed, direction)
    times = pd.date_range('2026-02-01T00:00:00', periods=n, freq='10min')
    return {
        'time': np.array([t.strftime('%Y-%m-%dT%H:%M:%S') for t in times]),
        'wind_speed': speed.astype(np.float32),
        'wind_direction': direction.astype(np.float32),
        'wind_u': u.astype(np.float32),
        'wind_v': v.astype(np.float32),
        'temperature': temperature.astype(np.float32),
        'relative_humidity': humidity.astype(np.float32),
        'precipitation': precipitation.astype(np.float32),
    }


def test_wind_shift_falls_back_to_half_metre_per_second(tmp_path):
    weather = _fallback_weather()
    config = _config(tmp_path)
    selection = select_windows(weather, config)
    shift = selection['wind_shift']

    assert selection['wind_shift_fallback_used'] is True
    assert selection['wind_shift_speed_threshold_used'] == 0.5
    assert shift['wind_shift_degrees'] < 0
    assert abs(shift['wind_shift_degrees']) > 60.0
    assert 2 * WINDOW - 8 <= shift['wind_shift_global_index'] <= 2 * WINDOW + 2
    assert abs(shift['wind_before'] - 1.0) < 1e-6
    assert abs(shift['wind_after'] - 1.0) < 1e-6

    report_path = tmp_path / 'scenarios.md'
    write_scenarios_report(selection, {}, report_path, config)
    report = report_path.read_text()
    assert 'Fallback used' in report
    assert '1.5 m/s limit' in report
    assert '0.5 m/s at both ends were used' in report


def _run_in(tmp_path, weather, stress_factor=1.0):
    config = _config(tmp_path)
    config['scenarios']['stress_wind_factor'] = stress_factor
    public_dir = tmp_path / 'public'
    public_dir.mkdir(parents=True)
    np.savez(public_dir / 'weather_10min.npz', **weather)
    config_path = tmp_path / 'config.yaml'
    config_path.write_text(yaml.safe_dump(config))
    return run_scenarios(str(config_path))


def test_stress_factor_scales_wind_and_labels_scenarios(tmp_path):
    weather = _handmade_weather()
    base = _run_in(tmp_path / 'base', weather, stress_factor=1.0)
    stress = _run_in(tmp_path / 'stress', weather, stress_factor=1.5)

    for name in SCENARIO_NAMES:
        # same windows are selected; selection uses the unscaled weather
        assert stress['selection'][name]['start_index'] == base['selection'][name]['start_index']
        stress_file = tmp_path / 'stress' / 'public' / 'scenarios' / f'{name}_stress.npz'
        plain_file = tmp_path / 'stress' / 'public' / 'scenarios' / f'{name}.npz'
        assert stress_file.exists()
        assert not plain_file.exists()
        base_file = tmp_path / 'base' / 'public' / 'scenarios' / f'{name}.npz'

        s = np.load(stress_file, allow_pickle=False)
        b = np.load(base_file, allow_pickle=False)
        assert float(s['stress_wind_factor']) == 1.5
        assert float(b['stress_wind_factor']) == 1.0
        assert np.allclose(s['wind_speed'], b['wind_speed'] * 1.5, atol=1e-4)
        assert np.allclose(s['wind_u'], b['wind_u'] * 1.5, atol=1e-4)
        assert np.allclose(s['wind_v'], b['wind_v'] * 1.5, atol=1e-4)
        # direction, humidity and moisture are not scaled
        assert np.allclose(s['wind_direction'], b['wind_direction'])
        assert np.allclose(s['relative_humidity'], b['relative_humidity'])
        assert np.allclose(s['moisture'], b['moisture'])
        assert abs(
            stress['selection'][name]['mean_wind_speed']
            - base['selection'][name]['mean_wind_speed'] * 1.5
        ) < 1e-4

    stress_report = (tmp_path / 'stress' / 'scenarios.md').read_text()
    assert '_stress' in stress_report
    assert 'Wind stress factor' in stress_report
    assert '1.5' in stress_report
    assert 'what-if' in stress_report
    assert (tmp_path / 'stress' / 'scenarios.png').exists()

    base_report = (tmp_path / 'base' / 'scenarios.md').read_text()
    assert 'No wind scaling was applied' in base_report
    assert '_stress' not in base_report


def _weather_from_blocks(speeds_per_block, humidity_per_block, direction_per_block, n_blocks=4):
    n = n_blocks * WINDOW
    speed = np.empty(n)
    humidity = np.empty(n)
    direction = np.empty(n)
    for i in range(n_blocks):
        speed[i * WINDOW:(i + 1) * WINDOW] = speeds_per_block[i]
        humidity[i * WINDOW:(i + 1) * WINDOW] = humidity_per_block[i]
        direction[i * WINDOW:(i + 1) * WINDOW] = direction_per_block[i]
    temperature = np.full(n, 30.0)
    precipitation = np.zeros(n)
    u, v = wind_from_meteorological(speed, direction)
    times = pd.date_range('2026-02-01T00:00:00', periods=n, freq='10min')
    return {
        'time': np.array([t.strftime('%Y-%m-%dT%H:%M:%S') for t in times]),
        'wind_speed': speed.astype(np.float32),
        'wind_direction': direction.astype(np.float32),
        'wind_u': u.astype(np.float32),
        'wind_v': v.astype(np.float32),
        'temperature': temperature.astype(np.float32),
        'relative_humidity': humidity.astype(np.float32),
        'precipitation': precipitation.astype(np.float32),
    }


def test_wind_shift_prefers_dry_block_over_larger_humid_shift(tmp_path):
    # 6 blocks of 144 steps (864 total, 721 windows).
    # blocks 0-1: humid (85%), wind 2 m/s, direction 90 -> 300 at step 144
    #             (larger circular shift -150 deg, but window min humidity 85%)
    # blocks 2-3: dry (25%), wind 2 m/s, direction 300 -> 200 at step 432
    #             (smaller circular shift -100 deg, window min humidity 25%)
    # blocks 4-5: humid (85%), wind 2 m/s, direction 200 (no shift)
    weather = _weather_from_blocks(
        speeds_per_block=[2.0] * 6,
        humidity_per_block=[85.0, 85.0, 25.0, 25.0, 85.0, 85.0],
        direction_per_block=[90.0, 300.0, 300.0, 200.0, 200.0, 200.0],
        n_blocks=6,
    )
    config = _config()
    selection = select_windows(weather, config)
    shift = selection['wind_shift']

    # The humid block has the larger shift, but the dry block must win.
    assert selection['wind_shift_humidity_fallback_used'] is False
    assert selection['wind_shift_humidity_percentile_used'] == 50.0
    assert 3 * WINDOW - 8 <= shift['wind_shift_global_index'] <= 3 * WINDOW + 2
    assert shift['wind_shift_degrees'] < 0
    assert 60.0 < abs(shift['wind_shift_degrees']) <= 101.0  # dry shift, not the -150 humid one
    assert abs(shift['min_humidity'] - 25.0) < 1e-6
    assert shift['min_moisture'] < 0.6  # dry block has lower moisture

    report_path = tmp_path / 'scenarios.md'
    write_scenarios_report(selection, {}, report_path, config)
    report = report_path.read_text()
    assert 'Humidity filter used: 50%' in report
    assert 'Chosen window minimum humidity 25.0%' in report
    assert 'minimum moisture' in report


def _humid_only_speed_weather():
    # 4 blocks (576 steps, 433 windows). Blocks 0-1 are dry (20%) with wind 1 m/s
    # (below the 1.5 m/s limit). Blocks 2-3 are humid (80%); wind 2 m/s only in
    # the middle of blocks 2-3 (steps 357..507), so every speed-qualified span
    # has a centred window that is fully humid (min humidity 80%). Only 145 of
    # 433 windows (33.5%) are fully humid, so the 50% threshold is 20% and no
    # span passes at 50%; the 75% threshold is 80% and spans pass there.
    weather = _weather_from_blocks(
        speeds_per_block=[1.0, 1.0, 2.0, 2.0],
        humidity_per_block=[20.0, 20.0, 80.0, 80.0],
        direction_per_block=[90.0, 90.0, 90.0, 300.0],
        n_blocks=4,
    )
    speed = weather['wind_speed'].astype(float).copy()
    speed[:357] = 1.0
    speed[508:] = 1.0
    weather['wind_speed'] = speed.astype(np.float32)
    u, v = wind_from_meteorological(speed, weather['wind_direction'].astype(float))
    weather['wind_u'] = u.astype(np.float32)
    weather['wind_v'] = v.astype(np.float32)
    return weather


def test_wind_shift_humidity_falls_back_to_75(tmp_path):
    weather = _humid_only_speed_weather()
    config = _config()
    selection = select_windows(weather, config)
    shift = selection['wind_shift']

    assert selection['wind_shift_fallback_used'] is False  # speed rule met at 1.5 m/s
    assert selection['wind_shift_humidity_fallback_used'] is True
    assert selection['wind_shift_humidity_percentile_used'] == 75.0
    assert shift['wind_shift_degrees'] < 0
    assert abs(shift['wind_shift_degrees']) > 60.0
    assert abs(shift['min_humidity'] - 80.0) < 1e-6

    report_path = tmp_path / 'scenarios.md'
    write_scenarios_report(selection, {}, report_path, config)
    report = report_path.read_text()
    assert 'Humidity fallback used' in report
    assert 'lowest 50% of all windows' in report
    assert 'fell back to the lowest 75%' in report


def test_stress_factor_must_be_positive(tmp_path):
    import pytest
    with pytest.raises(ValueError, match='stress_wind_factor'):
        _run_in(tmp_path, _handmade_weather(), stress_factor=0.0)
