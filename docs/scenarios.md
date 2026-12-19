# Weather scenarios

Source: `weather_10min.npz` (10-minute steps). Each scenario is a 144-step (24 hour) window.

| Scenario | Start time | Mean wind (m/s) | Max wind (m/s) | Mean humidity (%) | Wind-shift size (deg) |
|---|---|---|---|---|---|
| windy_dry | 2026-02-05T18:50:00 | 1.83 | 3.16 | 67.1 | -12.1 at local step 40 |
| wind_shift | 2026-02-03T09:30:00 | 1.54 | 3.18 | 71.9 | -163.3 at local step 72 |
| calm_baseline | 2026-02-05T03:20:00 | 1.14 | 2.72 | 78.3 | +12.7 at local step 61 |

## Scenario details

1. **windy_dry**: highest mean wind speed among all windows with mean humidity below the median window humidity (73.0%).
2. **wind_shift**: window centred on the largest single-step wind direction change of the smoothed direction (circular moving average, window 5 steps). Event: -163.3 degrees at local step 72 (2026-02-03T21:30:00). Circular differences are used, so wrap-around at 0/360 degrees is handled correctly.
3. **calm_baseline**: lowest mean wind speed.

Saved files: `windy_dry.npz`, `wind_shift.npz`, `calm_baseline.npz`

## Moisture modelling assumption

The per-step `moisture` array in each scenario file uses the same weights as the moisture proxy layer (`humidity_weight`, `temperature_weight`, `precipitation_weight` under `public_data.moisture_proxy` in `config.yaml`). Moisture varies over time but **not in space**: there is one value per time step, applied uniformly to all 64x64 cells. This is a modelling assumption, because the weather data comes from a single Open-Meteo point for the whole 6.4 km box. A spatial moisture layer would need gridded weather or soil data.
