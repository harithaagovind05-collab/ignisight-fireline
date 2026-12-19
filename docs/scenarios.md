# Weather scenarios

Source: `weather_10min.npz` (10-minute steps). Each scenario is a 144-step (24 hour) window.

| Scenario | Start time | Mean wind (m/s) | Max wind (m/s) | Mean humidity (%) | Min humidity (%) | Daytime mean humidity (%) | Min moisture | Wind-shift size (deg) |
|---|---|---|---|---|---|---|---|---|
| windy_dry | 2026-04-14T23:10:00 | 3.13 | 4.75 | 46.5 | 32.0 | 36.9 | 0.313 | +8.6 at local step 110 |
| wind_shift | 2026-02-03T09:30:00 | 1.54 | 3.18 | 71.9 | 28.0 | 43.3 | 0.316 | -163.3 at local step 72 |
| calm_baseline | 2026-04-03T20:40:00 | 0.85 | 2.36 | 82.4 | 64.0 | 72.9 | 0.600 | +25.9 at local step 3 |

## Scenario details

- **Humidity and moisture columns**: minimum humidity is the lowest relative humidity in the window. Daytime mean humidity uses 10:00 to 17:00 local time (Asia/Calcutta), inclusive of both ends. Minimum moisture is the lowest per-step moisture value in the window.
- **windy_dry selection**: highest mean wind speed among windows whose minimum humidity is in the lowest 25% of all windows. Percentile used: 25% (minimum-humidity threshold = 36.0%).

1. **windy_dry**: highest mean wind speed among windows whose minimum humidity is in the lowest 25% of the box's candidate windows.
2. **wind_shift**: window centred on the largest single-step wind direction change of the smoothed direction (circular moving average, window 5 steps). Event: -163.3 degrees at local step 72 (2026-02-03T21:30:00). Circular differences are used, so wrap-around at 0/360 degrees is handled correctly.
3. **calm_baseline**: lowest mean wind speed.

Saved files: `windy_dry.npz`, `wind_shift.npz`, `calm_baseline.npz`

## Moisture modelling assumption

The per-step `moisture` array in each scenario file uses the same weights as the moisture proxy layer (`humidity_weight`, `temperature_weight`, `precipitation_weight` under `public_data.moisture_proxy` in `config.yaml`). Moisture varies over time but **not in space**: there is one value per time step, applied uniformly to all 64x64 cells. This is a modelling assumption, because the weather data comes from a single Open-Meteo point for the whole 6.4 km box. A spatial moisture layer would need gridded weather or soil data.
