# Weather scenarios

Source: `weather_10min.npz` (10-minute steps). Each scenario is a 144-step (24 hour) window.

| Scenario | Start time | Mean wind (m/s) | Max wind (m/s) | Mean humidity (%) | Min humidity (%) | Daytime mean humidity (%) | Min moisture | Wind-shift size (6-step span, deg) |
|---|---|---|---|---|---|---|---|---|
| windy_dry | 2026-04-14T23:10:00 | 3.13 | 4.75 | 46.5 | 32.0 | 36.9 | 0.313 | +41.1 at local steps 107-113 |
| wind_shift | 2026-03-20T23:30:00 | 1.65 | 3.07 | 69.0 | 44.0 | 49.7 | 0.401 | +57.3 at local steps 69-75 |
| calm_baseline | 2026-04-03T20:40:00 | 0.85 | 2.36 | 82.4 | 64.0 | 72.9 | 0.600 | -17.4 at local steps 83-89 |

## Scenario details

- **Humidity and moisture columns**: minimum humidity is the lowest relative humidity in the window. Daytime mean humidity uses 10:00 to 17:00 local time (Asia/Calcutta), inclusive of both ends. Minimum moisture is the lowest per-step moisture value in the window.
- **Wind stress factor**: 1.0 (default). No wind scaling was applied.
- **windy_dry selection**: highest mean wind speed among windows whose minimum humidity is in the lowest 25% of all windows. Percentile used: 25% (minimum-humidity threshold = 36.0%).
- **wind_shift humidity filter**: Humidity filter used: 50% (window minimum humidity threshold = 44.0%).

1. **windy_dry**: highest mean wind speed among windows whose minimum humidity is in the lowest 25% of the box's candidate windows.
2. **wind_shift**: smooth the wind direction (circular moving average, window 5 steps), measure the circular direction change over a 6-step span, keep spans with wind speed >= 1.5 m/s at both ends, and choose the largest absolute change. Only spans whose centred 144-step window has minimum humidity in the lowest 50% of all windows are used (fallback: lowest 75%, then no humidity limit). Event: +57.3 degrees from local step 69 to step 75 (2026-03-21T11:00:00 to 2026-03-21T12:00:00), wind speed before 2.38 m/s and after 1.87 m/s. Chosen window minimum humidity 44.0% and minimum moisture 0.401. Circular differences are used, so wrap-around at 0/360 degrees is handled correctly. No fallback needed: every selected span endpoint has wind speed >= 1.5 m/s. Humidity filter used: 50% (window minimum humidity threshold = 44.0%).
3. **calm_baseline**: lowest mean wind speed.

Saved files: `windy_dry.npz`, `wind_shift.npz`, `calm_baseline.npz`

## Moisture modelling assumption

The per-step `moisture` array in each scenario file uses the same weights as the moisture proxy layer (`humidity_weight`, `temperature_weight`, `precipitation_weight` under `public_data.moisture_proxy` in `config.yaml`). Moisture varies over time but **not in space**: there is one value per time step, applied uniformly to all 64x64 cells. This is a modelling assumption, because the weather data comes from a single Open-Meteo point for the whole 6.4 km box. A spatial moisture layer would need gridded weather or soil data.
