# Weather scenarios

Source: `weather_10min.npz` (10-minute steps). Each scenario is a 144-step (24 hour) window.

| Scenario | Start time | Mean wind (m/s) | Max wind (m/s) | Mean humidity (%) | Min humidity (%) | Daytime mean humidity (%) | Min moisture | Wind-shift size (6-step span, deg) |
|---|---|---|---|---|---|---|---|---|
| windy_dry | 2026-04-14T23:10:00 | 3.13 | 4.75 | 46.5 | 32.0 | 36.9 | 0.313 | +41.1 at local steps 107-113 |
| wind_shift | 2026-03-21T23:30:00 | 1.65 | 3.35 | 82.6 | 69.0 | 73.4 | 0.621 | +84.7 at local steps 69-75 |
| calm_baseline | 2026-04-03T20:40:00 | 0.85 | 2.36 | 82.4 | 64.0 | 72.9 | 0.600 | -17.4 at local steps 83-89 |

## Scenario details

- **Humidity and moisture columns**: minimum humidity is the lowest relative humidity in the window. Daytime mean humidity uses 10:00 to 17:00 local time (Asia/Calcutta), inclusive of both ends. Minimum moisture is the lowest per-step moisture value in the window.
- **Wind stress factor**: 1.0 (default). No wind scaling was applied.
- **windy_dry selection**: highest mean wind speed among windows whose minimum humidity is in the lowest 25% of all windows. Percentile used: 25% (minimum-humidity threshold = 36.0%).

1. **windy_dry**: highest mean wind speed among windows whose minimum humidity is in the lowest 25% of the box's candidate windows.
2. **wind_shift**: smooth the wind direction (circular moving average, window 5 steps), measure the circular direction change over a 6-step span, keep spans with wind speed >= 1.5 m/s at both ends, and choose the largest absolute change. The 144-step window is centred on that span. Event: +84.7 degrees from local step 69 to step 75 (2026-03-22T11:00:00 to 2026-03-22T12:00:00), wind speed before 1.96 m/s and after 2.33 m/s. Circular differences are used, so wrap-around at 0/360 degrees is handled correctly. No fallback needed: every selected span endpoint has wind speed >= 1.5 m/s.
3. **calm_baseline**: lowest mean wind speed.

Saved files: `windy_dry.npz`, `wind_shift.npz`, `calm_baseline.npz`

## Moisture modelling assumption

The per-step `moisture` array in each scenario file uses the same weights as the moisture proxy layer (`humidity_weight`, `temperature_weight`, `precipitation_weight` under `public_data.moisture_proxy` in `config.yaml`). Moisture varies over time but **not in space**: there is one value per time step, applied uniformly to all 64x64 cells. This is a modelling assumption, because the weather data comes from a single Open-Meteo point for the whole 6.4 km box. A spatial moisture layer would need gridded weather or soil data.
