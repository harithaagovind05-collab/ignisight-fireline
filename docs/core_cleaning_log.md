# CORE data cleaning log

Source data: `data/raw/core_reference/{terrain,weather,historical_transitions,resources}.csv`.
Grid: 64 x 64 cells, 100 m per cell. Dataset orientation: row 0 = south edge,
+row = north, +col = east. Engine orientation (row 0 = north) needs
`to_engine_orientation` (np.flipud).

## 1. Terrain (`terrain.csv`)

- Input: 4186 rows, 4096 unique `cell_id`, 90 exact duplicate rows.
- Found: 90 duplicate rows; 186 rows with `elevation_unit == "ft"` (180 unique cells);
  71 rows with `fuel_density == -999` (70 unique cells); 0 NaN `fuel_density`;
  134 NaN `fuel_moisture` (130 unique cells); land cover counts after dedup:
  forest 1870, grass 1015, shrub 1005, rock 206.
- Done:
  - Dropped 90 exact duplicate rows -> 4096 rows (assert 4096 unique cells).
  - Converted 180 cells from ft to m (x0.3048).
  - Treated 70 cells with `fuel_density == -999` as missing.
  - Filled 70 missing `fuel_density` and 130 missing `fuel_moisture` with the
    median of the same `land_cover` (medians: forest 0.555, grass 0.542,
    shrub 0.52, rock 0.5595). Missing after fill: 0.
  - Set `burnable = False` for 206 `rock` cells.
- Output: `data/processed/core/{elevation,slope,fuel_density,fuel_moisture,
  burnable,land_cover_code}.npy`.

## 2. Weather (`weather.csv`)

- Input: 1571 rows, 64 stations x 24 hours expected = 1536, 35 exact duplicate rows.
- Found: 35 duplicate rows; 815 raw rows (794 after dedup) with
  `speed_unit == "km/h"`; 75 NaN `wind_speed` (47 stations); 0 missing station-hour
  combos after dedup.
- Done:
  - Dropped 35 duplicate rows -> 1536 rows (assert 64 stations x 24 hours).
  - Converted 794 rows from km/h to m/s (/3.6).
  - Filled 75 NaN wind speeds by time-linear interpolation within the same
    station (fallback: station mean; 0 remaining NaN).
- Output: used for `data/processed/core/wind_hourly.npz` and mean
  `wind_u.npy` / `wind_v.npy`.

## 3. Historical transitions (`historical_transitions.csv`)

- Input: 12120 rows, 120 exact duplicate rows.
- Found: 120 duplicate rows; 303 NaN `moisture` (300 after dedup).
- Done:
  - Dropped 120 duplicate rows -> 12000 rows.
  - Kept blank `moisture` as NaN; added `moisture_imputed` (and aliases)
    with median 0.277 for all 12000 rows.
- Rows changed: 120 dropped, 300 imputed values.

## 4. Resources (`resources.csv`)

- Input: 6 rows.
- Done:
  - `speed_m_per_min` -> cells per 10-minute step (x10/100): 9.0, 8.0, 7.0,
    10.0, 6.0, 8.5.
  - `cooldown_min` -> steps (round up, original minutes kept): 3, 4, 5, 3, 5, 4.
  - `start_cell` -> (row, col): C0000 (0,0), C0063 (0,63), C4032 (63,0),
    C4095 (63,63), C0032 (0,32), C2048 (32,0).

## 5. Layers

- Built 64 x 64 float32 layers in dataset orientation.
- Slope from elevation with `np.gradient` (100 m cells).
- Wind: inverse-distance interpolation of the 8 x 8 station grid to 64 x 64,
  hourly (24 steps), stored as `wind_hourly.npz`; mean wind stored as
  `wind_u.npy` / `wind_v.npy`.
- `meta.json` states the orientation.
