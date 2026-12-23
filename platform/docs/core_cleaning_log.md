# CORE & Blackout Data Cleaning Log

Verified directly against `data/raw/` (counts cross-checked with `docs/core_cleaning_log.md` and `docs/blackout_data_cleaning.md`; zero mismatches on previously reported counts).

Grid: 64 × 64 cells, 100 m per cell. CORE dataset orientation: row 0 = south (`+row` north, `+col` east). Engine/dashboard orientation: row 0 = north (single vertical flip via `np.flipud`).

## Summary table

| file | issue | count | decision |
|---|---|---|---|
| `terrain.csv` | Rows before cleaning | 4,186 | Input raw rows (4,096 unique `cell_id`) |
| `terrain.csv` | Exact duplicate rows | 90 | Dropped → **4,096 rows** after cleaning |
| `terrain.csv` | Elevation in feet (`elevation_unit == "ft"`) | 180 unique cells (186 raw rows) | Converted ft → m (`× 0.3048`) |
| `terrain.csv` | Sentinel `-999` in `fuel_density` | 70 unique cells (71 raw rows) | Treated as missing; filled with `land_cover` median (forest 0.555, grass 0.542, shrub 0.52, rock 0.5595); 0 NaN before fill |
| `terrain.csv` | Missing `fuel_moisture` (`NaN`) | 130 unique cells (134 raw rows) | Filled with `land_cover` median; 0 remaining NaN |
| `terrain.csv` | `rock` land-cover cells | 206 cells | Marked `burnable = False` (3,890 burnable; forest 1,870, grass 1,015, shrub 1,005) |
| `weather.csv` | Rows before cleaning | 1,571 | Input raw rows |
| `weather.csv` | Exact duplicate rows | 35 | Dropped → **1,536 rows** (64 stations × 24 hours) |
| `weather.csv` | Wind speed in km/h (`speed_unit == "km/h"`) | 794 after dedup (815 raw rows) | Converted km/h → m/s (`÷ 3.6`) |
| `weather.csv` | Missing `wind_speed` (`NaN`) | 75 rows (47 stations) | Time-linear interpolation within station (fallback: station mean); 0 remaining NaN |
| `weather.csv` | Other columns (`wind_from_deg`, `temp_c`, `humidity_pct`) | 0 NaN, 0 `-999` | No change needed |
| `historical_transitions.csv` | Rows before cleaning | 12,120 | Input raw rows |
| `historical_transitions.csv` | Exact duplicate rows | 120 | Dropped → **12,000 rows** after cleaning |
| `historical_transitions.csv` | Missing `moisture` (`NaN`) | 300 after dedup (303 raw rows) | Raw blank kept as NaN; imputed in `moisture_imputed` with median `0.277` (0 remaining NaN) |
| `resources.csv` | Rows before / after cleaning | 6 / 6 | 0 duplicates, 0 missing; converted speed `m/min → cells/10-min step` (`×10/100`), cooldown `min → ceil(steps)`, `start_cell → (row, col)` |
| `thermal_packets.csv` | Rows before cleaning | 60,533 | Input raw rows |
| `thermal_packets.csv` | Exact duplicate rows | 1,354 | Dropped → 59,179 rows |
| `thermal_packets.csv` | Unit `pct` (`thermal_unit == "pct"`) | 27,162 (dedup; 32,017 already `fraction`) | Converted percent → fraction (`÷ 100`) |
| `thermal_packets.csv` | Missing or sentinel `-999` `thermal_value` | 3,972 (DRONE_A 920, DRONE_B 877, GROUND_A 1,232, SAT_A 943) | **Dropped** → **55,207 rows** after cleaning |
| `thermal_packets.csv` | Out-of-range values (outside `[0, 1]` after normalisation) | 1,040 | **Clipped** to `[0, 1]` and flagged `out_of_range = True` (not dropped) |
| `weather_packets.csv` | Rows before cleaning | 4,087 | Input raw rows |
| `weather_packets.csv` | Exact duplicate rows | 171 | Dropped → **3,916 rows** after cleaning (rows retained) |
| `weather_packets.csv` | Wind speed in km/h (`speed_unit == "km/h"`) | 1,972 (dedup) | Converted km/h → m/s (`÷ 3.6`) |
| `weather_packets.csv` | `wind_speed > 30 m/s` (out-of-range) | 78 (dedup) | Set to `NaN` (not dropped) |
| `weather_packets.csv` | Sentinel `-999` in `wind_speed` | 52 (dedup) | Set to `NaN` *(newly enumerated during re-verification)* |
| `weather_packets.csv` | `wind_from_deg` outside `[0, 360]` | 186 (dedup; includes 57 sentinel `-999`) | Set to `NaN` (not dropped) |
| `weather_packets.csv` | `humidity_pct` outside `[0, 100]` | 156 (dedup; includes 61 sentinel `-999`) | Set to `NaN` (not dropped) |
| `weather_packets.csv` | Sentinel `-999` in `temp_c` | 56 (dedup; plus 192 pre-existing `NaN`) | Set to `NaN` (not dropped) |

## Leakage-safe packet access

Blackout queries use `get_available(df, cutoff_step)` filtering strictly on `available_step <= cutoff_step` (never `event_step`).

## Discrepancy / omission notes from re-verification against `data/raw/`

- **0 mismatches** on any count previously documented in `docs/core_cleaning_log.md` or `docs/blackout_data_cleaning.md`.
- **Additional detail enumerated (previously omitted):** `thermal_packets.csv` `pct` row count (`27,162` after dedup), `weather_packets.csv` `km/h` row count (`1,972`), sentinel `-999` breakdowns in `weather_packets.csv` (`wind_speed`: `52`, `wind_from_deg`: `57`, `humidity_pct`: `61`), and pre-existing `temp_c` `NaN` count (`192`).
