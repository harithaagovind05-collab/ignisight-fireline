# Assumptions

## Grid, time and conventions (all profiles)

- Grid cell is 100 m x 100 m. Row 0 is north, column 0 is west.
- Contract wind direction (`wind_schedule.npy`) is the direction the wind blows
  toward, clockwise from north. Real scenario files and the fireline config use
  the meteorological FROM direction; the real adapter converts it once.
- A protected cell (state 3) never ignites.
- `containment_step = -1` means the fire still burns at step 144.

## Mock profile (Phase 1)

- Mock data only: the fire spread rule, unit speed and unit actions in
  `mock/make_mock.py` are simple placeholders. They are not the simulation
  engine. Mock units use the same 6 units as the core resource table
  (`config.yaml -> units.per_unit`: per-unit speed, capacity and cooldown).
  They are not tuned to look good.
- A burning cell spreads for two steps and then becomes burnt (state 2). The
  real engine sets its own timing.
- Mock strategy ordering is constructed; mock numbers are not results.

## Real-data adapters (real profile)

- `run_all.py --real` copies the four fire layers (elevation, slope,
  vegetation, moisture), the scenario risk map and the scenario wind series
  into `data_real/processed/`. It does not change teammate files.
- Layer selection uses `paths.layer_source` (default `core`) and the file map
  in `paths.core_layer_files` (`vegetation` -> `fuel_density.npy`,
  `moisture` -> `fuel_moisture.npy`, `elevation` and `slope` as is). If
  `data/processed/core/` has all four files at grid size (`64 x 64`, float32,
  finite, contract range) they are copied from core. Otherwise all four come
  from the public supplementary layers and `data_real/data_source.json`
  records `"layer_source": "public"` and `"core_layers_missing": [...]`.
  The risk map is always from the public scenario files.
- Core `fuel_density.npy` and `fuel_moisture.npy` are in 0..1 and are used as
  the contract `vegetation` and `moisture` layers. The numeric range matches,
  but the exact physical meaning of core `fuel_density` is not documented in
  the contract. It is not confirmed to equal WorldCover vegetation cover.
- Wind: if core `wind_hourly.npz` exists and covers 24 hourly values (hours
  0..23, m/s, FROM direction, `wind_u`/`wind_v` components), the real adapter
  averages `wind_u` and `wind_v` over the grid, interpolates the hourly series
  to the 144 ten-minute steps (the 6 steps after hour 23 hold the hour-23
  value), converts m/s to km/h (x 3.6) and FROM to TOWARD (+180 mod 360).
  Otherwise it falls back to the public scenario `.npz` wind series.
- Units come from core `core_reference/resources.csv` (path in
  `paths.core_resources`), written to `data_real/units.json`. The start cell
  `Cxxxx` maps to `row = id // grid_size`, `col = id % grid_size`.
  `speed_cells_per_step = speed_m_per_min * step_minutes / cell_size_m`.
  `capacity_cells_per_step = capacity_cells`.
- **Cooldown rounding assumption:** `cooldown_steps = ceil(cooldown_min /
  step_minutes)` (30 -> 3, 40 -> 4, 45 -> 5, 25 -> 3, 50 -> 5, 35 -> 4).
  The organiser specification is unclear about rounding, so a partial step
  is rounded up to a full rest step. A missing resource table shows a
  missing-file message with the owner role (ML lead for core files).
- Moisture is flat: `moisture.npy` is a uniform, time-mean weather proxy
  (about 0.59 for the public window), not measured fuel moisture. There is no
  in-situ fuel moisture dataset for this area.
- The risk map copied from `outputs/<scenario>/risk_map.npy` is heuristic:
  normalised vegetation x (1 - moisture) x (1 + slope factor), with no fire
  labels for Nilgiris. It is not trained. Because moisture is one value for
  the whole grid, the spatial pattern is the same in every scenario.
- If the ML source is switched to the model, that model is trained on
  synthetic placeholder data, not on Nilgiris fires. Its probabilities are
  not validated for this area.
- The wind series is converted from m/s to km/h and from FROM to TOWARD. The
  `wind_shift` scenario includes an injected wind shift to test replanning and
  adaptability; it is a scenario input, not a weather forecast.
- The real cleaning log is a copy of the synthetic-data log with an explicit
  synthetic-data notice until the ML lead replaces it.
- Mock and real folders are separate. Real adapters never write into `data/`
  or `results/`.

## Final docs additions

- Real data is loaded through the adapters in `player_data.py`: core layers from `../data/processed/core/`, weather from `../data/processed/core/wind_hourly.csv`, resources from `../real dataset/core_reference/resources.csv`, and scenario metadata from `../real dataset/real_dataset.json`.
- Cooldown is rounded up with `math.ceil`. A zero or negative cooldown is treated as no cooldown.
- Wind direction is converted from FROM to TOWARD. Wind speed is converted from m/s to km/h.
- Unit movement is limited by a step budget. A unit can move at most its step budget per step.
- `strategy_map` maps platform names to teammate names: `none` -> `no_suppression`, `closest` -> `nearest_fire`, `threat` -> `threat_based`, `full` -> `full_suppression`.
- "Ever ignited" is computed by the dashboard from the run arrays. It is not stored in the run files.

- Core resource start cells use core row 0 = south. The platform layers use row 0 = north, so the real adapter flips unit start rows: north_row = grid_size - 1 - south_row. Example: C0032 -> (63, 32) and C2048 -> (31, 0).
