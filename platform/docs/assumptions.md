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
  The handed-over `platform/data/processed/risk_map.npy` is a Monte Carlo burn
  probability from the calibrated simulator using the trained spread model
  (see the note below and `docs/risk_map.md`). The legacy public scenario risk
  maps are used only as an optional fallback.
- Yes. fuel_density is the organisers' per-cell column in terrain.csv: a relative fuel or vegetation density from 0 to 1 (about 0.1 to 1.0 after cleaning; 70 cells with the placeholder value -999 were imputed). The organisers did not supply a data dictionary, so we treat it as relative fuel density. It is the same as the contract's vegetation layer: vegetation.npy is fuel_density copied directly (mean 0.545). The 206 rock cells (land cover rock) are marked non-burnable separately.
  Source: ML lead, 2026-12-23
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
- Moisture: the CORE handover layer `platform/data/processed/moisture.npy` comes
  from `terrain.csv` (`fuel_moisture`, range `[0.08, 0.4]`, mean `0.24`). Only
  the legacy public fallback layer is a uniform, time-mean weather proxy
  (about `0.59` for the public window).
- The ROC-AUC of 0.832 in model_metrics.json comes from the organisers' real core data. It does not come from synthetic data. The spread model was trained on historical_transitions.csv (12,000 rows after removing 120 exact duplicates, 120 scenarios). It was validated with 5-fold cross-validation grouped by scenario_id, so no scenario appears in both the training and test folds. The metrics are pooled out-of-fold predictions: ROC-AUC 0.832, PR-AUC 0.578, Brier 0.116 (base rate 0.197). At a threshold of 0.31, precision is 0.520, recall is 0.608, and the confusion matrix is [[8317, 1323], [924, 1436]]. We chose logistic regression over gradient boosting because its mean cross-validated PR-AUC was higher (0.578 against 0.529). The file docs/model_report.md describes an earlier standalone demo pipeline that was trained on synthetic data. It is not the source of the dashboard metrics. The exported 6-hour risk_map.npy is not a trained classifier's output and not a heuristic index. It is a Monte Carlo result from our calibrated fire simulator, which uses the trained spread model inside it. It is the share of runs in which each cell burns within 6 hours, over 200 random ignition cells with 20 random seeds each. The map itself has no ground truth to validate against. Its inputs are validated separately: the spread model by cross-validation, and the simulator by calibration against the labelled CAL01 fire.
  Source: ML lead, 2026-12-23
- The wind series is converted from m/s to km/h and from FROM to TOWARD. The
  `wind_shift` scenario includes an injected wind shift to test replanning and
  adaptability; it is a scenario input, not a weather forecast.
- The core cleaning log (`docs/cleaning_log_core.md` and the full verified
  CORE + Blackout table in `docs/core_cleaning_log.md`) is verified directly
  against `data/raw/` (0 mismatches). The earlier synthetic-data log is kept
  separately under `docs/cleaning_log.md` for reference only.
- Mock and real folders are separate. Real adapters never write into `data/`
  or `results/`.

## Final docs additions

- Real data is loaded through the adapters in `player_data.py`: core layers from `../data/processed/core/`, weather from `../data/processed/core/wind_hourly.npz`, resources from `../real dataset/core_reference/resources.csv` (falling back to the committed `data/processed/units_core.json` when it is absent), and scenario metadata from `scenario_catalog.csv`.
- Cooldown is rounded up with `math.ceil`. A zero or negative cooldown is treated as no cooldown.
- Wind direction is converted from FROM to TOWARD. Wind speed is converted from m/s to km/h.
- Unit movement is limited by a step budget. A unit can move at most its step budget per step.
- `strategy_map` maps platform names to teammate names: `none` -> `noop`, `nearest` -> `sim_fixture`, `risk` -> `+priority`, `risk_firebreak` -> `+all`.
- "Ever ignited" is computed by the dashboard from the run arrays. It is not stored in the run files.

- Core resource start cells use core row 0 = south. The platform layers use row 0 = north, so the real adapter flips unit start rows: north_row = grid_size - 1 - south_row. Example: C0032 -> (63, 32) and C2048 -> (31, 0).
