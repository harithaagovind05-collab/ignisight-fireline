# Fireline data contract

This is the handover format for Mission 01: The Fireline.
All four teammates write and read the files below.
`check_contract.py` checks every rule in this document.

## 1. Basics

- Grid: 64 x 64 cells, 100 m per cell. Row 0 is north, column 0 is west.
  Row numbers grow to the south, column numbers grow to the east.
- Time: 144 steps of 10 minutes (24 h). Step 0 is ignition, step 144 is the end.
- All arrays are numpy arrays. All numbers come from `config.yaml`.
- Processed inputs live in `data/processed/`. Outputs live in `results/`.
- Every file name uses the strategy names exactly as written here:
  `none`, `nearest`, `risk`, `risk_firebreak`.

## 2. Processed layers (`data/processed/`)

One `.npy` file per layer, shape `(64, 64)`, dtype `float32`:

| File | Range | Meaning |
|---|---|---|
| `elevation.npy` | 0 to 6000 | height above sea level in metres |
| `slope.npy` | 0 to 90 | slope in degrees, never negative |
| `vegetation.npy` | 0 to 1 | vegetation cover, 1 = dense fuel |
| `moisture.npy` | 0 to 1 | fuel moisture, 1 = wet |
| `risk_map.npy` | 0 to 1 | modelled fire risk, 1 = highest risk |

No non-finite values (NaN, inf) are allowed.

## 3. Wind schedule (`data/processed/wind_schedule.npy`)

Shape `(144, 2)`, dtype `float32`:

- column 0: wind speed in km/h, range 0 to 120
- column 1: wind direction in degrees, range 0 to 360

Direction is the direction the wind blows TOWARD, clockwise from north
(0 = north, 90 = east, 180 = south, 270 = west).
In grid units the wind vector is `(row, col) = (-cos(dir), sin(dir))`.

When the real-data adapter builds this file from a scenario `.npz`, the
source `wind_speed` is in m/s and `wind_direction` is the meteorological
**FROM** direction. The adapter converts:
`speed_kmh = wind_speed * 3.6` and
`direction_toward = (wind_direction + 180) % 360`.
Example: wind FROM west (270) blows TOWARD east (90), so the arrow on
page 2 points east.

## 4. Model metrics (`data/processed/model_metrics.json`)

A JSON object with these keys:

| Key | Type | Rule |
|---|---|---|
| `roc_auc` | float | 0 to 1 |
| `pr_auc` | float | 0 to 1 (spread model CV mean from `docs/spread_cv_results.json`) |
| `brier` | float | 0 to 1 (spread model CV mean from `docs/spread_cv_results.json`) |
| `base_rate` | float | 0 to 1 (positive share in `docs/spread_cv_results.json`) |
| `precision` | float | 0 to 1 |
| `recall` | float | 0 to 1 |
| `confusion_matrix` | 2 x 2 list of ints | `[[TN, FP], [FN, TP]]`, all >= 0 |
| `feature_importance` | object | feature name -> number, at least one entry |

`precision` and `recall` must match the confusion matrix:
`precision = TP / (TP + FP)`, `recall = TP / (TP + FN)` (within `checks.metric_tolerance`).

### 4.1 CAL01 calibration (single labelled scenario, CAL01) summary (`data/processed/validation_cal01.json`)

Read-only snapshot compiled directly from existing `CAL01` reports (no model
re-runs). Records both separately fitted simulators so dashboard pages never
mix them up:

- `fire_sim` (`model: "fire_sim"`): Blackout simulator (`src/core/fire_sim.py`
  + `models/spread_model.joblib`): three parameters calibrated on cutoffs
  18/30/42 and checked on 54/66; single scenario, so calibration, not
  independent validation.
  Records per-cutoff affected counts, percent error, ROC-AUC, Brier, and
  centroid error.
- `fireline_fitted` (`model: "fireline_fitted"`): dashboard engine numpy
  logistic spread model — two parameters tuned on CAL01 cutoffs 18/30/42 and
  checked on 54/66; the base burn duration was set earlier using all
  checkpoints; single scenario, so calibration, not validation. (Logistic
  coefficients were fitted on `historical_transitions.csv` only, independent
  of `CAL01`.)
  Records per-cutoff counts before and after tuning, and `54/66` error
  comparison.
- Both simulators use the same fit/hold-out split (`18/30/42` fit, `54/66`
  held out), with held-out errors: `fireline` `+0.9% / -3.0%`, `fire_sim`
  `+1.5% / +5.0%`.
- `blackout_state_estimation` (`model: "fire_sim"`): per-cutoff LOCO PR-AUC,
  ROC-AUC, Brier, and chance level for `A_sim`, `B_sensors`, and `C_fused`.
- `blackout_robustness` (`model: "fire_sim"`): source-removal and 20%
  corruption tables at cutoffs `30` and `54`.
- `blackout_leakage_tests` (`model: "fire_sim"`): future-packet invariance
  results on `BLIND01` and `BLIND02` plus unit-test references.
- `packet_decay_curve` (`model: "fire_sim"`): sensor packet ROC-AUC by age `k`.
- `blackout_final_forecast` (`model: "fire_sim"`): final column methods
  (open-loop fusion for `now` columns; `CAL01` Platt-calibrated `sim_only`
  for `p_new_30`/`p_new_60`), `CAL01` LOCO PR-AUC and chance level, and blind
  summaries.
- `orientation_check` (`model: "fire_sim"`): empirical grid-orientation check.
- `caveats`: list of methodological limitations (single labelled scenario,
  archived warm-start cutoff-54 over-prediction resolved by switching to
  open-loop fusion, inferred orientation, forecasts only modestly above chance
  at mid/late cutoffs, two separately fitted simulators).

Every table section carries both `"model"` (`"fire_sim"` or
`"fireline_fitted"`) and a one-line `"description"`.

## 5. Run files (`results/{strategy}_{seed}.npz`)

One file per strategy and per seed in `config.yaml -> runs.seeds`.
Keys: `fire_state`, `unit_positions`, `unit_actions`, `replan_events`, `metrics`.

Load with `np.load(path, allow_pickle=True)`.
`unit_actions` and `replan_events` are lists stored as object arrays
(pickle is required to load them).

### 5.1 `fire_state`

Shape `(145, 64, 64)`, dtype `int8`. Values:

| Value | Meaning |
|---|---|
| 0 | unburnt |
| 1 | burning |
| 2 | burnt |
| 3 | protected / firebreak |

Rules:
- `fire_state[0]` has at least one burning cell (value 1): the ignition is not empty.
- `fire_state[0]` has no cells with value 2 or 3.
- A cell with value 2 (burnt) never changes to another value in later frames.

### 5.2 `unit_positions`

Shape `(145, n_units, 2)`, signed integer dtype (`int16`).
`unit_positions[t, k] = (row, col)` is the position of unit `k` at step `t`.
Values are in `0 .. 63`.

### 5.3 `unit_actions`

List of dicts. Each dict has exactly these keys:

| Key | Type | Rule |
|---|---|---|
| `unit_id` | int | 0 to `n_units - 1` |
| `step` | int | 0 to 143 |
| `action` | str | `move`, `suppress`, or `firebreak` |
| `target` | [int, int] | `(row, col)` in the grid |
| `risk_score` | float | `risk_map` at the target, 0 to 1 |
| `wind_alignment` | float | -1 to 1, cosine between the unit's move (or target) direction and the wind direction; 0 if there is no direction |
| `distance` | float | metres moved in this action, using the distance rule in 5.3.1 (0 for `suppress` and `firebreak`) |

Timing: an action with `step = t` uses `fire_state[t]` and `unit_positions[t]`.
After the action the unit is at `unit_positions[t + 1]`.
For a `move` action, `target` is the destination cell the unit moves toward.
The unit stops on `target`, short of it, or adjacent to it.
The strategy `none` has no actions.

### 5.3.1 Unit movement and distance (decision, 2026-12-21: cell-step budget)

This follows the movement rule of the teammate engine (`fireline/sim/units.py`).

Each unit `k` has its own rules from `config.yaml -> units.per_unit[k]`
(`speed_cells_per_step`, `capacity_cells_per_step`, `cooldown_steps`).
If `units.per_unit[k]` is absent, the scalar `units.*` keys apply.
The per-unit values are built from core `resources.csv`:
`speed_cells_per_step = speed_m_per_min * step_minutes / cell_size_m`,
`capacity_cells_per_step = capacity_cells`,
`cooldown_steps = ceil(cooldown_min / step_minutes)`.

- **Grid moves.** Units move on an 8-connected grid. One step moves one cell
  in one of the 8 directions (orthogonal or diagonal).
- **Speed limit.** In one step unit `k` moves at most
  `floor(units.per_unit[k].speed_cells_per_step)` cells.
  The check is `Chebyshev(after, before) <= floor(speed_k)`, where
  `Chebyshev(dr, dc) = max(|dr|, |dc|)`. Diagonal steps count as one cell step.
- **Toward the target.** After a `move`, `target` is the destination cell the
  unit moves toward. The unit is not farther from `target` than before:
  `Chebyshev(after, target) <= Chebyshev(before, target)`. It may stop on
  `target` or adjacent to it (`Chebyshev(after, target) <= 1`), and it never
  ends farther from `target` than it started.
- **Capacity.** One `suppress` action of unit `k` suppresses at most
  `capacity_cells_per_step[k]` burning cells. A `firebreak` action uses the
  same per-unit capacity for the cells it suppresses next to the target.
- **Cooldown.** After a `suppress` or `firebreak` action at step `t`, unit `k`
  can make its next `suppress` or `firebreak` action only at a step `t2` with
  `t2 - t > cooldown_steps[k]`. `move` actions are not limited.
- **Distance travelled.** `distance` of a move action is the distance the
  engine counts in `distance_travelled_total`, in metres. That distance adds
  one cell length for each orthogonal cell step and `sqrt(2)` cell lengths
  for each diagonal cell step from `before` to `after`. For two cells
  `(r1, c1)` and `(r2, c2)` this is
  `min(|dr|, |dc|) * sqrt(2) + ||dr| - |dc||` cells, where `dr = r2 - r1`
  and `dc = c2 - c1`. Multiply the cell distance by `grid.cell_size_m`:
  `distance = cell_distance * cell_size_m` metres.
- `metrics.distance` is the sum of `distance` over all actions.
- `suppress` and `firebreak` actions do not move the unit. Their `distance` is 0,
  and the unit stays at the same position: `unit_positions[t + 1, k] == unit_positions[t, k]`.
- For every step `t` and every unit `k`, the Chebyshev distance between
  `unit_positions[t, k]` and `unit_positions[t + 1, k]` is at most
  `floor(speed_k)`.
- Every position change must come from a `move` action at that step.
- The mock generator, `check_contract.py` and the metrics all use this one rule.

### 5.4 `replan_events`

List of pairs `(step, reason)`. `step` is an int in `0 .. 144`.
`reason` is a short string, for example `wind_shift` or `fire_jump`.
The strategy `none` has no replan events.

### 5.6 Optional run keys (Phase 5 B2c-prep)

Run files may also carry these optional keys. They are not required; a run
file without them is still valid, but `check_contract.py` records a WARN.

- `wind_schedule`: shape `(144, 2)`, dtype `float32`, km/h and TOWARD degrees.
  If present, it must match `data/processed/wind_schedule.npy` within
  `checks.wind_tolerance`.
- `data_sources`: dict with keys `layers`, `weather`, `units`, each one of
  `core` or `public`.

### 5.5 `metrics`

Dict with exactly these keys:

| Key | Type | Meaning |
|---|---|---|
| `burned_cells` | int | number of cells with value 2 in `fire_state[144]` |
| `containment_step` | int | first step `t >= 1` with no burning cells; `-1` if fire still burns at step 144 |
| `units_used` | int | number of units with at least one action |
| `distance` | float | sum of `distance` over all actions, in metres |

## 6. Burn probability (`results/burn_prob_{strategy}.npz`)

One file per strategy. Keys: `burn_prob`, `snapshot_steps`.

- `snapshot_steps`: int array `[0, 6, 12, ..., 144]` (25 values, every 6 steps).
- `burn_prob`: shape `(25, 64, 64)`, dtype `float32`, values 0 to 1.
  `burn_prob[i, r, c]` = share of Monte Carlo runs where cell `(r, c)`
  has value 2 (burnt) in `fire_state[snapshot_steps[i]]`.
- The values never decrease over `i`.

## 7. Leaderboard (`results/leaderboard.csv`)

One row per strategy, in the order `none`, `nearest`, `risk`, `risk_firebreak`.
Columns:

`strategy, n_seeds, burned_cells_mean, burned_cells_std, containment_step_mean,
containment_step_std, units_used_mean, units_used_std, distance_mean, distance_std`

Mean and standard deviation (ddof = 1) come from the run files of that strategy.
`containment_step = -1` (not contained) is kept as is in the statistics.
`check_contract.py` recomputes every mean and std from the run files and
compares them within `checks.summary_tolerance`.

Outcome rule (mock ordering): `burned_cells_mean` must fall in the order
`none >= nearest >= risk >= risk_firebreak`.

## 8. Sensitivity (`results/sensitivity.csv`)

Columns: `strategy, n_units, mean_burned, ci_low, ci_high`.

- `strategy`: one of the four strategy names
- `n_units`: positive int, from `config.yaml -> sensitivity.n_units`
- `mean_burned`: mean `burned_cells` over the sensitivity seeds
- `ci_low`, `ci_high`: 95 % confidence interval, `ci_low <= mean_burned <= ci_high`

Raw per-seed values may be stored in `results/sensitivity_runs.csv` with columns
`strategy, n_units, seed, burned_cells`. If that file is absent in the mock
profile (Phase 1 mock data), `check_contract.py` recomputes the sweep with the
deterministic mock generator. In the real profile the raw file is required;
the checker never recomputes real sensitivity from the mock generator.
Seed rule: every config seed (`runs.seeds[:sensitivity.seeds]`) must be in
`sensitivity_runs.csv`; extra seeds are allowed. Every `(strategy, n_units)`
cell must have the identical seed set, and `(strategy, n_units, seed)` rows
must be unique. The checker recomputes `mean_burned` and the CI from all raw
seed rows within `checks.summary_tolerance`, and writes the seed count per
cell to the checker report and the generated known-issues file.

Outcome rule: `mean_burned` must fall (or stay equal) as `n_units` rises.

## 9. Config (`config.yaml`)

All tunable numbers live here: grid size, cell size, steps, number of units,
unit speed, unit capacity, unit cooldown, run seeds, Monte Carlo runs,
snapshot interval, sensitivity unit counts, wind shift step and angle.
Code must read these values from `config.yaml`, not hard-code them.

- `data_profile`: `mock` (default) or `real`. The dashboard and the checker
  read this value. Page code has no profile branch.
- `paths.processed`, `paths.results`: file folders for the mock profile
  (`data/processed`, `results`).
- `paths.scenario`: scenario name for the real-data adapters (default
  `wind_shift`).
- `paths.real_root`: real-profile folder (`data_real`). The real profile
  reads processed layers from `{real_root}/processed/` and the cleaning log
  from `{real_root}/docs/cleaning_log.md`.
- `paths.real_results`: real-profile results folder (`results_real`).
  Real adapters write only under `{real_root}/` and `{real_results}/`.
- `data_source.json`: `results/data_source.json` for mock, and
  `{real_root}/data_source.json` for real with `source`, `missing`,
  `layer_source` (`core` or `public`), `core_layers_missing` (names),
  `layers`, `risk_map`, `weather` and `units` (source, found, file, count).
  The mock folder never gets `"source": "real"`.
- `paths.layer_source`: `core` (default) or `public`. With `core`, the real
  adapter copies the four layers from `paths.core_layers` when all exist at
  grid size; else it falls back to public and records `layer_source: public`
  and `core_layers_missing`.
- `paths.core_layers`, `paths.core_resources`: repo-root paths to the cleaned
  core layers and to `core_reference/resources.csv`. The real adapter writes
  `{real_root}/units.json` from the resource table.
- `units.source`: source of the unit rules (`core_resources`).
- `units.start_position`: one `[row, col]` base cell (unit `k` starts at
  `(row, col + k)`), or a list of per-unit `[row, col]` cells.
- `units.per_unit`: optional list of `{speed_cells_per_step,
  capacity_cells_per_step, cooldown_steps}` per unit. Missing entries use the
  scalar `units.*` keys.
- `strategy_map`: platform strategy name to teammate strategy name (`none` ->
  `noop`, `nearest` -> `sim_fixture`, `risk` -> `+priority`, `risk_firebreak`
  -> `+all`). Used only by the real exporter step; the mock does not use it.
- `checks.*`: tolerances used by `check_contract.py`.
- `sensitivity.confidence`: confidence level of the sensitivity interval.
- `owners`: list of `{match, owner}` entries used in missing-file errors.
  The first match (exact path or path prefix) wins. The four owner roles are
  `ML lead`, `Simulation engineer`, `Agents lead`, `Integration`.
  A missing `config.yaml` always names `Integration`.

## 10. Validation

Run `python check_contract.py [--root PATH] [--mock] [--partial]` (or
`python run_all.py --mock` / `python run_all.py --real`).

The script prints a PASS/FAIL/WARN table for every file and rule in this document.
Exit code 0 means no hard failure. With `--partial` the checker checks only
items that exist, lists missing items as `MISSING` with their owner role, and
exits with code 2 when any item is missing. `python run_all.py --real` runs the
real-data adapters, prints a coverage table (file found, checks pass, owner)
and calls the checker in `--partial` mode.

- **Correctness checks** are hard failures in both modes: shapes, dtypes, ranges,
  fire-state rules, movement step budget and distance, action timing, recomputed
  leaderboard and sensitivity values, and precision/recall consistency.
- **Outcome checks** (strategy ordering and sensitivity trend) are hard failures
  with `--mock` and warnings (`WARN`) on real data.
- Missing-file errors name the path and the owner role from `config.yaml -> owners`.
