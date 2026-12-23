# THE FIRELINE — Simulation Engine Interface

Offline 64x64 grid wildfire simulator. Needs only Python 3.10+, numpy, pyyaml
(pytest and matplotlib are optional). All tunables live in `config.yaml`.

```python
from sim.config import load_config
from sim.state import make_state
from sim.strategy import NoOpStrategy
from sim.engine import simulate

cfg = load_config("config.yaml")
state = make_state(cfg, seed=42)
result = simulate(state, NoOpStrategy(), seed=42, cfg=cfg)
# Resume / Monte Carlo: simulate(..., start_t=10, max_steps=20)
# Layer refresh hook: simulate(..., refresh_layers=callable(state, weather, t))
```

## State — dict of arrays shape (N, N) plus non-array keys

| Key | Type | Meaning |
|---|---|---|
| `elevation` | float | metres above sea level |
| `slope` | float | slope in degrees |
| `aspect` | float | downslope direction in degrees, 0 = north |
| `vegetation` | int | fuel class: 0 bare rock, 1 grass, 2 shola, 3 plantation, 4 scrub |
| `moisture` | float | 0..1, 1 = very wet |
| `risk_map` | float | 0..1, ML fire risk |
| `vulnerability_map` | float | 0..1, ML exposure |
| `spread_prior` | float | 0..1, prior spread likelihood |
| `fire_state` | int8 | 0 unburnt, 1 burning, 2 burnt, 3 suppressed/firebreak |
| `burn_timer` | int | remaining steps a burning cell stays burning |
| `units` | list[dict] | `{id, pos, speed, capacity, cooldown, cooldown_remaining, distance_travelled, resources_used}` |
| `weather` | dict | `{t, wind_speed, wind_dir_deg, moisture_scale}`, refreshed each step |

`make_state(cfg, seed)` uses the real Nilgiris data from the
summit-expedition repo when `repo_data.enabled: true` in `config.yaml`
(`sim/realdata.py`): 64x64 elevation, slope, vegetation/fuel, moisture,
`risk_map`, `vulnerability_map` and `spread_prior` from
`data/processed/public/` and `models/`, plus the 10-minute weather series
from `weather_10min.npz` (wind speed, wind FROM direction, moisture).
Vegetation density 0..1 maps to fuel classes 0..4; the 8-direction
`spread_prior` is averaged to one (64x64) map. Set `repo_data.enabled: false`
to use synthetic terrain (hill, four fuel patches, smooth random maps).
Put `.npy` paths in `cfg["layers"]` to override individual layers.
`make_controlled_state(cfg, elevation, fuel, moisture, risk_map, spread_prior, units)`
builds uniform terrain for tests. `simulate()` never changes its input state.

## `simulate(state, strategy, seed, cfg, refresh_layers=None, start_t=0, max_steps=None)`

| Output key | Type | Meaning |
|---|---|---|
| `fire_history` | int8 array (T, N, N) | `fire_state` snapshot per step |
| `burning_cells_per_step` | list[int] | burning cells after each step |
| `burned_area_cells` | int | cells with final `fire_state == 2` |
| `burned_fraction` | float | `burned_area_cells / (N * N)` |
| `containment_step` | int or None | first step with no burning cells |
| `weather_history` | list[dict] | weather dict per step |
| `unit_positions` | int array (T, U, 2) | unit `(row, col)` per step |
| `distance_travelled_total` / `_per_unit` | float / dict | path distance moved |
| `resources_used_total` / `_per_unit` | int / dict | cells treated |
| `actions_log` | list[dict] | raw strategy dict per step plus `rejected_orders` |
| `runtime_seconds` | float | wall time |
| `initial_fire_state` | int8 array (N, N) | state after ignition, before step 1 |
| `initial_unit_positions` | int array (U, 2) | unit `(row, col)` before step 1 |
| `unit_events` | list[dict] | per step per unit: `unit_id`, `step`, `kind` (`move`/`suppress`/`firebreak`/`idle`), `from`, `to`, `target`, `distance_cells`, `cells_treated` |
| `weather_used` | list[dict] | per step: `wind_speed` (m/s), `wind_dir_from_deg`, `moisture_scale` |
| `ignition_cells` | list[[int, int]] | run ignition cells (empty when `start_t > 0`) |
| `scenario` | str or None | scenario name from `apply_scenario` |

Deterministic: one `np.random.default_rng(seed)` is passed down.
`max_steps` is the number of steps to run (default `cfg["max_steps"]`).
`start_t` resumes at step `start_t` (no new ignition when `start_t > 0`).
`refresh_layers(state, weather, t)` runs only when
`layers_refresh.enabled` and weather change passed the thresholds.

Step order: (1) weather, (2) optional layer refresh, (3) `strategy.act`,
(4) units move/act/cooldown, (5) spread, (6) age burning cells, (7) record,
(8) stop when no cell burns or max steps reached. Ignition is applied at
t = 0 before step 1.

## Strategy contract

```python
class MyStrategy(BaseStrategy):
    def act(self, state, t):          # state is a copy; t is 0-based step
        return {
            "orders": [
                {"unit_id": "u1", "target": (r, c), "action": "suppress"},
                {"unit_id": "u2", "target": (r, c), "action": "firebreak"},
                {"unit_id": "u3", "target": (r, c), "action": "hold"},
            ],
            "debug": None,            # optional, kept in actions_log
        }
```

The engine executes all movement, cooldown and actions per unit:
- Cooldown > 0: decrement, stay, no action.
- Else move along a shortest 8-connected path (diagonal cost sqrt(2)) at
  most `speed` cells, never into a burning cell (fire_state == 1). No path
  means stay and no distance.
- If within 1 cell of target and action is not hold: execute, then cooldown.
  - `suppress`: burning cells within `actions.suppress_radius` of target,
    nearest first, up to `capacity_cells` -> fire_state 3.
  - `firebreak`: up to `capacity_cells` unburnt cells in a line of
    `actions.firebreak_length` cells through target, perpendicular to the
    downwind direction -> fire_state 3. Cooldown adds `firebreak_cooldown_extra`.
- Unknown unit, bad/out-of-bounds target or unknown action: ignored and put
  in `actions_log[t]["rejected_orders"]`.

`NoOpStrategy` and `NearestBurningStrategy` live in `sim/strategy.py`
(the latter is a test fixture only). Legacy `suppress` / `firebreaks`
lists are still accepted.

## Spread rule

For each unburnt target cell and each burning 8-neighbour, per offset:

```
p = base_prob * fuel_spread_factor[target] * wind_factor * slope_factor
    * (1 - moisture_weight * moisture_effective)
    * (1 + risk_alpha * risk_map) * (1 + prior_beta * spread_prior)
```

`moisture_effective = clip(moisture * moisture_scale, 0, 1)`. `p` is
clipped to 0..1; neighbours combine as `1 - prod(1 - p_i)`. Fuel class 0,
burnt (2) and suppressed (3) cells never ignite. Vectorised over the 8
offsets, no per-cell loops.

**Wind convention.** `wind_dir_deg` (config keys `weather.wind_dir_base_deg`
and `weather.wind_shifts[*].new_dir_deg`) is the direction the wind blows
**FROM**: 0 = north, 90 = east, 180 = south, 270 = west (north = up = -row,
east = +col). Fire is pushed **TOWARD** `(wind_dir_deg + 180) % 360`.
Wind from the west (270) pushes fire east. For spread bearing `b` and
downwind bearing `d`: `wind_factor = exp(wind_strength * (wind_speed /
wind_speed_ref) * cos(b - d))`. Downwind > 1, upwind < 1, crosswind = 1;
one scalar per offset.

**Slope.** `tan_slope = (elev[target] - elev[source]) / (cell_size_m * dist)`
with `dist` 1 orthogonal, sqrt(2) diagonal;
`slope_factor = clip(exp(slope_strength * tan_slope), min_slope_factor,
max_slope_factor)`. Uphill > 1, downhill < 1; one (64, 64) array per offset.

**Weather.** `weather_at(t, cfg, rng=None) -> (wind_speed, wind_dir_deg,
moisture_scale)`. `weather.source` selects the source:

- `core_hourly` (default with `repo_data.source: core`): the SAME wind as the
dashboard: `data/processed/core/wind_hourly.npz` (hourly domain-mean
`wind_u`/`wind_v` in m/s, interpolated to 10-minute steps, returned as m/s
and meteorological FROM degrees). The dashboard-facing scenarios
`windy_shift`/`wind_shift`, `wind_shift_72`, `calm`, `dry_multi_ignition`
and `hard_windy_dry` set `weather_source: core_hourly`. Moisture comes from
the core `fuel_moisture` layer (`moisture_scale` = 1.0).
- `weather_10min` windows: only used when `repo_data.source: legacy_public`
(or `repo_data` is disabled). `weather.scenarios_real` holds named windows
`{start_step, length}` (calm, windy, dry); `weather.window` selects one and
the series index is `start_step + (t % length)` inside that window. A window
with `start_step < 0`, `length <= 0` or `start_step + length > series
length` raises `ValueError` (no silent clamping). Without a window the whole
series wraps.
- `core_packets`: the cleaned `data/core/weather_packets.csv` for
`weather.scenario_id`, median across stations, packets filtered by
`available_step <= t`; used by the official CAL01/BLIND01/BLIND02 scenarios.
- `scenario_npz`: reads `data/processed/public/scenarios/<name>.npz`
(wind_speed m/s, wind_direction FROM degrees, moisture 0..1) and loads the
matching `outputs/<name>/risk_map.npy`, `vulnerability_map.npy` and mean
`spread_prior_example_step.npy`; the moisture layer is set to 1.0 because
the scenario moisture is absolute.

`weather.scenario_aliases` maps fireline scenario names to platform names
(`calm` -> `calm_baseline`, `windy_shift` -> `wind_shift`,
`dry_multi_ignition` -> `windy_dry`); `apply_scenario` accepts either name.
Supports `wind_shifts` (`{t_step, new_dir_deg, optional new_speed}`), a
daily moisture cycle (driest in the afternoon ~15:00,
`moisture_daily_amplitude`), and optional seeded gusts (`weather.gust_std`,
default 0).

## Data sources

CORE data is mandatory for all demo and scoring runs. With the default
`repo_data.source: "core"` the engine reads the same CORE files as the
dashboard:

- layers: `data/processed/core/{elevation,slope,fuel_density,fuel_moisture,burnable,land_cover_code}.npy`
  (flipped with `np.flipud` from dataset row 0 = south to engine/dashboard
  row 0 = north; `fuel_density` is the dashboard's vegetation layer and
  `fuel_moisture` is its moisture layer);
- wind: `data/processed/core/wind_hourly.npz` (hourly `wind_u`/`wind_v` in m/s,
  converted to domain-mean u/v, interpolated to 10-minute steps with the last
  value held when the series ends, and returned as m/s + meteorological FROM
  direction, 0 = N, 90 = E). This is the same wind series the platform
  dashboard builds in `platform/src/data/real_adapters.py` from the same file.
  All dashboard-facing scenarios use it (`weather_source: core_hourly`); the
  `weather_10min.npz` windows are only used under `repo_data.source:
  legacy_public`.
- units: `data/core/core_reference/resources.csv` (6 official units; speed
  m/min -> cells per 10-minute step at 100 m cells, cooldown minutes -> steps
  rounded up, `start_cell` -> engine row/col).

`spread.model` defaults to `fitted` for CORE runs. `repo_data.source:
"legacy_public"` keeps the old `data/processed/public/` layers and
`weather_10min.npz` wind path as an explicit fallback only; it is not for
demo or scoring runs. Each run prints a short data-source report with the
layer, wind and unit files it uses.

## Config keys

- Grid/time: `grid_size`, `cell_size_m`, `time_step_minutes`, `max_steps`,
  `ignition`, `rng_default_seed`, `layers`, `moisture_base` (0..1, used by
  `make_state` when no moisture layer is loaded).
- `spread`: `model` (`fitted` default, or `legacy`), `base_prob`,
  `wind_strength`, `slope_strength`, `moisture_weight`, `risk_alpha`,
  `prior_beta`, `wind_speed_ref`, `min_slope_factor`, `max_slope_factor`,
  plus `fitted` coefficients.
- `units`: mapping with `source` (`resources_csv` default, or `list`),
  `resources_file`, `dispatch_after_step` (default 12), `active` (null = all
  units, int N = first N units, or a list of unit ids filtered in
  resources.csv order), `items`, or a plain
  list of `{id, speed_cells_per_step, capacity_cells, cooldown_steps,
  start: [r, c]}`. While step `t < units.dispatch_after_step`, strategies get
  no orders and units stay at their start cells, so the fire runs unopposed.
- `actions`: `suppress_radius`, `firebreak_length`,
  `firebreak_cooldown_extra`.
- `layers_refresh`: `enabled`, `moisture_change_threshold`,
  `wind_change_threshold_deg`.
- `weather`: `source` (`core_hourly` default = dashboard wind from
  `wind_hourly.npz`; `weather_10min` windows only under
  `repo_data.source: legacy_public`; `core_packets`; `scenario_npz`),
  `scenarios_real` (named `{start_step, length}` windows in the legacy
  10-minute weather series), `window` (window name to use, null = full
  series; legacy_public only), `wind_speed_base`, `wind_dir_base_deg` (FROM direction),
  `wind_shifts_enabled` (false disables all shifts), `wind_shifts`,
  `moisture_daily_amplitude`, `gust_std`. The default shift at step 20
  rotates the wind by 90 degrees.
- `fuel_table`: per class `{name, spread_factor, burn_steps}`.
- `repo_data`: `enabled`, `source` (`core` default, or `legacy_public`),
  `root` (repo root, relative to config file), `core_layers_dir`,
  `core_weather_file`, `layers_dir`, `models_dir`, `weather` (use the real
  time series), `weather_file`, `scenarios_dir`, `outputs_dir`. When a
  scenario overrides wind or moisture, the config overrides apply instead of
  the repo weather/moisture.
- `scenarios`: name -> overrides for `weather_window`, `weather_source`,
  `weather_scenario_id`, `available_step_cutoff`, `ignition`,
  `wind_dir_base_deg`, `wind_speed_base`, `wind_shifts`, `moisture`,
  `active_units`, `num_units`, and optional `n_steps` (72 or 144; overrides
  `max_steps` for that scenario only). Shipped scenarios: `calm`,
  `windy_shift` (demo_wind_shift: our own what-if scenario, NOT an organiser
  scenario; full `max_steps`, 144 steps), `wind_shift_72` (same fire, 72
  steps), `dry_multi_ignition`, `hard_windy_dry` (dry weather, two ignition
  cells) and the official organiser scenarios `CAL01`, `BLIND01`, `BLIND02`
  (ignition C2015 -> engine (32,31), 72 steps, `core_packets` weather
  filtered by `available_step <= t`). Explicit wind or moisture overrides
  still replace the real weather window.
  `sim.config.apply_scenario(cfg, name)` returns a copy of the config with
  the overrides applied (`name=None` returns a plain copy).

## Scripts

- `python calibrate.py` — 30-seed NoOp burned fraction over the whole grid
  AND over burnable cells (mean/min/max), mean `containment_step`, plus
  NearestBurning mean burned cells and burnable fraction.
- `python evaluate.py --n 30` — compares NoOp vs NearestBurning on identical
  states and seeds; prints a table and writes `results.csv`, `results.json`.
  Tables and output files include `burned_fraction_burnable` (fraction of
  cells with vegetation != 0) and `burned_fraction_grid` (fraction of all
  grid cells). Add `--scenario NAME` for one scenario or `--all-scenarios`
  to print one table per scenario and write `results_<scenario>.csv` /
  `.json`.
- `sim.montecarlo.burn_probability(state, cfg, n_runs, horizon_steps, seed)`
  — burn probability map from NoOp runs resumed from `state`.
- `python export_contract.py --scenario NAME --strategies none,nearest --seeds 0-4 --out export/`
  — writes platform-contract files: `results/{strategy}_{seed}.npz`,
  `results/burn_prob_{strategy}.npz` (with `--burn-prob-runs N`),
  `results/leaderboard.csv` and `data/processed/wind_schedule.npy`
  under `--out` (default `fireline/export/`). Names: NoOp -> `none`,
  NearestBurning -> `nearest`.
- `python scenario_benchmark.py --n 30` — 30-seed NoOp / NearestBurning
  comparison on the platform scenario files (`calm_baseline`, `wind_shift`,
  `windy_dry`) with `weather.source: "scenario_npz"`; writes
  `outputs/scenario_alignment.json`.
- `python wind_risk_report.py` — 30-seed NoOp wind sweep (`wind_speed_ref`
  10/6/4), calibration for the chosen `wind_speed_ref` (4.0), the risk/prior
  handshake (four `(risk_alpha, prior_beta)` settings) and pitch visuals.
  Writes `outputs/wind_risk_summary.json`, `outputs/burn_prob_vs_risk.png`,
  `outputs/burn_prob_maps_risk.png`, `outputs/windy_noop.png` and
  `outputs/windy_nearest_burning.png`. PNGs are written with the standard
  library, so matplotlib is not needed.
- `pytest` — run the fast test set from `fireline/` (skips tests marked
  `slow`).
- `pytest -m slow` — run the full set, including the heavy real-data and
  multi-seed simulation tests.

## Final export notes

- `platform/results/leaderboard.csv` uses 5 seeds.
- `platform/results/sensitivity.csv` and `sensitivity_runs.csv` use 30 seeds (seeds 7, 13, 21, 42, 99, 100-124).
- A copy of the 30-seed sensitivity files is in `fireline/outputs/sensitivity_30seeds/`.
- `platform/results/sensitivity_containment.csv` (written by `export_contract.py --containment-out FILE`) uses this definition: contained = no burning cell at some step t>=1 within the 144-step run; not contained = fire still burning at step 144.
- Official risk map: `platform/data/processed/risk_map.npy`
  (SHA-256 `db4c1243ce6f6c1523a356a740096f3533b8038f58d141fcf1b65499e7f0b249`).
- 30-seed table (`fireline/outputs/leaderboard_30seeds.csv`, windy_shift, 144 steps,
  dispatch 12, 6 units):

| strategy | n_seeds | burned_cells_mean | burned_cells_std | share_not_contained |
|---|---:|---:|---:|---:|
| none | 30 | 3556.83 | 61.02 | 0.200 |
| nearest | 30 | 2839.17 | 482.20 | 0.567 |
| risk | 30 | 2944.87 | 774.99 | 0.033 |
| risk_firebreak | 30 | 2944.93 | 775.01 | 0.033 |
