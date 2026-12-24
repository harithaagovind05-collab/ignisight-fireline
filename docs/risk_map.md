# Platform risk map

Built by `python -m src.core.build_risk_map` from the calibrated fire simulator
`src/core/fire_sim.py`.

## Parameters and wind

- Parameters are read from `models/fire_sim_params.json`:
  `K = 5`, `logit_offset = 0.0`, `wind_scale = 0.5`. They are never hard-coded.
- Wind is built from `data/raw/core_reference/weather.csv` with
  `src.core.fire_sim.build_wind_from_weather`, using `hour = step // 6`
  (10-minute steps, 6 per hour). Length is 145 for steps 0..144.
- Simulation uses the same wind, K, logit offset, wind scale and 144 steps for
  both the random-ignition map and the C2015 map.
- Outputs are saved in engine orientation (row 0 = north) using
  `np.flipud`. Rock cells (`burnable == 0`) are set to 0.

## Random-ignition runs

- 200 burnable ignition cells are drawn uniformly without replacement
  (`seed = 42`), which is 3890 burnable cells to choose from.
- Each ignition runs 20 Monte Carlo runs (20 seeds per ignition), so
  `200 x 20 = 4000` runs in total.
- Normalisation: `P(cell burned) = (runs in which the cell burned) / (total runs)`.
  The old map divided by the number of seeds twice (mean `0.0436 = 0.8708 / 20`).
  The corrected map divides by the total number of runs exactly once.

Random-ignition final burned fraction per run (step 144, fraction of 4096 cells):

| min | 10th | 50th | 90th | max | mean |
|---|---|---|---|---|---|
| 0.0002 | 0.8733 | 0.8801 | 0.8862 | 0.8955 | 0.8713 |

- Runs where the fire died out within 6 steps: `30 / 4000 = 0.0075`.

## Horizon comparison

`P(cell burns within H steps)` over 200 random ignitions x 20 seeds, all
64x64 cells with rock = 0:

| Horizon H | Steps | Mean | Std | 10th pct | 90th pct |
|---|---|---|---|---|---|
| 18 | 3 h | 0.0513 | 0.0262 | 0.0198 | 0.0892 |
| 36 | 6 h | 0.2237 | 0.0952 | 0.1082 | 0.3480 |
| 72 | 12 h | 0.7862 | 0.2273 | 0.5415 | 0.9718 |
| 144 | 24 h | 0.8713 | 0.2323 | 0.6406 | 0.9902 |

Chosen horizon: **H = 36 steps (6 hours)**.

Why: among H in {18, 36, 72}, only H = 36 has a mean in [0.10, 0.60]. H = 18
is too small (mean 0.0513), and H = 72 saturates (mean 0.7862). H = 36 has the
largest spatial std among the eligible horizons (0.0952).

Saved as `platform/data/processed/risk_map.npy`:

- float32, shape (64, 64), range [0, 0.4182]
- mean 0.2237, std 0.0952
- engine orientation (row 0 = north), rock = 0

## C2015 outputs

- Centre ignition is cell index 2015 (row 31, col 31 in dataset orientation),
  with 100 seeds, 144 steps and the same parameters.
- `risk_map_c2015.npy`: 24-hour burn probability from C2015.
  float32, shape (64, 64), mean 0.8365, std 0.2984, max 1.0, rock = 0.
- C2015 per-run final burned fraction (step 144, /4096 cells):
  min 0.8657, p10 0.8735, p50 0.8809, p90 0.8870, max 0.8899, mean 0.8801.
  Died out within 6 steps: `0 / 100 = 0.0000`.
- `arrival_time_c2015.npy`: mean steps until each cell burns from the centre
  ignition, averaged over 100 seeds. Cells that never burn in any run are set
  to 144.0. float32, shape (64, 64), range [0, 144], p10 25.3, p50 51.6,
  p90 75.7. Saved in engine orientation.

## Legacy path alignment

- On 2026-12-24, `models/risk_map.npy` (previously a stale synthetic placeholder,
  sha256 `0d7de00ff4498f2cf37daad9da09055ed283afee1eda9727ae6d7311401c6335`) was
  replaced with a byte-for-byte identical copy of
  `platform/data/processed/risk_map.npy` (sha256
  `db4c1243ce6f6c1523a356a740096f3533b8038f58d141fcf1b65499e7f0b249`).
- `platform/data/processed/risk_map.npy` itself was not modified.
- Loader orientation audit: `fireline/sim/realdata.py`, `agents/layers.py`,
  `src/ml/vulnerability.py`, `src/ml/plot_importance.py`, and
  `src/data/export_for_fireline.py` do **not** flip or transpose the loaded
  risk map; `src/blackout/` and `src/core/` do not read `models/risk_map.npy`.

## Test

`platform/tests/test_risk_map.py` checks shape (64, 64), float32, finite
values, range [0, 1], std > 0.05, rock = 0, engine orientation, and the C2015
map and arrival time shapes/ranges.
