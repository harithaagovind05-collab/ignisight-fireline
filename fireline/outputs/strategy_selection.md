# Strategy selection report (train/test split)

## Selection rule (fixed before running)

Applied to the 7 candidate variants only (not to the `nearest` and `noop`
references):

1. **Primary:** lowest mean burned cells over the 30 training seeds.
2. **Secondary:** lowest not-contained rate at step 144 (the fire is still
   burning at the final step).
3. **Tie-break:** if two variants are within 1% on both mean burned cells and
   not-contained rate, prefer fewer units used (lower mean units used), then
   shorter travel distance (lower mean distance).
4. No point is selected, tuned, or changed on any evaluation seed.

"Within 1%" means the two values differ by at most 1% of the larger value.

## Seeds

- Evaluation seeds already used for reporting (30): the 5 leaderboard seeds
  (7, 13, 21, 42, 99) and the 30-seed sensitivity set read from
  `platform/results/sensitivity_runs.csv`:
  7, 13, 21, 42, 99, 100, 101, ..., 124 (the sensitivity set includes the 5
  leaderboard seeds).
- **Training seeds (30, disjoint from all evaluation seeds):**
  1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009,
  1010, 1011, 1012, 1013, 1014, 1015, 1016, 1017, 1018, 1019,
  1020, 1021, 1022, 1023, 1024, 1025, 1026, 1027, 1028, 1029.
- Held-out evaluation seeds (30): 7, 13, 21, 42, 99, 100..124.

## Setup

- Scenario: `windy_shift` (our own what-if, not an organiser scenario),
  144 steps, 6 core units, ignition `[[8, 54]]`, dispatch after step 12,
  CORE layers and core hourly wind, official platform risk map
  (`platform/data/processed/risk_map.npy`).
  Same config as the final export: `apply_scenario(load_config(fireline/config.yaml), "windy_shift")`.
  Check: on seed 7 the runner gives none 3486, nearest 2633, risk 3127, the
  same as `platform/results/sensitivity_runs.csv`.
- Variants and parameters are unchanged from
  `agents/run_fireline_experiments.py` (`PRIORITY_TOGGLES`, `SCORING_VARIANTS`,
  `make_strategy`):
  - `baseline`: `BaselineFirelineStrategy`
  - `+priority`: priority, risk map, unique targets
  - `+priority_concentrated`: priority, duplicate targets allowed
  - `+priority_fuelslope`: priority with `scoring="fuelslope"`
  - `+firebreaks`: priority with firebreaks
  - `+priority+replanning`: priority with replanning
  - `+all`: priority with firebreaks and replanning
  - `nearest` (reference): `NearestBurningStrategy`
  - `noop` (reference): `NoOpStrategy`
- Runner: `fireline/strategy_selection.py`. Per-run data:
  `fireline/outputs/strategy_selection_runs.csv`, summaries:
  `fireline/outputs/strategy_selection_train_summary.csv` and
  `strategy_selection_heldout_summary.csv`.
- Seconds per run is the mean over seeds of the engine runtime inside a
  8-worker pool (wall time includes layer loading).

## Table 1: training seeds (1000..1029), 30 seeds per variant

| variant | mean burned | std | not-contained rate | mean distance | mean units used | firebreak orders | seconds/run |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 2987.47 | 480.67 | 0.333 | 961.42 | 205.80 | 0.000 | 1.69 |
| +priority | 2835.03 | 874.00 | 0.067 | 1197.99 | 273.20 | 0.000 | 1.80 |
| +priority_concentrated | 3110.87 | 585.38 | 0.100 | 1299.59 | 246.90 | 0.000 | 1.48 |
| +priority_fuelslope | 2790.03 | 940.21 | 0.100 | 1215.87 | 277.00 | 0.000 | 1.25 |
| +firebreaks | 2835.10 | 874.02 | 0.067 | 1170.17 | 273.23 | 0.033 | 1.24 |
| **+priority+replanning** | **2785.50** | 907.35 | **0.033** | 1233.14 | 272.33 | 0.000 | 1.32 |
| +all | 2785.63 | 907.36 | 0.033 | 1200.79 | 272.37 | 0.067 | 1.29 |
| nearest (ref) | 2987.47 | 480.67 | 0.333 | 961.42 | 205.80 | 0.000 | 0.90 |
| noop (ref) | 3539.03 | 110.74 | 0.267 | 0.00 | 0.00 | 0.000 | 0.68 |

Firebreak orders are mean firebreak actions per run (1 in 30 runs for
`+firebreaks`, 2 in 30 runs for `+all`).

### Rule applied

- Lowest mean burned on training seeds: `+priority+replanning` (2785.50),
  then `+all` (2785.63). They differ by 0.005%, so both are within 1%.
- Not-contained rate: both are 0.033 (1 of 30 seeds), so they tie.
- Tie-break: fewer units used, then shorter distance. `+priority+replanning`
  has 272.33 mean units used vs 272.37 for `+all`.
- **Winner: `+priority+replanning`.**
- Note: `baseline` and the `nearest` reference give identical numbers on all
  30 training seeds.

## Table 2: held-out seeds (30: 7, 13, 21, 42, 99, 100..124)

| strategy | mean burned | std | not-contained rate | mean distance | seeds where winner burned less |
|---|---:|---:|---:|---:|---:|
| **+priority+replanning (winner)** | **2942.43** | 761.55 | 0.067 | 1253.90 | - |
| risk (`+priority`, current export) | 2944.87 | 774.99 | 0.033 | 1231.75 | 15 of 30 |
| nearest (ref) | 2839.17 | 482.20 | 0.567 | 973.00 | 13 of 30 |
| noop (ref) | 3556.83 | 61.02 | 0.200 | 0.00 | - |

No seed gave an exact tie between the winner and nearest.

## Verdict

The training-rule winner is `+priority+replanning`. On the held-out seeds it
does **not** beat `nearest` on mean burned cells: 2942.43 vs 2839.17 (the
winner burned less than nearest on 13 of 30 seeds, and more on 17 of 30).
It is about equal to the current exported `risk` (`+priority`) on burned
cells (2942.43 vs 2944.87, well inside the seed spread), with a higher
not-contained rate (0.067 vs 0.033). No settings were changed after seeing
the held-out seeds.

## Provenance

- Date: 2026-12-24
- Git commit at run time: `bef34f63b38a44d6602c79f1918efc7afe32191e` (main)
- Python: 3.11.18
- NumPy: 1.26.0
