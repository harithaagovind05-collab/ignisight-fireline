# Limitations

## Scenario and data scope

- The demo scenario is our own what-if scenario (`scenario_id` = `windy_shift`). It is not an organiser scenario.
- The demo scenario runs in `results/` use our own ignition cell (8, 54). They do not use the organiser ignition cell C2015.
- The organiser scenarios CAL01, BLIND01 and BLIND02 do not have agent-simulated run files in `results/`; their offline Blackout forecasts, open-loop containment dispatch plan (`outputs/blackout/containment_plan.csv`, not simulated back through the fire engine; straight-line Euclidean distance; `30/30` firebreaks), and `CAL01` calibration summary are shown on the **Blackout** page (`pages/9_Blackout.py`).
- Weather source of the demo scenario: the run files record `data_sources`: layers core, weather core, units core.
- The demo run files in `results/` are 4 strategies x 5 seeds on the 64 x 64 grid at 100 m. Each run has 144 steps (145 frames) and uses 6 units.
- The Sandbox page is hidden from the demo sidebar navigation (placeholder only).

## Mock profile

- All files in `data_mock/` and `results_mock/` come from `mock/make_mock.py`. All mock numbers are fake. They test the dashboard format only and are not results.
- The mock fire model is a simple cellular automaton. It does not model embers, spotting, fuel types, water limits or real unit coordination.
- Mock burn probability uses the configured `monte_carlo.runs` (10) Monte Carlo runs per strategy and seed.
- Mock runs are fake and not scenario-labelled; real runs record `scenario_id`.

## Real profile

- The real layers are 64 x 64 cells at 100 m. Units are the 6 core units from `data/raw/core_reference/resources.csv`.
- The `risk` and `risk_firebreak` rows are effectively tied (2492.4 and 2492.6 burned cells, 5 seeds; vs `none` 3507.2 and `nearest` 2620.4). Over 30 seeds, `risk_firebreak` placed only 6 firebreak orders and equals `risk` in 28 of 30 seeds (`fireline/outputs/firebreak_usage.md`).
- The real checker reports one warning: on the 5-seed leaderboard, `risk` (2492.4) burns 0.2 cells less than `risk_firebreak` (2492.6). The 30-seed sensitivity sweep is monotone across all 4 strategies.
- The ROC-AUC of 0.832 in model_metrics.json comes from the organisers' real core data. It does not come from synthetic data. The spread model was trained on historical_transitions.csv (12,000 rows after removing 120 exact duplicates, 120 scenarios). It was validated with 5-fold cross-validation grouped by scenario_id, so no scenario appears in both the training and test folds. The metrics are pooled out-of-fold predictions: ROC-AUC 0.832, PR-AUC 0.578, Brier 0.116 (base rate 0.197). At a threshold of 0.31, precision is 0.520, recall is 0.608, and the confusion matrix is [[8317, 1323], [924, 1436]]. We chose logistic regression over gradient boosting because its mean cross-validated PR-AUC was higher (0.578 against 0.529). The file docs/model_report.md describes an earlier standalone demo pipeline that was trained on synthetic data. It is not the source of the dashboard metrics. The exported 6-hour risk_map.npy is not a trained classifier's output and not a heuristic index. It is a Monte Carlo result from our calibrated fire simulator, which uses the trained spread model inside it. It is the share of runs in which each cell burns within 6 hours, over 200 random ignition cells with 20 random seeds each. The map itself has no ground truth to validate against. Its inputs are validated separately: the spread model by cross-validation, and the simulator by calibration against the labelled CAL01 fire.
  Source: ML lead, 2026-12-23
- Yes. fuel_density is the organisers' per-cell column in terrain.csv: a relative fuel or vegetation density from 0 to 1 (about 0.1 to 1.0 after cleaning; 70 cells with the placeholder value -999 were imputed). The organisers did not supply a data dictionary, so we treat it as relative fuel density. It is the same as the contract's vegetation layer: vegetation.npy is fuel_density copied directly (mean 0.545). The 206 rock cells (land cover rock) are marked non-burnable separately.
  Source: ML lead, 2026-12-23
- The wind-shift caption on the Adaptability page appears only when the run wind turns by at least half the shift angle within 6 steps of the shift step. When the run has no wind shift, the page shows that adaptability is not demonstrated here and hides the before/after metrics behind an expander.
- "Ever ignited" is computed by the dashboard from the run arrays. It is not stored in the run files.
- The demo results are means over 5 seeds, and the seed spread is large: `risk` burns 2492.4 +/- 1291.2 cells and `risk_firebreak` 2492.6 +/- 1291.3 (mean +/- std). Use the 30-seed table (`fireline/outputs/leaderboard_30seeds.csv`) for comparisons. Owner: Agents lead.
- The demo runs have no wind shift: the run wind schedule does not turn at the shift step, so adaptability is not demonstrated in these runs. Owner: Simulation engineer.
- On 5 seeds, `risk` (2492.4) and `risk_firebreak` (2492.6) are nearly tied (0.2 cells apart); over 30 seeds, `risk_firebreak` placed 6 firebreak orders and matched `risk` in 28 of 30 seeds. Owner: Agents lead. Source: `fireline/outputs/firebreak_usage.md`.
- Official risk map: **`platform/data/processed/risk_map.npy`** (built from CORE layers and the calibrated simulator; checked via `risk_score` in run files; sha256 `db4c1243ce6f6c1523a356a740096f3533b8038f58d141fcf1b65499e7f0b249`). The old `models/risk_map.npy` was a synthetic placeholder and was replaced on 2026-12-24 with an identical copy of `platform/data/processed/risk_map.npy`. Owner: ML lead.
- `risk` and `risk_firebreak` gave identical results in these runs (only distance differs). Owner: Agents lead (confirm whether the firebreak action is used).
- Leaderboard uses 5 seeds; sensitivity uses 30 seeds. Owner: Agents lead.

## Adapters and errors

- The real adapters are in `src/data/real_adapters.py`. The dashboard loads the active profile through `player_data.py`.
- A missing data file shows its path and owner role and stops the page.
- If the profile flag file `data_source.json` is missing or unreadable, the dashboard shows an unknown-source notice.
