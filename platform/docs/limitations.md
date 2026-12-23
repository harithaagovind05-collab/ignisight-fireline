# Limitations

## Scenario and data scope

- The demo scenario is our own what-if scenario (`scenario_id` = `windy_shift`). It is not an organiser scenario.
- The demo scenario runs in `results/` ignite at cell (8, 54). They do not use the organiser ignition cell C2015.
- The organiser scenarios CAL01, BLIND01 and BLIND02 are not yet run on the platform. Their run files are not in `results/`.
- Weather source of the demo scenario: TODO owner: Agents lead.
- The demo run files in `results/` are 4 strategies x 5 seeds on the 64 x 64 grid at 100 m. Each run has 144 steps (145 frames) and uses 6 units.
- The Sandbox page is a placeholder only.

## Mock profile

- All files in `data_mock/` and `results_mock/` come from `mock/make_mock.py`. All mock numbers are fake. They test the dashboard format only and are not results.
- The mock fire model is a simple cellular automaton. It does not model embers, spotting, fuel types, water limits or real unit coordination.
- Mock burn probability uses the configured `monte_carlo.runs` (10) Monte Carlo runs per strategy and seed.
- Mock run files do not record a `scenario_id`. The checker reports this warning for all 20 mock run files. TODO owner: Simulation engineer: which scenario id should be recorded in each run file?

## Real profile

- The real layers are 64 x 64 cells at 100 m. Units are the 6 core units from `../real dataset/core_reference/resources.csv`.
- The `risk` and `risk_firebreak` rows tie on the demo leaderboard (1474.0 burned cells each). The leaderboard does not rank one above the other.
- The real checker reports one warning: mean burned cells rises from 2 to 3 units for `risk` and `risk_firebreak` in the sensitivity sweep.
- The risk map is heuristic and is not trained on Nilgiris fire labels. TODO owner: ML lead: state the validation data and metric used for the risk model.
- The meaning of `fuel_density` compared with vegetation is not confirmed. TODO owner: ML lead: is `fuel_density` the same as, or different from, vegetation fuel load?
- The wind-shift caption on the Adaptability page appears only when the run wind turns by at least half the shift angle within 6 steps of the shift step.
- "Ever ignited" is computed by the dashboard from the run arrays. It is not stored in the run files.

## Adapters and errors

- The real adapters are in `src/data/real_adapters.py`. The dashboard loads the active profile through `player_data.py`.
- A missing data file shows its path and owner role and stops the page.
- If the profile flag file `data_source.json` is missing or unreadable, the dashboard shows an unknown-source notice.
