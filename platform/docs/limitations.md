# Limitations

## Mock profile

- All data in `data_mock/` and `results_mock/` is mock data from `mock/make_mock.py`. All mock numbers are fake. They are only for building and testing the dashboard, not results.
- The mock simulation is a single simple cellular automaton. It does not model embers, spotting, fuel types, suppression water limits or real unit coordination.
- The mock burn probability uses 10 Monte Carlo runs. It shows the format, not a scientific result.
- The mock scenario is `core_v1`, a flat 64 x 64 grid with 12 units and 10 steps.

## Real profile

- The real grid is 800 x 800 cells at 30 m. The real run uses 32 units, 10 seeds and 10 steps.
- The real run does not record the simulation scenario in its result files. The checker reports this as a warning for all 20 run files. TODO owner: Simulation engineer: which scenario id should be recorded in each run file?
- Strategies tie at the full core fleet: there is one ignition and the fire is contained in 3 to 4 steps. In that case the leaderboard is a tie, not a ranking.
- Unit and ignition orientation is not confirmed against the engine. The platform assumes core row 0 = south and the layers are north-up. TODO owner: Simulation engineer: confirm this orientation with the engine.
- The risk model is validated on data according to teammate docs. The platform docs do not state which validation set, split or metric was used. TODO owner: ML lead: state the validation data and metric used for the risk model.
- The meaning of `fuel_density` compared with vegetation is not confirmed. TODO owner: ML lead: is `fuel_density` the same as, or different from, vegetation fuel load?
- The moisture layer is a simple uniform time-mean proxy. It is not a full moisture model.
- The wind-shift caption appears only when a run shows a wind turn of at least the threshold inside the first 6 steps. If the run does not show such a turn, no caption is shown.
- The dashboard computes "ever ignited" from the run arrays. It is not stored in the run files.

## Adapters

- Real data is loaded through the adapters in `player_data.py`. If an adapter is missing or a path is wrong, the dashboard shows "data source unknown".
- The real profile is partial. Some checks are warnings, not failures, by design.
- `results/sensitivity.csv` is currently stale or wrong: `mean_burned=104.6` does not match the recomputed `3210.600`. This is expected until the sensitivity file is regenerated.
" 