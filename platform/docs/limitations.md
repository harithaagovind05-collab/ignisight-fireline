# Limitations

## Mock profile

- All data in `data/processed/` and `results/` is mock data from
  `mock/make_mock.py`. All mock numbers are fake. They are only for building
  and testing the dashboard, not results.
- The mock simulation is a single simple cellular automaton. It does not model
  embers, spotting, fuel types, suppression water limits or real unit
  coordination.
- The mock burn probability uses 10 Monte Carlo runs. It shows the format,
  not a scientific result.
- The mock sensitivity sweep uses only the first 3 run seeds, so the confidence
  intervals are wide.

## Real profile

- Moisture is flat: the real adapter uses a uniform time-mean moisture proxy,
  so the real profile has no spatial moisture variation and no live fuel
  moisture measurement.
- The risk map is heuristic and has no Nilgiris fire labels. It orders cells
  by vegetation, slope and dryness, but it is not a calibrated ignition
  probability for this area.
- The ML risk model is trained on synthetic placeholder data. Any model-based
  risk or metrics are synthetic-trained and are not validated on Nilgiris
  fires.
- The real wind shift is an injected scenario change used to test replanning.
  It is not a forecast or a measured future weather change.
- The real handover is incomplete: `data_real/processed/model_metrics.json`
  and the real run files, burn probability maps, leaderboard and sensitivity
  outputs are not present yet, so `run_all.py --real` exits with code 2.
- `data_real/docs/cleaning_log.md` is still the synthetic-data log with a
  notice until the ML lead replaces it.
- Fireline and platform unit settings differ (for example capacity 1 vs 8
  cells per action, cooldown 6 vs 2 steps). A shared unit contract is still
  needed.
