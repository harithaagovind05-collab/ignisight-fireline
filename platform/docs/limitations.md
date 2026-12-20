# Limitations

Filled in as the project grows. Current Phase 1 limitations:

- All data in `data/processed/` and `results/` is mock data from `mock/make_mock.py`.
  It is only for building and testing the dashboard.
- The mock simulation is a single simple cellular automaton. It does not model
  embers, spotting, fuel types, suppression water limits or real unit coordination.
- The mock burn probability uses 10 Monte Carlo runs. It shows the format,
  not a scientific result.
- The mock sensitivity sweep uses only the first 3 run seeds, so the confidence
  intervals are wide.
