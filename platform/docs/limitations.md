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
  It is not a forecast or a measured future weather change. When core
  `wind_hourly.npz` is present, the real wind series comes from its 24 hourly
  values instead, and has no injected shift.
- The real handover is incomplete: `data_real/processed/model_metrics.json`
  and the real run files, burn probability maps, leaderboard and sensitivity
  outputs are not present yet, so `run_all.py --real` exits with code 2.
- `data_real/docs/cleaning_log.md` is still the synthetic-data log with a
  notice until the ML lead replaces it.
- Platform units now come from core `resources.csv` (`data_real/units.json`,
  6 units with per-unit speed, capacity and cooldown). They are not yet wired
  into the `fireline/` simulation, whose `fireline/config.yaml` still has
  different unit settings. `strategy_map` names the teammate strategies for
  the real exporter step, which is not wired yet.
- Core `fuel_density.npy` (0.1..1.0) and `fuel_moisture.npy` (0.08..0.40)
  map to contract `vegetation` and `moisture`. The numeric ranges match the
  contract, but it is not confirmed that core `fuel_density` has the same
  meaning as vegetation density from land cover. Core layers are in dataset
  orientation (row 0 = south); the adapter copies them as they are.
