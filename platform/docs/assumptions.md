# Assumptions

## Grid, time and conventions (all profiles)

- Grid cell is 100 m x 100 m. Row 0 is north, column 0 is west.
- Contract wind direction (`wind_schedule.npy`) is the direction the wind blows
  toward, clockwise from north. Real scenario files and the fireline config use
  the meteorological FROM direction; the real adapter converts it once.
- A protected cell (state 3) never ignites.
- `containment_step = -1` means the fire still burns at step 144.

## Mock profile (Phase 1)

- Mock data only: the fire spread rule, unit speed and unit actions in
  `mock/make_mock.py` are simple placeholders. They are not the simulation
  engine. Mock strategies use `mock.capacity_by_strategy` in `config.yaml`
  (capacity) and the shared `units.cooldown_steps` rest rule for every
  strategy, so that `none` is worst and `risk_firebreak` is best.
- A burning cell spreads for two steps and then becomes burnt (state 2). The
  real engine sets its own timing.
- All mock numbers are fake. They exist to build and test the dashboard.

## Real-data adapters (real profile)

- `run_all.py --real` copies the four public Nilgiris layers (elevation,
  slope, vegetation, moisture), the scenario risk map and the scenario wind
  series into `data_real/processed/`. It does not change teammate files.
- Moisture is flat: `moisture.npy` is a uniform, time-mean weather proxy
  (about 0.59 for the public window), not measured fuel moisture. There is no
  in-situ fuel moisture dataset for this area.
- The risk map copied from `outputs/<scenario>/risk_map.npy` is heuristic:
  normalised vegetation x (1 - moisture) x (1 + slope factor), with no fire
  labels for Nilgiris. It is not trained. Because moisture is one value for
  the whole grid, the spatial pattern is the same in every scenario.
- If the ML source is switched to the model, that model is trained on
  synthetic placeholder data, not on Nilgiris fires. Its probabilities are
  not validated for this area.
- The wind series is converted from m/s to km/h and from FROM to TOWARD. The
  `wind_shift` scenario includes an injected wind shift to test replanning and
  adaptability; it is a scenario input, not a weather forecast.
- The real cleaning log is a copy of the synthetic-data log with an explicit
  synthetic-data notice until the ML lead replaces it.
- Mock and real folders are separate. Real adapters never write into `data/`
  or `results/`.
