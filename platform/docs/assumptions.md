# Assumptions

Filled in as the project grows. Current Phase 1 assumptions:

- Grid cell is 100 m x 100 m. Row 0 is north, column 0 is west.
- Wind direction is the direction the wind blows toward, clockwise from north.
- Mock only: a burning cell spreads for two steps and then becomes burnt (state 2). The real engine sets its own timing.
- A protected cell (state 3) never ignites.
- `containment_step = -1` means the fire still burns at step 144.
- Mock data only: the fire spread rule, unit speed and unit actions in `mock/make_mock.py`
  are simple placeholders. They are not the simulation engine. Mock strategies use
  `mock.capacity_by_strategy` in `config.yaml` (capacity) and the shared
  `units.cooldown_steps` rest rule for every strategy, so that `none` is worst and
  `risk_firebreak` is best.
