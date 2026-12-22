# Blackout data cleaning

## Thermal packets (`thermal_packets.csv`)

- Exact duplicate rows dropped: 1,354 (global). CAL01 keeps its own subset.
- `thermal_unit` normalised: `pct` values divided by 100; `fraction` unchanged.
- Missing values (`NaN` or `-999`) dropped. Counts per source after deduplication:
  - DRONE_A: 920
  - DRONE_B: 877
  - GROUND_A: 1,232
  - SAT_A: 943
  - Total: 3,972
- Other out-of-range values (outside [0, 1] after normalisation) clipped to [0, 1] and flagged with `out_of_range` (not dropped): 1,040 globally.
- `latency = available_step - event_step` added. `cell_id` is not changed.
- Cleaned row count: 55,207.

## Weather packets (`weather_packets.csv`)

- Exact duplicate rows dropped: 171.
- `km/h` converted to `m/s`.
- Set to NaN: wind direction outside 0-360 (186), humidity outside 0-100 (156), temperature -999 (56), speed above 30 m/s (78).
- Cleaned row count: 3,916.

## Leakage-safe access

`get_available(df, cutoff_step)` returns only rows with `available_step <= cutoff_step`. It never filters on `event_step`.

Leakage tests:
- A packet measured before the cutoff but arriving after it is excluded.
- No returned row has `available_step > cutoff`.

CAL01 usable thermal counts (cleaned, by `available_step <= cutoff`):

| Cutoff | Raw usable | Cleaned usable |
|---|---|---|
| 18 | 5,069 | 4,636 |
| 30 | 8,036 | 7,325 |
| 42 | 10,916 | 9,933 |
| 54 | 14,142 | 12,884 |
| 66 | 17,533 | 15,966 |

## Reliability model (CAL01 only)

Diagnosis of the previous model: it mixed packets of all ages into one training
set. Age 0 packets have ROC-AUC ~0.89 for raw thermal vs burning_now, but
packets older than 6 steps have AUC below 0.5 (a cell that was burning long ago
is usually burnt out now). This mixed-age training produced LOCO AUC of
0.34-0.46.

Fix: train only on packets whose `event_step` equals a checkpoint step
(18, 30, 42, 54, 66), regardless of `available_step`. The label is the truth
state at that checkpoint (measurement time). This gives 2,318 packets. Labels
join on (scenario_id, cutoff_step, cell_id).

- Fitted `models/sensor_reliability.joblib` (burning) and
  `models/sensor_reliability_affected.joblib` (affected).
- LOCO ROC-AUC by source (burning): DRONE_A 0.865, DRONE_B 0.938,
  GROUND_A 0.948, SAT_A 0.917.
- LOCO ROC-AUC by source (affected): DRONE_A 0.779, DRONE_B 0.716,
  GROUND_A 0.740, SAT_A 0.716.
- Most trusted source: GROUND_A.
- `quality_hint` does not improve LOCO ROC-AUC (0.9107 with vs 0.9105 without);
  dropped from the final model.
- Decay of a packet's information with time (AUC of thermal value vs truth at
  checkpoint, by k = checkpoint - event_step):

| k | n | AUC burning | AUC affected |
|---|---|---|---|
| 0 | 2318 | 0.909 | 0.693 |
| 1 | 392 | 0.774 | 0.633 |
| 2 | 1528 | 0.749 | 0.664 |
| 3 | 1213 | 0.651 | 0.644 |
| 4 | 1556 | 0.568 | 0.653 |
| 5 | 389 | 0.475 | 0.626 |
| 6 | 2150 | 0.485 | 0.667 |

- Conflict accuracy (difference > 0.3 on same cell/event, higher-reliability
  source): DRONE_B 0.643 (14 conflicts), GROUND_A 0.857 (14 conflicts),
  SAT_A 0.667 (9 conflicts).

Plain-language finding: a thermal reading is a strong indicator of whether a
cell is burning right now (AUC ~0.9), but it is only a moderate indicator of
whether a cell has been affected (burning or burnt), because burnt ground no
longer reads hot. A reading also loses value quickly with age: by 3-6 steps it
is much less informative. When two sources disagree, the higher-reliability
source (GROUND_A) is right most often.
PY