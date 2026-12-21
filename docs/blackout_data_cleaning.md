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

- Fitted `models/sensor_reliability.joblib`.
- LOCO ROC-AUC by source: DRONE_A 0.344, DRONE_B 0.368, GROUND_A 0.459, SAT_A 0.441.
- Most trusted source: GROUND_A.
- `quality_hint` does not improve LOCO ROC-AUC (0.396 with vs 0.397 without).
- Age bins do not show a simple decay; older readings are not clearly worse in this model.
- Conflict accuracy (difference > 0.3 on same cell/event): DRONE_A 0.689, DRONE_B 0.601, GROUND_A 0.619, SAT_A 0.552.
