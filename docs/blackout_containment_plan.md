# Blackout Containment Plan (Bonus)

Deterministic checkpoint-by-checkpoint unit dispatch plan generated for `BLIND01` and `BLIND02` by `src/blackout/containment_plan.py`.

## Inputs & no-leakage guarantee

- Forecast probabilities: `outputs/blackout/BLIND01.csv` and `outputs/blackout/BLIND02.csv` (each checkpoint `c` uses strictly `checkpoint_step == c`, which itself uses only `available_step <= c`).

- Fleet constraints: `data/raw/core_reference/resources.csv` (6 units `U1`–`U6` with exact `start_cell`, `speed_m_per_min`, `capacity_cells`, and `cooldown_min`).

- Terrain mask & fuel density: `data/raw/core_reference/terrain.csv` (deduplicated; `rock` cells excluded; `-999` fuel density imputed with burnable median).


## Method & constraints respected

- At each checkpoint (`18, 30, 42, 54, 66`), scores the top 80 burnable threat cells by ahead-of-front **firebreak value** (`p_new_60 * (1 + 0.5 * p_new_30) * (0.75 + 0.25 * fuel_density)` when `p_burning_now < 0.25`) vs active-front **suppress value** (`0.15 * p_burning_now * (0.75 + 0.25 * fuel_density)` when `p_burning_now >= 0.35`).

- Solves global 1-to-1 unit-to-cell assignment via `scipy.optimize.linear_sum_assignment` maximising `threat_value / (1 + (wait + eta_min) / 30)` — **no duplicate targets per checkpoint**.

- Enforces travel distance (Euclidean metres at 100 m/cell), ETA (`distance_m / speed_m_per_min`), cooldown (`arrival_min + cooldown_min`), and per-unit `capacity_cells`.

- Full dispatch table: `outputs/blackout/containment_plan.csv` (60 rows = 2 scenarios × 5 checkpoints × 6 units).


## Comparison vs nearest-threat baseline

| scenario_id | strategy | assignments | firebreaks | suppress | sum_p_new_60_targeted | sum_p_new_30_targeted | mean_p_new_60_targeted | total_distance_km | mean_eta_min |
|---|---|---|---|---|---|---|---|---|---|
| BLIND01 | nearest_threat | 30 | 26 | 4 | 3.287 | 1.725 | 0.110 | 15.261 | 6.326 |
| BLIND01 | risk_priority | 30 | 30 | 0 | 7.270 | 3.946 | 0.242 | 39.055 | 16.375 |
| BLIND02 | nearest_threat | 30 | 28 | 2 | 3.443 | 1.826 | 0.115 | 15.431 | 6.451 |
| BLIND02 | risk_priority | 30 | 30 | 0 | 7.615 | 4.007 | 0.254 | 43.029 | 18.024 |


## Sample plan (checkpoint 18)

| scenario_id | unit_id | start_cell | target_cell | action | eta_min | p_new_30 | p_new_60 | priority_score |
|---|---|---|---|---|---|---|---|---|
| BLIND01 | U1 | C0000 | C1557 | firebreak | 35.430 | 0.134 | 0.250 | 0.121 |
| BLIND01 | U2 | C0063 | C1577 | firebreak | 40.700 | 0.134 | 0.271 | 0.116 |
| BLIND01 | U3 | C4032 | C2456 | firebreak | 49.510 | 0.123 | 0.249 | 0.098 |
| BLIND01 | U4 | C4095 | C2649 | firebreak | 43.910 | 0.124 | 0.250 | 0.108 |
| BLIND01 | U5 | C0032 | C1249 | firebreak | 31.710 | 0.126 | 0.263 | 0.130 |
| BLIND01 | U6 | C2048 | C2196 | firebreak | 23.650 | 0.113 | 0.253 | 0.148 |
| BLIND02 | U1 | C0000 | C1450 | firebreak | 52.680 | 0.129 | 0.309 | 0.114 |
| BLIND02 | U2 | C0063 | C1515 | firebreak | 38.100 | 0.140 | 0.314 | 0.143 |
| BLIND02 | U3 | C4032 | C2658 | firebreak | 57.850 | 0.120 | 0.257 | 0.093 |
| BLIND02 | U4 | C4095 | C1579 | firebreak | 43.830 | 0.146 | 0.294 | 0.124 |
| BLIND02 | U5 | C0032 | C1250 | firebreak | 31.840 | 0.121 | 0.262 | 0.129 |
| BLIND02 | U6 | C2048 | C2456 | firebreak | 29.100 | 0.119 | 0.220 | 0.116 |


## Caveats

- This is an offline decision-support dispatch plan derived from predicted probabilities; it is **not** evaluated inside the ground-truth blind simulator (truth is withheld).

- Straight-line travel distance ignores routing around active fire cells.
