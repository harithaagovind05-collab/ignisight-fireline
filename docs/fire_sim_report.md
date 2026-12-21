# Fire simulator report (CAL01)

## Data and orientation

- Grid: 64 x 64 cells, 100 m per cell, dataset orientation (row 0 = south, +row north, +col east). No flipping is done in `src/core/fire_sim.py`.
- Ignition: cell C2015 (row 31, col 31) burning at step 0.
- Spread model: `models/spread_model.joblib` (`predict_spread_prob`).

## Fitted parameters

Saved to `models/fire_sim_params.json`:

- K (burn duration, steps): 5
- logit offset: 0.0
- wind-effect scale: 0.5

Calibration used cutoffs 18, 30, 42 (40 seeds, coarse grid). Hold-out: 54, 66 (200 seeds).

## Uncalibrated vs calibrated (200 seeds)

Counts are mean affected_now / burning_now with 5-95% bands in brackets.

### Uncalibrated (K=6, offset 0, wind scale 1)

| Cutoff | Truth aff | Sim aff (band) | Truth burn | Sim burn (band) | ROC-AUC aff | Brier aff | PR-AUC burn | PR-AUC new3 | PR-AUC new6 | Truth centroid (r,c) | Sim centroid (r,c) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 18 | 170 | 193.6 [107.8,277.1] | 94 | 104.6 [57.0,143.0] | 0.990 | 0.017 | 0.319 | 0.113 | 0.201 | (29.07,27.88) | (29.66,30.75) |
| 30 | 569 | 645.7 [453.6,813.0] | 209 | 216.9 [164.0,267.0] | 0.958 | 0.063 | 0.195 | 0.114 | 0.208 | (30.25,26.51) | (30.48,32.02) |
| 42 | 1211 | 1360.6 [1086.3,1639.0] | 338 | 339.4 [280.9,396.1] | 0.925 | 0.111 | 0.151 | 0.093 | 0.145 | (34.52,26.33) | (31.09,31.98) |
| 54 | 2060 | 2356.3 [2007.9,2681.1] | 404 | 437.3 [374.9,497.1] | 0.847 | 0.182 | 0.129 | 0.070 | 0.127 | (35.05,25.72) | (30.70,31.98) |
| 66 | 2920 | 3452.4 [3235.4,3625.1] | 398 | 432.7 [309.8,565.0] | 0.715 | 0.187 | 0.128 | 0.090 | 0.165 | (32.07,27.09) | (31.92,31.96) |

### Calibrated (K=5, offset 0, wind scale 0.5)

| Cutoff | Truth aff | Sim aff (band) | Truth burn | Sim burn (band) | ROC-AUC aff | Brier aff | PR-AUC burn | PR-AUC new3 | PR-AUC new6 | Truth centroid (r,c) | Sim centroid (r,c) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 18 | 170 | 171.4 [73.0,249.0] | 94 | 76.8 [33.0,108.1] | 0.987 | 0.019 | 0.307 | 0.125 | 0.230 | (29.07,27.88) | (29.52,31.11) |
| 30 | 569 | 549.9 [314.6,722.0] | 209 | 151.6 [98.0,198.1] | 0.963 | 0.055 | 0.184 | 0.114 | 0.200 | (30.25,26.51) | (29.82,31.52) |
| 42 | 1211 | 1182.2 [835.1,1467.5] | 338 | 245.3 [181.0,295.0] | 0.923 | 0.104 | 0.177 | 0.105 | 0.152 | (34.52,26.33) | (30.43,31.42) |
| 54 | 2060 | 2090.5 [1589.5,2439.1] | 404 | 324.9 [270.9,383.0] | 0.848 | 0.166 | 0.129 | 0.072 | 0.135 | (35.05,25.72) | (30.25,31.37) |
| 66 | 2920 | 3064.7 [2621.2,3344.2] | 398 | 312.6 [229.9,397.0] | 0.797 | 0.149 | 0.125 | 0.088 | 0.178 | (32.07,27.09) | (31.42,31.55) |

## Acceptance checks

- Affected area within +/-15% of truth at all five cutoffs: yes (calibrated: +0.8%, -3.4%, -2.4%, +1.5%, +5.0%).
- ROC-AUC of P(affected_now) > 0.85 from cutoff 42 on: missed at 54 (0.848) and 66 (0.797); met at 42 (0.923).
- Truth centroid and sim centroid within 3 cells: missed (shifts 5.0 to 7.7 cells at cutoffs 30-54; 4.7 at 66).

## Grid orientation: inferred from data

The organisers never documented the grid orientation. Running the calibrated simulator under four layouts gives:

| Layout | Mean AUC (30/42/54/66) |
|---|---|
| +col east, +row north | 0.8816 |
| +col west, +row north | 0.8589 |
| +col east, +row south | 0.8228 |
| +col west, +row south | 0.8499 |

The +row = north, +col = east layout has the highest mean AUC, so it is used. This is inferred from data, not confirmed by the organisers.

## Caveats

- One labelled scenario only (CAL01); no independent fire data.
- Orientation inferred, not documented by the organisers.
- Calibration on 3 cutoffs, hold-out on 2.
- Only 3 free parameters (K, logit offset, wind scale).
- Statistical spread model, not a physical fire model.
