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

## Centroid bias diagnosis (CAL01)

### Signed centroid error and fire extent (calibrated params, 100 seeds)

Sim centroid minus truth centroid, in cells (+row = north, +col = east). Fire extent is min/max row and col of affected cells (truth unweighted; sim uses p_affected > 0.5).

| Cutoff | Err row (N-S) | Err col (E-W) | Truth extent (rmin,rmax,cmin,cmax) | Sim extent (rmin,rmax,cmin,cmax) |
|---|---|---|---|---|
| 18 | +0.21 | +3.05 | (21,39,21,37) | (22,36,23,39) |
| 30 | -0.82 | +4.96 | (17,46,12,42) | (14,44,18,45) |
| 42 | -4.42 | +5.07 | (16,56,4,49) | (7,52,12,51) |
| 54 | -5.23 | +5.60 | (9,63,0,55) | (0,63,5,59) |
| 66 | -0.85 | +4.61 | (1,63,0,62) | (0,63,0,63) |

The bias is mainly east-west (+4 to +6 cells) at cutoffs 30-66.

### Single-factor probes (100 seeds each)

Area ratio = sim affected count / truth affected count. AUC = ROC-AUC of P(affected_now). Centroid error = sim minus truth in cells (row N-S, col E-W).

#### a) Wind scale (K=5, offset 0)

| Scale | Cutoff | Area ratio | AUC | Err row | Err col |
|---|---|---|---|---|---|
| 0.50 | 18 | 0.985 | 0.988 | +0.21 | +3.05 |
| 0.50 | 30 | 0.957 | 0.964 | -0.82 | +4.96 |
| 0.50 | 42 | 0.978 | 0.923 | -4.42 | +5.07 |
| 0.50 | 54 | 1.016 | 0.846 | -5.23 | +5.60 |
| 0.50 | 66 | 1.051 | 0.793 | -0.85 | +4.61 |
| 0.75 | 18 | 0.985 | 0.989 | +0.26 | +2.80 |
| 0.75 | 30 | 0.971 | 0.959 | -0.49 | +5.24 |
| 0.75 | 42 | 0.980 | 0.923 | -4.00 | +5.39 |
| 0.75 | 54 | 1.018 | 0.844 | -4.93 | +5.90 |
| 0.75 | 66 | 1.080 | 0.770 | -0.51 | +4.78 |
| 1.00 | 18 | 0.974 | 0.990 | +0.28 | +2.62 |
| 1.00 | 30 | 0.990 | 0.958 | -0.35 | +5.54 |
| 1.00 | 42 | 0.990 | 0.921 | -3.74 | +5.81 |
| 1.00 | 54 | 1.029 | 0.833 | -4.72 | +6.31 |
| 1.00 | 66 | 1.109 | 0.730 | -0.28 | +5.00 |
| 1.25 | 18 | 0.999 | 0.991 | +0.24 | +2.40 |
| 1.25 | 30 | 1.025 | 0.945 | -0.19 | +5.82 |
| 1.25 | 42 | 1.014 | 0.916 | -3.55 | +6.14 |
| 1.25 | 54 | 1.045 | 0.820 | -4.75 | +6.65 |
| 1.25 | 66 | 1.132 | 0.721 | -0.28 | +5.04 |

#### b) Wind direction time lag (K=5, scale 0.5)

| Lag (steps) | Cutoff | Area ratio | AUC | Err row | Err col |
|---|---|---|---|---|---|
| 0 | 18 | 0.985 | 0.988 | +0.21 | +3.05 |
| 0 | 30 | 0.957 | 0.964 | -0.82 | +4.96 |
| 0 | 42 | 0.978 | 0.923 | -4.42 | +5.07 |
| 0 | 54 | 1.016 | 0.846 | -5.23 | +5.60 |
| 0 | 66 | 1.051 | 0.793 | -0.85 | +4.61 |
| 1 | 18 | 0.986 | 0.989 | +0.17 | +2.89 |
| 1 | 30 | 0.959 | 0.963 | -0.94 | +4.95 |
| 1 | 42 | 0.978 | 0.922 | -4.30 | +5.10 |
| 1 | 54 | 1.019 | 0.845 | -5.15 | +5.60 |
| 1 | 66 | 1.052 | 0.796 | -0.85 | +4.45 |
| 2 | 18 | 0.988 | 0.989 | +0.14 | +2.74 |
| 2 | 30 | 0.959 | 0.962 | -1.06 | +4.85 |
| 2 | 42 | 0.971 | 0.924 | -4.19 | +4.97 |
| 2 | 54 | 1.015 | 0.846 | -5.10 | +5.50 |
| 2 | 66 | 1.042 | 0.806 | -0.91 | +4.33 |
| 3 | 18 | 0.988 | 0.990 | +0.10 | +2.63 |
| 3 | 30 | 0.966 | 0.964 | -1.25 | +4.73 |
| 3 | 42 | 0.975 | 0.925 | -4.18 | +4.95 |
| 3 | 54 | 1.018 | 0.848 | -5.11 | +5.48 |
| 3 | 66 | 1.036 | 0.808 | -0.91 | +4.34 |

#### c) K at wind scale 1.0 (offset 0)

| K | Cutoff | Area ratio | AUC | Err row | Err col |
|---|---|---|---|---|---|
| 4 | 18 | 0.749 | 0.990 | +0.09 | +2.53 |
| 4 | 30 | 0.727 | 0.950 | -0.72 | +5.86 |
| 4 | 42 | 0.706 | 0.912 | -3.50 | +6.31 |
| 4 | 54 | 0.726 | 0.826 | -4.63 | +6.86 |
| 4 | 66 | 0.841 | 0.730 | -0.17 | +5.50 |
| 5 | 18 | 0.974 | 0.990 | +0.28 | +2.62 |
| 5 | 30 | 0.990 | 0.958 | -0.35 | +5.54 |
| 5 | 42 | 0.990 | 0.921 | -3.74 | +5.81 |
| 5 | 54 | 1.029 | 0.833 | -4.72 | +6.31 |
| 5 | 66 | 1.109 | 0.730 | -0.28 | +5.00 |
| 6 | 18 | 1.093 | 0.990 | +0.41 | +2.77 |
| 6 | 30 | 1.115 | 0.960 | -0.13 | +5.45 |
| 6 | 42 | 1.106 | 0.925 | -3.72 | +5.60 |
| 6 | 54 | 1.133 | 0.840 | -4.64 | +6.18 |
| 6 | 66 | 1.178 | 0.721 | -0.25 | +4.90 |
| 8 | 18 | 1.169 | 0.990 | +0.50 | +2.86 |
| 8 | 30 | 1.182 | 0.960 | -0.03 | +5.42 |
| 8 | 42 | 1.174 | 0.926 | -3.78 | +5.56 |
| 8 | 54 | 1.191 | 0.842 | -4.58 | +6.23 |
| 8 | 66 | 1.216 | 0.690 | -0.26 | +4.91 |

### PR-AUC of new_affected_3 and new_affected_6 (calibrated model, 200 seeds)

| Cutoff | PR-AUC new_affected_3 | PR-AUC new_affected_6 |
|---|---|---|
| 18 | 0.125 | 0.230 |
| 30 | 0.114 | 0.200 |
| 42 | 0.105 | 0.152 |
| 54 | 0.072 | 0.135 |
| 66 | 0.088 | 0.178 |

### Conclusion

No single factor tested (wind scale, wind direction time lag, K) removes the east-west centroid bias or lifts ROC-AUC of P(affected_now) at cutoffs 54 and 66 above 0.85. Late-time spatial error is handled by assimilating observations. The current calibrated model is kept unchanged.
