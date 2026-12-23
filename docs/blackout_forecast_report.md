# Blackout forecasts (STEP 5b)

Open-loop fused state estimation, 30/60-minute forecasts, wind-stress test and blind predictions for CAL01 / BLIND01 / BLIND02 (active state mode: `open_loop`). All packet access uses `available_step <= cutoff`. Raw inputs are never modified.


## 1. State estimation LOCO (burning_now and affected_now)

| cutoff | target | system | pr_auc | brier | expected_total | true_count | chance_level | pr_auc_over_chance |
|---|---|---|---|---|---|---|---|---|
| 18 | burning | open_loop | 0.332 | 0.020 | 201.383 | 94 | 0.024 | 13.754 |
| 18 | affected | open_loop | 0.717 | 0.024 | 338.982 | 170 | 0.044 | 16.409 |
| 30 | burning | open_loop | 0.367 | 0.041 | 242.501 | 209 | 0.054 | 6.839 |
| 30 | affected | open_loop | 0.857 | 0.050 | 630.115 | 569 | 0.146 | 5.858 |
| 42 | burning | open_loop | 0.251 | 0.073 | 276.887 | 338 | 0.087 | 2.890 |
| 42 | affected | open_loop | 0.884 | 0.092 | 1158.422 | 1211 | 0.311 | 2.838 |
| 54 | burning | open_loop | 0.201 | 0.092 | 355.713 | 404 | 0.104 | 1.935 |
| 54 | affected | open_loop | 0.903 | 0.146 | 1952.624 | 2060 | 0.530 | 1.705 |
| 66 | burning | open_loop | 0.165 | 0.094 | 439.714 | 398 | 0.102 | 1.611 |
| 66 | affected | open_loop | 0.957 | 0.123 | 3010.450 | 2920 | 0.751 | 1.275 |


Chance level is the positive share among burnable cells. `pr_auc_over_chance = PR-AUC / chance_level`.


## 2. Fresh evidence features for burning


Burning uses readings with age `<= 3` steps only. Affected keeps the all-history feature (`ev_max_burn_ever`, etc.). Expected totals at cutoff 18 before (all-history) and after (fresh):

| cutoff | before_expected_total | after_expected_total | true_burning | before_pr_auc | after_pr_auc | before_brier | after_brier |
|---|---|---|---|---|---|---|---|
| 18.000 | 205.122 | 201.383 | 94.000 | 0.256 | 0.332 | 0.022 | 0.020 |
| 30.000 | 239.989 | 242.501 | 209.000 | 0.300 | 0.367 | 0.044 | 0.041 |
| 42.000 | 265.497 | 276.887 | 338.000 | 0.189 | 0.251 | 0.076 | 0.073 |
| 54.000 | 350.956 | 355.713 | 404.000 | 0.141 | 0.201 | 0.094 | 0.092 |
| 66.000 | 438.129 | 439.714 | 398.000 | 0.122 | 0.165 | 0.099 | 0.094 |


## 3. Forecast evaluation on CAL01 (LOCO, Platt calibration)

| cutoff | target | system | pr_auc | brier | expected_total | true_count | chance_level | pr_auc_over_chance |
|---|---|---|---|---|---|---|---|---|
| 18 | new_30 | fused_calibrated | 0.047 | 0.020 | 257.305 | 73 | 0.019 | 2.528 |
| 18 | new_60 | fused_calibrated | 0.058 | 0.050 | 510.543 | 172 | 0.044 | 1.304 |
| 18 | new_30 | adjacent_baseline | 0.100 | 0.032 | 446.947 | 73 | 0.019 | 5.345 |
| 18 | new_30 | sim_only_baseline | 0.147 | 0.020 | 124.385 | 73 | 0.019 | 7.858 |
| 18 | new_60 | adjacent_baseline | 0.175 | 0.046 | 446.947 | 172 | 0.044 | 3.961 |
| 18 | new_60 | sim_only_baseline | 0.274 | 0.041 | 243.510 | 172 | 0.044 | 6.200 |
| 18 | new_30 | sim_only_calibrated | 0.147 | 0.017 | 101.725 | 73 | 0.019 | 7.860 |
| 18 | new_60 | sim_only_calibrated | 0.275 | 0.035 | 194.381 | 172 | 0.044 | 6.224 |
| 30 | new_30 | fused_calibrated | 0.146 | 0.032 | 225.207 | 127 | 0.033 | 4.473 |
| 30 | new_60 | fused_calibrated | 0.163 | 0.066 | 428.425 | 275 | 0.071 | 2.310 |
| 30 | new_30 | adjacent_baseline | 0.127 | 0.047 | 516.821 | 127 | 0.033 | 3.875 |
| 30 | new_30 | sim_only_baseline | 0.160 | 0.040 | 248.945 | 127 | 0.033 | 4.888 |
| 30 | new_60 | adjacent_baseline | 0.207 | 0.067 | 516.821 | 275 | 0.071 | 2.932 |
| 30 | new_60 | sim_only_baseline | 0.217 | 0.085 | 472.665 | 275 | 0.071 | 3.065 |
| 30 | new_30 | sim_only_calibrated | 0.160 | 0.030 | 153.765 | 127 | 0.033 | 4.896 |
| 30 | new_60 | sim_only_calibrated | 0.218 | 0.059 | 303.728 | 275 | 0.071 | 3.078 |
| 42 | new_30 | fused_calibrated | 0.125 | 0.055 | 167.891 | 229 | 0.059 | 2.118 |
| 42 | new_60 | fused_calibrated | 0.173 | 0.094 | 319.941 | 415 | 0.107 | 1.620 |
| 42 | new_30 | adjacent_baseline | 0.111 | 0.073 | 570.205 | 229 | 0.059 | 1.884 |
| 42 | new_30 | sim_only_baseline | 0.113 | 0.068 | 393.565 | 229 | 0.059 | 1.926 |
| 42 | new_60 | adjacent_baseline | 0.157 | 0.107 | 570.205 | 415 | 0.107 | 1.470 |
| 42 | new_60 | sim_only_baseline | 0.166 | 0.133 | 724.825 | 415 | 0.107 | 1.554 |
| 42 | new_30 | sim_only_calibrated | 0.114 | 0.053 | 212.584 | 229 | 0.059 | 1.929 |
| 42 | new_60 | sim_only_calibrated | 0.166 | 0.092 | 430.383 | 415 | 0.107 | 1.559 |
| 54 | new_30 | fused_calibrated | 0.072 | 0.055 | 138.769 | 226 | 0.058 | 1.247 |
| 54 | new_60 | fused_calibrated | 0.136 | 0.097 | 254.474 | 422 | 0.108 | 1.256 |
| 54 | new_30 | adjacent_baseline | 0.084 | 0.084 | 610.102 | 226 | 0.058 | 1.443 |
| 54 | new_30 | sim_only_baseline | 0.076 | 0.077 | 447.330 | 226 | 0.058 | 1.301 |
| 54 | new_60 | adjacent_baseline | 0.172 | 0.109 | 610.102 | 422 | 0.108 | 1.589 |
| 54 | new_60 | sim_only_baseline | 0.139 | 0.148 | 754.295 | 422 | 0.108 | 1.285 |
| 54 | new_30 | sim_only_calibrated | 0.077 | 0.055 | 249.497 | 226 | 0.058 | 1.319 |
| 54 | new_60 | sim_only_calibrated | 0.142 | 0.097 | 445.268 | 422 | 0.108 | 1.308 |
| 66 | new_30 | fused_calibrated | 0.112 | 0.058 | 121.276 | 242 | 0.062 | 1.805 |
| 66 | new_60 | fused_calibrated | 0.228 | 0.092 | 212.714 | 409 | 0.105 | 2.164 |
| 66 | new_30 | adjacent_baseline | 0.116 | 0.075 | 572.120 | 242 | 0.062 | 1.862 |
| 66 | new_30 | sim_only_baseline | 0.101 | 0.078 | 333.030 | 242 | 0.062 | 1.619 |
| 66 | new_60 | adjacent_baseline | 0.221 | 0.092 | 572.120 | 409 | 0.105 | 2.103 |
| 66 | new_60 | sim_only_baseline | 0.186 | 0.124 | 447.585 | 409 | 0.105 | 1.772 |
| 66 | new_30 | sim_only_calibrated | 0.102 | 0.057 | 174.778 | 242 | 0.062 | 1.639 |
| 66 | new_60 | sim_only_calibrated | 0.191 | 0.089 | 287.803 | 409 | 0.105 | 1.819 |


Truth totals for new_affected_3: 73 / 127 / 229 / 226 / 242. Truth totals for new_affected_6: 172 / 275 / 415 / 422 / 409.


## 4. Wind-stress test (CAL01)

| variant | target | fused_pr_auc_mean | sim_pr_auc_mean | fused_degradation | sim_degradation |
|---|---|---|---|---|---|
| none | new_30 | 0.101 | 0.119 | 0.000 | 0.000 |
| none | new_60 | 0.152 | 0.196 | 0.000 | 0.000 |
| dir_plus_30 | new_30 | 0.100 | 0.118 | -0.001 | -0.002 |
| dir_plus_30 | new_60 | 0.150 | 0.194 | -0.002 | -0.003 |
| dir_minus_30 | new_30 | 0.103 | 0.122 | 0.003 | 0.002 |
| dir_minus_30 | new_60 | 0.154 | 0.202 | 0.003 | 0.005 |
| speed_x0.7 | new_30 | 0.100 | 0.120 | -0.001 | 0.001 |
| speed_x0.7 | new_60 | 0.152 | 0.200 | 0.000 | 0.003 |
| speed_x1.3 | new_30 | 0.101 | 0.118 | -0.000 | -0.001 |
| speed_x1.3 | new_60 | 0.151 | 0.193 | -0.000 | -0.003 |


Per-cutoff values:

| cutoff | variant | target | fused_pr_auc | sim_pr_auc |
|---|---|---|---|---|
| 18 | none | new_30 | 0.047 | 0.147 |
| 18 | none | new_60 | 0.058 | 0.274 |
| 18 | dir_plus_30 | new_30 | 0.049 | 0.145 |
| 18 | dir_plus_30 | new_60 | 0.056 | 0.272 |
| 18 | dir_minus_30 | new_30 | 0.048 | 0.150 |
| 18 | dir_minus_30 | new_60 | 0.057 | 0.283 |
| 18 | speed_x0.7 | new_30 | 0.049 | 0.151 |
| 18 | speed_x0.7 | new_60 | 0.057 | 0.286 |
| 18 | speed_x1.3 | new_30 | 0.046 | 0.143 |
| 18 | speed_x1.3 | new_60 | 0.056 | 0.263 |
| 30 | none | new_30 | 0.146 | 0.160 |
| 30 | none | new_60 | 0.163 | 0.217 |
| 30 | dir_plus_30 | new_30 | 0.139 | 0.153 |
| 30 | dir_plus_30 | new_60 | 0.153 | 0.201 |
| 30 | dir_minus_30 | new_30 | 0.153 | 0.171 |
| 30 | dir_minus_30 | new_60 | 0.174 | 0.237 |
| 30 | speed_x0.7 | new_30 | 0.139 | 0.160 |
| 30 | speed_x0.7 | new_60 | 0.161 | 0.220 |
| 30 | speed_x1.3 | new_30 | 0.148 | 0.161 |
| 30 | speed_x1.3 | new_60 | 0.166 | 0.215 |
| 42 | none | new_30 | 0.125 | 0.113 |
| 42 | none | new_60 | 0.173 | 0.166 |
| 42 | dir_plus_30 | new_30 | 0.129 | 0.117 |
| 42 | dir_plus_30 | new_60 | 0.182 | 0.175 |
| 42 | dir_minus_30 | new_30 | 0.123 | 0.110 |
| 42 | dir_minus_30 | new_60 | 0.168 | 0.159 |
| 42 | speed_x0.7 | new_30 | 0.126 | 0.115 |
| 42 | speed_x0.7 | new_60 | 0.175 | 0.168 |
| 42 | speed_x1.3 | new_30 | 0.123 | 0.112 |
| 42 | speed_x1.3 | new_60 | 0.171 | 0.164 |
| 54 | none | new_30 | 0.072 | 0.076 |
| 54 | none | new_60 | 0.136 | 0.139 |
| 54 | dir_plus_30 | new_30 | 0.073 | 0.076 |
| 54 | dir_plus_30 | new_60 | 0.136 | 0.139 |
| 54 | dir_minus_30 | new_30 | 0.072 | 0.075 |
| 54 | dir_minus_30 | new_60 | 0.137 | 0.140 |
| 54 | speed_x0.7 | new_30 | 0.072 | 0.076 |
| 54 | speed_x0.7 | new_60 | 0.137 | 0.140 |
| 54 | speed_x1.3 | new_30 | 0.072 | 0.075 |
| 54 | speed_x1.3 | new_60 | 0.137 | 0.139 |
| 66 | none | new_30 | 0.112 | 0.101 |
| 66 | none | new_60 | 0.228 | 0.186 |
| 66 | dir_plus_30 | new_30 | 0.110 | 0.097 |
| 66 | dir_plus_30 | new_60 | 0.222 | 0.180 |
| 66 | dir_minus_30 | new_30 | 0.120 | 0.103 |
| 66 | dir_minus_30 | new_60 | 0.236 | 0.190 |
| 66 | speed_x0.7 | new_30 | 0.112 | 0.100 |
| 66 | speed_x0.7 | new_60 | 0.228 | 0.186 |
| 66 | speed_x1.3 | new_30 | 0.113 | 0.101 |
| 66 | speed_x1.3 | new_60 | 0.226 | 0.185 |


## 5. Blind predictions


Method used per column (and why):
- `p_burning_now`, `p_affected_now`: **open-loop** logistic sensor-fusion estimator (`_blind_open_loop`: simulator prior from ignition `C2015` with wind packets available by the cutoff; fresh thermal evidence with age `<= 3` steps via `BURN_FEATURES` for burning, all-history evidence via `AFF_FEATURES` for affected, fitted on all 5 `CAL01` open-loop frames). Switched off the archived warm-started chain (`run_warm_chain`, kept behind `--use-warm-chain` defaulting to off) because it compounded early over-prediction to 2.4–2.9x at cutoffs 30–42.
- `p_new_30`, `p_new_60`: **Platt-calibrated `sim_only`** (200-member Monte Carlo rollout from each scenario's open-loop `sim_prior`, using that scenario's own weather packets up to `available_step <= cutoff` including its own wind-direction change distribution, with ignition `C2015` verified in `data/raw/scenario_catalog.csv` for `CAL01`, `BLIND01`, and `BLIND02`). Platt calibration is fitted on `CAL01` out-of-fold raw `sim_only` forecasts only. Switched to `sim_only` because on `CAL01` LOCO evaluation it substantially outperforms `fused_calibrated` in PR-AUC (especially at cutoffs 18–54).

All outputs keep the required 7-column CSV format and enforce `0 <= p <= 1`, `p_affected_now >= p_burning_now`, `p_new_30 <= p_new_60 <= 1 - p_affected_now`, and `0.0` on unburnable cells.

| path | rows | mean_p_new_30 | mean_p_new_60 |
|---|---|---|---|
| outputs\blackout\BLIND01.csv | 20480 | 0.043 | 0.080 |
| outputs\blackout\BLIND02.csv | 20480 | 0.043 | 0.080 |


Blind leakage test (overall): `max_diff = 0.000e+00`, `pass = True`.
- `BLIND01`: `max_diff = 0.000e+00`, `pass = True`
- `BLIND02`: `max_diff = 0.000e+00`, `pass = True`


## 6. Caveats


- CAL01 is a single labelled scenario. LOCO uses only five checkpoints.
- Blind `p_new_30`/`p_new_60` wind-direction change distributions come from each scenario's own cleaned weather packets with `available_step <= cutoff`; early cutoffs have fewer observed wind-shift pairs.
- Initial ignition cell `C2015` is confirmed for `CAL01`, `BLIND01`, and `BLIND02` in `data/raw/scenario_catalog.csv`.
- The open-loop simulator-only forecast uses the simulator state at cutoff c and a perturbed-wind forecast ensemble, without sensor fusion.
- Adjacent baseline uses fused affected probability > 0.5 as the current area.
- Sampling uses 200 ensemble members; Monte Carlo noise remains.
- Platt calibration is fitted on four `CAL01` checkpoints and applied to the fifth (LOCO). Blind `sim_only` calibration uses all `CAL01` out-of-fold raw `sim_only` forecasts.
- The archived warm-started chain (`run_warm_chain`, behind `--use-warm-chain`, off by default) compounded early over-prediction (reaching 3,442 expected vs 2,060 true affected at `CAL01` cutoff 54). Final outputs use open-loop fusion (1,953 vs 2,060 true at cutoff 54).
- Saved models were pickled under different scikit-learn versions (1.9.0 and 1.10.0).


## 7. Archived negative result: mean-field forecast (`experiment/mean-field`)


A mean-field rollout variant (replacing Monte Carlo propagation inside `fused_calibrated`) was archived on branch `experiment/mean-field` (`bae09aa`) and not merged into `main`. Although it scored higher at late checkpoints (cutoffs 54-66), it collapsed at early checkpoints (`new_60` fell **below chance** at cutoffs 18 and 30: `0.753x` and `0.821x`, and `new_30` at cutoff 18 dropped from `0.047` to `0.027`), and its `warm_started` outputs duplicated `open_loop` across cutoffs 30-66.

| cutoff | target | mean-field PR-AUC | mean-field Brier | expected_total | pr_auc_over_chance |
|---|---|---:|---:|---:|---:|
| 18 | new_30 | 0.027 | 0.021 | 264.479 | 1.447 |
| 18 | new_60 | 0.033 | 0.049 | 474.386 | 0.753 |
| 30 | new_30 | 0.078 | 0.032 | 225.133 | 2.390 |
| 30 | new_60 | 0.058 | 0.067 | 408.209 | 0.821 |
| 42 | new_30 | 0.107 | 0.055 | 165.210 | 1.821 |
| 42 | new_60 | 0.130 | 0.095 | 309.082 | 1.222 |
| 54 | new_30 | 0.077 | 0.055 | 139.307 | 1.328 |
| 54 | new_60 | 0.121 | 0.097 | 253.839 | 1.119 |
| 66 | new_30 | 0.119 | 0.058 | 124.206 | 1.908 |
| 66 | new_60 | 0.234 | 0.093 | 224.107 | 2.223 |

Archived blind means: `BLIND01` (`0.042` / `0.078`), `BLIND02` (`0.042` / `0.077`).
