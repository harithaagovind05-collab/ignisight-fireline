# Spread-probability model report

## Data

- Source: provided `data/raw/core_reference/historical_transitions.csv`
- Cleaned with `src/core/load_core.py::clean_transitions()`
- Rows after cleaning: 12,000 (120 duplicates removed from 12,120)
- Scenarios (groups): 120
- Base rate (ignition in next 10-minute step): 0.1967
- Missing moisture values: 300, imputed with training median 0.277

## Features

- fuel_density
- moisture
- slope_deg (positive = target uphill)
- wind_toward_target_ms (positive = wind toward target)
- distance_m

## Model comparison (5-fold GroupKFold by scenario_id)

| Model | ROC-AUC (mean +/- std) | PR-AUC (mean +/- std) | Brier (mean +/- std) |
|---|---|---|---|
| Logistic regression | 0.8323 +/- 0.0039 | 0.5775 +/- 0.0100 | 0.1164 +/- 0.0010 |
| HistGradientBoosting | 0.8070 +/- 0.0056 | 0.5287 +/- 0.0092 | 0.1255 +/- 0.0011 |

No ROC-AUC is above 0.95, so no leakage was detected.

## Chosen model

Logistic regression, chosen by higher mean cross-validated PR-AUC
(0.5775 vs 0.5287). The difference (0.0488) is larger than the fold
standard deviations (0.0100 and 0.0092), so it is not within noise.
The simpler model is also better calibrated, so no calibration step was
applied.

## Calibration / reliability

Out-of-fold reliability (logistic regression) shows small gaps between
predicted and observed rates in every quantile bin (largest gap about
-0.028). The model is treated as adequately calibrated.

## Confusion matrix at threshold chosen on validation folds

Threshold = 0.31 (maximises F1 on out-of-fold predictions).

```
[[8317, 1323],
 [ 924, 1436]]
```

Precision = 0.5205, recall = 0.6085, F1 = 0.5610.

## Logistic coefficients (plain language)

Raw coefficient (change in log-odds per unit):

- fuel_density: +3.116 per 1.0 (odds multiplier 22.55 per unit; about 1.37 per +0.1)
- moisture: -5.166 per 1.0 (odds multiplier 0.0057 per unit; about 0.60 per +0.1)
- slope_deg: +0.0455 per degree (odds multiplier 1.047 per degree; about 1.58 per +10 degrees)
- wind_toward_target_ms: +0.1224 per m/s (odds multiplier 1.130 per m/s)
- distance_m: -0.00888 per metre (odds multiplier 0.991 per metre)

## Feature importance (chosen logistic regression)

Standardised importance = |raw coefficient| x training feature std (single
scaling). This equals the absolute scaler-space coefficient, so it is not
scaled twice. The export uses the saved model's own StandardScaler scale for
every feature, including `distance_m`, so no feature is scaled differently.

Permutation importance = mean PR-AUC drop with 5-fold GroupKFold by
`scenario_id`, 20 repeats. The model is fit on the four train folds and
features are permuted on the held-out fold.

| Feature | Training std | Raw coefficient | |coef| x std | Permutation importance (PR-AUC drop) |
|---|---|---|---|---|
| fuel_density | 0.2741 | +3.1157 | 0.8540 | 0.1663 |
| wind_toward_target_ms | 6.8910 | +0.1224 | 0.8432 | 0.1674 |
| slope_deg | 17.3286 | +0.0455 | 0.7893 | 0.1481 |
| moisture | 0.1283 | -5.1662 | 0.6629 | 0.1085 |
| distance_m | 20.7098 | -0.00888 | 0.1839 | 0.0100 |

## Limits

- 12,000 rows from 120 scenarios; no independent test set beyond grouped CV.
- No ignition-source effects are modelled.
- Only one burning neighbour is assumed; multiple-ignition interactions are not represented.
- Missing moisture is imputed with a single median value.
- The model is a statistical fit to the provided transitions; it is not a physical fire model.


## Why raw coefficients mislead

The raw logistic coefficients are per unit of each feature. Features have very
different scales (e.g. wind in m/s vs. distance in metres vs. moisture 0-1),
so a small raw coefficient can still matter a lot. For example, slope has a
raw coefficient of only 0.0455 per degree, but its training std is 17.3
degrees, so its standardised importance is 0.789. Distance has a raw
coefficient of -0.00888 per metre, but its training std is 20.7 m, so its
standardised importance is 0.184. Standardised importance (`|coef| x feature
std`) shows wind_toward_target_ms (0.843) and slope_deg (0.789) are among the
most important predictors, and wind is no longer negligible.

Reproduced under scikit-learn 1.5.0 / NumPy 1.26: ROC-AUC 0.8324, PR-AUC 0.5766, Brier 0.1164, precision 0.5203, recall 0.6068, cm [[8320,1320],[928,1432]]. Fold assignment depends on the scikit-learn version; dashboard numbers come from scikit-learn 1.10.
