# Ablation: burning_neighbors_frac

Same spatial train/test split and random seeds for both versions. Scores are test-set ROC-AUC, PR-AUC and Brier score (lower Brier is better).

| Version | Model | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|---|
| with burning_neighbors_frac | logistic_regression | 0.8789 | 0.4342 | 0.1435 |
| with burning_neighbors_frac | random_forest | 0.8829 | 0.5252 | 0.0840 |
| with burning_neighbors_frac | xgboost | 0.8782 | 0.5151 | 0.0818 |
| without burning_neighbors_frac | logistic_regression | 0.8769 | 0.4252 | 0.1449 |
| without burning_neighbors_frac | random_forest | 0.8841 | 0.5173 | 0.0846 |
| without burning_neighbors_frac | xgboost | 0.8758 | 0.4871 | 0.0818 |

## Difference (with - without)

| Model | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|
| logistic_regression | +0.0020 | +0.0091 | -0.0014 |
| random_forest | -0.0011 | +0.0079 | -0.0005 |
| xgboost | +0.0023 | +0.0280 | -0.0000 |

## Note on a legitimate version

`burning_neighbors_frac` is built from the fire labels of neighbouring cells at the same time step as the target. This leaks the target, so it is off by default (`features.use_burning_neighbors: false`).

A legitimate version would use the simulator's fire state at time t to predict ignition at time t+1. At prediction time the previous fire state is known, so it does not leak the future target. That feature must be built from the simulator state, not from the label of the current time step.

