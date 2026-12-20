# Wildfire risk model report

## Data source

- Active data.source: `synthetic`
- Data folder: `data/processed/synthetic`

## Model selection (spatial cross-validation)

Models are compared with 5-fold spatial cross-validation. Spatial blocks are held out per fold, so nearby cells are not shared between train and validation. Primary metric: `pr_auc_mean` (mean PR-AUC). Tiebreaker: `roc_auc_mean` (mean ROC-AUC). The test set is used only for the final report.

| Model | PR-AUC mean | PR-AUC std | ROC-AUC mean | ROC-AUC std | Brier mean | Recall mean | F1 mean |
|---|---|---|---|---|---|---|---|
| logistic_regression | 0.4209 | 0.0536 | 0.8808 | 0.0185 | 0.1445 | 0.8174 | 0.4367 |
| random_forest | 0.4792 | 0.0383 | 0.8881 | 0.0132 | 0.0836 | 0.6087 | 0.5160 |
| xgboost | 0.4509 | 0.0373 | 0.8798 | 0.0134 | 0.0785 | 0.4869 | 0.4895 |

Selected model: **random_forest**

## Final test-set report (not used for selection)

| Model | ROC-AUC | PR-AUC | Recall | F1 |
|---|---|---|---|---|
| logistic_regression | 0.8769 | 0.4252 | 0.8018 | 0.4734 |
| random_forest | 0.8841 | 0.5173 | 0.5856 | 0.5285 |
| xgboost | 0.8758 | 0.4871 | 0.4775 | 0.4977 |

## Calibration (model, method and threshold chosen on validation)

- Model: random_forest
- Method: isotonic (lowest validation Brier score)
- Decision threshold: 0.2800 (f1 on validation)

| Split | ROC-AUC | PR-AUC | Brier | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| validation | 0.8757 | 0.4338 | 0.0753 | 0.4653 | 0.5732 | 0.5137 |
| test (once) | 0.8769 | 0.5076 | 0.0724 | 0.5000 | 0.5766 | 0.5356 |

## Ablation: burning_neighbors_frac

See `docs/ablation_burning_neighbors.md` for the with/without comparison. `burning_neighbors_frac` leaks the target (neighbour labels at the same time step), so it is off by default (`features.use_burning_neighbors: false`). A legitimate version would use the simulator's fire state at time t to predict ignition at time t+1.

## Base-rate check: risk map mean vs training fire rate

- Mean of `models/risk_map.npy`: 0.1988
- Fire rate in training data: 0.0999
- Ratio: 1.99 (warn if outside 0.50 to 2.00)
- Warning raised: no

## How the optimiser should use the risk map

The risk map is a calibrated probability *on the training distribution*. The prediction grid is synthetic (fixed July weather, no fire history), so the map mean can differ from the training fire rate.

- If the base-rate check **passes** (ratio between 0.5 and 2), the raw value can be read as a risk probability for the training-like conditions, and also used as a ranking score.
- If the base-rate check **warns** (ratio above 2 or below 0.5), do **not** use the raw probability as an expected fire frequency or expected burned area. Use the map as a **rank** instead: pick the top-k share of cells, or normalise to quantiles, so the optimiser only relies on the relative ordering of cells.
- In both cases the relative ordering is the part that transfers best to the simulator. The raw probability is only as good as the base rate and the calibration data; re-check the base rate when real historical fire data arrives.

