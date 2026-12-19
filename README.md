# Summit Expedition — Wildfire Risk ML Pipeline

Wildfire risk model and prediction interface for the simulation.

## Setup

```bash
python -m venv venv
venv\Scripts\activate          # PowerShell: .\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Tunable values live in `config.yaml`. The pipeline works on synthetic data by
default (`data.source: "synthetic"`).

## ML outputs and interface

### Output files

| File | Shape | Dtype | Content |
|---|---|---|---|
| `models/risk_map.npy` | (64, 64) | float32 | Calibrated fire risk probability per cell |
| `models/vulnerability_map.npy` | (64, 64) | float32 | `normalised(risk x (1 + downwind_exposure))` in [0, 1] |
| `models/spread_prior.npy` | (8, 64, 64) | float32 | One 10-minute spread step to each of 8 neighbours, in [0, 1]. Axis 0 order: N, NE, E, SE, S, SW, W, NW |
| `models/<model>.joblib` | — | — | Trained models (plain) |
| `models/<model>_calibrated.joblib` | — | — | Calibrated model used by `predict.py` and the API |
| `models/scaler.joblib` | — | — | Feature scaler for logistic regression |
| `models/feature_importance.csv` | — | — | Feature importance table for the selected model |
| `docs/training_results.json` | — | — | Spatial-CV table, selected model, test report |
| `docs/calibration_results.json` | — | — | Calibration methods compared, chosen method, threshold, validation/test metrics |
| `docs/leakage_results.json` | — | — | Leakage check report |
| `docs/ablation_burning_neighbors.md` | — | — | With/without `burning_neighbors_frac` ablation table |
| `docs/model_report.md` | — | — | Model selection, calibration, base-rate check, optimiser note |
| `docs/risk_map.png` | — | — | Risk map plot |
| `docs/vulnerability_map.png` | — | — | Vulnerability map plot |
| `docs/reliability_plot.png` | — | — | Calibration reliability diagram |
| `docs/threshold_analysis.png` | — | — | Decision threshold analysis |
| `docs/feature_importance.png` | — | — | Feature importance plot |
| `docs/model_comparison.png` | — | — | Model comparison plot |

### Re-callable interface

`src/ml/api.py` gives the simulator one function:

```python
from src.ml.api import predict_all

out = predict_all(features_or_layers, weather)
# out['risk_map']           -> float32 (64, 64)
# out['vulnerability_map']  -> float32 (64, 64)
# out['spread_prior']       -> float32 (8, 64, 64)
```

`features_or_layers` is either the engineered 64x64 grid DataFrame or a dict of
2D layers (`risk_map`, `vegetation`, `elevation`/`slope`, `wind_u`, `wind_v`,
optional `moisture`). `weather` can override `wind_u`, `wind_v`, `wind_speed`,
`wind_direction`, `temperature`, `humidity`, `moisture`. The model is loaded
once and cached, so a call after a wind change does not read joblib files again.

### Regenerate everything

```bash
python -m src.ml.run_pipeline          # all steps: clean, features, leakage, train, calibrate, predict, plot
```

Other commands:

```bash
python -m src.ml.run_pipeline --steps predict    # reuse saved intermediates/models
python -m src.ml.ablation                        # burning_neighbors_frac ablation table
python -m src.ml.api                             # time predict_all on the 64x64 grid
python -m pytest tests -q                        # run the tests
```

A subset of steps is safe: skipped steps load their saved outputs from
`data/processed/`, `models/` and `docs/`.

## Notes

- `burning_neighbors_frac` leaks the target (it uses neighbour labels at the
  same time step), so it is off by default (`features.use_burning_neighbors:
  false`). See `docs/ablation_burning_neighbors.md`.
- `spread_prior` coefficients are placeholders and must be calibrated on real
  historical fires when the core datasets arrive.
- Model selection uses 5-fold spatial cross-validation (mean PR-AUC, ROC-AUC
  tiebreaker). The test set is used only for the final report.
