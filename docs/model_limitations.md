# Model limitations

- **Spread-probability model:** the spread-probability model (`models/spread_model.joblib`) is trained on the provided CORE historical transitions (`data/raw/core_reference/historical_transitions.csv`, cleaned with `src/core/load_core.py::clean_transitions()`), not on synthetic data. See `docs/spread_model_report.md`, `docs/fire_sim_report.md`, `docs/risk_map.md`, and `docs/core_cleaning_log.md`. The older risk model is a **Standalone demo on synthetic data (`src/ml/run_pipeline.py`), not the pipeline behind the dashboard**, with its cleaning log in `docs/data_issues_log.md`.
- **No Nilgiris labels:** there are **no fire labels for the Nilgiris test area**. Nothing in the training data comes from Nilgiris fires. `platform/data/processed/model_metrics.json` records `data_source: "provided core historical_transitions.csv"`.
- **Metrics only cover the training distribution:** `platform/data/processed/model_metrics.json` now reports the spread-probability model trained on the provided transitions (ROC-AUC 0.8323, PR-AUC 0.5775, Brier 0.1164, threshold 0.31, confusion matrix `[[8317, 1323], [924, 1436]]`). These numbers come from 5-fold GroupKFold by scenario_id on 12,000 rows and do not show performance on Nilgiris or on any real fire data.
- **Current dashboard risk map:** `platform/data/processed/risk_map.npy` is a **Monte Carlo burn probability from the calibrated simulator using the trained spread model** (not a heuristic index). See `docs/risk_map.md`, `docs/spread_model_report.md`, `docs/fire_sim_report.md`, and `docs/core_cleaning_log.md`.
- **Legacy `risk.source: model` option:** **Standalone demo on synthetic data (`src/ml/run_pipeline.py`), not the pipeline behind the dashboard.** The calibrated `random_forest` model was trained only on synthetic data and has no Nilgiris validation. See the four real-data documents above for the dashboard pipeline.
- **Other layers are simplified:** `moisture.npy` is a uniform time-mean moisture proxy placeholder (no spatial variation; value 0.591913). `spread_prior` coefficients are placeholders. Weather is one value per step for the whole grid. The fireline `aspect` layer is computed but the current fireline spread rule does not use it.
- **Feature importance:** `feature_importance` and `feature_importance_standardised` in `platform/data/processed/model_metrics.json` are the single-scaled standardised importance (`|raw coef| x training std`) of the chosen spread-probability logistic regression on the five CORE transition features. `feature_importance_permutation` is the grouped-CV PR-AUC drop (5-fold GroupKFold by scenario_id, 20 repeats). They describe that model only.

## Fire simulator calibration (single labelled scenario, CAL01) limitations

- Calibration (single labelled scenario, CAL01) only.
- **`fire_sim` (Blackout simulator):** three parameters calibrated on cutoffs 18/30/42 and checked on 54/66; single scenario, so calibration, not independent validation.
- **`fireline_fitted` (dashboard engine):** two parameters tuned on CAL01 cutoffs 18/30/42 and checked on 54/66; the base burn duration was set earlier using all checkpoints; single scenario, so calibration, not validation. (Logistic coefficients were fitted on `historical_transitions.csv` only, independent of `CAL01`.)
- Both simulators use the same fit/hold-out split (`18/30/42` fit, `54/66` held out), with held-out errors: `fireline` `+0.9% / -3.0%`, `fire_sim` `+1.5% / +5.0%`.
- The two simulators use different wind scales (`0.9` vs `0.5`) and burn durations (`burn_steps=4` with slope `0.015`/step vs `K=5`), and were fitted separately.
- Grid orientation inferred from data (+row north, +col east), not documented by organisers.
- ROC-AUC of P(affected_now) drops below 0.85 at cutoffs 54 (0.848) and 66 (0.797).
- Truth vs sim centroid shift exceeds 3 cells at cutoffs 30-54.
- Statistical spread model, not a physical fire model.
