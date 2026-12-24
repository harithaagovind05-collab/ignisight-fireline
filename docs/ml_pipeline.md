# Root ML pipeline notes

These notes preserve information removed from the root `README.md`.
They describe the root-level ML pipeline and its relation to the rest of
the repository.

## Problem and fixed constraints

Wildfire spread depends on terrain, vegetation, moisture, wind and weather.
Given multi-source (and deliberately messy) datasets, we must clean and
integrate them, predict ignition and vulnerable regions, simulate
propagation with physics-style rules, coordinate firefighting units that
have speed, capacity and cooldown limits, allocate scarce resources
intelligently, visualise everything interactively, and quantify the
improvement over a baseline.

Fixed constraints: 64 x 64 grid, 100 m per cell, 10-minute simulation
step, limited resources, core datasets mandatory, core simulation must run
without internet, software only.

## System overview

```
RAW DATA (core + supplementary)
   |
   v
[1] Data layer      clean -> features -> 64x64 layers
   |
   v
[2] ML layer        risk_map | vulnerability_map | spread_prior
   |
   v
[3] Fire simulator  <---- state / actions ---->  [4] Agents + optimiser
   |                                                   |
   +---------------------------+-----------------------+
                               v
[5] Evaluation   same seeds, many runs, baseline vs optimised
                               v
[6] Dashboard    interactive map, controls, comparison charts
```

| Block | Purpose | Status |
|---|---|---|
| 1. Data layer | Cleaning, integration, feature engineering, issue log | done (`docs/core_cleaning_log.md`; standalone demo on synthetic data in `src/ml/run_pipeline.py`, not the pipeline behind the dashboard) |
| 2. ML layer | Trained spread model, calibrated simulator risk map | done (`docs/spread_model_report.md`, `docs/fire_sim_report.md`, `docs/risk_map.md`; standalone demo on synthetic data in `src/ml/run_pipeline.py`, not the pipeline behind the dashboard) |
| 3. Fire simulator | Vectorised cellular automaton, 10-minute steps, seeded randomness | in progress |
| 4. Agents + optimiser | Units, cooldowns, assignment, firebreaks, replanning | in progress |
| 5. Evaluation | Burned area, containment time, resources, travel distance | planned |
| 6. Dashboard | Streamlit interface | in progress |

## Getting the data

The organiser datasets are not committed. Never commit `data/raw/`.

1. Extract the organisers' zip into `data/raw/`.
2. From the repository root, rebuild every platform handover file from
   `data/raw` and `data/processed/core`:

```powershell
python -m src.core.export_platform_layers
```

This writes the four base layers (`elevation.npy`, `slope.npy`,
`vegetation.npy`, `moisture.npy`), `risk_map.npy`,
`risk_map_c2015.npy`, `arrival_time_c2015.npy` and `model_metrics.json`
under `platform/data/processed/`. All spatial layers use engine
orientation (row 0 = north). Simulator parameters are read from
`models/fire_sim_params.json`.

Status: command exists in the repo; not verified in this environment.

## Root ML commands

```powershell
python verify_setup.py                 # checks that all libraries import
python -m src.ml.run_pipeline          # raw data -> models -> ML output arrays
python -m src.ml.api                   # prints the three outputs and timing
pytest -q                              # project test suite (pytest.ini: testpaths = tests)
streamlit run app/main.py              # dashboard at http://localhost:8501
```

```powershell
python -m src.ml.public_outputs --scenario windy_dry
python -m src.ml.public_outputs
python -m src.data.export_for_fireline
```

Status: `python -m src.ml.run_pipeline` was verified to exit 0 in a
temporary copy with Python 3.12 and the core dependencies installed.
`verify_setup.py` fails in this environment because optional modules are
missing. The other commands were not run.

## Repository layout

```
ignisight-fireline/
|-- config.yaml            all tunable values and the random seed
|-- requirements.txt
|-- verify_setup.py
|-- app/main.py            Streamlit dashboard
|-- platform/              platform dashboard, mock pipeline, real adapters and contract checker (own venv and requirements.txt)
|-- data/
|   |-- raw/               provided datasets (not committed)
|   `-- processed/         cleaned data and 64x64 layers
|-- src/
|   |-- ml/                data cleaning, features, training, calibration,
|   |                      prediction, vulnerability, spread prior, api
|   |-- sim/               grid and fire-spread engine         (in progress)
|   |-- agents/            units, strategies, optimiser        (in progress)
|   `-- eval/              metrics and experiments             (planned)
|-- models/                trained models and output arrays
|-- docs/                  data issue log, model report, plots, AI usage log
`-- tests/                 pytest tests
```

## Data contract

- Grid: 64 x 64, 100 m per cell, 10 minutes per step.
- Spatial layers are `float32` arrays of shape `(64, 64)`: `elevation`,
  `slope`, `vegetation`, `moisture`, `wind_u`, `wind_v`.
- Orientation: spatial layers in `data/processed/public/` use row 0 =
  north (row 63 = south), column 0 = west, east = +col.
- Plots: `docs/public_layers.png`, `docs/public_outputs.png` and
  `docs/worldcover_source.png` draw all 64x64 layers with `origin='upper'`
  and `extent=[0, 6.4, 0, 6.4]`, so row 0 (north) is at the top. Wind
  arrows point toward where the wind blows.
- Time-varying weather: shape `(T, 64, 64)`, or `(T,)` when uniform
  over the grid.
- Fire state codes: `0` unburnt, `1` burning, `2` burnt, `3`
  firebreak/protected.
- Every tunable number lives in `config.yaml`. Every random call uses
  the seed from `config.yaml`.
- The core simulation never needs the internet.

Conventions to confirm once the real datasets arrive (and then record
here):
- Wind: whether `wind_u` / `wind_v` mean the direction the wind blows
  toward or comes from. Datasets usually give the direction it comes
  from; convert once, in the data layer.
- Neighbour order for `spread_prior` (axis 0): N, NE, E, SE, S, SW, W,
  NW. The exact `(dy, dx)` pairs are defined in
  `src/ml/spread_prior.py`. Use the same order in the simulator.

## ML outputs and interface

Regenerate everything with:

```powershell
python -m src.ml.run_pipeline
```

| Output | File | Shape / dtype | Meaning |
|---|---|---|---|
| Risk map | `models/risk_map.npy` | (64, 64) float32, 0 to 1 | Calibrated ignition probability per cell |
| Vulnerability map | `models/vulnerability_map.npy` | (64, 64) float32, 0 to 1 | Risk weighted by downwind fuel exposure; target priority for the optimiser |
| Spread prior | `models/spread_prior.npy` | (8, 64, 64) float32 | Probability that a burning cell ignites each of its 8 neighbours in one 10-minute step |

Re-callable interface for the simulator (recomputes quickly when wind
changes):

```python
from src.ml.api import predict_all
out = predict_all(layers_or_dataframe, weather)
# out["risk_map"], out["vulnerability_map"], out["spread_prior"]
```

Notes for consumers:
- The risk map is calibrated on the training table, which is a different
  population from the full grid. The optimiser should use ranks or
  percentiles of the map, not raw probabilities.
- Recompute with `predict_all` only when the wind changes by more than a
  set threshold, and cache the result.
- `spread_prior` coefficients (in `config.yaml` under `spread_prior`)
  are placeholders until calibrated on the provided historical fires.

Public test-area outputs (Nilgiris, `data/processed/public/`):

```powershell
python -m src.ml.public_outputs --scenario windy_dry
python -m src.ml.public_outputs
```

- `build_public_outputs(scenario_name_or_weather, step)` returns
  `risk_map`, `vulnerability_map` and `spread_prior` for one 10-minute
  step.
- The risk source is set by `risk.source` in `config.yaml`.
- Per-scenario static files live in
  `data/processed/public/outputs/<scenario>/`.
- Cells with `vegetation == 0` are non-burnable.

Fireline-ready exports (row 0 = north):

```powershell
python -m src.data.export_for_fireline
```

- Writes `data/processed/public/fireline_inputs/`.
- Orientation: exported files are row 0 = north.
- `fuel_class.npy` (int8) is mapped from ESA WorldCover 2021.
- `aspect.npy` (float32) is the downslope direction.
- `moisture.npy` is the time-mean moisture proxy.
- `fireline_inputs/meta.json` records orientation, units, dtype, source,
  fuel-class fractions and the aspect convention.

## ML pipeline details

1. Cleaning (`clean_data.py`): missing values, duplicate rows, unit
   conversions, mixed formats. Every fix is appended to
   `docs/data_issues_log.md`.
2. Features (`features.py`): slope from elevation, wind u/v components,
   dryness index, vegetation density, interactions, temporal features.
   The feature `burning_neighbors_frac` is off by default
   (`features.use_burning_neighbors: false`).
3. Training (`train.py`): logistic regression, random forest, XGBoost,
   with class weights, a spatial train/test split, and 5-fold spatial
   cross-validation.
4. Leakage check (`leakage_check.py`): flags target-derived features,
   high correlation and high single-feature ROC-AUC.
5. Calibration (`calibration.py`): sigmoid vs isotonic compared on a
   spatial validation split.
6. Prediction (`predict.py`): risk map plus a base-rate check against
   the training fire rate.
7. Vulnerability and spread prior (`vulnerability.py`,
   `spread_prior.py`): vectorised with NumPy and SciPy.

Reports: `docs/model_report.md`, `docs/training_results.json`,
`docs/calibration_results.json`, plots in `docs/`.

## Simulation and optimisation design

Per 10-minute step:
1. Update weather (wind, moisture).
2. Recompute risk, vulnerability and spread prior if conditions changed.
3. Optimiser assigns each available unit a target and an action.
4. Units move, then suppress fire or build a firebreak, then enter
   cooldown.
5. Fire spreads using `spread_prior` and a seeded random draw.
6. Record burned area, burning cells, unit positions, distance
   travelled, resources used.
7. Stop when nothing is burning (containment time) or the scenario ends.

Strategies compared (identical start conditions and seeds):
1. No action
2. Baseline: each unit goes to the nearest burning cell
3. Risk-priority: units target high-vulnerability cells ahead of the
   fire front
4. Risk-priority plus firebreaks
5. Adaptive (optional): Monte Carlo burn probabilities and replanning
   on wind shifts

Metrics: total burned area, containment time, resource consumption,
total unit travel distance.

## Reproducibility

- Fixed seeds from `config.yaml`.
- One command per component (see Root ML commands).
- Pinned `requirements.txt`.
- Before submission, test on a fresh clone: new folder, new venv,
  install, run the commands above.

## Assumptions and limitations

- **Standalone demo on synthetic data (`src/ml/run_pipeline.py`), not the pipeline behind the dashboard.** For the real-data pipeline behind the dashboard, see `docs/spread_model_report.md`, `docs/fire_sim_report.md`, `docs/risk_map.md`, and `docs/core_cleaning_log.md`.
- The legacy spread formula is a simplified physics-style model, not a full
  Rothermel implementation; the dashboard uses the CORE-fitted spread model
  (`docs/spread_model_report.md`, `docs/fire_sim_report.md`).
- The current dashboard `risk_map.npy` is a **Monte Carlo burn probability from the calibrated simulator using the trained spread model** (see `docs/risk_map.md`); the legacy tabular risk model in `src/ml/run_pipeline.py` is a standalone demo on synthetic data, not the pipeline behind the dashboard.
- Units move at constant speed and cannot cross active fire.
- Add further assumptions here as they are made.

## Team

| Role | Owner | Responsibility |
|---|---|---|
| ML and Data Lead | Harithaa | Cleaning, features, risk models, validation, ML outputs |
| Simulation Engineer | Harshitha | Grid engine, spread rules, weather dynamics |
| Agents and Optimisation Lead | Isaac Daniel | Units, strategies, metrics, experiments |
| Frontend, Integration and Pitch Lead | Gowthaman | Dashboard, merging, documentation, demo |

Team name: Git Fauna | College: Sri Shakthi Institute of Engineering and
Technology
