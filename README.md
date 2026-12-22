# The Fireline: Autonomous Wildfire Simulation & Containment Intelligence

**OOTY HACKS 2026 | The Summit Expedition | Mission 01**

An offline, software-only decision-support platform that predicts wildfire risk, simulates fire propagation on a 64 x 64 terrain grid, coordinates a limited fleet of firefighting units, and measures how much better an optimised strategy performs than a baseline under identical conditions.

> **Status note:** Parts marked *(done)* exist in this repository. Parts marked *(in progress)* or *(planned)* are being built during the event. All ML numbers produced so far come from **synthetic placeholder data** and are not findings. They will be regenerated on the provided core datasets.

---

## 1. Problem in one paragraph

Wildfire spread depends on terrain, vegetation, moisture, wind and weather. Given multi-source (and deliberately messy) datasets, we must clean and integrate them, predict ignition and vulnerable regions, simulate propagation with physics-style rules, coordinate firefighting units that have speed, capacity and cooldown limits, allocate scarce resources intelligently, visualise everything interactively, and quantify the improvement over a baseline.

**Fixed constraints:** 64 x 64 grid, 100 m per cell, 10-minute simulation step, limited resources, core datasets mandatory, core simulation must run **without internet**, software only.

---

## 2. System overview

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
| 1. Data layer | Cleaning, integration, feature engineering, issue log | done (on synthetic data), real data pending |
| 2. ML layer | Calibrated ignition risk, vulnerability map, spread prior | done (on synthetic data) |
| 3. Fire simulator | Vectorised cellular automaton, 10-minute steps, seeded randomness | in progress |
| 4. Agents + optimiser | Units, cooldowns, assignment, firebreaks, replanning | in progress |
| 5. Evaluation | Burned area, containment time, resources, travel distance | planned |
| 6. Dashboard | Streamlit interface | in progress |

---

## Getting the data

The organiser datasets are not committed. Never commit `data/raw/`.

1. Extract the organisers' zip into `data/raw/`.
2. From the repository root, rebuild every platform handover file from `data/raw` and `data/processed/core`:

```powershell
python -m src.core.export_platform_layers
```

This writes the four base layers (`elevation.npy`, `slope.npy`, `vegetation.npy`, `moisture.npy`), `risk_map.npy`, `risk_map_c2015.npy`, `arrival_time_c2015.npy` and `model_metrics.json` under `platform/data/processed/`. All spatial layers use engine orientation (row 0 = north). Simulator parameters are read from `models/fire_sim_params.json`.

---

## 3. Quick start (Windows, PowerShell)

```powershell
git clone <repository-url>
cd summit-expedition
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

python verify_setup.py                 # checks that all libraries import
python -m src.ml.run_pipeline          # raw data -> models -> ML output arrays
python -m src.ml.api                   # prints the three outputs and timing
pytest -q                              # project test suite (pytest.ini: testpaths = tests)
streamlit run app/main.py              # dashboard at http://localhost:8501
```

The platform dashboard and mock pipeline use their own environment and requirements:

```powershell
cd platform
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python run_all.py --mock          # build mock data, check contract, run platform tests
python run_all.py --real          # build real-data adapters and show coverage (exit 2 until complete)
streamlit run app/Home.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Other test suites live in their own folders and run separately from the project suite:

```powershell
# fireline simulation suite
cd fireline
python -m pytest
cd ..

# platform suite
cd platform
python -m pytest
cd ..
```

At the repository root, plain `pytest` runs only `tests/` because `pytest.ini` sets `testpaths = tests`.

Requirements: Python 3.10+ (developed on 3.13), CPU only (no GPU needed).

The pipeline runs on synthetic placeholder data by default (`data.source: "synthetic"` in `config.yaml`). Switch this setting once the real core datasets are placed in `data/raw/`.

---

## 4. Repository layout

```
summit-expedition/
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

---

## 5. Data contract (shared by everyone)

- Grid: **64 x 64**, **100 m** per cell, **10 minutes** per step.
- Spatial layers are `float32` arrays of shape `(64, 64)`: `elevation`, `slope`, `vegetation`, `moisture`, `wind_u`, `wind_v`.
- Orientation: spatial layers in `data/processed/public/` use **row 0 = north** (row 63 = south), column 0 = west, east = +col. This was checked against the source rasters. The fireline exports in `data/processed/public/fireline_inputs/` use the same orientation (row 0 = north).
- Plots: `docs/public_layers.png`, `docs/public_outputs.png` and `docs/worldcover_source.png` draw all 64x64 layers with `origin='upper'` and `extent=[0, 6.4, 0, 6.4]`, so row 0 (north) is at the top. Wind arrows point toward where the wind blows.
- Time-varying weather: shape `(T, 64, 64)`, or `(T,)` when uniform over the grid.
- Fire state codes: `0` unburnt, `1` burning, `2` burnt, `3` firebreak/protected.
- Every tunable number lives in `config.yaml`. Every random call uses the seed from `config.yaml`.
- The core simulation never needs the internet.

**Conventions to confirm once the real datasets arrive** (and then record here):
- Wind: whether `wind_u` / `wind_v` mean the direction the wind blows **toward** or comes **from**. Datasets usually give the direction it comes *from*; convert once, in the data layer.
- Neighbour order for `spread_prior` (axis 0): **N, NE, E, SE, S, SW, W, NW**. The exact `(dy, dx)` pairs are defined in `src/ml/spread_prior.py`. Use the same order in the simulator.

---

## 6. ML outputs and interface

Regenerate everything with:

```powershell
python -m src.ml.run_pipeline
```

| Output | File | Shape / dtype | Meaning |
|---|---|---|---|
| Risk map | `models/risk_map.npy` | (64, 64) float32, 0 to 1 | Calibrated ignition probability per cell |
| Vulnerability map | `models/vulnerability_map.npy` | (64, 64) float32, 0 to 1 | Risk weighted by downwind fuel exposure; target priority for the optimiser |
| Spread prior | `models/spread_prior.npy` | (8, 64, 64) float32 | Probability that a burning cell ignites each of its 8 neighbours in one 10-minute step |

Re-callable interface for the simulator (recomputes quickly when wind changes):

```python
from src.ml.api import predict_all
out = predict_all(layers_or_dataframe, weather)
# out["risk_map"], out["vulnerability_map"], out["spread_prior"]
```

Notes for consumers:
- The risk map is calibrated on the training table, which is a different population from the full grid. **The optimiser should use ranks or percentiles of the map**, not raw probabilities.
- Recompute with `predict_all` only when the wind changes by more than a set threshold, and cache the result.
- `spread_prior` coefficients (in `config.yaml` under `spread_prior`) are placeholders until calibrated on the provided historical fires.

**Public test-area outputs (Nilgiris, `data/processed/public/`):**

```powershell
python -m src.ml.public_outputs --scenario windy_dry   # one step, prints stats and spread-prior time
python -m src.ml.public_outputs                         # saves static outputs for all scenarios
```

- `build_public_outputs(scenario_name_or_weather, step)` returns `risk_map`, `vulnerability_map` and `spread_prior` for one 10-minute step. `scenario_name_or_weather` is a scenario name such as `windy_dry`, or a dict with `moisture`, `wind_u`, `wind_v` (plus `temperature`, `relative_humidity`, `time` for the model source). `compute_spread_prior(layers, moisture, wind_u, wind_v)` is also available on its own, is fully vectorised and does not load a model.
- The risk source is set by `risk.source` in `config.yaml`. `heuristic` (default) is `normalised(vegetation x (1 - moisture) x (1 + slope_factor))` with coefficients in `risk.heuristic`; it is **not trained, no fire labels for this area**. Because moisture is one value for the whole grid, the min-max normalisation removes the moisture level from the spatial pattern, so the heuristic risk map has the same shape in all three scenarios. `model` uses the calibrated model trained on synthetic data (all 21 of its features can be built from the public layers, scenario weather and timestamps). File names state the source, e.g. `risk_map_heuristic.npy`.
- Per-scenario static files live in `data/processed/public/outputs/<scenario>/`: `risk_map.npy` and `vulnerability_map.npy` (built at the scenario mean wind), one `spread_prior_example_step.npy`, and `outputs_meta.json`. **Spread priors are not saved for every step** (that would be tens of MB). The simulator should call `src.ml.public_outputs.compute_spread_prior` each step (about 10 ms on the 64x64 grid), or only when the wind changes by more than `outputs.wind_change_threshold_mps` (0.5 m/s).
- Cells with `vegetation == 0` are non-burnable: risk is 0 and no spread prior points into them.

**Fireline-ready exports (row 0 = north):**

```powershell
python -m src.data.export_for_fireline
```

- Writes `data/processed/public/fireline_inputs/`: `elevation.npy`, `slope.npy`, `aspect.npy`, `fuel_class.npy`, `moisture.npy`, and `<scenario>/risk_map.npy` plus `<scenario>/vulnerability_map.npy` for `calm_baseline`, `wind_shift` and `windy_dry`. It does not change the original files.
- Orientation: exported files are **row 0 = north**, east = +col, the same as fireline. No vertical flip is applied because the public layers are already row 0 = north (checked against the source rasters); a flip would make them south-up. `orient_to_row0_north()` supports `source_row0="south"` for other inputs.
- `fuel_class.npy` (int8, fireline key `vegetation`) is mapped from ESA WorldCover 2021 with NEAREST resampling and `public_data.fuel_class_map` in `config.yaml`: tree cover (10) -> 2, shrubland (20) -> 4, grassland (30) -> 1, cropland (40) -> 1 (tea estates fall here; change the table entry to 3 if a plantation class is wanted), built-up (50), bare (60), snow (70), water (80), wetlands (90) -> 0, mangroves (95) -> 2, moss/lichen (100) -> 1. **Class 3 is unused** because WorldCover has no species split.
- `aspect.npy` (float32) is the downslope direction, 0 = north, clockwise degrees; flat cells are set to 0.0 explicitly. The current fireline spread rule does not use aspect (it uses elevation differences).
- `moisture.npy` is the time-mean moisture proxy (uniform in space) as a placeholder layer. Per-scenario `risk_map.npy` and `vulnerability_map.npy` come from `data/processed/public/outputs/<scenario>/`; cells with `fuel_class == 0` have zero risk and zero vulnerability.
- `fireline_inputs/meta.json` records orientation, units, dtype, source, fuel-class fractions and the aspect convention. `docs/fireline_inputs.md` has the ready-to-paste `layers:` YAML snippet for `fireline/config.yaml`. `spread_prior` is not exported as a static layer because it is per step and has 8 directions per cell.

---

## 7. ML pipeline details

1. **Cleaning** (`clean_data.py`): missing values, duplicate rows, unit conversions, mixed formats. Every fix is appended to `docs/data_issues_log.md`.
2. **Features** (`features.py`): slope from elevation, wind u/v components, dryness index, vegetation density, interactions, temporal features. The feature `burning_neighbors_frac` is **off by default** (`features.use_burning_neighbors: false`) because it is built from neighbouring fire labels. An ablation (`docs/ablation_burning_neighbors.md`) showed the models do not need it.
3. **Training** (`train.py`): logistic regression, random forest, XGBoost, with class weights, a spatial train/test split, and 5-fold spatial cross-validation. The best model is chosen by mean CV PR-AUC (ROC-AUC as tiebreaker). The test set is used only for the final report.
4. **Leakage check** (`leakage_check.py`): flags target-derived features, high correlation and high single-feature ROC-AUC.
5. **Calibration** (`calibration.py`): sigmoid vs isotonic compared on a spatial validation split; the decision threshold is chosen on validation, not on the test set.
6. **Prediction** (`predict.py`): risk map plus a base-rate check against the training fire rate.
7. **Vulnerability and spread prior** (`vulnerability.py`, `spread_prior.py`): vectorised with NumPy and SciPy, no per-cell Python loops.

Reports: `docs/model_report.md`, `docs/training_results.json`, `docs/calibration_results.json`, plots in `docs/`.

---

## 8. Simulation and optimisation design

**Per 10-minute step:**
1. Update weather (wind, moisture).
2. Recompute risk, vulnerability and spread prior if conditions changed.
3. Optimiser assigns each available unit a target and an action.
4. Units move (speed limit, cannot cross active fire), then suppress fire or build a firebreak, then enter cooldown.
5. Fire spreads using `spread_prior` and a seeded random draw.
6. Record burned area, burning cells, unit positions, distance travelled, resources used.
7. Stop when nothing is burning (containment time) or the scenario ends.

**Strategies compared** (identical start conditions and seeds):
1. No action
2. Baseline: each unit goes to the nearest burning cell
3. Risk-priority: units target high-vulnerability cells ahead of the fire front
4. Risk-priority plus firebreaks
5. Adaptive (optional): Monte Carlo burn probabilities and replanning on wind shifts

**Metrics:** total burned area, containment time, resource consumption, total unit travel distance. Reported as averages over many seeded runs, with spread (for example standard deviation).

---

## 9. Reproducibility

- Fixed seeds from `config.yaml`.
- One command per component (see Quick start).
- Pinned `requirements.txt`.
- Before submission, test on a fresh clone: new folder, new venv, install, run the commands above.

---

## 10. Disclosures

**AI development tools used:** Adaption AI chat (organiser-provided), OpenClaude, FreeBuff, and Claude. Details of what each was used for are kept in `docs/ai_usage.md`.

**Open-source libraries:** NumPy, pandas, SciPy, scikit-learn, XGBoost, LightGBM, matplotlib, seaborn, plotly, geopandas, shapely, rasterio, folium, Streamlit, PyTorch (CPU), networkx, simpy, pytest, and others listed in `requirements.txt`.

**Datasets:** the provided core simulation datasets (to be listed here with file names once released), plus any supplementary datasets, each with its source and licence in `docs/data_sources.md`.

**Public supplementary data attribution (Nilgiris test box, 6.4 km, 2026-02-01 to 2026-04-15):** elevation from the Copernicus DEM GLO-30 (30 m COG window via the AWS Open Data registry), used under the Copernicus DEM GLO-30 free and open licence (COP-DEM-GLO-30-F), not CC BY 4.0: “produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved”; the old fallback elevation cache came from the Open-Meteo Elevation API (Copernicus DEM GLO-90, same Copernicus notice, API data CC BY 4.0). Land cover from ESA WorldCover 2021 v200, CC BY 4.0: “© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium” (Zanaga et al., 2022, doi:10.5281/zenodo.7254221). Hourly weather from the Open-Meteo Historical Weather API, API data CC BY 4.0: “Weather data by Open-Meteo.com” (https://open-meteo.com/); underlying models ERA5/ECMWF and national weather services keep their own open licences. URLs, licence terms and download dates are listed in `docs/data_sources.md`.

**Original work:** the main project is developed during the hackathon. Placeholder development before the datasets were released used only synthetic data and generic code.

---

## 11. Assumptions and limitations

- Current ML results are computed on **synthetic data** and demonstrate the pipeline only.
- The spread formula is a simplified physics-style model, not a full Rothermel implementation. Its coefficients must be calibrated on the provided historical fires.
- The risk model is trained on tabular rows and applied to a grid, so probabilities are rank-reliable but not guaranteed to be absolute.
- Units move at constant speed and cannot cross active fire.
- Add further assumptions here as they are made.

---

## 12. Team

| Role | Owner | Responsibility |
|---|---|---|
| ML and Data Lead | *Harithaa* | Cleaning, features, risk models, validation, ML outputs |
| Simulation Engineer | *Harshitha* | Grid engine, spread rules, weather dynamics |
| Agents and Optimisation Lead | *Isaac Daniel* | Units, strategies, metrics, experiments |
| Frontend, Integration and Pitch Lead | *Gowthaman* | Dashboard, merging, documentation, demo |

Team name: *Git Fauna* | College: Sri Shakthi Institute of Engineering and Technology
