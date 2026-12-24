# Ignisight: Autonomous Wildfire Simulation & Containment Intelligence

See the fire. Predict the spread. Hold the line.

Autonomous wildfire simulation and containment system for the Nilgiris (OOTY HACKS 2026, Mission 01: The Fireline) — https://github.com/harithaagovind05-collab/ignisight-fireline

---

**OOTY HACKS 2026 | The Summit Expedition | Mission 01**

> **Status note:** CORE calibration, the blackout track (`CAL01` / `BLIND01` / `BLIND02`), the bonus containment plan, and the platform dashboard/contract check are implemented and verified on the provided core datasets. Legacy synthetic-data commands (`src/ml/run_pipeline.py`) remain available as a standalone demo pipeline.

---

This repository has two parts:

- Root ML pipeline (`src/`, `app/main.py`): data cleaning, features, model training, blackout forecasts/containment plan and dashboard.
- `platform/`: platform dashboard, mock pipeline, real-data adapters and contract checker. It has its own venv and requirements.

### Dashboard quickstart (tested on `Python 3.11.16`)

```powershell
cd platform
pip install -r requirements.txt
streamlit run app\Home.py
```

For platform setup and commands, see [platform/README.md](platform/README.md).

Detailed root ML notes: [docs/ml_pipeline.md](docs/ml_pipeline.md).

## Verified results snapshot

- **Engine spread model (`fireline_fitted`, `fireline/outputs/core_calibration.md`):** hold-out ROC-AUC **`0.827`**, log-loss **`0.363`**, Brier **`0.115`** (`historical_transitions.csv`, 12,000 deduplicated rows). Simulator tuning uses calibration (single labelled scenario, CAL01), not independent validation — see `platform/data/processed/validation_cal01.json` and `docs/model_limitations.md`.
- **Analysis spread model (`src/core/spread_model.py`):** ROC-AUC **`0.8323`**, PR-AUC **`0.5775`**, Brier **`0.1164`**, 5-fold GroupKFold by scenario, 12,000 rows.
- **Platform leaderboard (`platform/results/leaderboard.csv`; `windy_shift`, our own what-if and not an organiser scenario; 144 steps, 5 seeds; dispatch delay of 12 steps is our assumption; core layers & `platform/data/processed/risk_map.npy`):** `none` `3507.2` (std `108.2`), `nearest` `2620.4` (std `527.0`), `risk` `2492.4` (std `1291.2`), `risk_firebreak` `2492.6` (std `1291.3`) mean burned cells (30-seed `fireline/outputs/leaderboard_30seeds.csv`: `none` `3556.8` std `61.0`, `nearest` `2839.2` std `482.2`, `risk` `2944.9` std `775.0`, `risk_firebreak` `2944.9` std `775.0`). The gap between nearest and the risk strategies is well within the seed-to-seed spread, so it is not a ranking.
- **Platform real-profile contract check:** **35 passed, 1 warning, 0 failed** (`platform/docs/known_issues_manual.md`; generated findings go to gitignored `platform/results_generated/known_issues_generated.md`).
- **Blackout blind forecasts (`docs/blackout_forecast_report.md`):** `p_burning_now`/`p_affected_now` use open-loop logistic sensor fusion (with the archived warm-started chain kept behind `--use-warm-chain`, default off); `p_new_30`/`p_new_60` use `CAL01`-calibrated `sim_only` with each scenario's own weather/wind shifts. Both `BLIND01` and `BLIND02` pass future-packet leakage tests (`max_diff = 0.000e+00`).
- **Bonus blackout containment plan (`docs/blackout_containment_plan.md`):** deterministic 6-unit dispatch for `BLIND01`/`BLIND02` (`outputs/blackout/containment_plan.csv`, 60 rows); the plan targets about 2.2x more expected new spread than the nearest-threat plan (a plan-quality measure, not simulated containment; plans were not simulated) (`7.270 vs 3.287` and `7.615 vs 3.443`).
- **Root test suite (`tests/`):** **171 passed, 3 skipped** with the organisers' data (**152 passed, 22 skipped** on a fresh clone without the organisers' data).

## Getting the data

Extract the organisers' dataset zip into `data/raw/` (so `data/raw/core_reference/*.csv`, `weather_packets.csv`, `thermal_packets.csv`, and `calibration_truth.csv` exist). `fireline` checks `FIRELINE_CORE_DIR`, then `data/core/core_reference/`, then `data/raw/core_reference/`.

## Running the tests

- **Without the organisers' data** (fresh clone): tests that depend on `data/raw/` or `data/core/` are skipped with a clear message referencing this section; unit, contract, and saved-output tests run and pass.
- **With the organisers' data** (after extracting into `data/raw/` or setting `FIRELINE_CORE_DIR`): all root, `platform/`, and `fireline/` tests run against the real datasets.

```powershell
# Root suite (tests/)
pytest -q

# Platform suite (platform/tests/)
cd platform; pytest -q; cd ..

# Fireline simulator suite (fireline/tests/)
cd fireline; pytest -q; cd ..
```

## Data

Some processed layers and model parameters are committed (for example `data/processed/` and `models/fire_sim_params.json`). Raw organiser datasets are not committed; they are provided by the organisers as a zip. The organizer zip is not in the repo. Put it in data/raw/ (see docs/core_cleaning_log.md). Licences for tracked data are recorded in `platform/docs/datasets.md` and `docs/data_sources.md`; core datasets have no licence recorded in the repo.

Legacy `models/*.npy` from `src/ml/run_pipeline.py` are synthetic and are not used for any reported result.

## Team

- Harithaa (ML and data)
- Isaac (simulator)
- Harshitha (optimization)
- Gowthaman (evaluation and dashboard)

## Repository layout

```
ignisight-fireline/
|-- config.yaml
|-- requirements.txt
|-- platform/          platform dashboard, mock pipeline, adapters, checker
|-- data/              processed layers (some committed)
|-- src/               root ML pipeline and blackout track
|-- models/            parameters and arrays
|-- docs/              reports and data sources
`-- tests/             root pytest tests
```
