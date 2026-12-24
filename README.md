# IGNISIGHT

**See the fire. Predict the spread. Hold the line.**

![Python](https://img.shields.io/badge/Python-3.11.16-2F4F3E?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-offline%20dashboard-8A6A2F?style=flat-square)
![scikit-learn](https://img.shields.io/badge/scikit--learn-logistic%20spread%20model-B05A1E?style=flat-square)
![Status](https://img.shields.io/badge/status-decision--support%20prototype-3D3D3D?style=flat-square)

An autonomous wildfire simulation and containment intelligence system for the Nilgiris.
It predicts where a fire spreads next, maps long-horizon burn risk, and plans where six
firefighting units should go. It runs fully offline.

Built for **OOTY HACKS 2026 · Mission 01: The Fireline and The Blackout**.

![Ignisight dashboard Home page with headline metrics and the 30-seed strategy summary](platform/docs/screenshots/dashboard_home.png)

*Dashboard Home page: headline metrics, quick links, and the 30-seed strategy summary.*

---

## The Mission

Wildfire response asks two questions in the same hour. Where will the fire be in 30 minutes?
Which scarce crew goes where?

Both are hard. Spread depends on terrain, fuel, moisture and shifting wind. Crews are limited
by travel time, capacity and cooldown. A plan that ignores either one wastes the only resource
that matters: time ahead of the front.

Mission 01 gave a 64 × 64 grid (100 m cells) over the Nilgiris, 144 steps of 10 minutes
(24 hours), messy field data, six firefighting units, and one labelled calibration fire
(`CAL01`). The blackout track withheld ground truth and released sensor packets step by step.

Ignisight answers with four parts: a trained spread model, a calibrated cellular automaton
simulator, a blind forecast track, and an offline dashboard that shows the numbers behind them.

---

## What We Built

### Wildfire spread prediction (ML)

Two logistic-regression spread models are trained on the organisers' 12,000 deduplicated
historical transitions. Features are fuel density, moisture, slope, wind toward the target
and distance.

- **Engine model** (`fireline_fitted`): sits inside the simulator and drives its spread step.
- **Analysis model** (`src/core/spread_model.py`): selected over gradient boosting by
  cross-validated PR-AUC. It feeds the dashboard metrics, the risk map and the blackout forecasts.

### Monte Carlo burn-risk mapping

`src/core/build_risk_map.py` runs 200 random ignitions × 20 seeds through the calibrated
simulator. Each cell gets the share of runs in which it burned within the horizon. This map is
a simulation output: not a classifier and not a hand-built index
([method and parameters](docs/risk_map.md)). The 6-hour map is shown on the Data and Risk page
in the gallery below (value range 0.000 to 0.418).

### Calibrated fire simulation

A vectorised cellular automaton (`src/core/fire_sim.py`) steps the fire every 10 minutes with
seeded randomness. Burn duration, ignition offset and wind scaling were fitted on `CAL01`
([calibration report](docs/fire_sim_report.md)).

### Autonomous blackout forecasting

Under partial observation, [the blackout track](docs/blackout_forecast_report.md) estimates
the current fire from sensor packets, then forecasts 30 and 60 minutes ahead. Each checkpoint
uses only packets with `available_step <= cutoff`.

### Six-unit containment planning

A deterministic plan assigns units `U1`–`U6` to firebreak and suppression targets at five
checkpoints, under real travel, capacity and cooldown limits
([containment report](docs/blackout_containment_plan.md)).

### Offline dashboard

Nine pages in Streamlit: Home, Data and Risk, Simulation, Uncertainty, Leaderboard, Adaptability,
Sensitivity, Sandbox, Methods, and the Blackout page. It makes no network calls; the rule is
enforced by `platform/tests/test_offline.py`.

---

## System Architecture

```mermaid
flowchart TD
    A["Organiser core data<br/>core_reference CSV, packets"] --> B["Cleaning and layers<br/>src/core, src/blackout"]
    B --> C["64x64 layers<br/>elevation, slope, fuel, moisture"]
    C --> D["Spread model<br/>logistic regression"]
    C --> E["Calibrated simulator<br/>src/core/fire_sim.py"]
    D --> E
    E --> F["Risk map<br/>Monte Carlo 200 x 20"]
    B --> G["Blackout state estimator<br/>open-loop packet fusion"]
    G --> H["Blind forecasts<br/>BLIND01, BLIND02"]
    H --> I["Containment planner<br/>6 units, 5 checkpoints"]
    F --> J["Firebreak engine<br/>fireline/"]
    E --> J
    J --> K["Leaderboard runs<br/>none, nearest, risk, risk_firebreak"]
    F --> L["Dashboard<br/>platform/app, 9 pages"]
    H --> L
    I --> L
    K --> L
```

Three layers, kept separate on purpose:

| Layer | Path | Role |
|---|---|---|
| Root ML pipeline | `src/` | Cleaning, spread model, risk map, calibration, blackout track |
| Simulation engine | `fireline/` | Independent offline simulator, dispatch strategies, seed sweeps |
| Platform | `platform/` | Nine-page dashboard, contract checker, mock and real profiles |

The root `app/main.py` is a small entry page. It points to the platform dashboard and lists
which output artifacts are present.

---

## Key Results

### Spread models

| Model | Evaluation | ROC-AUC | PR-AUC | Log-loss | Brier |
|---|---|---|---|---|---|
| Engine (`fireline_fitted`) | Hold-out 9,600 / 2,400 rows, seed 42 | **0.827** | — | **0.363** | **0.115** |
| Analysis (`src/core/spread_model.py`) | 5-fold GroupKFold by `scenario_id`, 12,000 rows | **0.8323** | **0.5775** | — | **0.1164** |

Sources: [core calibration report](fireline/outputs/core_calibration.md),
[spread model report](docs/spread_model_report.md), `platform/data/processed/model_metrics.json`.

At threshold 0.31 the analysis model reaches precision 0.520 and recall 0.608 (base rate 0.197).
These scores describe the training distribution only, not the Nilgiris and not real fires
([limitations](docs/model_limitations.md)).

### Simulator calibration against `CAL01`

| Check | Result |
|---|---|
| Affected area within ±15% at all five cutoffs (18/30/42/54/66) | **Met**: +0.8%, −3.4%, −2.4%, +1.5%, +5.0% |
| `P(affected_now)` ROC-AUC above 0.85 from cutoff 42 on | **Not met** at 54 (0.848) and 66 (0.797); met at 42 (0.923) |
| Simulated and true centroid within 3 cells | **Not met** (4.7 to 7.7 cells) |

`CAL01` is one labelled scenario. Tuning and scoring use the same fire, so this is calibration,
not independent validation.

### Dispatch strategies: two separate setups

Platform leaderboard: `windy_shift` what-if scenario (not an organiser scenario), 5 seeds,
144 steps, 12-step dispatch delay.

| Strategy | Mean burned cells | Std | Share not contained |
|---|---|---|---|
| `none` | 3507.2 | 108.2 | 0.20 |
| `nearest` | 2620.4 | 527.0 | 0.57 |
| `risk` | 2492.4 | 1291.2 | 0.57 |
| `risk_firebreak` | 2492.6 | 1291.3 | 0.57 |

30-seed sweep (`fireline/outputs/leaderboard_30seeds.csv`):

| Strategy | Mean burned cells | Std |
|---|---|---|
| `none` | 3556.8 | 61.0 |
| `nearest` | 2839.2 | 482.2 |
| `risk` | 2944.9 | 775.0 |
| `risk_firebreak` | 2944.9 | 775.0 |

Read these rows with care. The gap between `nearest` and the risk strategies is far smaller than
the seed-to-seed spread, and the two setups do not agree on an order. `risk` and `risk_firebreak`
differ by 0.2 cells on 5 seeds and 0.07 cells on 30 seeds. On these runs, firebreaks do not
measurably change burned area.

### Checks and tests

| Check | Result |
|---|---|
| Platform contract check (real profile) | **35 passed, 1 warning, 0 failed** ([notes](platform/docs/known_issues_manual.md)) |
| Root `tests/` with organiser data | **171 passed, 3 skipped** |
| Root `tests/` on a fresh clone | **152 passed, 22 skipped** |
| Blind forecast leakage, `BLIND01` and `BLIND02` | **Pass**, `max_diff = 0.000e+00` |

The one contract warning is the 5-seed order of `risk` (2492.4) against `risk_firebreak` (2492.6).

---

## Blackout Intelligence

Under blackout the ground truth is withheld. Sensor packets arrive late and unevenly.

| Column | Meaning | Method |
|---|---|---|
| `p_burning_now` | Cell is burning at the cutoff | Open-loop logistic sensor fusion |
| `p_affected_now` | Cell has burned at the cutoff | Open-loop logistic sensor fusion |
| `p_new_30` | Cell burns in the next 30 minutes | `CAL01`-calibrated `sim_only` |
| `p_new_60` | Cell burns in the next 60 minutes | `CAL01`-calibrated `sim_only` |

- The future columns run the calibrated simulator with each scenario's own weather and wind
  shifts, not `CAL01`'s.
- An older warm-started chain is still in the code behind `--use-warm-chain`. It is off by default.
- **Leakage test:** each scenario is rerun with future packets withheld. The forecasts do not
  change (`max_diff = 0.000e+00`), so they do not use future information.

Reports: [forecast report](docs/blackout_forecast_report.md),
[state estimator](docs/blackout_state_estimator.md), [assumptions](docs/blackout_assumptions.md).

---

## Containment Intelligence

`src/blackout/containment_plan.py` builds a deterministic plan for `BLIND01` and `BLIND02`:

- Scores the top 80 burnable threat cells at each checkpoint by firebreak value or suppression value.
- Solves a global one-to-one assignment with `scipy.optimize.linear_sum_assignment`, so no two
  units share a target.
- Respects start cell, speed, capacity and cooldown for units `U1`–`U6` at checkpoints
  18, 30, 42, 54 and 66.
- Writes 60 rows to `outputs/blackout/containment_plan.csv`.

| Scenario | Plan | Sum of expected new spread targeted | Total distance | Mean ETA |
|---|---|---|---|---|
| `BLIND01` | Risk priority | 7.270 | 39.06 km | 16.4 min |
| `BLIND01` | Nearest threat | 3.287 | 15.26 km | 6.3 min |
| `BLIND02` | Risk priority | 7.615 | 43.03 km | 18.0 min |
| `BLIND02` | Nearest threat | 3.443 | 15.43 km | 6.5 min |

The risk-priority plan targets about **2.2×** more expected new spread. This is a plan-quality
measure: it scores the probabilities each plan aims at. The plans were not simulated against
ground truth, so this is **not** demonstrated containment, and it does not mean burned area
falls by 2.2×. The plan also costs more travel time.

Report: [blackout containment plan](docs/blackout_containment_plan.md).

---

## Dashboard Preview

Captures of the running dashboard. The sidebar lists every page.

**Data and Risk**

![Data and Risk page showing four 64x64 input layers, the 6-hour burn risk map, model metrics and feature importance](platform/docs/screenshots/dashboard_data_and_risk.png)

*Four input layers (elevation, slope, vegetation, moisture), the 6-hour Monte Carlo burn map
(range 0.000 to 0.418), model metrics (ROC-AUC 0.832, precision 0.520, recall 0.608, PR-AUC 0.578,
Brier 0.116) and feature importance.*

**Leaderboard**

![Leaderboard page with the 30-seed summary, 5-seed charts and containment rates](platform/docs/screenshots/dashboard_leaderboard.png)

*30-seed summary, 5-seed burned-area and distance charts, burned area over time, ranked table and
containment rates. `nearest` has the lowest mean burned area (2,839.2 cells); the difference from
`risk` is inside the seed spread.*

**The Blackout**

![Blackout page for BLIND01 at step 18 with four probability maps and the six-unit dispatch plan](platform/docs/screenshots/dashboard_blackout.png)

*`BLIND01` at step 18: expected burning 155.9 cells and affected 283.2 cells, the four probability
maps, the six-unit dispatch plan, the leakage check (`max_diff 0.0e+00`) and the caveats expanded.*

Launch the dashboard:

```bash
cd platform
pip install -r requirements.txt
streamlit run app/Home.py
```

On a fresh clone, run `python run_all.py --real` first. It writes the gitignored real-profile
files the pages read ([platform README](platform/README.md)).

---

## Quick Start

Tested with **Python 3.11.16**. `platform/requirements.txt` pins Python 3.11. The `fireline`
engine needs only Python 3.10, `numpy` and `pyyaml`.

### Root ML environment

```bash
git clone https://github.com/harithaagovind05-collab/ignisight-fireline.git
cd ignisight-fireline
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python verify_setup.py         # checks that all libraries import
streamlit run app/main.py      # entry page: artifact status and dashboard path
```

### Platform dashboard

```bash
cd platform
pip install -r requirements.txt
python run_all.py --real
streamlit run app/Home.py
```

### Blackout outputs

```bash
python -m src.blackout.forecast        # BLIND01 / BLIND02 forecasts
python -m src.blackout.containment_plan
```

Root pipeline notes, including the legacy synthetic demo commands, are in
[docs/ml_pipeline.md](docs/ml_pipeline.md).

---

## Dataset Setup

The organisers' raw data is **not** committed. Extract their ZIP so these paths exist:

```text
data/raw/
├── core_reference/        historical_transitions.csv, terrain.csv, weather.csv,
│                          resources.csv, scenario_catalog.csv, calibration_truth.csv
├── weather_packets.csv
├── thermal_packets.csv
└── calibration_truth.csv
```

The `fireline` engine looks for the core files in this order:

1. `FIRELINE_CORE_DIR` environment variable
2. `data/core/core_reference/`
3. `data/raw/core_reference/`

```bash
export FIRELINE_CORE_DIR=/path/to/core_reference   # Windows: set FIRELINE_CORE_DIR=...
```

Committed data is processed data, not raw data: `data/processed/`, `platform/data/processed/`,
and parameters such as `models/fire_sim_params.json`. To rebuild the platform layers from raw
data, run `python -m src.core.export_platform_layers`.

Licensing: the public supplementary layers are cited in
[docs/data_sources.md](docs/data_sources.md) and [platform/docs/datasets.md](platform/docs/datasets.md).
The organisers' core datasets have **no licence recorded in this repository**, so they are not
redistributed here. Ask the organisers before reusing them.

---

## Testing and Validation

| Suite | Command | Result |
|---|---|---|
| Root (`tests/`) | `pytest -q` | 171 passed, 3 skipped with data; 152 passed, 22 skipped on a fresh clone |
| Platform (`platform/tests/`) | `cd platform; pytest -q` | Passes |
| Engine (`fireline/tests/`) | `cd fireline; pytest -q` | Passes |
| Platform contract | `cd platform; python run_all.py --real` | 35 passed, 1 warning, 0 failed |

Without the organiser data, tests that read `data/raw/` or `data/core/` skip themselves with a
message that points to this section. Unit, contract and saved-output tests still run.
The root suite uses `pytest.ini` (`testpaths = tests`).

---

## Repository Structure

```text
ignisight-fireline/
├── src/
│   ├── core/          cleaning, spread model, fire simulator, risk map, export
│   └── blackout/      packet cleaning, state estimation, forecasts, containment plan
├── fireline/          offline simulator engine, strategies, sweeps, calibration outputs
├── platform/          9-page dashboard, contract checker, mock and real profiles
├── app/               root entry page (artifact status)
├── data/              processed layers (committed) and raw organiser data (not committed)
├── models/            simulator parameters and arrays
├── docs/              reports, assumptions, data sources, figures
├── tests/             root pytest suite
├── config.yaml        grid, weather and pipeline settings
└── requirements.txt
```

Legacy `models/*.npy` arrays come from the standalone synthetic demo pipeline
(`src/ml/run_pipeline.py`). No reported result uses them.

---

## Limitations and Responsible Use

- **Calibration is not validation.** The simulator is fitted and scored on one labelled fire
  (`CAL01`). No independent fire validates it.
- **Metrics cover the training distribution.** Spread-model scores come from the organisers'
  transitions. They say nothing about a new fire season or another region.
- **Grid orientation is inferred, not given.** The organisers did not document it. The layout
  with the best mean AUC is used ([report](docs/fire_sim_report.md)).
- **The risk map has no ground truth.** It is a Monte Carlo output from the simulator, and its
  value depends on the spread model and the calibration.
- **Dispatch results are simulated.** The wind, the dispatch delay and the `windy_shift`
  scenario are our own assumptions. Seed spread is large, so small order differences are not
  rankings.
- **Blackout plans are decision support only.** They were not run against withheld truth.
- **Straight-line travel.** The containment planner ignores routing around active fire cells.

Ignisight is a prototype for decision support. It does not replace emergency services, fire
behaviour analysts or professional wildfire management. Do not use it to direct real crews.

---

## Team

| Member | Role |
|---|---|
| Harithaa | ML and data |
| Isaac Daniel | Simulator |
| Harshitha | Optimization |
| Gowthaman | Evaluation and dashboard |

---

## Acknowledgements

- **OOTY HACKS 2026**
- **Mission 01: The Fireline and The Blackout** — organisers' data, scenario and evaluation brief.

---

## Documentation and References

| Document | Contents |
|---|---|
| [Pipeline notes](docs/ml_pipeline.md) | Root pipeline, commands, legacy demo |
| [Spread model report](docs/spread_model_report.md) | Model comparison and cross-validation |
| [Core calibration report](fireline/outputs/core_calibration.md) | Engine fit, coefficients, CAL01 checks |
| [Fire simulator report](docs/fire_sim_report.md) | Calibration, orientation, acceptance checks |
| [Risk map method](docs/risk_map.md) | Monte Carlo settings and normalisation |
| [Blackout forecast report](docs/blackout_forecast_report.md) | State estimation, forecasts, leakage test |
| [Blackout containment plan](docs/blackout_containment_plan.md) | Plan method, comparison, caveats |
| [Model limitations](docs/model_limitations.md) | What the numbers do and do not cover |
| [Data sources](docs/data_sources.md) | Licences and attributions |
| [Core cleaning log](docs/core_cleaning_log.md) | Cleaning decisions and row counts |
| [Platform contract](platform/docs/contract.md) | Every checked rule |
| [Platform limitations](platform/docs/limitations.md) | Known issues in the platform |
| [Engine interface](fireline/README_sim.md) | Offline simulator API and config |
