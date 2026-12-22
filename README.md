# Ignisight: Autonomous Wildfire Simulation & Containment Intelligence

See the fire. Predict the spread. Hold the line.

Autonomous wildfire simulation and containment system for the Nilgiris (OOTY HACKS 2026, Mission 01: The Fireline) — https://github.com/harithaagovind05-collab/ignisight-fireline

---

**OOTY HACKS 2026 | The Summit Expedition | Mission 01**

> **Status note:** Parts marked *(done)* exist in this repository. Parts marked *(in progress)* or *(planned)* are being built during the event. All ML numbers produced so far come from **synthetic placeholder data** and are not findings. They will be regenerated on the provided core datasets.

---

OOTY HACKS 2026 | Mission 01.

This repository has two parts:

- Root ML pipeline (`src/`, `app/main.py`): data cleaning, features, model training and dashboard.
- `platform/`: platform dashboard, mock pipeline, real-data adapters and contract checker. It has its own venv and requirements.

For platform setup and commands, see [platform/README.md](platform/README.md).

Detailed root ML notes: [docs/ml_pipeline.md](docs/ml_pipeline.md).

## Data

Some processed layers and model parameters are committed (for example `data/processed/` and `models/fire_sim_params.json`). Raw organiser datasets are not committed; they are provided as `real dataset.zip`. Licences for tracked data are recorded in `platform/docs/datasets.md` and `docs/data_sources.md`; core datasets have no licence recorded in the repo.

## Repository layout

```
ignisight-fireline/
|-- config.yaml
|-- requirements.txt
|-- platform/          platform dashboard, mock pipeline, adapters, checker
|-- data/              processed layers (some committed)
|-- src/               root ML pipeline
|-- models/            parameters and arrays
|-- docs/              reports and data sources
`-- tests/             root pytest tests
```
