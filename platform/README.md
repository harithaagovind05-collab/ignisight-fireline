# Mission 01: The Fireline (platform)

## Setup

```bash
git clone <repository-url>
cd ignisight-fireline/platform
python -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run the mock pipeline

```bash
python run_all.py --mock
```

Exits 0 when all contract checks and tests pass.

## Run the real-data adapters

```bash
python run_all.py --real
```

Exit codes:

- `0`: adapters and existing contract items passed.
- `1`: one or more hard failures in existing data.
- `2`: one or more contract items are missing.

## Launch the dashboard

On a fresh clone, run `python run_all.py --real` **before** starting the app (it generates the gitignored `data_real/data_source.json`, `data_real/docs/cleaning_log.md`, and `results_generated/known_issues_generated.md` files read by the real-profile dashboard):

```bash
python run_all.py --real
streamlit run app/Home.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

## Folder map

- `app/` — Streamlit pages
- `src/` — data, viz and helper code
- `mock/` — mock data generator
- `tests/` — pytest suite
- `docs/` — contract and notes
- `data/` — processed core layers (committed, organiser-sourced)
- `data_real/` — real-data outputs (generated)
- `results/` — mock run outputs
- `results_real/` — real run outputs
- `data_mock/` — generated mock handover data
- `results_mock/` — generated mock results
- `real dataset/` — organiser core datasets (compressed archive; not all files committed)
- `models/` — simulation parameters

## Contract

See [docs/contract.md](docs/contract.md).

## Features

- Grid: 64 x 64 cells at 100 m per cell. 144 steps of 10 minutes (24 h).
- Two data profiles: mock (`data_mock/`, `results_mock/`) and real (`data_real/`, `results_real/`).
- Real-data adapters copy core layers, wind series and unit rules without changing teammate files.
- Contract checker (`check_contract.py`) validates every rule in `docs/contract.md`.
- Offline Streamlit dashboard (`app/Home.py` plus 9 pages).

## Strategies

Run files use these strategy names exactly: `none`, `nearest`, `risk`, `risk_firebreak`.

## Dashboard pages

- `1_Data_and_Risk.py` — layer maps, risk heatmap, model metrics, cleaning log.
- `2_Simulation.py` — single or side-by-side strategy player.
- `3_Uncertainty.py` — burn probability map with hour slider and contours.
- `4_Leaderboard.py` — strategy comparison table and burned-area curves.
- `5_Adaptability.py` — wind-shift scenario and replan markers.
- `6_Sensitivity.py` — burned area vs number of units with CI band.
- `7_Sandbox.py` — placeholder only ("Not in this build").
- `8_Methods.py` — pipeline, assumptions, limitations, datasets, licences.
- `9_Blackout.py` — offline BLIND01/BLIND02 probability maps, unit dispatch plan, and CAL01 calibration/leakage checks.

## Testing

```bash
python run_all.py --mock    # builds mock data, runs checker and pytest
pytest -q                 # platform test suite
```

Full-size test mode sets `FIRELINE_FULL_SIZE=1`.

## Assumptions and limitations

- [docs/assumptions.md](docs/assumptions.md)
- [docs/limitations.md](docs/limitations.md)
- [docs/known_issues_manual.md](docs/known_issues_manual.md) (manual notes; `python run_all.py --real` writes current checker findings to the gitignored `results_generated/known_issues_generated.md`)

## Owners (from config.yaml)

| Match | Owner |
|---|---|
| `config.yaml` | Integration |
| `../data/processed/core/` | ML lead |
| `../real dataset/` | ML lead |
| `../core_reference/` | ML lead |
| `data/processed/wind_schedule.npy` | Simulation engineer |
| `data/processed/` | ML lead |
| `data_mock/processed/` | ML lead |
| `docs/cleaning_log.md` | ML lead |
| `docs/` | Integration |
| `results/leaderboard.csv` | Agents lead |
| `results_mock/leaderboard.csv` | Agents lead |
| `results/sensitivity.csv` | Agents lead |
| `results_mock/sensitivity.csv` | Agents lead |
| `results/sensitivity_runs.csv` | Agents lead |
| `results_mock/sensitivity_runs.csv` | Agents lead |
| `results/` | Simulation engineer |
| `data_real/processed/wind_schedule.npy` | Simulation engineer |
| `data_real/processed/` | ML lead |
| `data_real/docs/cleaning_log.md` | ML lead |
| `data_real/docs/data_issues_log.md` | ML lead |
| `data_real/docs/` | Integration |
| `data_real/` | Integration |
| `results_real/leaderboard.csv` | Agents lead |
| `results_real/sensitivity.csv` | Agents lead |
| `results_real/sensitivity_runs.csv` | Agents lead |
| `results_real/` | Simulation engineer |

**Conflict note:** Config has two entries that refer to core unit data. `../core_reference/` appears as an owner match, but the actual path used by the code is `../real dataset/core_reference/resources.csv` (via `paths.core_resources`). The `../core_reference/` match never resolves to any file; owner for core unit files falls through to the `../real dataset/` entry.

## Data licence

Data sources and licences are documented in `docs/datasets.md`. The repo records the following licence status for tracked groups:

- **Core datasets** (`data/processed/core/`, `real dataset.zip`): Provided to participants for OOTY HACKS 2026; licence or terms of use not stated by the organizers. Source: ML lead, 2026-12-23.
- **Public supplementary layers** (`data/processed/public/`, scenarios): recorded licences per `docs/datasets.md`:
  - Copernicus DEM GLO‑30: COP‑DEM‑GLO‑30 free and open licence (COP‑DEM‑GLO‑30‑F, attribution required)
  - ESA WorldCover 2021 v200: CC BY 4.0 (attribution required)
  - Open-Meteo Historical Weather API: CC BY 4.0 (attribution required, underlying models have separate licences)
  - Open-Meteo Elevation API (old cache): CC BY 4.0 (not used in current build)
  - No licence recorded for wildlife images/audio manifests; treat per‑manifest licences (CC BY‑NC, CC BY, CC BY‑NC‑ND, CC BY‑NC‑SA, CC BY‑SA, CC0, all‑rights‑reserved).
- **Generated platform data** (`results/`, `results_mock/`, `data_real/`, `results_real/`): no separate licence recorded; these are derived from the above sources.

**Flagged:** Core datasets and the `real dataset.zip`: Provided to participants for OOTY HACKS 2026; licence or terms of use not stated by the organizers. Source: ML lead, 2026-12-23.

## Real profile from a fresh clone

The organizer zip is not in the repo. Put it in data/raw/ (see docs/core_cleaning_log.md).

### Windows

```powershell
git pull
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python run_all.py --real
```

### macOS / Linux

```bash
git pull
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_all.py --real
```

### Exit codes for `python run_all.py --real`

- `0`: adapters and existing contract items passed.
- `1`: one or more hard failures in existing data.
- `2`: one or more contract items are missing.

### Banner meanings

- `MOCK DATA`: every number comes from `data_mock/` and `results_mock/`. (Banner text exactly: `"MOCK DATA: run files were generated by the mock generator."`)
- `PARTIAL REAL DATA`: the real profile is missing some items; the dashboard still runs. (Banner text exactly: `"PARTIAL REAL DATA: {n} items missing"`)
- `data source unknown`: an adapter failed or a path is wrong. (Banner text exactly: `"data source unknown"`)
- `Layers from public data (supplementary)`: the layer comes from the public supplementary data. (Banner text exactly: `"Layers from public data (supplementary)."`)

### Where teammate files go

- Core layers: `../data/processed/core/` (committed)
- Real dataset metadata: `../real dataset/real_dataset.json` — **not committed in this repo** (file does not exist; assumptions doc references scenario metadata from it, but code does not read it). See conflict note below.
- Real resources: `../real dataset/core_reference/resources.csv` (committed via `real dataset.zip`)
- Supplementary public layers: `../data/processed/public/`

### Mock profile from a fresh clone

```bash
python run_all.py --mock
```

Mock mode regenerates `data_mock/` and `results_mock/`, then runs the checker and pytest.

## Offline rule

Tests and the mock pipeline run offline. Do not add network calls to tests or mock generation.
