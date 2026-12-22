# Mission 01: The Fireline (platform)

## Setup

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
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

Exit code 2 means one or more contract items are still missing. The coverage table and owner roles show what is missing.

## Launch the dashboard

```bash
streamlit run app/Home.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

## Folder map

- `app/` - Streamlit pages
- `src/` - data, viz and helper code
- `mock/` - mock data generator
- `tests/` - pytest suite
- `docs/` - contract and notes
- `data/`, `data_real/`, `results/`, `results_real/` - generated data

## Contract

See [docs/contract.md](docs/contract.md).

## Owners (from config.yaml)

| Match | Owner |
|---|---|
| config.yaml | Integration |
| ../data/processed/core/ | ML lead |
| ../real dataset/ | ML lead |
| ../core_reference/ | ML lead |
| data/processed/wind_schedule.npy | Simulation engineer |
| data/processed/ | ML lead |
| docs/cleaning_log.md | ML lead |
| docs/ | Integration |
| results/leaderboard.csv | Agents lead |
| results/sensitivity.csv | Agents lead |
| results/sensitivity_runs.csv | Agents lead |
| results/ | Simulation engineer |
| data_real/processed/wind_schedule.npy | Simulation engineer |
| data_real/processed/ | ML lead |
| data_real/docs/cleaning_log.md | ML lead |
| data_real/docs/data_issues_log.md | ML lead |
| data_real/docs/ | Integration |
| data_real/ | Integration |
| results_real/leaderboard.csv | Agents lead |
| results_real/sensitivity.csv | Agents lead |
| results_real/sensitivity_runs.csv | Agents lead |
| results_real/ | Simulation engineer |

## Offline rule

Tests and the mock pipeline run offline. Do not add network calls to tests or mock generation.

## Data licence

Data sources and licences are listed in `docs/data_sources.md` in the repository root. Datasets and weights are not committed to Git; manifests are committed.

## Real profile from a fresh clone

Windows commands are shown first.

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

- `MOCK DATA`: every number comes from `data_mock/` and `results_mock/`.
- `PARTIAL REAL DATA`: the real profile is missing some items; the dashboard still runs.
- `data source unknown`: an adapter failed or a path is wrong.
- `layer source public`: the layer comes from the public supplementary data.

### Where teammate files go

- Core layers: `../data/processed/core/`
- Real dataset metadata: `../real dataset/real_dataset.json`
- Real resources: `../real dataset/core_reference/resources.csv`
- Supplementary public layers: `../data/processed/public/`

### Mock profile from a fresh clone

```powershell
python run_all.py --mock
```

Mock mode regenerates `data_mock/` and `results_mock/`, then runs the checker and pytest.
