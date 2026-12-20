# Mission 01: The Fireline

Offline wildfire simulation and decision-support platform.
64 x 64 grid (100 m cells), 10-minute steps, 144 steps (24 h).
Python + Streamlit. No live APIs, no CDN calls.

## Quick start

```bash
cd fireline
pip install -r requirements.txt
python run_all.py --mock      # build mock data, then check the contract
```

`run_all.py --mock` writes all handover files and prints a PASS/FAIL table.
Exit code 0 means every file matches `docs/contract.md`.

Other commands:

```bash
python mock/make_mock.py      # mock data only
python check_contract.py      # contract check only
python run_all.py             # real pipeline (hooks are wired in later phases)

# Offline dashboard launch (local only, no usage telemetry)
streamlit run app/Home.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

## Structure

```
fireline/
  config.yaml              all tunable numbers
  requirements.txt         pinned dependencies
  run_all.py               one-command runner (--mock for Phase 1)
  check_contract.py        contract checker with PASS/FAIL table
  data/raw/                raw inputs (not used by the mock)
  data/processed/          layers, wind_schedule, model_metrics.json
  results/                 run files, burn_prob, leaderboard.csv, sensitivity.csv
  src/{data,model,sim,agents,viz}/   teammate modules (wired in later phases)
  app/Home.py, app/pages/  Streamlit dashboard (later phases)
  mock/make_mock.py        mock data generator
  docs/                    contract, cleaning log, assumptions, limitations
  tests/                   contract test
```

## Strategies

`none`, `nearest`, `risk`, `risk_firebreak`.
The same names are used in code, file names and charts.

## Phase status

- Phase 1 (done): repo structure, config, contract, mock data, contract checker, runner.
- Phase 2+: data and model pages, real pipeline wiring, simulation, agents, dashboard pages.
