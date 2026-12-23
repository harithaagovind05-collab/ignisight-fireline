## Conflict notes (moved from platform/README.md)

- Top-level folder renamed from `summit-expedition` to `ignisight-fireline`. The old name persists only in historical git entries; root `README.md` uses `ignisight-fireline`. Use `ignisight-fireline` as the platform sub-directory.
- `real_dataset.json`: listed in `assumptions.md` as the source of scenario metadata, but no code reads this file; the checker uses `scenario_catalog.csv` instead. The row is kept in the README and marked **not committed in this repo**.
- `core_reference/`: config `paths.core_resources` now points to `../data/raw/core_reference/resources.csv`.
- Exit codes documented as `run_all.py` implements them (0 = all passed, 1 = hard failures, 2 = missing contract items).
- Banners copied exactly from `platform/src/viz/player.py`.
- 30-seed sensitivity sweep is monotone across all 4 strategies (`platform/results/sensitivity.csv`). On the 5-seed leaderboard, `risk` (2492.4) burns 0.2 cells less than `risk_firebreak` (2492.6).
