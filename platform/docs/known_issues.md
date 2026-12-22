# Known issues

- WARN: outcome: sensitivity falls as n_units rises: mean_burned must fall (or stay equal) as n_units rises: risk: n_units 2->3 mean_burned 2877.000->3044.600; risk_firebreak: n_units 2->3 mean_burned 2877.000->3044.600

## Conflict notes (moved from platform/README.md)

- Top-level folder renamed from `summit-expedition` to `ignisight-fireline`. The old name persists in some git history entries and in the root `README.md` (not edited here). Use `ignisight-fireline` as the platform sub-directory.
- `real_dataset.json`: listed in `assumptions.md` as the source of scenario metadata, but no code reads this file; the checker uses `scenario_catalog.csv` instead. The row is kept in the README and marked **not committed in this repo**.
- `core_reference/`: config owner table has a match for `../core_reference/` that never resolves; actual code path is `../real dataset/core_reference/resources.csv`. Conflict reported without changing config.
- Exit codes documented as `run_all.py` implements them (0 = all passed, 1 = hard failures, 2 = missing contract items).
- Banners copied exactly from `platform/src/viz/player.py`.
