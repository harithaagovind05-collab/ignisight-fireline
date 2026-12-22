"""Coverage table for every contract item of the active data profile.

Reads config.yaml, resolves the profile folders (mock: data/processed + results;
real: {real_root}/processed + {real_results}) and checks each existing file with
the same rules as check_contract.py. Missing items are listed with their owner
role. Nothing is written here.
"""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

PLATFORM_ROOT = Path(__file__).resolve().parents[2]
if str(PLATFORM_ROOT) not in sys.path:
    sys.path.insert(0, str(PLATFORM_ROOT))

import check_contract as cc  # noqa: E402


def cleaning_log_rel(cfg: dict) -> str:
    """Canonical (mock) or profile (real) cleaning-log path."""
    if str(cfg.get("data_profile", "mock")).lower() == "real":
        real_root = str((cfg.get("paths") or {}).get("real_root", "data_real")).replace("\\", "/").strip("/")
        return f"{real_root}/docs/cleaning_log.md"
    return "docs/cleaning_log.md"


def _check_cleaning_log(path: Path) -> str:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise AssertionError("file is empty")
    notice = ", synthetic-data notice present" if "synthetic-data log" in text.lower() else ""
    return f"{len(text)} chars{notice}"


def coverage_rows(root: Path | str | None = None, cfg: dict | None = None,
                  profile: str | None = None) -> list[dict]:
    """One row per contract item: item, found, passes, owner, detail.

    profile overrides data_profile from config (used by the real adapters).
    """
    root = Path(root) if root is not None else PLATFORM_ROOT
    if cfg is None:
        cfg_path = root / "config.yaml"
        if not cfg_path.exists():
            raise cc.MissingItem("config.yaml", cc.owner_for(None, "config.yaml"))
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if profile is not None:
        cfg = dict(cfg)
        cfg["data_profile"] = profile

    proc_rel, results_rel = cc.profile_data_dirs(cfg)
    proc = root / proc_rel
    results = root / results_rel
    size = int(cfg["grid"]["size"])
    n_steps = int(cfg["time"]["n_steps"])
    n_units = int(cfg["units"]["n_units"])
    seeds = [int(s) for s in cfg["runs"]["seeds"]]
    every = int(cfg["monte_carlo"]["snapshot_every"])

    rows: list[dict] = []

    def add(item: str, exists: Path | None, fn, owner: str | None = None) -> None:
        found = bool(exists is not None and Path(exists).exists())
        passes = "-"
        detail = "file missing"
        if found:
            try:
                detail = "" if fn is None else str(fn() or "")
                passes = "yes"
            except cc.OutcomeWarning as exc:
                passes = "warn"
                detail = str(exc)
            except Exception as exc:  # noqa: BLE001 - keep the table complete
                passes = "no"
                detail = f"{type(exc).__name__}: {exc}"
        elif fn is not None:
            try:
                fn()
            except cc.MissingItem as exc:
                detail = str(exc)
            except Exception:  # noqa: BLE001 - missing file is enough detail
                pass
        rows.append({
            "item": item,
            "found": found,
            "passes": passes,
            "owner": cc.owner_for(cfg, item) if owner is None else owner,
            "detail": detail,
        })

    for name in cc.LAYERS:
        rel = f"{proc_rel}/{name}.npy"
        add(rel, root / rel, cc.check_layer(proc, name, size, cfg, base_rel=proc_rel))
    rel = f"{proc_rel}/wind_schedule.npy"
    add(rel, root / rel, cc.check_wind(proc, n_steps, cfg, base_rel=proc_rel))
    rel = f"{proc_rel}/model_metrics.json"
    add(rel, root / rel, cc.check_model_metrics(proc, cfg, base_rel=proc_rel))

    for strategy in cc.STRATEGIES:
        for seed in seeds:
            rel = f"{results_rel}/{strategy}_{seed}.npz"
            add(rel, root / rel,
                cc.check_run(results, strategy, seed, n_steps, size, n_units, cfg,
                             base_rel=results_rel, proc=proc, proc_rel=proc_rel))
    for strategy in cc.STRATEGIES:
        rel = f"{results_rel}/burn_prob_{strategy}.npz"
        add(rel, root / rel,
            cc.check_burn_prob(results, strategy, n_steps, size, every, cfg, base_rel=results_rel))

    rel = f"{results_rel}/leaderboard.csv"
    add(rel, root / rel, cc.check_leaderboard(results, seeds, cfg, base_rel=results_rel))
    rel = f"{results_rel}/sensitivity.csv"
    add(rel, root / rel, cc.check_sensitivity(results, cfg, root, proc_rel, results_rel))

    rel = cleaning_log_rel(cfg)
    add(rel, root / rel, lambda p=root / rel: _check_cleaning_log(p))

    lb_rel = f"{results_rel}/leaderboard.csv"
    add("outcome: strategy ordering (burned area)", root / lb_rel,
        cc.check_outcome_ordering(results, cfg, False, base_rel=results_rel),
        owner=cc.owner_for(cfg, lb_rel))
    sens_rel = f"{results_rel}/sensitivity.csv"
    add("outcome: sensitivity falls as n_units rises", root / sens_rel,
        cc.check_outcome_sensitivity_trend(results, cfg, False, base_rel=results_rel),
        owner=cc.owner_for(cfg, sens_rel))
    return rows


def missing_items(rows: list[dict]) -> list[str]:
    """Missing file items (outcome rows are derived from files)."""
    return [r["item"] for r in rows if not r["found"] and not str(r["item"]).startswith("outcome:")]


def print_coverage(rows: list[dict]) -> None:
    """Print the coverage table: item, found, passes, owner, detail."""
    headers = ("Item", "Found", "Passes", "Owner", "Detail")
    widths = [
        max([len(headers[0])] + [len(str(r["item"])) for r in rows]),
        len(headers[1]),
        len(headers[2]),
        max([len(headers[3])] + [len(str(r["owner"])) for r in rows]),
    ]
    print(f"{headers[0].ljust(widths[0])}  {headers[1]:<5}  {headers[2]:<6}  "
          f"{headers[3].ljust(widths[3])}  {headers[4]}")
    print("-" * (sum(widths) + 20 + 60))
    for r in rows:
        found = "yes" if r["found"] else "no"
        print(f"{str(r['item']).ljust(widths[0])}  {found:<5}  {str(r['passes']):<6}  "
              f"{str(r['owner']).ljust(widths[3])}  {r['detail']}")
    n_found = sum(1 for r in rows if r["found"])
    n_missing = len(missing_items(rows))
    print("-" * (sum(widths) + 20 + 60))
    print(f"COVERAGE: {len(rows)} items, {n_found} found, {n_missing} missing")
