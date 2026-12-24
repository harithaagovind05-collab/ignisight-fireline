"""One-command runner for Mission 01: The Fireline.

Usage:
    python run_all.py --mock    # build full-size mock data, check the contract, run pytest
    python run_all.py --real    # run real-data adapters, print coverage, partial check
    python run_all.py           # legacy full pipeline hooks (not wired yet)

--real writes only under data_real/ and results_real/. It never writes
"real" into the mock results folder. It exits with code 2 while any contract
item is missing.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# --------------------------------------------------------------------------
# Real pipeline hooks (Phases 2+)
# --------------------------------------------------------------------------
def hook_data() -> None:
    """Clean raw layers into data/processed/*.npy (teammate 1)."""
    raise NotImplementedError("real data pipeline - Phase 2")


def hook_model() -> None:
    """Train/score the risk model, write risk_map.npy and model_metrics.json (teammate 1)."""
    raise NotImplementedError("real risk model - Phase 2")


def hook_simulation() -> None:
    """Run simulate(state, strategy, seed) for every strategy and seed (teammate 2)."""
    raise NotImplementedError("real simulation engine - Phase 3")


def hook_agents() -> None:
    """Run agents and optimisation for every strategy and seed (teammate 3)."""
    raise NotImplementedError("real agents - Phase 3")


def hook_summaries() -> None:
    """Build burn_prob_*.npz, leaderboard.csv and sensitivity.csv from real runs."""
    raise NotImplementedError("real summaries - Phase 3")


def run_real_adapters(root: Path) -> dict:
    """Copy real layers, wind and cleaning log into data_real/ (read-only on teammate files)."""
    from src.data.real_adapters import build_real
    return build_real(root)


def print_coverage(rows: list[dict]) -> None:
    from src.data.coverage import print_coverage as _print
    _print(rows)


PIPELINE = [
    ("data", hook_data),
    ("model", hook_model),
    ("simulation", hook_simulation),
    ("agents", hook_agents),
    ("summaries", hook_summaries),
]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run the Fireline pipeline and check the contract.")
    ap.add_argument("--mock", action="store_true", help="build full-size mock handover data, check it and run pytest")
    ap.add_argument("--real", action="store_true",
                    help="run real-data adapters, print the coverage table and run the partial checker")
    ap.add_argument("--skip-check", action="store_true", help="do not run check_contract.py at the end")
    ap.add_argument("--mc", type=int, metavar="N", default=None,
                    help="run N Monte Carlo runs per strategy/seed and save to results_real/")
    args = ap.parse_args(argv)
    t0 = time.time()

    if args.mock and args.real:
        print("[run_all] choose either --mock or --real, not both")
        return 2
    if args.mc is not None and (args.mock or args.real):
        print("[run_all] choose only one of --mock, --real, --mc")
        return 2
    if args.mc is not None and args.mc < 1:
        print("[run_all] --mc needs a positive integer")
        return 2

    if args.mc is not None:
        import yaml
        cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
        strategies = ["none", "nearest", "risk", "risk_firebreak"]
        seeds = [int(x) for x in cfg["runs"]["seeds"]]
        print(f"[run_all] monte carlo: {args.mc} run(s) x {len(strategies)} strategies x {len(seeds)} seeds -> results_real/")
        missing_exporters = []
        for name, hook in PIPELINE:
            try:
                hook()
            except NotImplementedError as exc:
                missing_exporters.append((name, str(exc)))
        if missing_exporters:
            for name, detail in missing_exporters:
                print(f"[run_all] exporter missing: {name} ({detail})")
            return 2
        (ROOT / "results_real").mkdir(parents=True, exist_ok=True)
        print("[run_all] monte carlo skeleton: exporters available")
        return 0

    if args.real:
        info = run_real_adapters(ROOT)
        rows = info.get("rows", []) if isinstance(info, dict) else []
        print_coverage(rows)
        if isinstance(info, dict) and "layer_source" in info:
            line = f"[run_all] layer_source: {info['layer_source']}"
            missing_layers = info.get("core_layers_missing") or []
            if missing_layers:
                line += " (core layers missing: " + ", ".join(str(m) for m in missing_layers) + ")"
            print(line)
            files = info.get("core_layer_files") or {}
            if files:
                print("[run_all] core layer files: " + ", ".join(
                    f"{k}={v}" for k, v in files.items()))
        if isinstance(info, dict) and isinstance(info.get("weather"), dict):
            w = info["weather"]
            print(f"[run_all] weather: {w.get('source')} ({w.get('file')})")
        if isinstance(info, dict) and isinstance(info.get("units"), dict):
            units_info = info["units"]
            if units_info.get("found"):
                src = units_info.get("source")
                if src == "committed derived table (organizer file not in repo)":
                    print(f"[run_all] units: {units_info.get('count')} from committed derived table -> {units_info.get('file')} (organizer file not in repo)")
                else:
                    print(f"[run_all] units: {units_info.get('count')} from core_resources -> {units_info.get('file')}")
            else:
                print(f"[run_all] units missing: {units_info.get('message')}")
        missing = [r["item"] for r in rows
                   if not r.get("found") and not str(r.get("item", "")).startswith("outcome:")]
        if args.skip_check:
            return 2 if missing else 0
        from check_contract import main as real_check_main
        generated_known_issues = ROOT / "results_generated" / "known_issues_generated.md"
        check_code = int(real_check_main(["--root", str(ROOT), "--partial", "--profile", "real",
                                     "--write-known-issues", str(generated_known_issues)]))
        if missing:
            print(f"[run_all] real data incomplete: {len(missing)} missing item(s); "
                  "see the coverage table and owner roles above")
            return 2
        if check_code != 0:
            print(f"[run_all] FAILED: check_contract exit {check_code}")
            return check_code
        print("[run_all] real adapters and partial contract checks passed")
        return 0

    saved: dict[str, bytes] = {}
    if args.mock:
        from mock.make_mock import build_all
        build_all(ROOT)
        print(f"[run_all] mock data written in {time.time() - t0:.1f}s")
    else:
        missing = []
        for name, hook in PIPELINE:
            try:
                hook()
                print(f"[run_all] {name}: ok")
            except NotImplementedError as exc:
                print(f"[run_all] {name}: not wired yet ({exc})")
                missing.append(name)
        if missing:
            print("[run_all] real pipeline is not complete: " + ", ".join(missing))
            print("[run_all] use --mock for the Phase 1 data set or --real for the real-data adapters.")
            return 2

    def restore_saved() -> None:
        if saved:
            proc = ROOT / "data" / "processed"
            for name, data in saved.items():
                (proc / name).write_bytes(data)

    if args.skip_check:
        restore_saved()
        return 0

    from check_contract import main as check_main
    check_args = ["--root", str(ROOT)]
    if args.mock:
        check_args.extend(["--mock", "--profile", "mock"])
    check_code = int(check_main(check_args))
    # Restore tracked teammate layers before pytest: tests/test_risk_map.py
    # checks the exported real risk map in data/processed, not the mock one.
    restore_saved()

    # The full-size test builds the mock again, so run it here; plain pytest skips it.
    # FIRELINE_IN_TEST=1 stops recursion when run_all is started from a pytest test.
    pytest_code = 0
    if os.environ.get("FIRELINE_IN_TEST") == "1":
        print("[run_all] FIRELINE_IN_TEST=1: pytest step skipped")
    else:
        print("[run_all] running pytest -q ...")
        env = dict(os.environ, FIRELINE_FULL_SIZE="1")
        proc = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=str(ROOT), env=env)
        pytest_code = int(proc.returncode)

    if check_code != 0 or pytest_code != 0:
        print(f"[run_all] FAILED: check_contract exit {check_code}, pytest exit {pytest_code}")
        return check_code or pytest_code
    print("[run_all] all checks and tests passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
