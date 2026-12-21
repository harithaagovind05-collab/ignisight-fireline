"""One-command runner for Mission 01: The Fireline.

Usage:
    python run_all.py --mock    # Phase 1: build full-size mock data, check the contract, run pytest
    python run_all.py           # full pipeline (hooks for the real teammate code)

The real pipeline hooks are placeholders. They will be wired to the teammate
modules (src/data, src/model, src/sim, src/agents, src/viz) in later phases.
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


def write_data_source_flag(root: Path, source: str) -> None:
    """Write results/data_source.json so the dashboard knows where the data came from."""
    results = Path(root) / "results"
    results.mkdir(parents=True, exist_ok=True)
    (results / "data_source.json").write_text(json.dumps({"source": source}), encoding="utf-8")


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
    ap.add_argument("--skip-check", action="store_true", help="do not run check_contract.py at the end")
    args = ap.parse_args(argv)
    t0 = time.time()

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
            print("[run_all] use --mock for the Phase 1 data set.")
            return 2
        write_data_source_flag(ROOT, "real")

    if args.skip_check:
        return 0

    from check_contract import main as check_main
    check_args = ["--root", str(ROOT)]
    if args.mock:
        check_args.append("--mock")
    check_code = int(check_main(check_args))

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
