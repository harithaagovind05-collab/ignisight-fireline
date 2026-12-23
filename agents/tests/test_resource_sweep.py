from __future__ import annotations

import csv
import re
from pathlib import Path

import pytest

RESOURCE_SWEEP = Path("agents/results/resource_sweep.csv")
SCENARIOS = [
    "calm",
    "calm_baseline",
    "wind_shift",
    "windy_dry",
    "windy_shift",
    "dry_multi_ignition",
]
N_UNITS = [1, 2, 3, 4, 5, 6]
SEEDS = list(range(30))
HEADERS = ["n_units", "scenario", "seed", "burned_area_cells", "ended_naturally_or_contained"]


@pytest.fixture(scope="module")
def resource_sweep_df():
    return _read_resource_sweep()


def _read_resource_sweep():
    if not RESOURCE_SWEEP.exists():
        pytest.skip("resource_sweep.csv has not been generated yet")
    with RESOURCE_SWEEP.open(newline="") as f:
        rows = list(csv.DictReader(f))
    import pandas as pd
    df = pd.DataFrame(rows)
    for col in ["n_units", "seed", "burned_area_cells", "ended_naturally_or_contained"]:
        df[col] = df[col].astype(int)
    return df


def test_resource_sweep_exists():
    assert RESOURCE_SWEEP.exists(), "resource_sweep.csv is missing"


def test_resource_sweep_headers(resource_sweep_df):
    assert list(resource_sweep_df.columns) == HEADERS


def test_resource_sweep_shape(resource_sweep_df):
    assert resource_sweep_df.shape == (1080, 5), resource_sweep_df.shape


def test_resource_sweep_exact_n_units_and_scenarios(resource_sweep_df):
    assert set(resource_sweep_df["n_units"].astype(int)) == set(N_UNITS)
    assert set(resource_sweep_df["scenario"]) == set(SCENARIOS)


def test_resource_sweep_row_counts_per_group(resource_sweep_df):
    counts = resource_sweep_df.groupby(["n_units", "scenario"]).size()
    assert counts.shape == (len(N_UNITS) * len(SCENARIOS),)
    assert (counts == 30).all()
    for n in N_UNITS:
        for sc in SCENARIOS:
            assert (counts.loc[n, sc] == 30), (n, sc)


@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize("n_units", N_UNITS)
def test_resource_sweep_seeds_are_0_to_29(resource_sweep_df, scenario, n_units):
    sub = resource_sweep_df[(resource_sweep_df["scenario"] == scenario) & (resource_sweep_df["n_units"] == n_units)]
    seeds = sorted(int(s) for s in sub["seed"].tolist())
    assert seeds == SEEDS


def test_resource_sweep_no_duplicate_rows(resource_sweep_df):
    dupes = resource_sweep_df.duplicated(subset=["n_units", "scenario", "seed"]).sum()
    assert dupes == 0, dupes


def test_resource_sweep_burned_area_integers(resource_sweep_df):
    ba = resource_sweep_df["burned_area_cells"]
    assert (ba >= 0).all()
    assert (ba == ba.astype(int)).all()


def test_resource_sweep_ended_flag_integers(resource_sweep_df):
    ef = resource_sweep_df["ended_naturally_or_contained"]
    assert set(ef.unique()).issubset({0, 100})
