import pandas as pd

from agents.metrics import EXPERIMENT_METRICS, summarize


def test_summary_has_mean_and_ci_per_metric():
    data = pd.DataFrame(
        {
            "variant": ["a", "a", "a", "b", "b", "b"],
            "burned_area": [1, 2, 3, 4, 5, 6],
            "containment_time": [1, 2, 3, 4, 5, 6],
            "resources_used": [1, 2, 3, 4, 5, 6],
            "distance_travelled": [1, 2, 3, 4, 5, 6],
        }
    )
    summary = summarize(data)
    assert list(summary["metric"].drop_duplicates()) == EXPERIMENT_METRICS
    assert (summary["ci95_low"] <= summary["mean"]).all()
    assert (summary["mean"] <= summary["ci95_high"]).all()
    assert (summary["n"] == 3).all()
