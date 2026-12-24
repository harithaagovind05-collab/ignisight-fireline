"""Tests for src.ml.export_metrics (contract-format model metrics)."""
import json
from pathlib import Path

import numpy as np
import pytest

from src.ml.export_metrics import (
    DATA_SOURCE,
    build_metrics_record,
    confusion_at_threshold,
    load_feature_importance,
)

ROOT = Path(__file__).resolve().parents[1]
CONTRACT_METRICS = ROOT / 'platform' / 'data' / 'processed' / 'model_metrics.json'


def test_confusion_at_threshold_tiny_fixture():
    # y_true: 0 0 0 1 1 1; pred at 0.5: 0 1 1 1 0 0 -> TN=1 FP=2 FN=2 TP=1
    y_true = [0, 0, 0, 1, 1, 1]
    y_prob = [0.1, 0.8, 0.5, 0.5, 0.4, 0.2]
    cm = confusion_at_threshold(y_true, y_prob, 0.5)
    assert cm == [[1, 2], [2, 1]]
    assert all(isinstance(v, int) for row in cm for v in row)


def test_feature_importance_sorted_numbers():
    imp_path = ROOT / 'models' / 'feature_importance.csv'
    if not imp_path.exists():
        pytest.skip("Generated artifact models/feature_importance.csv not present (gitignored). Run python -m src.ml.run_pipeline; see README section 'Getting the data'.")
    imp = load_feature_importance(imp_path)
    assert len(imp) == 21
    values = list(imp.values())
    assert values == sorted(values, reverse=True)
    assert all(isinstance(v, float) for v in values)
    assert 'dryness_index' in imp


@pytest.fixture(scope='module')
def record():
    if not (ROOT / 'models' / 'feature_importance.csv').exists():
        pytest.skip("Generated artifact models/feature_importance.csv not present (gitignored). Run python -m src.ml.run_pipeline; see README section 'Getting the data'.")
    try:
        return build_metrics_record()
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.startswith("numpy._core"):
            pytest.skip("legacy synthetic demo model pickled under NumPy 2; skipped on NumPy 1.26")
        raise


def test_record_contract_rules(record):
    for key in ('roc_auc', 'pr_auc', 'brier', 'precision', 'recall', 'f1'):
        assert key in record
        assert 0.0 <= float(record[key]) <= 1.0, key
    cm = np.asarray(record['confusion_matrix'])
    assert cm.shape == (2, 2)
    assert np.issubdtype(cm.dtype, np.integer)
    assert int(cm.min()) >= 0
    tn, fp = int(cm[0, 0]), int(cm[0, 1])
    fn, tp = int(cm[1, 0]), int(cm[1, 1])
    assert record['confusion_counts'] == {'TP': tp, 'FP': fp, 'TN': tn, 'FN': fn}
    assert record['precision'] == pytest.approx(tp / (tp + fp))
    assert record['recall'] == pytest.approx(tp / (tp + fn))
    assert record['data_source'] == DATA_SOURCE
    assert isinstance(record['feature_importance'], dict) and record['feature_importance']
    assert all(isinstance(v, (int, float)) for v in record['feature_importance'].values())
    values = list(record['feature_importance'].values())
    assert values == sorted(values, reverse=True)
    assert record['threshold'] == 0.28
    assert set(record['cv_table']) == {'logistic_regression', 'random_forest', 'xgboost'}


def test_record_matches_saved_calibration_and_training(record):
    cal = json.loads((ROOT / 'docs' / 'calibration_results.json').read_text())
    train = json.loads((ROOT / 'docs' / 'training_results.json').read_text())
    tm = cal['test_metrics']
    assert record['roc_auc'] == pytest.approx(tm['roc_auc'])
    assert record['pr_auc'] == pytest.approx(tm['pr_auc'])
    assert record['brier'] == pytest.approx(tm['brier'])
    assert record['precision'] == pytest.approx(tm['precision'])
    assert record['recall'] == pytest.approx(tm['recall'])
    assert record['f1'] == pytest.approx(tm['f1'])
    assert record['best_model'] == train['best_model']
    assert record['cv_table'] == train['cv_results']
    assert record['calibration_method'] == cal['chosen_method']
    # confusion matrix adds up to the test split size
    assert int(np.asarray(record['confusion_matrix']).sum()) == record['test_set']['size']


def test_written_contract_file_is_valid(record):
    assert CONTRACT_METRICS.exists(), 'Run python -m src.ml.export_metrics first'
    saved = json.loads(CONTRACT_METRICS.read_text(encoding='utf-8'))
    assert saved['data_source'] == 'provided core historical_transitions.csv' 
