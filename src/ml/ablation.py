"""Ablation study for the burning_neighbors_frac feature.

Trains every configured model twice on the same spatial train/test split and
the same seeds: once with burning_neighbors_frac and once without it.
Prints and saves a table of ROC-AUC, PR-AUC and Brier score.
"""
import argparse
import numpy as np
import pandas as pd
import yaml
from pathlib import Path
from sklearn.base import clone
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def _make_estimator(name: str, model):
    """Wrap logistic regression with a scaler; use other models as-is."""
    if name == 'logistic_regression':
        return Pipeline([('scaler', StandardScaler()), ('clf', clone(model))])
    return clone(model)


def _evaluate(estimator, X_train, y_train, X_test, y_test) -> dict:
    estimator.fit(X_train, y_train)
    prob = estimator.predict_proba(X_test)[:, 1]
    return {
        'roc_auc': float(roc_auc_score(y_test, prob)),
        'pr_auc': float(average_precision_score(y_test, prob)),
        'brier': float(brier_score_loss(y_test, prob)),
    }


def run_ablation(config_path: str = "config.yaml",
                 output_path: str = "docs/ablation_burning_neighbors.md") -> pd.DataFrame:
    """
    Compare models with and without burning_neighbors_frac.

    Args:
        config_path: Path to config.yaml
        output_path: Markdown file to write the table to

    Returns:
        DataFrame with columns: version, model, roc_auc, pr_auc, brier
    """
    from src.ml.clean_data import load_and_clean
    from src.ml.features import build_features, prepare_features_for_training
    from src.ml.train import get_models, spatial_train_test_split

    config = load_config(config_path)
    data_config = config.get('data', {})
    test_size = data_config.get('test_size', 0.2)
    random_seed = data_config.get('random_seed', 42)

    print("Loading data and building features (with burning neighbors column)...")
    df = load_and_clean(config_path)
    df_features = build_features(df, config_path, use_burning_neighbors=True)
    X_with, y = prepare_features_for_training(df_features)
    if 'burning_neighbors_frac' not in X_with.columns:
        raise RuntimeError("burning_neighbors_frac was not created; check build_features")
    X_without = X_with.drop(columns=['burning_neighbors_frac'])
    coords = df_features[['x', 'y']].copy()

    # One spatial split, reused for both versions
    _, _, _, _, train_mask, test_mask = spatial_train_test_split(
        X_with, y, coords, test_size=test_size, random_state=random_seed
    )
    versions = {
        'with burning_neighbors_frac': (X_with.loc[train_mask], X_with.loc[test_mask]),
        'without burning_neighbors_frac': (X_without.loc[train_mask], X_without.loc[test_mask]),
    }
    y_train = y.loc[train_mask]
    y_test = y.loc[test_mask]
    print(f"Train rows: {len(y_train)}, test rows: {len(y_test)} "
          f"(same spatial split and seed {random_seed} for both versions)")

    models = get_models(config)
    rows = []
    for version, (X_train, X_test) in versions.items():
        for name, base_model in models.items():
            print(f"Training {name} ({version})...")
            metrics = _evaluate(_make_estimator(name, base_model), X_train, y_train, X_test, y_test)
            rows.append({'version': version, 'model': name, **metrics})

    table = pd.DataFrame(rows)[['version', 'model', 'roc_auc', 'pr_auc', 'brier']]

    # Markdown output
    lines = []
    lines.append("# Ablation: burning_neighbors_frac\n")
    lines.append("Same spatial train/test split and random seeds for both versions. "
                 "Scores are test-set ROC-AUC, PR-AUC and Brier score "
                 "(lower Brier is better).\n")
    header = "| Version | Model | ROC-AUC | PR-AUC | Brier |"
    sep = "|---|---|---|---|---|"
    lines.append(header)
    lines.append(sep)
    for _, r in table.iterrows():
        lines.append(f"| {r['version']} | {r['model']} | {r['roc_auc']:.4f} | "
                     f"{r['pr_auc']:.4f} | {r['brier']:.4f} |")

    # Simple delta table (with - without) per model
    lines.append("\n## Difference (with - without)\n")
    lines.append("| Model | ROC-AUC | PR-AUC | Brier |")
    lines.append("|---|---|---|---|")
    for name in models:
        with_row = table[(table['version'] == 'with burning_neighbors_frac') & (table['model'] == name)].iloc[0]
        without_row = table[(table['version'] == 'without burning_neighbors_frac') & (table['model'] == name)].iloc[0]
        lines.append(f"| {name} | {with_row['roc_auc'] - without_row['roc_auc']:+.4f} | "
                     f"{with_row['pr_auc'] - without_row['pr_auc']:+.4f} | "
                     f"{with_row['brier'] - without_row['brier']:+.4f} |")

    lines.append("\n## Note on a legitimate version\n")
    lines.append("`burning_neighbors_frac` is built from the fire labels of neighbouring "
                 "cells at the same time step as the target. This leaks the target, so it is "
                 "off by default (`features.use_burning_neighbors: false`).\n")
    lines.append("A legitimate version would use the simulator's fire state at time t to "
                 "predict ignition at time t+1. At prediction time the previous fire state is "
                 "known, so it does not leak the future target. That feature must be built from "
                 "the simulator state, not from the label of the current time step.\n")

    markdown = "\n".join(lines) + "\n"
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        f.write(markdown)

    print("\n" + table.to_string(index=False))
    print(f"\nSaved ablation report to {output_path}")

    return table


def main():
    parser = argparse.ArgumentParser(description='Ablation study for burning_neighbors_frac')
    parser.add_argument('--config', default='config.yaml', help='Config file path')
    parser.add_argument('--output', default='docs/ablation_burning_neighbors.md',
                        help='Output markdown path')
    args = parser.parse_args()
    run_ablation(args.config, args.output)


if __name__ == "__main__":
    main()
