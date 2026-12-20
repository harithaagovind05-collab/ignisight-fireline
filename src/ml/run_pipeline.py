"""End-to-end ML pipeline runner for wildfire risk model.

The cleaned dataframe is loaded once and passed between steps. When a step is
skipped, the pipeline loads the saved intermediate output instead:
  - clean -> data/processed/cleaned_data.csv
  - features -> data/processed/features.csv
  - leakage_check -> docs/leakage_results.json
  - train -> models/*.joblib and docs/training_results.json
  - calibrate -> models/<model>_calibrated.joblib and docs/calibration_results.json
"""
import json
import yaml
import pandas as pd
from pathlib import Path


ALL_STEPS = ['clean', 'features', 'leakage_check', 'train', 'calibrate', 'predict', 'plot']


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def save_config(config: dict, config_path: str = "config.yaml") -> None:
    """Save configuration to YAML file."""
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)


def select_best_model(cv_results: dict, primary: str = 'pr_auc_mean',
                      tiebreaker: str = 'roc_auc_mean') -> str:
    """Pick the best model by spatial-CV mean PR-AUC (ROC-AUC tiebreaker)."""
    from src.ml.train import select_best_model_name
    return select_best_model_name(cv_results, primary=primary, tiebreaker=tiebreaker)


def load_best_model_name(config: dict) -> str:
    """Get the best model name from config, or from saved training results."""
    configured = config.get('prediction', {}).get('model_name')
    if configured:
        return configured
    results_file = Path("docs/training_results.json")
    if results_file.exists():
        with open(results_file) as f:
            data = json.load(f)
        if data.get('best_model'):
            return data['best_model']
        cv_results = data.get('cv_results', {})
        if cv_results:
            sel = data.get('selection', {})
            return select_best_model(
                cv_results,
                primary=sel.get('primary', 'pr_auc_mean'),
                tiebreaker=sel.get('tiebreaker', 'roc_auc_mean'),
            )
    return 'random_forest'


def write_model_report(config_path: str = "config.yaml", base_rate_check: dict = None,
                       output_path: str = None) -> str:
    """Write docs/model_report.md from saved training, calibration and ablation results."""
    config = load_config(config_path)
    pred_config = config.get('prediction', {})
    if output_path is None:
        output_path = pred_config.get('report_path', 'docs/model_report.md')

    data_config = config.get('data', {})
    active_source = str(data_config.get('source', 'synthetic'))
    source_dirs = data_config.get('processed_dirs', {}) or {}
    active_folder = source_dirs.get(active_source, f"data/processed/{active_source}")

    lines = ["# Wildfire risk model report\n"]
    lines.append("## Data source\n")
    lines.append(f"- Active data.source: `{active_source}`")
    lines.append(f"- Data folder: `{active_folder}`\n")

    # Model selection and test report
    training_file = Path("docs/training_results.json")
    if training_file.exists():
        with open(training_file) as f:
            data = json.load(f)
        best = data.get('best_model', 'unknown')
        selection = data.get('selection', {})
        cv_results = data.get('cv_results', {})
        test_results = data.get('test_results', {})

        lines.append("## Model selection (spatial cross-validation)\n")
        lines.append(f"Models are compared with {config.get('training', {}).get('cv_folds', 5)}-fold "
                     "spatial cross-validation. Spatial blocks are held out per fold, so nearby "
                     "cells are not shared between train and validation. "
                     f"Primary metric: `{selection.get('primary', 'pr_auc_mean')}` (mean PR-AUC). "
                     f"Tiebreaker: `{selection.get('tiebreaker', 'roc_auc_mean')}` (mean ROC-AUC). "
                     "The test set is used only for the final report.\n")
        if cv_results:
            lines.append("| Model | PR-AUC mean | PR-AUC std | ROC-AUC mean | ROC-AUC std | Brier mean | Recall mean | F1 mean |")
            lines.append("|---|---|---|---|---|---|---|---|")
            for name, m in cv_results.items():
                lines.append(
                    f"| {name} | {m.get('pr_auc_mean', float('nan')):.4f} | {m.get('pr_auc_std', float('nan')):.4f} | "
                    f"{m.get('roc_auc_mean', float('nan')):.4f} | {m.get('roc_auc_std', float('nan')):.4f} | "
                    f"{m.get('brier_mean', float('nan')):.4f} | {m.get('recall_mean', float('nan')):.4f} | "
                    f"{m.get('f1_mean', float('nan')):.4f} |")
        lines.append(f"\nSelected model: **{best}**\n")

        if test_results:
            lines.append("## Final test-set report (not used for selection)\n")
            lines.append("| Model | ROC-AUC | PR-AUC | Recall | F1 |")
            lines.append("|---|---|---|---|---|")
            for name, m in test_results.items():
                lines.append(f"| {name} | {m.get('roc_auc', float('nan')):.4f} | "
                             f"{m.get('pr_auc', float('nan')):.4f} | "
                             f"{m.get('recall', float('nan')):.4f} | "
                             f"{m.get('f1', float('nan')):.4f} |")
            lines.append("")

    # Calibration
    cal_file = Path("docs/calibration_results.json")
    if cal_file.exists():
        with open(cal_file) as f:
            cal = json.load(f)
        lines.append("## Calibration (model, method and threshold chosen on validation)\n")
        lines.append(f"- Model: {cal.get('model_name', 'unknown')}")
        lines.append(f"- Method: {cal.get('chosen_method', 'unknown')} (lowest validation Brier score)")
        lines.append(f"- Decision threshold: {cal.get('decision_threshold', float('nan')):.4f} "
                     f"({cal.get('threshold_metric', 'f1')} on validation)")
        vm = cal.get('validation_metrics', {})
        tm = cal.get('test_metrics', {})
        if vm and tm:
            lines.append("")
            lines.append("| Split | ROC-AUC | PR-AUC | Brier | Precision | Recall | F1 |")
            lines.append("|---|---|---|---|---|---|---|")
            for label, m in (('validation', vm), ('test (once)', tm)):
                lines.append(f"| {label} | {m.get('roc_auc', float('nan')):.4f} | {m.get('pr_auc', float('nan')):.4f} | "
                             f"{m.get('brier', float('nan')):.4f} | {m.get('precision', float('nan')):.4f} | "
                             f"{m.get('recall', float('nan')):.4f} | {m.get('f1', float('nan')):.4f} |")
            lines.append("")

    # Ablation reference
    ablation_file = Path("docs/ablation_burning_neighbors.md")
    if ablation_file.exists():
        lines.append("## Ablation: burning_neighbors_frac\n")
        lines.append("See `docs/ablation_burning_neighbors.md` for the with/without comparison. "
                     "`burning_neighbors_frac` leaks the target (neighbour labels at the same time "
                     "step), so it is off by default (`features.use_burning_neighbors: false`). "
                     "A legitimate version would use the simulator's fire state at time t to "
                     "predict ignition at time t+1.\n")

    # Base-rate check
    lines.append("## Base-rate check: risk map mean vs training fire rate\n")
    if base_rate_check:
        lines.append(f"- Mean of `models/risk_map.npy`: {base_rate_check['map_mean']:.4f}")
        lines.append(f"- Fire rate in training data: {base_rate_check['training_fire_rate']:.4f}")
        lines.append(f"- Ratio: {base_rate_check['ratio']:.2f} "
                     f"(warn if outside {1.0/base_rate_check['max_factor']:.2f} to {base_rate_check['max_factor']:.2f})")
        lines.append(f"- Warning raised: {'YES' if base_rate_check['warning'] else 'no'}\n")
    else:
        lines.append("No base-rate check result available. Run the `predict` step to fill this in.\n")

    lines.append("## How the optimiser should use the risk map\n")
    lines.append("The risk map is a calibrated probability *on the training distribution*. The "
                 "prediction grid is synthetic (fixed July weather, no fire history), so the "
                 "map mean can differ from the training fire rate.\n")
    lines.append("- If the base-rate check **passes** (ratio between 0.5 and 2), the raw value can be "
                 "read as a risk probability for the training-like conditions, and also used as a "
                 "ranking score.")
    lines.append("- If the base-rate check **warns** (ratio above 2 or below 0.5), do **not** use the raw "
                 "probability as an expected fire frequency or expected burned area. Use the map as a "
                 "**rank** instead: pick the top-k share of cells, or normalise to quantiles, so the "
                 "optimiser only relies on the relative ordering of cells.")
    lines.append("- In both cases the relative ordering is the part that transfers best to the "
                 "simulator. The raw probability is only as good as the base rate and the "
                 "calibration data; re-check the base rate when real historical fire data arrives.")
    lines.append("")

    markdown = "\n".join(lines) + "\n"
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        f.write(markdown)
    print(f"Model report saved to {output_path}")
    return output_path


def _load_or_build_csv(path: Path, builder, label: str) -> pd.DataFrame:
    """Load a saved intermediate CSV, or compute and save it if missing."""
    if path.exists():
        print(f"    Loaded saved {label} from {path}")
        return pd.read_csv(path)
    print(f"    No saved {label} at {path}; computing it now...")
    df = builder()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def run_pipeline(config_path: str = "config.yaml", steps: list = None) -> dict:
    """
    Run the complete ML pipeline from raw data to risk map.

    Args:
        config_path: Path to config.yaml
        steps: List of steps to run. Options:
            'clean', 'features', 'leakage_check', 'train', 'calibrate', 'predict', 'plot'
            Default: all steps

    Returns:
        Dictionary with pipeline results
    """
    from src.ml.clean_data import get_active_source, get_source_dir

    config = load_config(config_path)
    pred_config = config.get('prediction', {})
    pipe_config = config.get('pipeline', {})
    leak_config = config.get('leakage', {})
    model_path = pred_config.get('model_path', 'models/')
    active_source = get_active_source(config)
    source_dir = get_source_dir(config)
    # Intermediates live in the folder that matches the active data.source
    intermediate_dir = Path(pipe_config.get('intermediate_dir') or source_dir)
    cleaned_path = intermediate_dir / 'cleaned_data.csv'
    features_path = intermediate_dir / 'features.csv'
    leakage_results_path = Path(leak_config.get('results_path', 'docs/leakage_results.json'))

    if steps is None:
        steps = list(ALL_STEPS)
    unknown = [s for s in steps if s not in ALL_STEPS]
    if unknown:
        raise ValueError(f"Unknown pipeline step(s): {unknown}. Valid: {ALL_STEPS}")
    # Always run in canonical order
    steps = [s for s in ALL_STEPS if s in steps]

    results = {
        'data_source': {'source': active_source, 'folder': str(intermediate_dir)}
    }
    df = None
    best_model_name = None

    print("="*60)
    print("WILDFIRE RISK ML PIPELINE")
    print("="*60)
    print(f"Active data source: {active_source} (folder: {intermediate_dir})")
    print(f"Steps to run: {steps}")
    print(f"Step numbers below refer to the full 7-step pipeline.\n")

    needs_cleaned_df = 'clean' in steps or 'features' in steps
    needs_feature_df = any(s in steps for s in ('features', 'leakage_check', 'train', 'calibrate'))
    step_no = {name: i + 1 for i, name in enumerate(ALL_STEPS)}

    def ensure_cleaned_df():
        nonlocal df
        if df is not None:
            return df
        from src.ml.clean_data import load_and_clean
        df = _load_or_build_csv(cleaned_path, lambda: load_and_clean(config_path), 'cleaned data')
        return df

    # Step 1: Clean data
    if 'clean' in steps:
        print(f"\n[{step_no['clean']}/7] Cleaning data...")
        from src.ml.clean_data import load_and_clean
        df = load_and_clean(config_path)
        cleaned_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cleaned_path, index=False)
        print(f"    Saved cleaned data to {cleaned_path}")
        results['clean_data'] = {'shape': df.shape, 'target_dist': df['fire'].value_counts().to_dict()}
        print(f"    Cleaned data shape: {df.shape}")
    elif needs_cleaned_df:
        # A later step needs cleaned data; reuse the saved output
        ensure_cleaned_df()

    # Step 2: Build features
    if 'features' in steps:
        print(f"\n[{step_no['features']}/7] Building features...")
        from src.ml.features import build_features
        ensure_cleaned_df()
        df = build_features(df, config_path)
        features_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(features_path, index=False)
        print(f"    Saved engineered features to {features_path}")
        results['features'] = {'shape': df.shape, 'n_columns': len(df.columns)}
        print(f"    Features shape: {df.shape}")
    elif needs_feature_df:
        # Later steps need engineered features; reuse the saved output
        from src.ml.features import build_features
        df = _load_or_build_csv(
            features_path,
            lambda: build_features(ensure_cleaned_df(), config_path),
            'engineered features',
        )

    # Step 3: Leakage check
    if 'leakage_check' in steps:
        print(f"\n[{step_no['leakage_check']}/7] Checking for target leakage...")
        from src.ml.leakage_check import run_leakage_check
        leakage_results = run_leakage_check(config_path, df=df)
        leakage_results_path.parent.mkdir(parents=True, exist_ok=True)
        with open(leakage_results_path, 'w') as f:
            json.dump(leakage_results, f, indent=2)
        results['leakage_check'] = leakage_results
        if leakage_results['suspected_leakage']:
            print("    ⚠️  WARNING: Potential leakage detected!")
        else:
            print("    ✅ No leakage detected")

    # Step 4: Train models
    if 'train' in steps:
        print(f"\n[{step_no['train']}/7] Training models...")
        from src.ml.train import main as train_main
        test_results, cv_results, _ = train_main(config_path, df=df)
        best_model_name = select_best_model(cv_results)
        results['train'] = {
            'test_results': test_results,
            'cv_results': cv_results,
            'best_model': best_model_name
        }
        print(f"    Best model (by spatial-CV mean PR-AUC): {best_model_name}")
    else:
        best_model_name = load_best_model_name(config)

    # Step 5: Calibrate
    if 'calibrate' in steps:
        print(f"\n[{step_no['calibrate']}/7] Calibrating probabilities...")
        from src.ml.calibration import run_calibration
        if best_model_name is None:
            best_model_name = load_best_model_name(config)
        cal_results = run_calibration(config_path, df=df, model_name=best_model_name)
        results['calibration'] = cal_results
    elif 'predict' in steps:
        # Predict will use calibrated model if it exists, based on saved files
        pass

    # Step 6: Predict risk map
    if 'predict' in steps:
        print(f"\n[{step_no['predict']}/7] Generating risk map...")
        from src.ml.predict import main as predict_main
        risk_map = predict_main(config_path)
        from src.ml.predict import check_base_rate, get_training_fire_rate
        max_factor = pred_config.get('base_rate_max_factor', 2.0)
        fire_rate = get_training_fire_rate(
            config_path,
            df if (df is not None and 'fire' in df.columns) else None,
        )
        base_rate_check = check_base_rate(
            risk_map, fire_rate, max_factor=max_factor, verbose=False
        )
        results['predict'] = {
            'shape': list(risk_map.shape),
            'dtype': str(risk_map.dtype),
            'min': float(risk_map.min()),
            'max': float(risk_map.max()),
            'mean': float(risk_map.mean()),
            'base_rate_check': base_rate_check,
        }
        write_model_report(config_path, base_rate_check=base_rate_check)

        # Vulnerability map from the risk map and the grid layers
        from src.ml.vulnerability import run_vulnerability
        vuln_map = run_vulnerability(config_path, risk_map=risk_map)
        results['vulnerability'] = {
            'shape': list(vuln_map.shape),
            'dtype': str(vuln_map.dtype),
            'min': float(vuln_map.min()),
            'max': float(vuln_map.max()),
        }

        # Spread prior for one 10-minute step
        from src.ml.spread_prior import run_spread_prior
        spread = run_spread_prior(config_path)
        results['spread_prior'] = {
            'shape': list(spread.shape),
            'dtype': str(spread.dtype),
            'min': float(spread.min()),
            'max': float(spread.max()),
            'mean': float(spread.mean()),
        }

    # Step 7: Generate plots
    if 'plot' in steps:
        print(f"\n[{step_no['plot']}/7] Generating plots...")
        from src.ml.plot_importance import generate_all_plots
        generate_all_plots(config_path)
        results['plot'] = 'completed'

    print("\n" + "="*60)
    print("PIPELINE COMPLETE")
    print("="*60)
    print(f"\nOutputs:")
    print(f"  - Intermediates: {intermediate_dir}/")
    print(f"  - Models: {model_path}")
    print(f"  - Risk map: {pred_config.get('output_path', 'models/risk_map.npy')}")
    print(f"  - Plots: docs/")
    print(f"  - Logs: docs/data_issues_log.md")

    return results


def main():
    """Main entry point for command-line execution."""
    import argparse

    parser = argparse.ArgumentParser(description='Run wildfire risk ML pipeline')
    parser.add_argument('--config', default='config.yaml', help='Config file path')
    parser.add_argument('--steps', nargs='+', choices=ALL_STEPS,
                        help='Specific steps to run (default: all)')

    args = parser.parse_args()

    run_pipeline(args.config, args.steps)


if __name__ == "__main__":
    main()
