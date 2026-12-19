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
    config = load_config(config_path)
    pred_config = config.get('prediction', {})
    pipe_config = config.get('pipeline', {})
    leak_config = config.get('leakage', {})
    model_path = pred_config.get('model_path', 'models/')
    intermediate_dir = Path(pipe_config.get('intermediate_dir', 'data/processed'))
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

    results = {}
    df = None
    best_model_name = None

    print("="*60)
    print("WILDFIRE RISK ML PIPELINE")
    print("="*60)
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
        results['predict'] = {
            'shape': list(risk_map.shape),
            'min': float(risk_map.min()),
            'max': float(risk_map.max()),
            'mean': float(risk_map.mean())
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
