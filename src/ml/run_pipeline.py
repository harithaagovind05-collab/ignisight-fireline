"""End-to-end ML pipeline runner for wildfire risk model."""
import sys
import yaml
from pathlib import Path


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def save_config(config: dict, config_path: str = "config.yaml") -> None:
    """Save configuration to YAML file."""
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)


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

    all_steps = ['clean', 'features', 'leakage_check', 'train', 'calibrate', 'predict', 'plot']
    if steps is None:
        steps = all_steps

    results = {}

    print("="*60)
    print("WILDFIRE RISK ML PIPELINE")
    print("="*60)
    print(f"Steps to run: {steps}")
    print()

    # Step 1: Clean data
    if 'clean' in steps:
        print("\n[1/7] Cleaning data...")
        from src.ml.clean_data import load_and_clean
        df = load_and_clean(config_path)
        results['clean_data'] = {'shape': df.shape, 'target_dist': df['fire'].value_counts().to_dict()}
        print(f"    Cleaned data shape: {df.shape}")

    # Step 2: Build features
    if 'features' in steps:
        print("\n[2/7] Building features...")
        from src.ml.features import build_features
        df = build_features(df, config_path)
        results['features'] = {'shape': df.shape, 'n_features': len(df.columns)}
        print(f"    Features shape: {df.shape}")

    # Step 3: Leakage check
    if 'leakage_check' in steps:
        print("\n[3/7] Checking for target leakage...")
        from src.ml.leakage_check import run_leakage_check
        leakage_results = run_leakage_check(config_path)
        results['leakage_check'] = leakage_results
        if leakage_results['suspected_leakage']:
            print("    ⚠️  WARNING: Potential leakage detected!")
        else:
            print("    ✅ No leakage detected")

    # Step 4: Train models
    if 'train' in steps:
        print("\n[4/7] Training models...")
        from src.ml.train import main as train_main
        test_results, cv_results, best_model = train_main(config_path)
        results['train'] = {
            'test_results': test_results,
            'cv_results': cv_results,
            'best_model': 'random_forest'
        }

    # Step 5: Calibrate
    if 'calibrate' in steps:
        print("\n[5/7] Calibrating probabilities...")
        from src.ml.calibration import run_calibration
        cal_results = run_calibration(config_path)
        results['calibration'] = cal_results

    # Step 6: Predict risk map
    if 'predict' in steps:
        print("\n[6/7] Generating risk map...")
        from src.ml.predict import main as predict_main
        risk_map = predict_main(config_path)
        results['predict'] = {
            'shape': risk_map.shape,
            'min': float(risk_map.min()),
            'max': float(risk_map.max()),
            'mean': float(risk_map.mean())
        }

    # Step 7: Generate plots
    if 'plot' in steps:
        print("\n[7/7] Generating plots...")
        from src.ml.plot_importance import generate_all_plots
        generate_all_plots(config_path)
        results['plot'] = 'completed'

    print("\n" + "="*60)
    print("PIPELINE COMPLETE")
    print("="*60)
    print(f"\nOutputs:")
    print(f"  - Models: models/")
    print(f"  - Risk map: models/risk_map.npy")
    print(f"  - Plots: docs/")
    print(f"  - Logs: docs/data_issues_log.md")

    return results


def main():
    """Main entry point for command-line execution."""
    import argparse

    parser = argparse.ArgumentParser(description='Run wildfire risk ML pipeline')
    parser.add_argument('--config', default='config.yaml', help='Config file path')
    parser.add_argument('--steps', nargs='+', choices=[
        'clean', 'features', 'leakage_check', 'train', 'calibrate', 'predict', 'plot'
    ], help='Specific steps to run (default: all)')

    args = parser.parse_args()

    run_pipeline(args.config, args.steps)


if __name__ == "__main__":
    main()