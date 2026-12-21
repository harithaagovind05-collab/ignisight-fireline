"""Feature importance visualization for wildfire risk model."""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import yaml
from pathlib import Path
import joblib


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def plot_feature_importance(importance_df: pd.DataFrame,
                            top_k: int = 20,
                            output_path: str = "docs/feature_importance.png",
                            title: str = "Feature Importance - Wildfire Risk Model") -> None:
    """
    Create a horizontal bar plot of feature importance.

    Args:
        importance_df: DataFrame with 'feature' and 'importance' columns
        top_k: Number of top features to show
        output_path: Path to save the plot
        title: Plot title
    """
    # Get top k features
    top_features = importance_df.head(top_k).copy()

    # Create figure
    fig, ax = plt.subplots(figsize=(10, max(6, top_k * 0.3)))

    # Plot horizontal bars
    bars = ax.barh(range(len(top_features)), top_features['importance'],
                    color='#2E86AB', edgecolor='#A23B72', linewidth=0.5)

    # Customize
    ax.set_yticks(range(len(top_features)))
    ax.set_yticklabels(top_features['feature'], fontsize=10)
    ax.set_xlabel('Importance', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    ax.invert_yaxis()  # Most important at top

    # Add value labels on bars
    for i, (idx, row) in enumerate(top_features.iterrows()):
        ax.text(row['importance'] + 0.001, i, f"{row['importance']:.4f}",
                va='center', fontsize=9, fontweight='bold')

    # Style
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='x', alpha=0.3, linestyle='--')

    plt.tight_layout()

    # Save
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"Feature importance plot saved to {output_path}")


def plot_model_comparison(results: dict,
                          output_path: str = "docs/model_comparison.png") -> None:
    """
    Create a grouped bar chart comparing model metrics.

    Args:
        results: Dictionary with model names as keys and metrics dict as values
        output_path: Path to save the plot
    """
    models = list(results.keys())
    metrics = ['roc_auc', 'pr_auc', 'recall', 'f1']

    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(models))
    width = 0.2

    colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D']

    for i, metric in enumerate(metrics):
        values = [results[m][metric] for m in models]
        bars = ax.bar(x + i * width - 1.5 * width, values, width,
                      label=metric.upper(), color=colors[i], edgecolor='white', linewidth=0.5)

        # Add value labels
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                   f'{val:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    ax.set_xlabel('Model', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace('_', ' ').title() for m in models], fontsize=11)
    ax.legend(fontsize=10)
    ax.set_ylim(0, 1.15)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"Model comparison plot saved to {output_path}")


def plot_risk_map(risk_map: np.ndarray,
                  output_path: str = "docs/risk_map.png",
                  title: str = "Wildfire Risk Map") -> None:
    """
    Create a heatmap visualization of the risk map.

    Args:
        risk_map: 2D array of risk probabilities
        output_path: Path to save the plot
        title: Plot title
    """
    fig, ax = plt.subplots(figsize=(8, 7))

    im = ax.imshow(risk_map, cmap='hot_r', interpolation='bilinear',
                   vmin=0, vmax=1, origin='upper')

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Fire Risk Probability', fontsize=11)
    cbar.ax.tick_params(labelsize=10)

    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel('X Coordinate', fontsize=11)
    ax.set_ylabel('Y Coordinate', fontsize=11)

    # Add grid
    ax.grid(True, alpha=0.2, linestyle='--')

    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"Risk map plot saved to {output_path}")


def plot_roc_curves(models: dict, X_test: pd.DataFrame, y_test: pd.Series,
                    output_path: str = "docs/roc_curves.png") -> None:
    """
    Plot ROC curves for all models.

    Args:
        models: Dictionary of trained models
        X_test: Test features
        y_test: Test targets
        output_path: Path to save the plot
    """
    from sklearn.metrics import roc_curve, auc
    from sklearn.preprocessing import StandardScaler

    fig, ax = plt.subplots(figsize=(8, 7))

    colors = {'logistic_regression': '#2E86AB',
              'random_forest': '#A23B72',
              'xgboost': '#F18F01'}

    scaler = StandardScaler()
    X_test_scaled = scaler.fit_transform(X_test)

    for name, model in models.items():
        if name == 'logistic_regression':
            probs = model.predict_proba(X_test_scaled)[:, 1]
        else:
            probs = model.predict_proba(X_test)[:, 1]

        fpr, tpr, _ = roc_curve(y_test, probs)
        roc_auc = auc(fpr, tpr)

        ax.plot(fpr, tpr, color=colors.get(name, 'gray'), lw=2,
                label=f'{name.replace("_", " ").title()} (AUC = {roc_auc:.3f})')

    # Diagonal line
    ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5)

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=11)
    ax.set_ylabel('True Positive Rate', fontsize=11)
    ax.set_title('ROC Curves - Wildfire Risk Models', fontsize=14, fontweight='bold', pad=15)
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"ROC curves plot saved to {output_path}")


def plot_precision_recall_curves(models: dict, X_test: pd.DataFrame, y_test: pd.Series,
                                  output_path: str = "docs/pr_curves.png") -> None:
    """
    Plot Precision-Recall curves for all models.

    Args:
        models: Dictionary of trained models
        X_test: Test features
        y_test: Test targets
        output_path: Path to save the plot
    """
    from sklearn.metrics import precision_recall_curve, average_precision_score
    from sklearn.preprocessing import StandardScaler

    fig, ax = plt.subplots(figsize=(8, 7))

    colors = {'logistic_regression': '#2E86AB',
              'random_forest': '#A23B72',
              'xgboost': '#F18F01'}

    scaler = StandardScaler()
    X_test_scaled = scaler.fit_transform(X_test)

    # Baseline (random classifier)
    baseline = y_test.mean()
    ax.axhline(y=baseline, color='k', linestyle='--', lw=1, alpha=0.5,
               label=f'Baseline (AP = {baseline:.3f})')

    for name, model in models.items():
        if name == 'logistic_regression':
            probs = model.predict_proba(X_test_scaled)[:, 1]
        else:
            probs = model.predict_proba(X_test)[:, 1]

        precision, recall, _ = precision_recall_curve(y_test, probs)
        ap = average_precision_score(y_test, probs)

        ax.plot(recall, precision, color=colors.get(name, 'gray'), lw=2,
                label=f'{name.replace("_", " ").title()} (AP = {ap:.3f})')

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('Recall', fontsize=11)
    ax.set_ylabel('Precision', fontsize=11)
    ax.set_title('Precision-Recall Curves - Wildfire Risk Models', fontsize=14, fontweight='bold', pad=15)
    ax.legend(loc='lower left', fontsize=10)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"PR curves plot saved to {output_path}")


def generate_all_plots(config_path: str = "config.yaml") -> None:
    """Generate all visualization plots."""
    config = load_config(config_path)
    vis_config = config.get('visualization', {})
    importance_path = vis_config.get('importance_plot_path', 'docs/feature_importance.png')
    top_k = vis_config.get('top_k_features', 20)
    model_path = config.get('prediction', {}).get('model_path', 'models/')

    print("Generating visualization plots...")

    # 1. Feature importance
    importance_file = Path(model_path) / "feature_importance.csv"
    if importance_file.exists():
        importance_df = pd.read_csv(importance_file)
        plot_feature_importance(importance_df, top_k=top_k, output_path=importance_path)
    else:
        print(f"Feature importance file not found: {importance_file}")

    # 2. Load training results for model comparison
    results_file = Path("docs/training_results.json")
    if results_file.exists():
        import json
        with open(results_file) as f:
            results_data = json.load(f)
        test_results = results_data.get('test_results', {})
        if test_results:
            plot_model_comparison(test_results, output_path="docs/model_comparison.png")

    # 3. Risk map
    risk_map_file = Path(model_path) / "risk_map.npy"
    if risk_map_file.exists():
        risk_map = np.load(risk_map_file)
        plot_risk_map(risk_map, output_path="docs/risk_map.png")

    print("All plots generated!")


if __name__ == "__main__":
    generate_all_plots()