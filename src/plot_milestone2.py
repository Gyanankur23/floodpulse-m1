"""
FloodPulse Milestone 2 - Visualization and Error Audit Plots
Generates feature importance plots and error analysis visualizations.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
import joblib
import os

# Set style for clean, publication-quality plots
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

FEATURE_COLS = [
    "rain_1h_mm", "rain_3h_mm", "rain_6h_mm",
    "tide_height_m", "tide_rising", "tide_is_high_window"
]

FEATURE_NAMES = [
    "1h Rain (mm)", "3h Rain (mm)", "6h Rain (mm)",
    "Tide Height (m)", "Tide Rising", "High Tide Window"
]

TARGET_COL = "waterlogged_next_3h"


def load_data():
    """Load hourly data."""
    df = pd.read_csv("data/floodpulse_hourly_m1.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def time_based_split(df, train_end_date="2025-08-14"):
    """Strict time-based split."""
    train_end = pd.to_datetime(train_end_date)
    train_df = df[df["timestamp"] <= train_end].copy()
    test_df = df[df["timestamp"] > train_end].copy()
    return train_df, test_df


def train_models_for_importance(X_train, y_train):
    """Train models to extract feature importance."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    import lightgbm as lgb
    
    models = {}
    
    # Logistic Regression
    log_reg = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42))
    ])
    log_reg.fit(X_train, y_train)
    models["logistic_regression"] = log_reg
    
    # Random Forest
    rf = RandomForestClassifier(
        n_estimators=100, max_depth=10, min_samples_split=10,
        class_weight="balanced", random_state=42, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    models["random_forest"] = rf
    
    # LightGBM
    lgb_clf = lgb.LGBMClassifier(
        n_estimators=100, learning_rate=0.1, max_depth=6,
        class_weight="balanced", random_state=42, verbose=-1
    )
    lgb_clf.fit(X_train, y_train)
    models["lightgbm"] = lgb_clf
    
    return models


def plot_feature_importance(models, output_path):
    """Generate feature importance comparison plot."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Logistic Regression (absolute coefficients)
    log_reg = models["logistic_regression"]
    if hasattr(log_reg, "named_steps"):
        coef = np.abs(log_reg.named_steps["clf"].coef_[0])
    else:
        coef = np.abs(log_reg.coef_[0])
    coef = coef / coef.sum() * 100  # Normalize to percentage
    
    axes[0].barh(FEATURE_NAMES, coef, color='steelblue')
    axes[0].set_xlabel('Importance (%)', fontsize=11)
    axes[0].set_title('Logistic Regression\n(Absolute Coefficients)', fontsize=13, fontweight='bold')
    axes[0].invert_yaxis()
    
    # Random Forest
    rf = models["random_forest"]
    rf_importance = rf.feature_importances_ / rf.feature_importances_.sum() * 100
    axes[1].barh(FEATURE_NAMES, rf_importance, color='forestgreen')
    axes[1].set_xlabel('Importance (%)', fontsize=11)
    axes[1].set_title('Random Forest\n(Gini Importance)', fontsize=13, fontweight='bold')
    axes[1].invert_yaxis()
    
    # LightGBM
    lgb_clf = models["lightgbm"]
    lgb_importance = lgb_clf.feature_importances_ / lgb_clf.feature_importances_.sum() * 100
    axes[2].barh(FEATURE_NAMES, lgb_importance, color='coral')
    axes[2].set_xlabel('Importance (%)', fontsize=11)
    axes[2].set_title('LightGBM\n(Split Importance)', fontsize=13, fontweight='bold')
    axes[2].invert_yaxis()
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved feature importance plot to {output_path}")


def plot_error_comparison(error_analysis, output_path):
    """Generate error analysis comparison plot."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    models = list(error_analysis.keys())
    model_names = ["Logistic Regression", "Random Forest", "LightGBM"]
    
    # Extract error data
    fn_counts = [error_analysis[m]["false_negatives"]["count"] for m in models]
    fp_counts = [error_analysis[m]["false_positives"]["count"] for m in models]
    fn_rates = [error_analysis[m]["false_negative_rate"] for m in models]
    fp_rates = [error_analysis[m]["false_positive_rate"] for m in models]
    
    # False Negatives vs False Positives
    x = np.arange(len(models))
    width = 0.35
    axes[0, 0].bar(x - width/2, fn_counts, width, label='False Negatives', color='salmon')
    axes[0, 0].bar(x + width/2, fp_counts, width, label='False Positives', color='lightblue')
    axes[0, 0].set_ylabel('Count', fontsize=11)
    axes[0, 0].set_title('Misclassification Counts', fontsize=13, fontweight='bold')
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(model_names)
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Error Rates
    axes[0, 1].bar(x - width/2, fn_rates, width, label='False Negative Rate', color='salmon')
    axes[0, 1].bar(x + width/2, fp_rates, width, label='False Positive Rate', color='lightblue')
    axes[0, 1].set_ylabel('Rate', fontsize=11)
    axes[0, 1].set_title('Error Rates', fontsize=13, fontweight='bold')
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(model_names)
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # False Negative Analysis - Avg Rain
    fn_avg_rain = [error_analysis[m]["false_negatives"]["avg_rain_3h"] for m in models]
    axes[1, 0].bar(model_names, fn_avg_rain, color='orange', alpha=0.7)
    axes[1, 0].set_ylabel('Avg 3h Rain (mm)', fontsize=11)
    axes[1, 0].set_title('False Negatives: Avg Rainfall (3h)', fontsize=13, fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3, axis='y')
    
    # False Negative Analysis - High Tide Rate
    fn_high_tide = [error_analysis[m]["false_negatives"]["high_tide_rate"] * 100 for m in models]
    axes[1, 1].bar(model_names, fn_high_tide, color='teal', alpha=0.7)
    axes[1, 1].set_ylabel('High Tide Rate (%)', fontsize=11)
    axes[1, 1].set_title('False Negatives: High Tide Conditions', fontsize=13, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved error comparison plot to {output_path}")


def plot_model_comparison_metrics(metrics_path, output_path):
    """Generate model metrics comparison plot."""
    with open(metrics_path, "r") as f:
        metrics = json.load(f)
    
    models = list(metrics.keys())
    model_names = ["Logistic Regression", "Random Forest", "LightGBM"]
    
    metric_names = ["precision", "recall", "f1", "roc_auc", "pr_auc"]
    metric_labels = ["Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"]
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Metrics comparison
    x = np.arange(len(metric_names))
    width = 0.25
    
    for i, (model_key, model_name, color) in enumerate(zip(models, model_names, ['steelblue', 'forestgreen', 'coral'])):
        values = [metrics[model_key][m] for m in metric_names]
        axes[0].bar(x + i*width, values, width, label=model_name, color=color)
    
    axes[0].set_ylabel('Score', fontsize=11)
    axes[0].set_title('Model Metrics Comparison', fontsize=13, fontweight='bold')
    axes[0].set_xticks(x + width)
    axes[0].set_xticklabels(metric_labels, rotation=45, ha='right')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis='y')
    axes[0].set_ylim([0, 1])
    
    # F1 vs Recall trade-off
    f1_scores = [metrics[m]["f1"] for m in models]
    recall_scores = [metrics[m]["recall"] for m in models]
    
    for i, (model_name, color) in enumerate(zip(model_names, ['steelblue', 'forestgreen', 'coral'])):
        axes[1].scatter(recall_scores[i], f1_scores[i], s=200, label=model_name, color=color, alpha=0.7)
        axes[1].annotate(model_name, (recall_scores[i], f1_scores[i]), 
                        xytext=(5, 5), textcoords='offset points', fontsize=9)
    
    axes[1].set_xlabel('Recall', fontsize=11)
    axes[1].set_ylabel('F1-Score', fontsize=11)
    axes[1].set_title('Recall vs F1-Score Trade-off', fontsize=13, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xlim([0, 1])
    axes[1].set_ylim([0, 0.5])
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved model comparison plot to {output_path}")


def main():
    """Main visualization pipeline for Milestone 2."""
    print("=== FloodPulse Milestone 2 - Visualization ===\n")
    
    # Create artifacts directory
    os.makedirs("artifacts", exist_ok=True)
    
    # Load data
    df = load_data()
    train_df, test_df = time_based_split(df)
    X_train = train_df[FEATURE_COLS].values
    y_train = train_df[TARGET_COL].values
    
    # Train models for feature importance
    models = train_models_for_importance(X_train, y_train)
    
    # Generate feature importance plot
    plot_feature_importance(models, "artifacts/milestone2_feature_importance.png")
    
    # Load error analysis
    with open("models/milestone2_error_audit.json", "r") as f:
        error_analysis = json.load(f)
    
    # Generate error comparison plot
    plot_error_comparison(error_analysis, "artifacts/milestone2_error_analysis.png")
    
    # Generate model comparison plot
    plot_model_comparison_metrics("models/milestone2_metrics.json", "artifacts/milestone2_model_comparison.png")
    
    print("\n=== All Milestone 2 plots generated successfully ===")


if __name__ == "__main__":
    main()
