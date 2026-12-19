"""
FloodPulse Milestone 1 - Evaluation and Plotting
Generates evaluation plots and saves them to artifacts/.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve, auc
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import os

# Set style for clean, publication-quality plots
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

FEATURE_COLS = [
    "rain_1h_mm", "rain_3h_mm", "rain_6h_mm",
    "tide_height_m", "tide_rising", "tide_is_high_window"
]

TARGET_COL = "waterlogged_next_3h"


def load_data():
    """Load junctions and hourly data."""
    junctions_df = pd.read_csv("data/junctions.csv")
    hourly_df = pd.read_csv("data/floodpulse_hourly_m1.csv")
    hourly_df["timestamp"] = pd.to_datetime(hourly_df["timestamp"])
    return junctions_df, hourly_df


def time_based_split(df, train_end_date="2025-08-14"):
    """Strict time-based split."""
    train_end = pd.to_datetime(train_end_date)
    train_df = df[df["timestamp"] <= train_end].copy()
    test_df = df[df["timestamp"] > train_end].copy()
    return train_df, test_df


def train_and_predict(X_train, y_train, X_test):
    """Train all models and return predictions."""
    predictions = {}
    probabilities = {}
    
    # Dummy
    dummy = DummyClassifier(strategy="most_frequent", random_state=42)
    dummy.fit(X_train, y_train)
    predictions["dummy"] = dummy.predict(X_test)
    probabilities["dummy"] = dummy.predict_proba(X_test)[:, 1]
    
    # Logistic Regression
    log_reg = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42))
    ])
    log_reg.fit(X_train, y_train)
    predictions["logistic_regression"] = log_reg.predict(X_test)
    probabilities["logistic_regression"] = log_reg.predict_proba(X_test)[:, 1]
    
    # HistGradientBoosting
    hgb = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, max_depth=5, random_state=42)
    hgb.fit(X_train, y_train)
    predictions["hist_gradient_boosting"] = hgb.predict(X_test)
    probabilities["hist_gradient_boosting"] = hgb.predict_proba(X_test)[:, 1]
    
    return predictions, probabilities


def plot_data_preview(junctions_df, hourly_df, output_path):
    """Generate data preview table image."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    # Junctions table
    junctions_display = junctions_df[['junction_name', 'city', 'ward_zone', 'latitude', 'longitude', 'elevation_m', 'drainage_bottleneck_score']].head(10)
    axes[0].axis('tight')
    axes[0].axis('off')
    table1 = axes[0].table(
        cellText=junctions_display.values,
        colLabels=junctions_display.columns,
        cellLoc='center',
        loc='center'
    )
    table1.auto_set_font_size(False)
    table1.set_fontsize(9)
    table1.scale(1, 2)
    axes[0].set_title('Junction Metadata (Sample of 18 Junctions)', fontsize=14, fontweight='bold', pad=20)
    
    # Hourly data table
    hourly_sample = hourly_df[['timestamp', 'junction_id', 'rain_1h_mm', 'rain_3h_mm', 'tide_height_m', 'waterlogged_next_3h']].head(10)
    hourly_sample['timestamp'] = hourly_sample['timestamp'].dt.strftime('%Y-%m-%d %H:%M')
    axes[1].axis('tight')
    axes[1].axis('off')
    table2 = axes[1].table(
        cellText=hourly_sample.values,
        colLabels=hourly_sample.columns,
        cellLoc='center',
        loc='center'
    )
    table2.auto_set_font_size(False)
    table2.set_fontsize(9)
    table2.scale(1, 2)
    axes[1].set_title('Hourly FloodPulse Data (Sample of 25,920 Records)', fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved data preview to {output_path}")


def plot_confusion_matrices(y_test, predictions, output_path):
    """Generate side-by-side confusion matrices."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    models_to_plot = ["logistic_regression", "hist_gradient_boosting"]
    model_names = ["Logistic Regression", "HistGradientBoosting"]
    
    for idx, (model_key, model_name) in enumerate(zip(models_to_plot, model_names)):
        cm = confusion_matrix(y_test, predictions[model_key])
        
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Not Waterlogged', 'Waterlogged'],
            yticklabels=['Not Waterlogged', 'Waterlogged'],
            ax=axes[idx], cbar_kws={'label': 'Count'}
        )
        axes[idx].set_title(f'{model_name}\nConfusion Matrix', fontsize=13, fontweight='bold')
        axes[idx].set_xlabel('Predicted Label', fontsize=11)
        axes[idx].set_ylabel('True Label', fontsize=11)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved confusion matrices to {output_path}")


def plot_pr_roc_curves(y_test, probabilities, output_path):
    """Generate Precision-Recall and ROC curves."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    # ROC Curve
    models = ["dummy", "logistic_regression", "hist_gradient_boosting"]
    model_names = ["Dummy (Most Frequent)", "Logistic Regression", "HistGradientBoosting"]
    colors = ["gray", "blue", "green"]
    
    for model_key, model_name, color in zip(models, model_names, colors):
        fpr, tpr, _ = roc_curve(y_test, probabilities[model_key])
        roc_auc = auc(fpr, tpr)
        axes[0].plot(fpr, tpr, color=color, lw=2, label=f'{model_name} (AUC = {roc_auc:.3f})')
    
    axes[0].plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
    axes[0].set_xlabel('False Positive Rate', fontsize=12)
    axes[0].set_ylabel('True Positive Rate', fontsize=12)
    axes[0].set_title('ROC Curves - Model Comparison', fontsize=14, fontweight='bold')
    axes[0].legend(loc='lower right', fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    # Precision-Recall Curve
    for model_key, model_name, color in zip(models, model_names, colors):
        precision, recall, _ = precision_recall_curve(y_test, probabilities[model_key])
        pr_auc = auc(recall, precision)
        axes[1].plot(recall, precision, color=color, lw=2, label=f'{model_name} (AP = {pr_auc:.3f})')
    
    axes[1].set_xlabel('Recall', fontsize=12)
    axes[1].set_ylabel('Precision', fontsize=12)
    axes[1].set_title('Precision-Recall Curves - Model Comparison', fontsize=14, fontweight='bold')
    axes[1].legend(loc='lower left', fontsize=10)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved PR/ROC curves to {output_path}")


def main():
    """Main evaluation and plotting pipeline."""
    print("=== FloodPulse Milestone 1 - Evaluation and Plotting ===\n")
    
    # Create artifacts directory
    os.makedirs("artifacts", exist_ok=True)
    
    # Load data
    junctions_df, hourly_df = load_data()
    print(f"Loaded junctions: {len(junctions_df)}")
    print(f"Loaded hourly records: {len(hourly_df)}")
    
    # Time-based split
    train_df, test_df = time_based_split(hourly_df)
    X_train = train_df[FEATURE_COLS].values
    y_train = train_df[TARGET_COL].values
    X_test = test_df[FEATURE_COLS].values
    y_test = test_df[TARGET_COL].values
    
    print(f"Train samples: {len(X_train)}, Test samples: {len(X_test)}")
    
    # Train and predict
    predictions, probabilities = train_and_predict(X_train, y_train, X_test)
    
    # Generate plots
    plot_data_preview(junctions_df, hourly_df, "artifacts/data_preview.png")
    plot_confusion_matrices(y_test, predictions, "artifacts/confusion_matrix.png")
    plot_pr_roc_curves(y_test, probabilities, "artifacts/pr_roc_curves.png")
    
    print("\n=== All plots generated successfully ===")


if __name__ == "__main__":
    main()
