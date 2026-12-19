"""
FloodPulse Milestone 1 - Baseline Model Training
Trains and compares baseline classifiers with strict time-based split.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    confusion_matrix
)
import joblib
import os
from datetime import datetime

# Feature columns for training
FEATURE_COLS = [
    "rain_1h_mm", "rain_3h_mm", "rain_6h_mm",
    "tide_height_m", "tide_rising", "tide_is_high_window"
]

TARGET_COL = "waterlogged_next_3h"


def load_and_prepare_data(data_path: str) -> pd.DataFrame:
    """Load hourly data and parse timestamps."""
    df = pd.read_csv(data_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def time_based_split(df: pd.DataFrame, train_end_date: str = "2025-08-14"):
    """
    Strict time-based split: train on first 45 days, test on last 15 days.
    No temporal data leakage.
    """
    train_end = pd.to_datetime(train_end_date)
    
    train_df = df[df["timestamp"] <= train_end].copy()
    test_df = df[df["timestamp"] > train_end].copy()
    
    print(f"Train set: {len(train_df)} samples ({train_df['timestamp'].min()} to {train_df['timestamp'].max()})")
    print(f"Test set: {len(test_df)} samples ({test_df['timestamp'].min()} to {test_df['timestamp'].max()})")
    print(f"Train positive rate: {train_df[TARGET_COL].mean():.2%}")
    print(f"Test positive rate: {test_df[TARGET_COL].mean():.2%}")
    
    return train_df, test_df


def train_models(X_train, y_train, X_test, y_test):
    """Train and evaluate three baseline models."""
    models = {}
    predictions = {}
    probabilities = {}
    
    # 1. Dummy Baseline (most frequent)
    print("\n=== Training Dummy Baseline ===")
    dummy = DummyClassifier(strategy="most_frequent", random_state=42)
    dummy.fit(X_train, y_train)
    models["dummy"] = dummy
    predictions["dummy"] = dummy.predict(X_test)
    probabilities["dummy"] = dummy.predict_proba(X_test)[:, 1]
    
    # 2. Logistic Regression with StandardScaler
    print("\n=== Training Logistic Regression ===")
    log_reg = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42
        ))
    ])
    log_reg.fit(X_train, y_train)
    models["logistic_regression"] = log_reg
    predictions["logistic_regression"] = log_reg.predict(X_test)
    probabilities["logistic_regression"] = log_reg.predict_proba(X_test)[:, 1]
    
    # 3. HistGradientBoostingClassifier
    print("\n=== Training HistGradientBoostingClassifier ===")
    hgb = HistGradientBoostingClassifier(
        max_iter=100,
        learning_rate=0.1,
        max_depth=5,
        random_state=42
    )
    hgb.fit(X_train, y_train)
    models["hist_gradient_boosting"] = hgb
    predictions["hist_gradient_boosting"] = hgb.predict(X_test)
    probabilities["hist_gradient_boosting"] = hgb.predict_proba(X_test)[:, 1]
    
    return models, predictions, probabilities


def compute_metrics(y_true, y_pred, y_proba):
    """Compute evaluation metrics."""
    metrics = {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_proba),
        "pr_auc": average_precision_score(y_true, y_proba)
    }
    return metrics


def evaluate_all_models(y_test, predictions, probabilities):
    """Compute and return metrics for all models."""
    all_metrics = {}
    
    for model_name in predictions.keys():
        metrics = compute_metrics(
            y_test,
            predictions[model_name],
            probabilities[model_name]
        )
        all_metrics[model_name] = metrics
        print(f"\n{model_name.upper()} Metrics:")
        for metric_name, value in metrics.items():
            print(f"  {metric_name}: {value:.4f}")
    
    return all_metrics


def select_winning_model(all_metrics):
    """Select winning model based on F1-Score."""
    best_model = None
    best_f1 = -1
    
    for model_name, metrics in all_metrics.items():
        if model_name == "dummy":
            continue  # Skip dummy for selection
        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_model = model_name
    
    print(f"\n=== Winning Model: {best_model} (F1: {best_f1:.4f}) ===")
    return best_model


def save_artifacts(models, all_metrics, winning_model_name, output_dir: str):
    """Save model and metrics to disk."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Save winning model
    winning_model = models[winning_model_name]
    model_path = os.path.join(output_dir, "baseline_model.joblib")
    joblib.dump(winning_model, model_path)
    print(f"Saved winning model to {model_path}")
    
    # Save metrics summary
    metrics_path = os.path.join(output_dir, "metrics_summary.json")
    import json
    with open(metrics_path, "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"Saved metrics to {metrics_path}")
    
    return model_path, metrics_path


def main():
    """Main training pipeline."""
    print("=== FloodPulse Milestone 1 - Baseline Model Training ===\n")
    
    # Load data
    data_path = "data/floodpulse_hourly_m1.csv"
    df = load_and_prepare_data(data_path)
    print(f"Loaded data: {len(df)} rows")
    
    # Time-based split
    train_df, test_df = time_based_split(df)
    
    # Prepare features
    X_train = train_df[FEATURE_COLS].values
    y_train = train_df[TARGET_COL].values
    X_test = test_df[FEATURE_COLS].values
    y_test = test_df[TARGET_COL].values
    
    print(f"\nFeature shape: X_train={X_train.shape}, X_test={X_test.shape}")
    
    # Train models
    models, predictions, probabilities = train_models(X_train, y_train, X_test, y_test)
    
    # Evaluate
    all_metrics = evaluate_all_models(y_test, predictions, probabilities)
    
    # Select winner
    winning_model_name = select_winning_model(all_metrics)
    
    # Save artifacts
    model_path, metrics_path = save_artifacts(
        models, all_metrics, winning_model_name, "models"
    )
    
    print("\n=== Training Complete ===")
    return all_metrics, winning_model_name


if __name__ == "__main__":
    main()
