"""
FloodPulse Milestone 2 - Advanced Model Training
Trains Logistic Regression, Random Forest, and LightGBM with error audit.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    confusion_matrix, classification_report
)
import joblib
import os
import json
from datetime import datetime

# Try to import LightGBM, fallback if not available
try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    print("Warning: LightGBM not installed. Install with: pip install lightgbm")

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
    """Train and evaluate three models: Logistic Regression, Random Forest, LightGBM."""
    models = {}
    predictions = {}
    probabilities = {}
    
    # 1. Logistic Regression with StandardScaler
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
    
    # 2. Random Forest
    print("\n=== Training Random Forest ===")
    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=10,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    models["random_forest"] = rf
    predictions["random_forest"] = rf.predict(X_test)
    probabilities["random_forest"] = rf.predict_proba(X_test)[:, 1]
    
    # 3. LightGBM (if available)
    if LIGHTGBM_AVAILABLE:
        print("\n=== Training LightGBM ===")
        lgb_clf = lgb.LGBMClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=6,
            class_weight="balanced",
            random_state=42,
            verbose=-1
        )
        lgb_clf.fit(X_train, y_train)
        models["lightgbm"] = lgb_clf
        predictions["lightgbm"] = lgb_clf.predict(X_test)
        probabilities["lightgbm"] = lgb_clf.predict_proba(X_test)[:, 1]
    else:
        print("\n=== Skipping LightGBM (not installed) ===")
    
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


def error_audit(y_test, predictions, probabilities, test_df):
    """
    Perform detailed error audit:
    - Analyze misclassifications by feature ranges
    - Identify confusion patterns
    - Find high-risk false negatives
    """
    error_analysis = {}
    
    for model_name in predictions.keys():
        y_pred = predictions[model_name]
        y_proba = probabilities[model_name]
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()
        
        # Error rates
        false_positive_rate = fp / (fp + tn) if (fp + tn) > 0 else 0
        false_negative_rate = fn / (fn + tp) if (fn + tp) > 0 else 0
        
        # Analyze false negatives (high risk - missed waterlogging events)
        fn_indices = (y_test == 1) & (y_pred == 0)
        if fn_indices.sum() > 0:
            fn_data = test_df[fn_indices].copy()
            fn_analysis = {
                "count": int(fn_indices.sum()),
                "avg_rain_3h": float(fn_data["rain_3h_mm"].mean()),
                "avg_tide_height": float(fn_data["tide_height_m"].mean()),
                "high_tide_rate": float((fn_data["tide_height_m"] >= 4.0).mean()),
                "avg_elevation": None  # Would need junction merge
            }
        else:
            fn_analysis = {"count": 0, "avg_rain_3h": 0, "avg_tide_height": 0, "high_tide_rate": 0}
        
        # Analyze false positives (false alarms)
        fp_indices = (y_test == 0) & (y_pred == 1)
        if fp_indices.sum() > 0:
            fp_data = test_df[fp_indices].copy()
            fp_analysis = {
                "count": int(fp_indices.sum()),
                "avg_rain_3h": float(fp_data["rain_3h_mm"].mean()),
                "avg_tide_height": float(fp_data["tide_height_m"].mean()),
                "high_tide_rate": float((fp_data["tide_height_m"] >= 4.0).mean())
            }
        else:
            fp_analysis = {"count": 0, "avg_rain_3h": 0, "avg_tide_height": 0, "high_tide_rate": 0}
        
        error_analysis[model_name] = {
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
            "false_positive_rate": false_positive_rate,
            "false_negative_rate": false_negative_rate,
            "false_negatives": fn_analysis,
            "false_positives": fp_analysis
        }
        
        print(f"\n{model_name.upper()} Error Audit:")
        print(f"  False Negatives: {fn_indices.sum()} (missed waterlogging events)")
        print(f"  False Positives: {fp_indices.sum()} (false alarms)")
        print(f"  FN Avg Rain (3h): {fn_analysis['avg_rain_3h']:.2f}mm")
        print(f"  FN High Tide Rate: {fn_analysis['high_tide_rate']:.1%}")
    
    return error_analysis


def select_winning_model(all_metrics):
    """Select winning model based on F1-Score."""
    best_model = None
    best_f1 = -1
    
    for model_name, metrics in all_metrics.items():
        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_model = model_name
    
    print(f"\n=== Winning Model: {best_model} (F1: {best_f1:.4f}) ===")
    return best_model


def save_artifacts(models, all_metrics, error_analysis, winning_model_name, output_dir: str):
    """Save models, metrics, and error analysis to disk."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Save winning model
    winning_model = models[winning_model_name]
    model_path = os.path.join(output_dir, "milestone2_model.joblib")
    joblib.dump(winning_model, model_path)
    print(f"Saved winning model to {model_path}")
    
    # Save metrics summary
    metrics_path = os.path.join(output_dir, "milestone2_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"Saved metrics to {metrics_path}")
    
    # Save error analysis
    error_path = os.path.join(output_dir, "milestone2_error_audit.json")
    with open(error_path, "w") as f:
        json.dump(error_analysis, f, indent=2)
    print(f"Saved error analysis to {error_path}")
    
    return model_path, metrics_path, error_path


def main():
    """Main training pipeline for Milestone 2."""
    print("=== FloodPulse Milestone 2 - Advanced Model Training ===\n")
    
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
    
    # Error audit
    error_analysis = error_audit(y_test, predictions, probabilities, test_df)
    
    # Select winner
    winning_model_name = select_winning_model(all_metrics)
    
    # Save artifacts
    model_path, metrics_path, error_path = save_artifacts(
        models, all_metrics, error_analysis, winning_model_name, "models"
    )
    
    print("\n=== Milestone 2 Training Complete ===")
    return all_metrics, error_analysis, winning_model_name


if __name__ == "__main__":
    main()
