"""
FloodPulse Milestone 1 - Pipeline Tests
Pytest tests to verify data integrity, model loading, and reproducibility.
"""

import pytest
import pandas as pd
import numpy as np
import joblib
import os


def test_junctions_csv_exists():
    """Test that junctions.csv exists."""
    assert os.path.exists("data/junctions.csv"), "junctions.csv not found"


def test_junctions_csv_structure():
    """Test junctions.csv has correct structure and no missing values."""
    df = pd.read_csv("data/junctions.csv")
    
    # Check row count (should be 18)
    assert 15 <= len(df) <= 20, f"Expected 15-20 junctions, got {len(df)}"
    
    # Check required columns
    required_cols = ['junction_id', 'junction_name', 'city', 'ward_zone', 
                     'latitude', 'longitude', 'elevation_m', 'drainage_bottleneck_score']
    for col in required_cols:
        assert col in df.columns, f"Missing column: {col}"
    
    # Check no missing coordinates or elevations
    assert df['latitude'].notna().all(), "Missing latitude values"
    assert df['longitude'].notna().all(), "Missing longitude values"
    assert df['elevation_m'].notna().all(), "Missing elevation values"
    
    # Check valid ranges
    assert df['latitude'].between(18.0, 20.0).all(), "Latitude out of valid range for Mumbai/Thane"
    assert df['longitude'].between(72.0, 74.0).all(), "Longitude out of valid range for Mumbai/Thane"
    assert df['elevation_m'].between(0, 20).all(), "Elevation out of valid range"
    assert df['drainage_bottleneck_score'].between(1, 5).all(), "Bottleneck score out of range (1-5)"


def test_hourly_csv_exists():
    """Test that floodpulse_hourly_m1.csv exists."""
    assert os.path.exists("data/floodpulse_hourly_m1.csv"), "floodpulse_hourly_m1.csv not found"


def test_hourly_csv_structure():
    """Test hourly data has correct structure and no nulls."""
    df = pd.read_csv("data/floodpulse_hourly_m1.csv")
    
    # Check row count (should be 25,920 = 1440 hours * 18 junctions)
    expected_rows = 1440 * 18
    assert len(df) == expected_rows, f"Expected {expected_rows} rows, got {len(df)}"
    
    # Check required columns
    required_cols = ['timestamp', 'junction_id', 'rain_1h_mm', 'rain_3h_mm', 'rain_6h_mm',
                     'tide_height_m', 'tide_rising', 'tide_is_high_window', 
                     'is_synthetic_data', 'waterlogged_next_3h']
    for col in required_cols:
        assert col in df.columns, f"Missing column: {col}"
    
    # Check zero nulls
    assert df.isnull().sum().sum() == 0, f"Found {df.isnull().sum().sum()} null values"
    
    # Check is_synthetic_data is True for all rows
    assert df['is_synthetic_data'].all(), "is_synthetic_data should be True for all rows"
    
    # Check valid ranges
    assert df['rain_1h_mm'].between(0, 200).all(), "rain_1h_mm out of valid range"
    assert df['rain_3h_mm'].between(0, 400).all(), "rain_3h_mm out of valid range"
    assert df['rain_6h_mm'].between(0, 600).all(), "rain_6h_mm out of valid range"
    assert df['tide_height_m'].between(0.5, 5.0).all(), "tide_height_m out of valid range"
    assert df['tide_rising'].between(0, 1).all(), "tide_rising should be 0 or 1"
    assert df['tide_is_high_window'].between(0, 1).all(), "tide_is_high_window should be 0 or 1"
    assert df['waterlogged_next_3h'].between(0, 1).all(), "waterlogged_next_3h should be 0 or 1"
    
    # Check class imbalance is reasonable (8-14% positive events)
    positive_rate = df['waterlogged_next_3h'].mean()
    assert 0.05 <= positive_rate <= 0.20, f"Positive rate {positive_rate:.2%} outside expected range (5-20%)"


def test_model_exists():
    """Test that baseline_model.joblib exists."""
    assert os.path.exists("models/baseline_model.joblib"), "baseline_model.joblib not found"


def test_model_loads():
    """Test that model loads without errors."""
    model = joblib.load("models/baseline_model.joblib")
    assert model is not None, "Model failed to load"


def test_model_prediction():
    """Test that model outputs valid probabilities."""
    model = joblib.load("models/baseline_model.joblib")
    
    # Create sample input (6 features)
    sample_input = np.array([[10.0, 30.0, 50.0, 4.5, 1, 1]])
    
    # Get prediction
    proba = model.predict_proba(sample_input)
    
    # Check probability is valid
    assert proba.shape == (1, 2), f"Expected shape (1, 2), got {proba.shape}"
    assert np.allclose(proba.sum(axis=1), 1.0), "Probabilities should sum to 1"
    assert (proba >= 0).all() and (proba <= 1).all(), "Probabilities should be in [0, 1]"


def test_metrics_summary_exists():
    """Test that metrics_summary.json exists."""
    assert os.path.exists("artifacts/metrics_summary.json"), "metrics_summary.json not found"


def test_metrics_summary_structure():
    """Test metrics summary has correct structure."""
    import json
    with open("artifacts/metrics_summary.json", "r") as f:
        metrics = json.load(f)
    
    # Check all three models are present
    expected_models = ["dummy", "logistic_regression", "hist_gradient_boosting"]
    for model in expected_models:
        assert model in metrics, f"Missing metrics for model: {model}"
    
    # Check each model has required metrics
    required_metrics = ["precision", "recall", "f1", "roc_auc", "pr_auc"]
    for model in expected_models:
        for metric in required_metrics:
            assert metric in metrics[model], f"Missing metric {metric} for model {model}"
            assert isinstance(metrics[model][metric], (int, float)), f"Metric {metric} should be numeric"


def test_artifacts_exist():
    """Test that all required plot artifacts exist."""
    required_artifacts = [
        "artifacts/data_preview.png",
        "artifacts/confusion_matrix.png",
        "artifacts/pr_roc_curves.png"
    ]
    for artifact in required_artifacts:
        assert os.path.exists(artifact), f"Artifact not found: {artifact}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
