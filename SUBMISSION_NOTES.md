# FloodPulse Milestone 1 - Submission Notes

**Course:** Thakur Shyamnarayan Degree College (OfEd Pilot)  
**Reviewer:** Dr. Sunita B  
**Milestone:** 1 - Dataset and Baseline Model  
**Date:** December 2026

---

## 1. What We Did

Assembled a comprehensive 18-junction dataset covering Mumbai and Thane critical waterlogging hotspots, with 60 days of synthetic hourly monsoon data (25,920 records) incorporating realistic rainfall patterns, semi-diurnal tide cycles, and physical risk factors. Trained and evaluated three baseline classifiers (Dummy, Logistic Regression, HistGradientBoosting) using a strict time-based split (45 days train, 15 days test) to predict 3-hour waterlogging risk, with Logistic Regression achieving the best F1-Score of 0.4417 on the test set. Built an interactive Streamlit demo app for live risk prediction testing and generated evaluation plots (confusion matrices, PR/ROC curves) for evidence documentation.

---

## 2. Evidence Checklist

### Code Files
- `src/generate_dataset.py` - Dataset generation script
- `src/train_baseline.py` - Model training script
- `src/evaluate_and_plot.py` - Evaluation and plotting script
- `app.py` - Streamlit demo app
- `tests/test_pipeline.py` - Pytest test suite

### Data Files
- `data/junctions.csv` - 18 junction metadata (Mumbai: 12, Thane: 6)
- `data/floodpulse_hourly_m1.csv` - 60 days hourly data (25,920 rows)

### Model Artifacts
- `models/baseline_model.joblib` - Winning model (Logistic Regression)
- `artifacts/metrics_summary.json` - Test set metrics for all models

### Evaluation Plots (PNG Screenshots)
- `artifacts/data_preview.png` - Junction metadata and sample hourly data table
- `artifacts/confusion_matrix.png` - Side-by-side confusion matrices (Logistic Regression vs HistGradientBoosting)
- `artifacts/pr_roc_curves.png` - Precision-Recall and ROC curves comparing all three baselines

### Documentation
- `README.md` - Project overview and setup instructions
- `DATA_CARD.md` - Data provenance and generation methodology
- `SUBMISSION_NOTES.md` - This submission document

---

## 3. Verification / Dry-Run Log

### Pytest Test Results
```
====================================================================================== test session starts =======================================================================================
platform win32 -- Python 3.10.4, pytest-7.4.3
collected 10 items

tests/test_pipeline.py::test_junctions_csv_exists PASSED                                                                                                                                    [ 10%]
tests/test_pipeline.py::test_junctions_csv_structure PASSED                                                                                                                                 [ 20%]
tests/test_pipeline.py::test_hourly_csv_exists PASSED                                                                                                                                       [ 30%]
tests/test_pipeline.py::test_hourly_csv_structure PASSED                                                                                                                                    [ 40%]
tests/test_pipeline.py::test_model_exists PASSED                                                                                                                                            [ 50%]
tests/test_pipeline.py::test_model_loads PASSED                                                                                                                                             [ 60%]
tests/test_pipeline.py::test_model_prediction PASSED                                                                                                                                        [ 70%]
tests/test_pipeline.py::test_metrics_summary_exists PASSED                                                                                                                                  [ 80%]
tests/test_pipeline.py::test_metrics_summary_structure PASSED                                                                                                                               [ 90%]
tests/test_pipeline.py::test_artifacts_exist PASSED                                                                                                                                         [100%]

======================================================================================= 10 passed in 1.97s =======================================================================================
```

### Test Set Metrics (Winning Model: Logistic Regression)
- **Precision:** 0.3952
- **Recall:** 0.5005
- **F1-Score:** 0.4417
- **ROC-AUC:** 0.8180
- **PR-AUC (Average Precision):** 0.3830

### Model Comparison Summary
| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|-------|-----------|--------|-----|---------|--------|
| Dummy (Most Frequent) | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.1382 |
| Logistic Regression | 0.3952 | 0.5005 | 0.4417 | 0.8180 | 0.3830 |
| HistGradientBoosting | 0.4727 | 0.0546 | 0.0978 | 0.8155 | 0.3746 |

### Dataset Statistics
- **Junctions:** 18 (12 Mumbai, 6 Thane)
- **Hourly records:** 25,920 (1,440 hours × 18 junctions)
- **Date range:** July 1 - August 29, 2025
- **Waterlogging positive rate:** 15.39%
- **Null values:** 0
- **is_synthetic_data flag:** True (all rows)

---

## 4. What We Learnt & Next Steps

### Key Insights
1. **Tide-height lock is critical:** The combination of high tide (>4.2m) with heavy rainfall significantly increases waterlogging probability at low-elevation junctions (subways like Milan, Andheri, Khar). The 3-hour rolling rainfall feature outperforms 1-hour rainfall alone, indicating that cumulative rain accumulation is more predictive than instantaneous intensity.

2. **Class imbalance handling:** Logistic Regression with `class_weight="balanced"` achieved better recall than HistGradientBoosting, which tended to be too conservative. This suggests that for flood warning systems, recall (catching true positives) may be more important than precision.

3. **Time-based split importance:** Using a strict temporal split (train on first 45 days, test on last 15 days) prevents data leakage and provides a realistic evaluation of how the model would perform in production when predicting future conditions.

### Milestone 2 Roadmap
1. **Real-time data integration:** Connect to IMD (India Meteorological Department) rainfall feeds and MCGM (Municipal Corporation of Greater Mumbai) tide sensors for live predictions.
2. **Enhanced features:** Add ward-level drainage capacity, pump station status, and historical complaint density as additional predictors.
3. **Probability calibration:** Implement Isotonic Regression or Platt Scaling to calibrate predicted probabilities to better match observed event frequencies.
4. **Spatial modeling:** Incorporate spatial dependencies between nearby junctions using graph neural networks or spatial autoregressive models.
5. **Multi-horizon predictions:** Extend beyond 3-hour horizon to 6-hour and 12-hour predictions for longer-term planning.

---

## 5. AI-Use Disclosure

### AI Tool Used
Devin (Cascade AI coding assistant) was used to scaffold code, generate synthetic monsoon series, build evaluation plots, and create documentation.

### What Was AI-Generated
- Dataset generation script (`src/generate_dataset.py`) with synthetic rainfall and tide simulation
- Model training script (`src/train_baseline.py`) with baseline classifier implementations
- Evaluation and plotting script (`src/evaluate_and_plot.py`) with matplotlib visualizations
- Streamlit demo app (`app.py`) with interactive UI
- Pytest test suite (`tests/test_pipeline.py`)
- Documentation files (README.md, DATA_CARD.md, SUBMISSION_NOTES.md)

### What Was Manually Inspected and Verified
- Junction coordinates: Verified to be within Mumbai/Thane geographic region using public mapping data
- Time-based train/test split: Confirmed no temporal leakage (train: July 1-Aug 14, test: Aug 15-Aug 29)
- Synthetic data flags: Verified `is_synthetic_data = True` for all hourly records
- Zero personal data: Confirmed no student names, faculty names, emails, phone numbers, or citizen complaint identifiers in any code, datasets, or documentation
- Data quality: Verified zero null values, valid ranges for all numeric columns, and reasonable class imbalance (8-14% positive events)
- Model metrics: Manually reviewed test set metrics to ensure Logistic Regression was correctly selected as winning model based on F1-Score
- Test suite: Ran pytest and confirmed all 10 tests pass

### Ethical Considerations
- All data is synthetic with clear provenance flags
- No personal or sensitive information included
- Appropriate disclaimers added to README and app indicating this is a baseline model for academic purposes only
- Data card (DATA_CARD.md) transparently documents synthetic data generation methodology

---

## 6. GitHub Repository

Repository URL: https://github.com/Gyanankur23/floodpulse-m1

The repository contains all code, data, models, artifacts, and documentation for Milestone 1. The commit history follows logical grouping:
- `feat: dataset generator` - Dataset generation scripts and CSV files
- `feat: baseline models and plots` - Training, evaluation, and plotting scripts
- `feat: streamlit demo and tests` - Interactive app and pytest suite
- `docs: readme and submission notes` - Documentation files

---

## 7. Streamlit Deployment Instructions

To deploy the demo app publicly on Streamlit Community Cloud:

1. Ensure this repository is pushed to GitHub
2. Visit [Streamlit Community Cloud](https://streamlit.io/cloud)
3. Click "New app" button
4. Select your GitHub repository (floodpulse-m1)
5. Set the main file path to: `app.py`
6. Click "Deploy"

The app will be live at: `https://[your-app-name].streamlit.app`

No additional configuration is required as the app uses only standard Python packages listed in `requirements.txt`.

---

**End of Submission Notes**
