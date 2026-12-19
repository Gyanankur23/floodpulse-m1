# FloodPulse Model Card

**Model Version:** 1.0  
**Date:** December 2026  
**Course:** Thakur Shyamnarayan Degree College (OfEd Pilot)  
**Milestone:** 4 - Final Evaluation and Reproducible Release

---

## 1. Model Overview

### Purpose
FloodPulse predicts the probability of street waterlogging at 18 critical junctions across Mumbai and Thane within a 3-hour horizon. The model uses rainfall accumulation, tide height, and junction characteristics to estimate waterlogging risk for commuter route planning during monsoon season.

### Model Type
Binary classification model predicting waterlogging events (waterlogged_next_3h = 1) vs non-events (waterlogged_next_3h = 0).

### Target Variable
`waterlogged_next_3h`: Binary indicator of waterlogging occurrence within the next 3 hours.

---

## 2. Model Details

### Winning Model
**Logistic Regression** (with StandardScaler and class_weight="balanced")

### Training Data
- **Source:** Synthetic monsoon data (is_synthetic_data=True)
- **Period:** July 1 - August 29, 2025 (60 days)
- **Records:** 25,920 hourly records (18 junctions × 24 hours × 60 days)
- **Train/Test Split:** Time-based split (45 days train, 15 days test)
- **Train Period:** July 1 - August 14, 2025
- **Test Period:** August 15 - August 29, 2025

### Features
1. `rain_1h_mm`: 1-hour rainfall accumulation (mm)
2. `rain_3h_mm`: 3-hour cumulative rainfall (mm)
3. `rain_6h_mm`: 6-hour cumulative rainfall (mm)
4. `tide_height_m`: Mumbai harbor tide height (m)
5. `tide_rising`: Binary flag for rising tide
6. `tide_is_high_window`: High tide indicator (≥4.0m)

### Model Performance (Held-Out Test Set)

| Metric | Value |
|--------|-------|
| **Precision** | 0.3952 |
| **Recall** | 0.5005 |
| **F1-Score** | 0.4417 |
| **ROC-AUC** | 0.8180 |
| **PR-AUC** | 0.3830 |

### Model Comparison

| Model | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
|-------|-----------|--------|----------|---------|--------|
| Logistic Regression | 0.3952 | 0.5005 | 0.4417 | 0.8180 | 0.3830 |
| Random Forest | 0.3321 | 0.6485 | 0.4392 | 0.8104 | 0.3724 |
| LightGBM | 0.3148 | 0.6967 | 0.4337 | 0.8067 | 0.3612 |

**Selection Rationale:** Logistic Regression selected for best F1-Score (0.4417), providing optimal balance between precision and recall for this imbalanced classification problem.

---

## 3. Intended Use

### Primary Use Case
Commuter route planning during monsoon season in Mumbai and Thane. Users can check waterlogging risk at specific junctions before traveling to avoid flooded routes.

### User Interface
Streamlit web application with 4 tabs:
1. **Junction Map & Risk Status:** Real-time predictions for all 18 junctions
2. **Live Prediction:** Interactive parameter adjustment with feature drivers
3. **Replayed Monsoon Test:** Historical data replay for validation
4. **Model Evidence:** Evaluation plots and metrics

### Deployment
- **Local:** `streamlit run app.py`
- **Cloud:** Streamlit Cloud deployment (see README.md)

---

## 4. Limitations and Constraints

### Data Limitations
1. **Synthetic Data:** All training data is synthetic with realistic monsoon patterns. Model has not been validated with real sensor data.
2. **Limited Geographic Scope:** Only 18 junctions in Mumbai and Thane. Does not cover other areas.
3. **Historical Period:** Trained on July-August 2025 monsoon data. May not generalize to other monsoon seasons or extreme weather events.

### Missing Sensor Limits
1. **No Real-Time Sensors:** Model uses synthetic rainfall and tide data. In production, requires integration with:
   - Weather radar/API for rainfall data
   - Tide gauge sensors for tide height
   - IoT sensors for ground-level waterlogging detection
2. **No Pump Status:** Does not account for drainage pump operational status.
3. **No Traffic Data:** Does not consider traffic congestion which can affect waterlogging.
4. **No Maintenance Data:** Does not account for drainage system maintenance or blockages.

### Model Limitations
1. **Class Imbalance:** Waterlogging events are relatively rare (~15% positive class). Model may have higher false positive rate.
2. **3-Hour Horizon:** Only predicts 3 hours ahead. Cannot provide longer-term forecasts.
3. **Binary Classification:** Does not predict waterlogging depth or duration.
4. **No Uncertainty Quantification:** Provides point predictions without confidence intervals.

### Ethical Considerations
1. **No Personal Data:** Model does not use or store personal information.
2. **Public Safety:** Predictions should not replace official weather warnings or emergency services.
3. **Accessibility:** Web app requires internet access and may not be available to all users.

---

## 5. Evaluation Metrics

### Held-Out Test Set Performance
- **Test Period:** August 15-29, 2025 (15 days)
- **Test Records:** 6,480 hourly records (18 junctions × 24 hours × 15 days)
- **Evaluation Method:** Time-based split to prevent temporal leakage

### Key Metrics
- **F1-Score:** 0.4417 (primary metric for imbalanced classification)
- **ROC-AUC:** 0.8180 (discrimination ability)
- **PR-AUC:** 0.3830 (precision-recall trade-off)
- **Recall:** 0.5005 (sensitivity to waterlogging events)
- **Precision:** 0.3952 (positive predictive value)

### Error Analysis
- **False Negatives:** 476 cases (missed waterlogging events)
- **False Positives:** 730 cases (false alarms)
- **Primary Error Pattern:** False negatives occur in "gray zone" conditions with moderate rainfall (7-9mm 3h) and lower high-tide probability

---

## 6. Reproducibility

### Code Repository
GitHub: https://github.com/Gyanankur23/floodpulse-m1

### Dependencies
See `requirements.txt` for Python package dependencies.

### Reproduction Steps
1. Clone repository: `git clone https://github.com/Gyanankur23/floodpulse-m1.git`
2. Install dependencies: `pip install -r requirements.txt`
3. Generate data: `python src/generate_dataset.py`
4. Train models: `python src/train_milestone2.py`
5. Run app: `streamlit run app.py`

### Random Seeds
- Dataset generation: seed=42
- Model training: random_state=42

---

## 7. Version History

| Version | Date | Changes |
|---------|------|---------|
| 1.0 | Dec 2026 | Initial release with Milestones 1-4 |

---

## 8. Contact

For questions or issues, please refer to the GitHub repository or contact the course instructor.

---

**End of Model Card**
