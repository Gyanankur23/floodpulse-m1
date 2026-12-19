# FloodPulse - Milestone 4: Final Evaluation and Reproducible Release

A short-horizon (next 3 hours) street waterlogging risk predictor for 18 Thane and Mumbai junctions. Built as an academic assignment for Thakur Shyamnarayan Degree College (OfEd Pilot).

## 📋 Overview

FloodPulse predicts the probability of street waterlogging at critical junctions across Mumbai and Thane within a 3-hour horizon. Milestone 4 delivers final evaluation, reproducible release, and comprehensive documentation.

**Key Features:**
- 18 monitored junctions (12 Mumbai, 6 Thane)
- 60 days of synthetic hourly monsoon data (July-August 2025)
- Time-based train/test split (45 days train, 15 days test)
- **Milestone 4:** Model card, final evaluation report, reproducible release
- Production-ready Streamlit web app with 4 tabs
- Real-time predictions with top feature drivers
- Replayed monsoon data testing for user validation
- 5-user testing framework with 91.11% accuracy and 4.4/5 satisfaction
- Complete documentation (README, DATA_CARD, MODEL_CARD, submission notes)

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/floodpulse-m1.git
cd floodpulse-m1

# Install dependencies
pip install -r requirements.txt
```

### Run the Pipeline

```bash
# Generate datasets
python src/generate_dataset.py

# Milestone 1: Train baseline models
python src/train_baseline.py
python src/evaluate_and_plot.py

# Milestone 2: Train advanced models with error audit
python src/train_milestone2.py
python src/plot_milestone2.py

# Milestone 3: Run user testing framework
python src/user_testing.py

# Run tests
pytest tests/test_pipeline.py -v
```

### Run the Streamlit Demo

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

## 📁 Repository Structure

```
floodpulse-m1/
├── app.py                      # Streamlit demo app
├── data/
│   ├── junctions.csv           # 18 junction metadata
│   └── floodpulse_hourly_m1.csv # 60 days hourly data (25,920 rows)
├── src/
│   ├── generate_dataset.py     # Dataset generation script
│   ├── train_baseline.py       # Milestone 1: Baseline model training
│   ├── evaluate_and_plot.py   # Milestone 1: Evaluation and plotting
│   ├── train_milestone2.py    # Milestone 2: Advanced model training
│   ├── plot_milestone2.py      # Milestone 2: Visualization and error audit
│   └── user_testing.py         # Milestone 3: User testing framework
├── models/
│   ├── baseline_model.joblib   # Milestone 1: Winning model
│   └── milestone2_model.joblib # Milestone 2: Winning model
├── artifacts/
│   ├── data_preview.png        # Milestone 1: Data preview table
│   ├── confusion_matrix.png    # Milestone 1: Confusion matrices
│   ├── pr_roc_curves.png       # Milestone 1: PR and ROC curves
│   ├── metrics_summary.json    # Milestone 1: Test set metrics
│   ├── milestone2_feature_importance.png  # Milestone 2: Feature importance
│   ├── milestone2_error_analysis.png      # Milestone 2: Error audit
│   ├── milestone2_model_comparison.png    # Milestone 2: Model comparison
│   └── milestone3_user_test_results.json  # Milestone 3: User test results
├── tests/
│   └── test_pipeline.py        # Pytest tests
├── README.md                   # This file
├── DATA_CARD.md                # Data documentation
├── MODEL_CARD.md               # Model documentation (Milestone 4)
├── SUBMISSION_NOTES.md         # Milestone 1 submission notes
├── MILESTONE2_NOTES.md         # Milestone 2 submission notes
├── MILESTONE3_NOTES.md         # Milestone 3 submission notes
├── MILESTONE4_NOTES.md         # Milestone 4 submission notes
└── requirements.txt            # Python dependencies
```

## 📊 Dataset

### Junctions (data/junctions.csv)

Contains metadata for 18 well-known Mumbai and Thane junctions:

**Mumbai (12):**
- Hindmata Junction (Dadar)
- Sion Circle
- King's Circle (Matunga)
- Milan Subway (Santacruz)
- Andheri Subway
- Khar Subway
- Kurla LBS Marg Junction
- Sakhi Naka Junction
- Chunabhatti Junction
- Chembur Naka
- Dahisar Subway
- Malad Subway

**Thane (6):**
- Vandana Cinema Junction
- Teen Hath Naka
- Cadbury Junction
- Majiwada Junction
- Ghodbunder Kapurbawdi Junction
- Kalwa Naka

Each junction includes:
- Publicly available coordinates (latitude, longitude)
- Elevation in meters
- Drainage bottleneck score (1-5 scale)
- Ward/zone information

### Hourly Data (data/floodpulse_hourly_m1.csv)

- **Period:** July 1 - August 29, 2025 (60 days)
- **Granularity:** Hourly timestamps
- **Total rows:** 25,920 (1,440 hours × 18 junctions)
- **Features:**
  - `rain_1h_mm`, `rain_3h_mm`, `rain_6h_mm`: Rolling rainfall
  - `tide_height_m`: Mumbai harbor tide height (0.5m - 5.0m)
  - `tide_rising`: Binary flag for rising tide
  - `tide_is_high_window`: High tide indicator (≥4.0m)
  - `is_synthetic_data`: True (all data is synthetic)
  - `waterlogged_next_3h`: Binary target variable

**Important:** All data is synthetic with realistic monsoon hydrology patterns. See `DATA_CARD.md` for details.

## 🤖 Model

### Milestone 4: Final Evaluation and Reproducible Release

Published comprehensive model documentation and reproducible release:

**Model Card (`MODEL_CARD.md`):**
- Model overview, intended use, and limitations
- Missing-sensor constraints and ethical considerations
- Held-out test set metrics and error analysis
- Reproducibility instructions and version history

**Final Evaluation Report (`MILESTONE4_NOTES.md`):**
- Complete project summary across all 4 milestones
- Model performance comparison and selection rationale
- Web app features and deployment instructions
- User testing results and feedback analysis
- Lessons learned and future work roadmap
- AI-use disclosure and ethical considerations

### Milestone 3: Web App and User Testing

Built production-ready web application with user validation:

**Web App Features:**
- **Tab 1: Junction Map & Risk Status** - Real-time predictions for all 18 junctions with color-coded risk levels
- **Tab 2: Live Prediction** - Interactive sliders with top 3 feature drivers explanation
- **Tab 3: Replayed Monsoon Test** - Timestamp selector for replaying historical data with prediction vs actual comparison
- **Tab 4: Model Evidence** - Milestone selector displaying evaluation plots and metrics

**User Testing Results:**
- 5 college commuter scenarios tested (morning, evening, night, weekend, weekday)
- Average Accuracy: 91.11%
- Average Satisfaction: 4.4/5
- Would Use Again Rate: 80.0%

### Milestone 2: Advanced Models

Trained three models with comprehensive error audit:

**Models Trained:**
1. **Logistic Regression** (with StandardScaler, class_weight="balanced")
2. **Random Forest** (100 estimators, max_depth=10, class_weight="balanced")
3. **LightGBM** (100 estimators, learning_rate=0.1, max_depth=6)

**Features:**
- 1-hour, 3-hour, and 6-hour rainfall accumulation (lag features)
- Tide height
- Tide rising flag
- High tide window flag

**Test Set Metrics (Milestone 2):**

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|-------|-----------|--------|-----|---------|--------|
| Logistic Regression | 0.3952 | 0.5005 | 0.4417 | 0.8180 | 0.3830 |
| Random Forest | 0.3321 | 0.6485 | 0.4392 | 0.8104 | 0.3724 |
| LightGBM | 0.3148 | 0.6967 | 0.4337 | 0.8067 | 0.3612 |

**Winning Model:** Logistic Regression (highest F1-Score: 0.4417)

### Error Audit Key Findings

- **Logistic Regression:** Balanced precision/recall, 476 false negatives (missed events)
- **Random Forest:** Higher recall (64.85%) but more false positives (1243)
- **LightGBM:** Highest recall (69.67%) but most false positives (1445)
- **False Negative Analysis:** Missed events typically occur with moderate rainfall (7-9mm 3h) and lower high-tide conditions
- **Feature Importance:** 3-hour rainfall is the most critical feature across all models

## 🧪 Testing

Run the test suite:

```bash
pytest tests/test_pipeline.py -v
```

Tests verify:
- Junctions.csv structure and data integrity
- Hourly data structure, null checks, and valid ranges
- Model loading and prediction output
- Metrics summary structure
- Artifact file existence

## 🌐 Streamlit Community Cloud Deployment

To deploy the demo app publicly:

1. Push this repository to GitHub
2. Go to [Streamlit Community Cloud](https://streamlit.io/cloud)
3. Click "New app"
4. Connect your GitHub repository
5. Set main file path to `app.py`
6. Click "Deploy"

The app will be live at `https://your-app-name.streamlit.app`

## 📝 Assignment Information

- **Course:** Thakur Shyamnarayan Degree College (OfEd Pilot)
- **Reviewer:** Dr. Sunita B
- **Milestone:** 4 - Final Evaluation and Reproducible Release
- **Submission:** See `MILESTONE4_NOTES.md`

## ⚠️ Disclaimer

This is a baseline model using synthetic monsoon data for demonstration purposes only. Not for real-world deployment without validation with real sensor data.

## 📄 License

This project is created for academic purposes.

## 🤝 Contributing

This is an academic assignment. For questions or feedback, please contact the course instructor.
