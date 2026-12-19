# FloodPulse - Milestone 1: Dataset and Baseline Model

A short-horizon (next 3 hours) street waterlogging risk predictor for 18 Thane and Mumbai junctions. Built as an academic assignment for Thakur Shyamnarayan Degree College (OfEd Pilot).

## 📋 Overview

FloodPulse predicts the probability of street waterlogging at critical junctions across Mumbai and Thane within a 3-hour horizon. The baseline model uses rainfall accumulation, tide height, and junction characteristics to estimate risk.

**Key Features:**
- 18 monitored junctions (12 Mumbai, 6 Thane)
- 60 days of synthetic hourly monsoon data (July-August 2025)
- Time-based train/test split (45 days train, 15 days test)
- Three baseline models compared: Dummy, Logistic Regression, HistGradientBoosting
- Interactive Streamlit demo for live predictions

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

# Train baseline models
python src/train_baseline.py

# Generate evaluation plots
python src/evaluate_and_plot.py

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
│   ├── train_baseline.py       # Model training script
│   └── evaluate_and_plot.py   # Evaluation and plotting script
├── models/
│   └── baseline_model.joblib   # Trained winning model
├── artifacts/
│   ├── data_preview.png        # Data preview table
│   ├── confusion_matrix.png    # Confusion matrices
│   ├── pr_roc_curves.png       # PR and ROC curves
│   └── metrics_summary.json    # Test set metrics
├── tests/
│   └── test_pipeline.py        # Pytest tests
├── README.md                   # This file
├── DATA_CARD.md                # Data documentation
├── SUBMISSION_NOTES.md         # Assignment submission notes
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

### Winning Model: Logistic Regression

Selected based on highest F1-Score on test set.

**Features:**
- 1-hour, 3-hour, and 6-hour rainfall accumulation
- Tide height
- Tide rising flag
- High tide window flag

**Test Set Metrics:**
- Precision: 0.3952
- Recall: 0.5005
- F1-Score: 0.4417
- ROC-AUC: 0.8180
- PR-AUC: 0.3830

### Model Comparison

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|-------|-----------|--------|-----|---------|--------|
| Dummy (Most Frequent) | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.1382 |
| Logistic Regression | 0.3952 | 0.5005 | 0.4417 | 0.8180 | 0.3830 |
| HistGradientBoosting | 0.4727 | 0.0546 | 0.0978 | 0.8155 | 0.3746 |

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
- **Milestone:** 1 - Dataset and Baseline Model
- **Submission:** See `SUBMISSION_NOTES.md`

## ⚠️ Disclaimer

This is a baseline model using synthetic monsoon data for demonstration purposes only. Not for real-world deployment without validation with real sensor data.

## 📄 License

This project is created for academic purposes.

## 🤝 Contributing

This is an academic assignment. For questions or feedback, please contact the course instructor.
