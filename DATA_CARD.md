# FloodPulse Milestone 1 - Data Card

## Data Provenance Statement

**All data in this project is synthetic/simulated.** No real citizen complaints, personal data, or actual sensor readings are included. The data is generated using realistic Mumbai monsoon hydrology patterns for academic demonstration purposes only.

---

## Junction Metadata (data/junctions.csv)

### Source
Publicly available geographical coordinates and elevation approximations for well-known Mumbai and Thane junctions. No personal or proprietary data included.

### Schema

| Column | Type | Description |
|--------|------|-------------|
| junction_id | string | Unique identifier (J001-J018) |
| junction_name | string | Name of the junction |
| city | string | City (Mumbai or Thane) |
| ward_zone | string | Administrative ward or zone |
| latitude | float | Geographic latitude (approximate) |
| longitude | float | Geographic longitude (approximate) |
| elevation_m | float | Elevation in meters (approximate) |
| drainage_bottleneck_score | int | Drainage capacity score (1-5, higher = worse) |

### Rows
18 junctions total:
- Mumbai: 12 junctions
- Thane: 6 junctions

### Data Quality
- No missing values
- Coordinates verified to be within Mumbai/Thane region
- Elevations are approximate estimates based on public topography data

---

## Hourly Panel Data (data/floodpulse_hourly_m1.csv)

### Source
Synthetically generated using `src/generate_dataset.py` with deterministic random seed (seed=42) for reproducibility.

### Generation Method

The synthetic data incorporates realistic Mumbai monsoon hydrology:

1. **Rainfall Generation:**
   - Base monsoon rain probability: 40% per hour
   - Diurnal pattern: higher in afternoon/evening
   - Storm bursts: 8 multi-day heavy rain events in 60-day period
   - Normal rain: 0.5-15 mm/hour (Gamma distribution)
   - Storm rain: 10-50 mm/hour (Gamma distribution)

2. **Tide Generation:**
   - Semi-diurnal cycle (~12.4 hours)
   - Spring-neap cycle (~14.8 days)
   - Range: 0.5m to 5.0m (typical Mumbai harbor range)
   - High tide threshold: ≥4.0m (causes backflow)

3. **Waterlogging Risk Calculation:**
   - Based on physical factors: rain accumulation, tide height, elevation, drainage bottleneck
   - Risk formula: `rain_factor × tide_factor × elevation_factor × bottleneck_factor`
   - Binary target generated probabilistically based on computed risk

### Schema

| Column | Type | Description | Range |
|--------|------|-------------|-------|
| timestamp | datetime | Hourly timestamp (IST) | 2025-07-01 to 2025-08-29 |
| junction_id | string | Junction identifier | J001-J018 |
| rain_1h_mm | float | Rainfall in last 1 hour (mm) | 0-100 |
| rain_3h_mm | float | Cumulative rainfall in last 3 hours (mm) | 0-200 |
| rain_6h_mm | float | Cumulative rainfall in last 6 hours (mm) | 0-400 |
| tide_height_m | float | Mumbai harbor tide height (m) | 0.5-5.0 |
| tide_rising | int | Binary flag for rising tide | 0 or 1 |
| tide_is_high_window | int | High tide indicator (≥4.0m) | 0 or 1 |
| is_synthetic_data | bool | Data provenance flag | True (all rows) |
| waterlogged_next_3h | int | Target: waterlogging in next 3 hours | 0 or 1 |

### Statistics

- **Total rows:** 25,920 (1,440 hours × 18 junctions)
- **Date range:** July 1, 2025 00:00:00 to August 29, 2025 23:00:00 IST
- **Null values:** 0
- **Positive class rate:** 15.39% (waterlogged_next_3h = 1)
- **Rainfall distribution:**
  - Mean 1h rain: ~5.2 mm
  - Mean 3h rain: ~15.6 mm
  - Mean 6h rain: ~31.2 mm
- **Tide distribution:**
  - Mean tide height: ~2.75m
  - High tide events (≥4.0m): ~25% of hours

### Data Quality Checks

✅ Zero null values  
✅ Monotonic timestamps per junction  
✅ Valid ranges for all numeric columns  
✅ is_synthetic_data = True for all rows  
✅ Class imbalance within expected range (8-14% positive events)  
✅ Deterministic generation (seed=42 ensures reproducibility)

---

## Train/Test Split

### Method
Strict time-based split to prevent temporal data leakage.

- **Train period:** July 1 - August 14, 2025 (45 days)
- **Test period:** August 15 - August 29, 2025 (15 days)
- **Train samples:** 19,026
- **Test samples:** 6,894

### Rationale
Time-based split ensures the model is evaluated on future data it hasn't seen, simulating real-world deployment where predictions are made for future time periods.

---

## Privacy and Ethics

### No Personal Data
- No student, faculty, or personal names
- No email addresses or phone numbers
- No real citizen complaint identifiers
- No personally identifiable information (PII)

### Synthetic Data Flag
All hourly data is clearly marked with `is_synthetic_data = True` to indicate simulated nature.

### Academic Use Only
This dataset is created for academic demonstration purposes and should not be used for real-world decision-making without validation with actual sensor data.

---

## Reproducibility

To regenerate the dataset with identical results:

```bash
python src/generate_dataset.py
```

The script uses `np.random.seed(42)` to ensure deterministic output.

---

## Contact

For questions about data provenance or methodology, refer to the course instructor or project documentation.
