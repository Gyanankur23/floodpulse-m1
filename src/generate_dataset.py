"""
FloodPulse Milestone 1 - Dataset Generator
Generates junction metadata and synthetic hourly monsoon data for 18 Mumbai/Thane junctions.
All data is synthetic with realistic hydrology patterns (seed=42 for reproducibility).
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

# Set random seed for reproducibility
np.random.seed(42)

# Define 18 Mumbai and Thane junctions with public coordinates
JUNCTIONS_DATA = [
    # Mumbai Junctions (12)
    {
        "junction_id": "J001",
        "junction_name": "Hindmata Junction (Dadar)",
        "city": "Mumbai",
        "ward_zone": "G-South",
        "latitude": 19.0176,
        "longitude": 72.8446,
        "elevation_m": 4.2,
        "drainage_bottleneck_score": 5
    },
    {
        "junction_id": "J002",
        "junction_name": "Sion Circle",
        "city": "Mumbai",
        "ward_zone": "F-South",
        "latitude": 19.0389,
        "longitude": 72.8700,
        "elevation_m": 4.5,
        "drainage_bottleneck_score": 4
    },
    {
        "junction_id": "J003",
        "junction_name": "King's Circle (Matunga)",
        "city": "Mumbai",
        "ward_zone": "F-North",
        "latitude": 19.0286,
        "longitude": 72.8556,
        "elevation_m": 4.8,
        "drainage_bottleneck_score": 3
    },
    {
        "junction_id": "J004",
        "junction_name": "Milan Subway (Santacruz)",
        "city": "Mumbai",
        "ward_zone": "H-West",
        "latitude": 19.0747,
        "longitude": 72.8325,
        "elevation_m": 3.8,
        "drainage_bottleneck_score": 5
    },
    {
        "junction_id": "J005",
        "junction_name": "Andheri Subway",
        "city": "Mumbai",
        "ward_zone": "K-West",
        "latitude": 19.1156,
        "longitude": 72.8364,
        "elevation_m": 4.0,
        "drainage_bottleneck_score": 5
    },
    {
        "junction_id": "J006",
        "junction_name": "Khar Subway",
        "city": "Mumbai",
        "ward_zone": "K-West",
        "latitude": 19.0786,
        "longitude": 72.8328,
        "elevation_m": 4.1,
        "drainage_bottleneck_score": 4
    },
    {
        "junction_id": "J007",
        "junction_name": "Kurla LBS Marg Junction",
        "city": "Mumbai",
        "ward_zone": "L-Ward",
        "latitude": 19.0667,
        "longitude": 72.8861,
        "elevation_m": 4.6,
        "drainage_bottleneck_score": 3
    },
    {
        "junction_id": "J008",
        "junction_name": "Sakhi Naka Junction",
        "city": "Mumbai",
        "ward_zone": "Andheri East",
        "latitude": 19.1189,
        "longitude": 72.8744,
        "elevation_m": 4.3,
        "drainage_bottleneck_score": 4
    },
    {
        "junction_id": "J009",
        "junction_name": "Chunabhatti Junction",
        "city": "Mumbai",
        "ward_zone": "F-North",
        "latitude": 19.0456,
        "longitude": 72.8700,
        "elevation_m": 4.7,
        "drainage_bottleneck_score": 3
    },
    {
        "junction_id": "J010",
        "junction_name": "Chembur Naka",
        "city": "Mumbai",
        "ward_zone": "M-West",
        "latitude": 19.0583,
        "longitude": 72.8967,
        "elevation_m": 4.9,
        "drainage_bottleneck_score": 2
    },
    {
        "junction_id": "J011",
        "junction_name": "Dahisar Subway",
        "city": "Mumbai",
        "ward_zone": "R-North",
        "latitude": 19.2478,
        "longitude": 72.8656,
        "elevation_m": 5.2,
        "drainage_bottleneck_score": 3
    },
    {
        "junction_id": "J012",
        "junction_name": "Malad Subway",
        "city": "Mumbai",
        "ward_zone": "P-North",
        "latitude": 19.1861,
        "longitude": 72.8467,
        "elevation_m": 4.4,
        "drainage_bottleneck_score": 4
    },
    # Thane Junctions (6)
    {
        "junction_id": "J013",
        "junction_name": "Vandana Cinema Junction",
        "city": "Thane",
        "ward_zone": "Thane West",
        "latitude": 19.1867,
        "longitude": 72.9756,
        "elevation_m": 5.5,
        "drainage_bottleneck_score": 3
    },
    {
        "junction_id": "J014",
        "junction_name": "Teen Hath Naka",
        "city": "Thane",
        "ward_zone": "Thane West",
        "latitude": 19.1917,
        "longitude": 72.9700,
        "elevation_m": 5.8,
        "drainage_bottleneck_score": 4
    },
    {
        "junction_id": "J015",
        "junction_name": "Cadbury Junction",
        "city": "Thane",
        "ward_zone": "Thane West",
        "latitude": 19.1789,
        "longitude": 72.9689,
        "elevation_m": 5.3,
        "drainage_bottleneck_score": 2
    },
    {
        "junction_id": "J016",
        "junction_name": "Majiwada Junction",
        "city": "Thane",
        "ward_zone": "Thane West",
        "latitude": 19.2011,
        "longitude": 72.9783,
        "elevation_m": 5.0,
        "drainage_bottleneck_score": 4
    },
    {
        "junction_id": "J017",
        "junction_name": "Ghodbunder Kapurbawdi Junction",
        "city": "Thane",
        "ward_zone": "Thane West",
        "latitude": 19.2167,
        "longitude": 72.9667,
        "elevation_m": 5.6,
        "drainage_bottleneck_score": 3
    },
    {
        "junction_id": "J018",
        "junction_name": "Kalwa Naka",
        "city": "Thane",
        "ward_zone": "Kalwa",
        "latitude": 19.1333,
        "longitude": 73.0500,
        "elevation_m": 5.4,
        "drainage_bottleneck_score": 3
    }
]


def generate_junctions_csv(output_path: str) -> pd.DataFrame:
    """Generate junctions.csv with metadata for all 18 junctions."""
    df = pd.DataFrame(JUNCTIONS_DATA)
    df.to_csv(output_path, index=False)
    print(f"Generated junctions.csv with {len(df)} junctions at {output_path}")
    return df


def generate_tide_height(hour_of_day: int, day_of_year: int) -> float:
    """
    Generate semi-diurnal tide height for Mumbai harbor.
    Realistic range: ~0.6m to ~4.9m with 12.4-hour cycle.
    """
    # Semi-diurnal tide cycle (approximately 12.4 hours)
    tide_cycle = np.sin(2 * np.pi * (hour_of_day + day_of_year * 0.5) / 12.4)
    # Spring-neap cycle (approximately 14.8 days)
    spring_neap = np.sin(2 * np.pi * day_of_year / 14.8)
    
    # Base tide height in meters (Mumbai harbor typical range)
    base_tide = 2.75 + 1.15 * tide_cycle + 0.5 * spring_neap
    return max(0.5, min(5.0, base_tide))


def generate_rainfall(hour_of_day: int, day_idx: int, is_storm_burst: bool) -> float:
    """
    Generate realistic monsoon rainfall in mm/hour.
    Includes diurnal patterns and multi-day storm bursts.
    """
    # Base probability of rain during monsoon
    base_rain_prob = 0.4
    
    # Diurnal pattern: more rain in afternoon/evening
    diurnal_factor = 1.0 + 0.5 * np.sin(2 * np.pi * (hour_of_day - 6) / 24)
    
    if np.random.random() < base_rain_prob * diurnal_factor:
        if is_storm_burst:
            # Heavy rainfall during storm bursts (10-50 mm/hour)
            return np.random.gamma(2.5, 8.0)
        else:
            # Normal monsoon rain (0.5-15 mm/hour)
            return np.random.gamma(1.5, 3.0)
    return 0.0


def compute_waterlogging_risk(
    rain_1h: float,
    rain_3h: float,
    rain_6h: float,
    tide_height: float,
    elevation: float,
    bottleneck_score: int
) -> float:
    """
    Compute waterlogging probability based on physical factors.
    High risk when: high rain accumulation + high tide + low elevation + poor drainage.
    """
    # Rain accumulation factor (3h rain is most critical)
    rain_factor = np.tanh(rain_3h / 30.0)
    
    # Tide backflow factor (critical when tide > 4.2m)
    tide_factor = 1.0 if tide_height < 4.0 else 1.0 + (tide_height - 4.0) / 0.8
    
    # Elevation factor (lower elevation = higher risk)
    elevation_factor = max(0.5, (6.0 - elevation) / 2.0)
    
    # Drainage bottleneck factor
    bottleneck_factor = bottleneck_score / 5.0
    
    # Combined risk score
    risk_score = rain_factor * tide_factor * elevation_factor * bottleneck_factor
    
    # Add some randomness for realistic variability
    risk_score *= np.random.uniform(0.8, 1.2)
    
    return min(0.95, max(0.01, risk_score))


def generate_hourly_data(
    junctions_df: pd.DataFrame,
    start_date: str = "2025-07-01",
    end_date: str = "2025-08-29"
) -> pd.DataFrame:
    """
    Generate 60 days of hourly synthetic monsoon data for all junctions.
    """
    start = datetime.strptime(start_date, "%Y-%m-%d")
    end = datetime.strptime(end_date, "%Y-%m-%d")
    
    # Generate all hourly timestamps (inclusive of end date 23:00:00)
    timestamps = []
    current = start
    end_inclusive = end.replace(hour=23, minute=59, second=59)
    while current <= end_inclusive:
        timestamps.append(current)
        current += timedelta(hours=1)
    
    print(f"Generating {len(timestamps)} hourly records for {len(junctions_df)} junctions...")
    
    # Create storm burst patterns (multi-day heavy rain events)
    total_days = (end - start).days + 1
    storm_days = set()
    for _ in range(8):  # 8 storm events in 60 days
        storm_start = np.random.randint(0, total_days - 3)
        storm_days.update(range(storm_start, min(storm_start + 3, total_days)))
    
    records = []
    for junction in JUNCTIONS_DATA:
        junction_id = junction["junction_id"]
        elevation = junction["elevation_m"]
        bottleneck = junction["drainage_bottleneck_score"]
        
        # Rain accumulation buffers
        rain_buffer_3h = [0.0] * 3
        rain_buffer_6h = [0.0] * 6
        
        for idx, ts in enumerate(timestamps):
            day_of_year = (ts - start).days
            hour_of_day = ts.hour
            is_storm_burst = day_of_year in storm_days
            
            # Generate tide
            tide_height = generate_tide_height(hour_of_day, day_of_year)
            
            # Generate rainfall
            rain_1h = generate_rainfall(hour_of_day, day_of_year, is_storm_burst)
            
            # Update rain buffers
            rain_buffer_3h.append(rain_1h)
            rain_buffer_3h.pop(0)
            rain_buffer_6h.append(rain_1h)
            rain_buffer_6h.pop(0)
            
            rain_3h = sum(rain_buffer_3h)
            rain_6h = sum(rain_buffer_6h)
            
            # Tide flags
            tide_rising = 1 if idx % 6 < 3 else 0  # Simplified rising/falling
            tide_is_high_window = 1 if tide_height >= 4.0 else 0
            
            # Compute waterlogging risk for next 3 hours
            risk_prob = compute_waterlogging_risk(
                rain_1h, rain_3h, rain_6h,
                tide_height, elevation, bottleneck
            )
            
            # Binary target based on risk probability
            waterlogged_next_3h = 1 if np.random.random() < risk_prob else 0
            
            records.append({
                "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "junction_id": junction_id,
                "rain_1h_mm": round(rain_1h, 2),
                "rain_3h_mm": round(rain_3h, 2),
                "rain_6h_mm": round(rain_6h, 2),
                "tide_height_m": round(tide_height, 2),
                "tide_rising": tide_rising,
                "tide_is_high_window": tide_is_high_window,
                "is_synthetic_data": True,
                "waterlogged_next_3h": waterlogged_next_3h
            })
    
    df = pd.DataFrame(records)
    print(f"Generated hourly data with {len(df)} rows")
    print(f"Waterlogging event rate: {df['waterlogged_next_3h'].mean():.2%}")
    return df


def main():
    """Main function to generate all datasets."""
    # Create data directory if it doesn't exist
    os.makedirs("data", exist_ok=True)
    
    # Generate junctions.csv
    junctions_path = "data/junctions.csv"
    junctions_df = generate_junctions_csv(junctions_path)
    
    # Generate hourly data
    hourly_path = "data/floodpulse_hourly_m1.csv"
    hourly_df = generate_hourly_data(junctions_df)
    hourly_df.to_csv(hourly_path, index=False)
    print(f"Saved hourly data to {hourly_path}")
    
    # Print summary statistics
    print("\n=== Dataset Summary ===")
    print(f"Junctions: {len(junctions_df)}")
    print(f"Hourly records: {len(hourly_df)}")
    print(f"Date range: {hourly_df['timestamp'].min()} to {hourly_df['timestamp'].max()}")
    print(f"Null values: {hourly_df.isnull().sum().sum()}")
    print(f"Waterlogging positive rate: {hourly_df['waterlogged_next_3h'].mean():.2%}")


if __name__ == "__main__":
    main()
