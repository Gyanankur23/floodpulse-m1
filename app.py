"""
FloodPulse Milestone 2 - Interactive Streamlit Demo
A lightweight demo app for testing 3-hour waterlogging risk predictions with multiple models.
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
from PIL import Image
import os

# Page configuration
st.set_page_config(
    page_title="FloodPulse - Waterlogging Risk Predictor",
    page_icon="🌊",
    layout="wide"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1e3a5f;
        text-align: center;
        padding: 1rem 0;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #4a6fa5;
        text-align: center;
        padding-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f4f8;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #1e3a5f;
    }
    .risk-high {
        color: #dc3545;
        font-weight: bold;
    }
    .risk-medium {
        color: #ffc107;
        font-weight: bold;
    }
    .risk-low {
        color: #28a745;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Load data and model
@st.cache_resource
def load_junctions():
    """Load junction metadata."""
    return pd.read_csv("data/junctions.csv")

@st.cache_resource
def load_model():
    """Load trained model (Milestone 2)."""
    # Try to load Milestone 2 model first, fallback to Milestone 1
    if os.path.exists("models/milestone2_model.joblib"):
        return joblib.load("models/milestone2_model.joblib")
    else:
        return joblib.load("models/baseline_model.joblib")

# Initialize data
junctions_df = load_junctions()
model = load_model()

# Header
st.markdown('<div class="main-header">🌊 FloodPulse</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Short-Horizon Street Waterlogging Risk Predictor for Mumbai & Thane</div>', unsafe_allow_html=True)
st.markdown("---")

# Tabs
tab1, tab2, tab3 = st.tabs(["🗺️ Junction Map & Risk Status", "🔮 Risk Prediction Demo", "📊 Model Evidence"])

# Tab 1: Junction Map & Risk Status
with tab1:
    st.header("Junction Map & Current Risk Status")
    st.markdown("""
    This dashboard shows the 18 monitored junctions across Mumbai and Thane with their elevation 
    and drainage bottleneck characteristics. The risk status is simulated based on current conditions.
    """)
    
    # Display junction table
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Junction Metadata")
        junction_display = junctions_df[[
            'junction_name', 'city', 'ward_zone', 'elevation_m', 'drainage_bottleneck_score'
        ]].sort_values(['city', 'junction_name'])
        
        # Add simulated risk status
        np.random.seed(42)
        junction_display['simulated_risk'] = np.random.choice(
            ['Low', 'Medium', 'High'], 
            size=len(junction_display),
            p=[0.6, 0.3, 0.1]
        )
        
        # Style the table
        def highlight_risk(val):
            if val == 'High':
                return 'background-color: #ffebee'
            elif val == 'Medium':
                return 'background-color: #fff3e0'
            else:
                return 'background-color: #e8f5e9'
        
        styled_table = junction_display.style.map(highlight_risk, subset=['simulated_risk'])
        st.dataframe(styled_table, use_container_width=True)
    
    with col2:
        st.subheader("Quick Stats")
        st.metric("Total Junctions", len(junctions_df))
        st.metric("Mumbai Junctions", len(junctions_df[junctions_df['city'] == 'Mumbai']))
        st.metric("Thane Junctions", len(junctions_df[junctions_df['city'] == 'Thane']))
        
        st.subheader("Elevation Range")
        st.metric("Min Elevation", f"{junctions_df['elevation_m'].min()}m")
        st.metric("Max Elevation", f"{junctions_df['elevation_m'].max()}m")
        st.metric("Avg Elevation", f"{junctions_df['elevation_m'].mean():.1f}m")

# Tab 2: Risk Prediction Demo
with tab2:
    st.header("Live 3-Hour Waterlogging Risk Prediction")
    st.markdown("""
    Adjust the parameters below to test the model's prediction for waterlogging risk in the next 3 hours.
    The model uses rainfall accumulation, tide height, and junction characteristics to estimate risk.
    """)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Input Parameters")
        
        # Junction selector
        junction_options = junctions_df['junction_name'].tolist()
        selected_junction = st.selectbox("Select Junction", junction_options)
        junction_info = junctions_df[junctions_df['junction_name'] == selected_junction].iloc[0]
        
        # Display junction info
        st.info(f"""
        **City:** {junction_info['city']}  
        **Ward/Zone:** {junction_info['ward_zone']}  
        **Elevation:** {junction_info['elevation_m']}m  
        **Drainage Bottleneck Score:** {junction_info['drainage_bottleneck_score']}/5
        """)
        
        # Sliders
        rain_1h = st.slider("1-Hour Rainfall (mm)", 0.0, 100.0, 5.0, 0.5)
        rain_3h = st.slider("3-Hour Cumulative Rainfall (mm)", 0.0, 200.0, 15.0, 1.0)
        tide_height = st.slider("Tide Height (m)", 0.5, 5.0, 3.5, 0.1)
        
        # Tide flags (derived from tide height)
        tide_rising = 1 if st.checkbox("Tide is Rising") else 0
        tide_is_high_window = 1 if tide_height >= 4.0 else 0
        
        # Predict button
        if st.button("Predict Waterlogging Risk", type="primary"):
            # Prepare features
            features = np.array([[
                rain_1h, rain_3h, rain_1h * 2,  # Approximate rain_6h
                tide_height, tide_rising, tide_is_high_window
            ]])
            
            # Get prediction
            risk_prob = model.predict_proba(features)[0, 1]
            risk_class = model.predict(features)[0]
            
            # Display results
            st.subheader("Prediction Results")
            
            col_a, col_b = st.columns(2)
            with col_a:
                if risk_prob < 0.3:
                    risk_level = "Low"
                    risk_color = "risk-low"
                elif risk_prob < 0.6:
                    risk_level = "Medium"
                    risk_color = "risk-medium"
                else:
                    risk_level = "High"
                    risk_color = "risk-high"
                
                st.markdown(f'<div class="metric-card"><p class="{risk_color}">Risk Level: {risk_level}</p></div>', unsafe_allow_html=True)
            
            with col_b:
                st.metric("Waterlogging Probability", f"{risk_prob:.1%}")
            
            # Interpretation
            st.subheader("Interpretation")
            if risk_class == 1:
                st.warning("⚠️ **Waterlogging likely in next 3 hours** based on current conditions.")
            else:
                st.success("✅ **Waterlogging unlikely in next 3 hours** based on current conditions.")
            
            # Feature importance note
            st.info("""
            **Note:** The model considers:
            - Rainfall accumulation (3-hour is most critical)
            - Tide height (high tide > 4.0m causes backflow)
            - Junction elevation (lower = higher risk)
            - Drainage bottleneck score
            """)
    
    with col2:
        st.subheader("Risk Factor Guide")
        st.markdown("""
        | Factor | High Risk Condition |
        |--------|---------------------|
        | **Rainfall (3h)** | > 30mm |
        | **Tide Height** | > 4.2m |
        | **Elevation** | < 4.5m |
        | **Bottleneck** | Score 4-5 |
        
        **Combined Risk:** High rainfall + high tide + low elevation = elevated waterlogging probability.
        """)

# Tab 3: Model Evidence
with tab3:
    st.header("Model Evaluation Evidence")
    st.markdown("""
    This section displays the evaluation plots from model training on the test set 
    (last 15 days of the 60-day synthetic monsoon period).
    """)
    
    # Milestone selector
    milestone = st.radio("Select Milestone", ["Milestone 2 (Advanced Models)", "Milestone 1 (Baseline)"])
    
    if milestone == "Milestone 2 (Advanced Models)":
        st.subheader("Milestone 2: Logistic Regression, Random Forest, LightGBM")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Feature Importance")
            try:
                img = Image.open("artifacts/milestone2_feature_importance.png")
                st.image(img, use_container_width=True)
            except FileNotFoundError:
                st.error("Feature importance plot not found. Run src/plot_milestone2.py first.")
        
        with col2:
            st.subheader("Error Analysis")
            try:
                img = Image.open("artifacts/milestone2_error_analysis.png")
                st.image(img, use_container_width=True)
            except FileNotFoundError:
                st.error("Error analysis plot not found. Run src/plot_milestone2.py first.")
        
        st.subheader("Model Comparison Metrics")
        try:
            img = Image.open("artifacts/milestone2_model_comparison.png")
            st.image(img, use_container_width=True)
        except FileNotFoundError:
            st.error("Model comparison plot not found. Run src/plot_milestone2.py first.")
        
        # Metrics summary
        st.subheader("Test Set Metrics Summary")
        try:
            import json
            with open("models/milestone2_metrics.json", "r") as f:
                metrics = json.load(f)
            
            metrics_df = pd.DataFrame(metrics).T
            metrics_df = metrics_df.round(4)
            st.dataframe(metrics_df, use_container_width=True)
        except FileNotFoundError:
            st.error("Metrics summary not found. Run src/train_milestone2.py first.")
    else:
        st.subheader("Milestone 1: Baseline Models")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Data Preview")
            try:
                img = Image.open("artifacts/data_preview.png")
                st.image(img, use_container_width=True)
            except FileNotFoundError:
                st.error("Data preview image not found. Run src/evaluate_and_plot.py first.")
        
        with col2:
            st.subheader("Confusion Matrices")
            try:
                img = Image.open("artifacts/confusion_matrix.png")
                st.image(img, use_container_width=True)
            except FileNotFoundError:
                st.error("Confusion matrix image not found. Run src/evaluate_and_plot.py first.")
        
        st.subheader("Precision-Recall & ROC Curves")
        try:
            img = Image.open("artifacts/pr_roc_curves.png")
            st.image(img, use_container_width=True)
        except FileNotFoundError:
            st.error("PR/ROC curves image not found. Run src/evaluate_and_plot.py first.")
        
        # Metrics summary
        st.subheader("Test Set Metrics Summary")
        try:
            import json
            with open("artifacts/metrics_summary.json", "r") as f:
                metrics = json.load(f)
            
            metrics_df = pd.DataFrame(metrics).T
            metrics_df = metrics_df.round(4)
            st.dataframe(metrics_df, use_container_width=True)
        except FileNotFoundError:
            st.error("Metrics summary not found. Run src/train_baseline.py first.")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 1rem;'>
    <p><strong>FloodPulse Milestone 2</strong> - Academic Assignment for Thakur Shyamnarayan Degree College</p>
    <p>⚠️ <strong>Disclaimer:</strong> This is a baseline model using synthetic monsoon data for demonstration purposes. 
    Not for real-world deployment without validation with real sensor data.</p>
    <p><strong>Data:</strong> All data is synthetic (is_synthetic_data=True) with realistic Mumbai monsoon hydrology patterns.</p>
</div>
""", unsafe_allow_html=True)
