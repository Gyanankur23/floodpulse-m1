"""
FloodPulse Milestone 3 - Web App and 5-User Test
Enhanced Streamlit app with map/list UI, replayed monsoon data simulation, and user testing framework.
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
from PIL import Image
import os
import json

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
    .feature-driver {
        background-color: #e8f4f8;
        padding: 0.5rem;
        border-radius: 5px;
        margin: 0.25rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Load data and model
@st.cache_resource
def load_junctions():
    """Load junction metadata."""
    return pd.read_csv("data/junctions.csv")

@st.cache_resource
def load_hourly_data():
    """Load hourly data for replay simulation."""
    df = pd.read_csv("data/floodpulse_hourly_m1.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df

@st.cache_resource
def load_model():
    """Load trained model (Milestone 2)."""
    if os.path.exists("models/milestone2_model.joblib"):
        return joblib.load("models/milestone2_model.joblib")
    else:
        return joblib.load("models/baseline_model.joblib")

# Initialize data
junctions_df = load_junctions()
hourly_df = load_hourly_data()
model = load_model()

# Header
st.markdown('<div class="main-header">🌊 FloodPulse</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Short-Horizon Street Waterlogging Risk Predictor for Mumbai & Thane</div>', unsafe_allow_html=True)
st.markdown("---")

# Tabs
tab1, tab2, tab3, tab4 = st.tabs(["🗺️ Junction Map & Risk Status", "🔮 Live Prediction", "🎬 Replayed Monsoon Test", "📊 Model Evidence"])

# Tab 1: Junction Map & Risk Status with Predictions
with tab1:
    st.header("Junction Map & Current Risk Status")
    st.markdown("""
    This dashboard shows the 18 monitored junctions across Mumbai and Thane with their elevation, 
    drainage bottleneck characteristics, and current predicted waterlogging risk.
    """)
    
    # Get latest timestamp from data
    latest_timestamp = hourly_df["timestamp"].max()
    latest_data = hourly_df[hourly_df["timestamp"] == latest_timestamp].copy()
    
    # Merge with junction metadata
    junction_risk = junctions_df.merge(
        latest_data[['junction_id', 'rain_1h_mm', 'rain_3h_mm', 'rain_6h_mm', 'tide_height_m', 'tide_rising', 'tide_is_high_window', 'waterlogged_next_3h']],
        on='junction_id',
        how='left'
    )
    
    # Prepare features for prediction
    feature_cols = ['rain_1h_mm', 'rain_3h_mm', 'rain_6h_mm', 'tide_height_m', 'tide_rising', 'tide_is_high_window']
    X = junction_risk[feature_cols].fillna(0).values
    
    # Get predictions
    junction_risk['risk_probability'] = model.predict_proba(X)[:, 1]
    junction_risk['predicted_risk'] = model.predict(X)
    
    # Classify risk levels
    def classify_risk(prob):
        if prob < 0.3:
            return 'Low'
        elif prob < 0.6:
            return 'Medium'
        else:
            return 'High'
    
    junction_risk['risk_level'] = junction_risk['risk_probability'].apply(classify_risk)
    
    # Display junction table with predictions
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Junction Risk Status")
        display_df = junction_risk[[
            'junction_name', 'city', 'ward_zone', 'elevation_m', 'drainage_bottleneck_score',
            'risk_probability', 'risk_level'
        ]].sort_values(['city', 'junction_name'])
        
        # Format risk probability as percentage
        display_df['risk_probability'] = display_df['risk_probability'].apply(lambda x: f"{x:.1%}")
        
        # Style the table
        def highlight_risk(val):
            if val == 'High':
                return 'background-color: #ffebee'
            elif val == 'Medium':
                return 'background-color: #fff3e0'
            else:
                return 'background-color: #e8f5e9'
        
        styled_table = display_df.style.map(highlight_risk, subset=['risk_level'])
        st.dataframe(styled_table, use_container_width=True)
    
    with col2:
        st.subheader("Quick Stats")
        st.metric("Total Junctions", len(junction_risk))
        st.metric("High Risk", len(junction_risk[junction_risk['risk_level'] == 'High']))
        st.metric("Medium Risk", len(junction_risk[junction_risk['risk_level'] == 'Medium']))
        st.metric("Low Risk", len(junction_risk[junction_risk['risk_level'] == 'Low']))
        
        st.subheader("Risk Distribution")
        risk_counts = junction_risk['risk_level'].value_counts()
        st.bar_chart(risk_counts)

# Tab 2: Live Prediction with Feature Drivers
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
        rain_6h = st.slider("6-Hour Cumulative Rainfall (mm)", 0.0, 300.0, 30.0, 1.0)
        tide_height = st.slider("Tide Height (m)", 0.5, 5.0, 3.5, 0.1)
        
        # Tide flags (derived from tide height)
        tide_rising = 1 if st.checkbox("Tide is Rising") else 0
        tide_is_high_window = 1 if tide_height >= 4.0 else 0
        
        # Predict button
        if st.button("Predict Waterlogging Risk", type="primary"):
            # Prepare features
            features = np.array([[
                rain_1h, rain_3h, rain_6h,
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
            
            # Top Feature Drivers
            st.subheader("Top Feature Drivers")
            
            # Calculate feature contributions (simplified for Logistic Regression)
            if hasattr(model, 'named_steps') and 'clf' in model.named_steps:
                # For pipeline models
                clf = model.named_steps['clf']
                scaler = model.named_steps['scaler']
                scaled_features = scaler.transform(features)
                coefficients = clf.coef_[0]
                contributions = scaled_features[0] * coefficients
            else:
                # For direct models
                coefficients = model.coef_[0] if hasattr(model, 'coef_') else np.zeros(6)
                contributions = features[0] * coefficients
            
            # Get top 3 features
            feature_names = ['1h Rain', '3h Rain', '6h Rain', 'Tide Height', 'Tide Rising', 'High Tide Window']
            feature_contributions = list(zip(feature_names, contributions))
            feature_contributions.sort(key=lambda x: abs(x[1]), reverse=True)
            
            for i, (name, contrib) in enumerate(feature_contributions[:3], 1):
                direction = "increases" if contrib > 0 else "decreases"
                st.markdown(f'<div class="feature-driver"><strong>{i}. {name}:</strong> {direction} risk</div>', unsafe_allow_html=True)
    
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

# Tab 3: Replayed Monsoon Test
with tab3:
    st.header("🎬 Replayed Monsoon Data Test")
    st.markdown("""
    Test the model with replayed monsoon data from the synthetic dataset. 
    Select a timestamp to see predictions for all junctions at that time.
    """)
    
    # Select timestamp for replay
    available_timestamps = hourly_df["timestamp"].sort_values().unique()
    selected_timestamp = st.selectbox(
        "Select Timestamp for Replay",
        options=available_timestamps,
        format_func=lambda x: x.strftime("%Y-%m-%d %H:%M")
    )
    
    if st.button("Run Replay Prediction", type="primary"):
        # Get data for selected timestamp
        replay_data = hourly_df[hourly_df["timestamp"] == selected_timestamp].copy()
        
        # Merge with junction metadata
        replay_junctions = junctions_df.merge(
            replay_data[['junction_id', 'rain_1h_mm', 'rain_3h_mm', 'rain_6h_mm', 'tide_height_m', 'tide_rising', 'tide_is_high_window', 'waterlogged_next_3h']],
            on='junction_id',
            how='left'
        )
        
        # Prepare features
        X_replay = replay_junctions[feature_cols].fillna(0).values
        
        # Get predictions
        replay_junctions['risk_probability'] = model.predict_proba(X_replay)[:, 1]
        replay_junctions['predicted_risk'] = model.predict(X_replay)
        replay_junctions['actual_risk'] = replay_junctions['waterlogged_next_3h']
        
        # Classify risk levels
        replay_junctions['risk_level'] = replay_junctions['risk_probability'].apply(classify_risk)
        
        # Display results
        st.subheader(f"Predictions for {selected_timestamp.strftime('%Y-%m-%d %H:%M')}")
        
        display_replay = replay_junctions[[
            'junction_name', 'city', 'risk_probability', 'risk_level', 'actual_risk',
            'rain_3h_mm', 'tide_height_m'
        ]].sort_values(['city', 'junction_name'])
        
        display_replay['risk_probability'] = display_replay['risk_probability'].apply(lambda x: f"{x:.1%}")
        display_replay['actual_risk'] = display_replay['actual_risk'].map({0: 'No', 1: 'Yes'})
        
        # Style the table
        def highlight_risk(val):
            if val == 'High':
                return 'background-color: #ffebee'
            elif val == 'Medium':
                return 'background-color: #fff3e0'
            else:
                return 'background-color: #e8f5e9'
        
        styled_replay = display_replay.style.map(highlight_risk, subset=['risk_level'])
        st.dataframe(styled_replay, use_container_width=True)
        
        # Summary statistics
        st.subheader("Replay Summary")
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            st.metric("High Risk Junctions", len(replay_junctions[replay_junctions['risk_level'] == 'High']))
        with col_b:
            st.metric("Actual Waterlogging Events", replay_junctions['actual_risk'].sum())
        with col_c:
            st.metric("Prediction Accuracy", f"{(replay_junctions['predicted_risk'] == replay_junctions['actual_risk']).mean():.1%}")

# Tab 4: Model Evidence
with tab4:
    st.header("Model Evaluation Evidence")
    st.markdown("""
    This section displays the evaluation plots from model training on the test set 
    (last 15 days of the 60-day synthetic monsoon period).
    """)
    
    # Milestone selector
    milestone = st.radio("Select Milestone", ["Milestone 3 (Web App)", "Milestone 2 (Advanced Models)", "Milestone 1 (Baseline)"])
    
    if milestone == "Milestone 3 (Web App)":
        st.subheader("Milestone 3: Web App and User Testing")
        st.markdown("""
        The web app serves predictions and top feature drivers in a simple map/list UI.
        Users can test replayed monsoon data to evaluate model performance.
        """)
        
        # Display app screenshots if available
        try:
            img = Image.open("artifacts/milestone3_app_screenshot.png")
            st.image(img, use_container_width=True, caption="FloodPulse Web App Interface")
        except FileNotFoundError:
            st.info("App screenshot not available. Run the app to see the interface.")
        
        # User test results
        st.subheader("User Testing Results")
        try:
            with open("artifacts/milestone3_user_test_results.json", "r") as f:
                user_results = json.load(f)
            
            st.json(user_results)
        except FileNotFoundError:
            st.info("User test results not available. Run user testing framework first.")
    
    elif milestone == "Milestone 2 (Advanced Models)":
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
    <p><strong>FloodPulse Milestone 3</strong> - Academic Assignment for Thakur Shyamnarayan Degree College</p>
    <p>⚠️ <strong>Disclaimer:</strong> This is a baseline model using synthetic monsoon data for demonstration purposes. 
    Not for real-world deployment without validation with real sensor data.</p>
    <p><strong>Data:</strong> All data is synthetic (is_synthetic_data=True) with realistic Mumbai monsoon hydrology patterns.</p>
</div>
""", unsafe_allow_html=True)
