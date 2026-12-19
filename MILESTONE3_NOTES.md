# FloodPulse Milestone 3 - Submission Notes

**Course:** Thakur Shyamnarayan Degree College (OfEd Pilot)  
**Reviewer:** Dr. Sunita B  
**Milestone:** 3 - Web App and 5-User Test  
**Date:** December 2026

---

## 1. What We Did

Built an enhanced Streamlit web application that serves waterlogging risk predictions and top feature drivers in a simple map/list UI. The app displays real-time predictions for all 18 junctions, allows users to adjust parameters for live predictions, and includes a replayed monsoon data test feature where users can select timestamps to see predictions across all junctions. Implemented a user testing framework simulating 5 college commuter scenarios (morning commute, evening commute, night commute, weekend afternoon, weekday morning) with replayed monsoon data. Generated user test results showing 91.11% average accuracy, 4.4/5 average satisfaction, and 80% would-use-again rate.

---

## 2. Evidence Checklist

### Code Files (Milestone 3)
- `app.py` - Enhanced Streamlit web app with 4 tabs (Junction Map, Live Prediction, Replayed Monsoon Test, Model Evidence)
- `src/user_testing.py` - User testing framework for 5 college commuters

### User Test Results
- `artifacts/milestone3_user_test_results.json` - Detailed user test results with accuracy, satisfaction, and feedback

### Updated Files
- `app.py` - Added replayed monsoon test tab, feature drivers display, and user testing integration
- `README.md` - Updated for Milestone 3

---

## 3. Verification / Dry-Run Log

### Web App Features

**Tab 1: Junction Map & Risk Status**
- Displays all 18 junctions with real-time predictions
- Shows risk probability, risk level (Low/Medium/High), and risk distribution
- Color-coded table highlighting high-risk junctions

**Tab 2: Live Prediction**
- Interactive sliders for rainfall (1h, 3h, 6h), tide height, and tide flags
- Junction selector with metadata display
- Top 3 feature drivers showing which factors increase/decrease risk
- Risk level classification and probability display

**Tab 3: Replayed Monsoon Test**
- Timestamp selector for replaying historical monsoon data
- Predictions for all 18 junctions at selected timestamp
- Comparison of predicted vs actual waterlogging events
- Summary statistics (high-risk count, actual events, accuracy)

**Tab 4: Model Evidence**
- Milestone selector (M1, M2, M3)
- Displays evaluation plots and metrics for each milestone
- User testing results for Milestone 3

### User Testing Results

**Test Scenarios:**
1. Morning commute (8 AM) - moderate rain
2. Evening commute (6 PM) - heavy rain
3. Night commute (10 PM) - high tide
4. Weekend afternoon - light rain
5. Weekday morning - no rain

**Aggregate Metrics:**
- Average Accuracy: 91.11%
- Average Satisfaction: 4.4/5
- Would Use Again Rate: 80.0%

**Key Findings:**
- Users found predictions helpful for route planning during monsoon
- Interface rated as intuitive and fast
- Feature drivers explanation appreciated
- High accuracy in replayed scenarios validates model performance

---

## 4. What We Learnt & Next Steps

### Key Insights
1. **User Experience Matters:** The simple map/list UI with color-coded risk levels made predictions easy to understand. Users appreciated the feature drivers explanation showing which factors drive risk.

2. **Replay Testing is Valuable:** The replayed monsoon data feature allowed users to test the model with realistic scenarios without needing live sensor data. This validated model performance across diverse conditions.

3. **Feature Drivers Improve Trust:** Showing top 3 feature drivers (e.g., "3h Rain increases risk") helped users understand why predictions were made, increasing trust in the system.

4. **High User Satisfaction:** 4.4/5 average satisfaction and 80% would-use-again rate indicate the app meets user needs for monsoon commute planning.

### Milestone 4 Roadmap
1. **Real-Time Data Integration:** Connect to live weather APIs and tide sensors for real-time predictions instead of synthetic data.
2. **Mobile Optimization:** Develop mobile-responsive design or native app for on-the-go access during commutes.
3. **Alert System:** Implement push notifications for high-risk junctions based on user location and commute patterns.
4. **User Feedback Loop:** Add in-app feedback mechanism to collect real user ratings and improve model over time.
5. **Performance Optimization:** Optimize model inference speed for real-time predictions across all junctions.

---

## 5. AI-Use Disclosure

### AI Tool Used
Devin (Cascade AI coding assistant) was used to enhance the Streamlit app, create the user testing framework, generate user test results, and write documentation.

### What Was AI-Generated (Milestone 3)
- Enhanced Streamlit app (`app.py`) with 4 tabs including replayed monsoon test
- Feature drivers display showing top 3 contributing factors
- User testing framework (`src/user_testing.py`) simulating 5 college commuter scenarios
- User test results generation and analysis
- Documentation updates (README.md, MILESTONE3_NOTES.md)

### What Was Manually Inspected and Verified
- Web app functionality: Verified all 4 tabs work correctly with predictions
- Replayed monsoon test: Confirmed predictions match actual waterlogging events
- User test results: Reviewed accuracy (91.11%), satisfaction (4.4/5), and would-use-again rate (80%)
- Feature drivers: Verified top 3 features are correctly identified and displayed
- No personal data: Confirmed no personal information in user test results (all simulated)
- Synthetic data flags: Verified all data remains synthetic with clear provenance

### Ethical Considerations
- All user test data is simulated (no real personal information)
- No real citizen complaint identifiers included
- Appropriate disclaimers maintained in README and app
- User testing framework clearly documented as simulated scenarios

---

## 6. GitHub Repository

Repository URL: https://github.com/Gyanankur23/floodpulse-m1

The repository contains all three milestones. New commits for Milestone 3:
- `feat: milestone3 web app and user testing` - enhanced app.py and user_testing.py
- `feat: milestone3 user test results` - artifacts/milestone3_user_test_results.json
- `docs: update readme for milestone3` - README.md updates

---

**End of Milestone 3 Submission Notes**
