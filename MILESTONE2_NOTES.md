# FloodPulse Milestone 2 - Submission Notes

**Course:** Thakur Shyamnarayan Degree College (OfEd Pilot)  
**Reviewer:** Dr. Sunita B  
**Milestone:** 2 - Trained Classifier and Error Audit  
**Date:** December 2026

---

## 1. What We Did

Trained three advanced classifiers (Logistic Regression, Random Forest, LightGBM) using lag rainfall features (1h, 3h, 6h) on the 18-junction Mumbai/Thane dataset with strict time-based split (45 days train, 15 days test). Performed comprehensive error audit analyzing misclassifications, confusion patterns, and feature importance across all models. Logistic Regression achieved the best F1-Score of 0.4417 on the test set, with Random Forest achieving highest recall (64.85%) and LightGBM achieving highest recall (69.67%) but with more false positives. Generated visualization plots (feature importance, error analysis, model comparison) and updated the Streamlit demo app to display Milestone 2 results alongside Milestone 1 baseline.

---

## 2. Evidence Checklist

### Code Files (Milestone 2)
- `src/train_milestone2.py` - Advanced model training with error audit
- `src/plot_milestone2.py` - Visualization and error audit plotting

### Model Artifacts (Milestone 2)
- `models/milestone2_model.joblib` - Winning model (Logistic Regression)
- `models/milestone2_metrics.json` - Test set metrics for all three models
- `models/milestone2_error_audit.json` - Detailed error analysis

### Evaluation Plots (Milestone 2)
- `artifacts/milestone2_feature_importance.png` - Feature importance comparison (LR, RF, LightGBM)
- `artifacts/milestone2_error_analysis.png` - Error analysis and misclassification patterns
- `artifacts/milestone2_model_comparison.png` - Model metrics comparison

### Updated Files
- `app.py` - Updated to load Milestone 2 model and display Milestone 2 evidence
- `requirements.txt` - Added lightgbm dependency
- `README.md` - Updated for Milestone 2

---

## 3. Verification / Dry-Run Log

### Model Training Results

**Test Set Metrics:**

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|-------|-----------|--------|-----|---------|--------|
| Logistic Regression | 0.3952 | 0.5005 | 0.4417 | 0.8180 | 0.3830 |
| Random Forest | 0.3321 | 0.6485 | 0.4392 | 0.8104 | 0.3724 |
| LightGBM | 0.3148 | 0.6967 | 0.4337 | 0.8067 | 0.3612 |

### Error Audit Summary

**Logistic Regression:**
- False Negatives: 476 (missed waterlogging events)
- False Positives: 730 (false alarms)
- FN Avg Rain (3h): 9.08mm
- FN High Tide Rate: 12.8%

**Random Forest:**
- False Negatives: 335 (missed waterlogging events)
- False Positives: 1243 (false alarms)
- FN Avg Rain (3h): 7.51mm
- FN High Tide Rate: 14.9%

**LightGBM:**
- False Negatives: 289 (missed waterlogging events)
- False Positives: 1445 (false alarms)
- FN Avg Rain (3h): 7.54mm
- FN High Tide Rate: 10.4%

### Key Insight
Tree-based models (Random Forest, LightGBM) achieve higher recall but at the cost of significantly more false positives. Logistic Regression provides the best balance (F1-Score) for this imbalanced classification problem. False negatives typically occur with moderate rainfall (7-9mm over 3 hours) and lower high-tide conditions, suggesting the model struggles with edge cases where risk factors are borderline.

---

## 4. What We Learnt & Next Steps

### Key Insights
1. **Recall vs Precision Trade-off:** Tree-based models (RF, LightGBM) prioritize recall (catching more true waterlogging events) but generate many false alarms. For flood warning systems, this may be acceptable if the cost of false alarms is lower than missed events.

2. **Feature Importance Consistency:** Across all three models, 3-hour rainfall accumulation is consistently the most important feature, confirming that cumulative rain is more predictive than instantaneous intensity.

3. **Error Patterns:** False negatives (missed events) tend to occur in "gray zone" conditions - moderate rainfall with lower high-tide probability. This suggests the model's decision boundary may need adjustment or additional features (e.g., drain capacity, pump status) to improve performance in edge cases.

4. **Model Selection Rationale:** Logistic Regression was selected as the winning model based on F1-Score, which balances precision and recall. However, for operational deployment, the choice should consider the relative costs of false positives vs false negatives.

### Milestone 3 Roadmap
1. **Hyperparameter Tuning:** Use GridSearchCV or Optuna to optimize hyperparameters for Random Forest and LightGBM to improve precision while maintaining high recall.
2. **Ensemble Methods:** Implement stacking or voting ensembles combining all three models to leverage their complementary strengths.
3. **Threshold Optimization:** Analyze precision-recall trade-offs at different probability thresholds to select optimal operating point based on business requirements.
4. **Additional Features:** Incorporate ward-level drainage capacity, pump station status, and historical complaint density as additional predictors.
5. **Cross-Validation:** Implement time-series cross-validation to ensure model robustness across different monsoon patterns.

---

## 5. AI-Use Disclosure

### AI Tool Used
Devin (Cascade AI coding assistant) was used to scaffold code, train models, generate error analysis, and create documentation.

### What Was AI-Generated (Milestone 2)
- Model training script (`src/train_milestone2.py`) with Logistic Regression, Random Forest, and LightGBM implementations
- Error audit functionality analyzing misclassifications and confusion patterns
- Visualization script (`src/plot_milestone2.py`) with feature importance and error analysis plots
- Streamlit app updates to display Milestone 2 evidence
- Documentation updates (README.md, MILESTONE2_NOTES.md)

### What Was Manually Inspected and Verified
- Model training outputs: Verified all three models trained successfully with expected metrics
- Error audit results: Manually reviewed false negative/positive counts and patterns
- Feature importance plots: Verified 3-hour rainfall is consistently most important across models
- Model comparison: Confirmed Logistic Regression has highest F1-Score
- No personal data: Confirmed no new personal data introduced in Milestone 2
- Synthetic data flags: Verified all data remains synthetic with clear provenance

### Ethical Considerations
- All data remains synthetic with clear provenance flags
- No personal or sensitive information added
- Appropriate disclaimers maintained in README and app
- Error analysis transparency: All misclassification patterns documented

---

## 6. GitHub Repository

Repository URL: https://github.com/Gyanankur23/floodpulse-m1

The repository contains both Milestone 1 and Milestone 2 work. New commits for Milestone 2:
- `feat: milestone2 advanced model training` - train_milestone2.py and models
- `feat: milestone2 visualization and error audit` - plot_milestone2.py and artifacts
- `feat: update streamlit app for milestone2` - app.py updates
- `docs: update readme for milestone2` - README.md updates

---

**End of Milestone 2 Submission Notes**
