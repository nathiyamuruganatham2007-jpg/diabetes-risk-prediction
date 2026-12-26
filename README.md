# Early Diabetes Risk Prediction using Machine Learning

Estimates diabetes risk from 8 health measurements using **Logistic Regression**, **Random Forest** and **XGBoost**. Educational project, not a medical tool.

## Method
Zeros in Glucose, BloodPressure, SkinThickness, Insulin and BMI are treated as missing and filled with the median inside a pipeline (no data leakage). Logistic Regression uses scaling. 80/20 stratified split and 5-fold cross-validation.

## Results
| Model | CV Accuracy | CV ROC-AUC | Test Accuracy | Test Recall | Test ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.762 | 0.844 | 0.734 | 0.704 | 0.813 |
| Random Forest | 0.777 | 0.837 | 0.740 | 0.741 | 0.816 |
| XGBoost | 0.751 | 0.820 | 0.766 | 0.759 | 0.830 |

All three models perform similarly. Random Forest is used in the app because it is best on most cross-validation metrics.

## Files
- `Diabetes_Risk_Prediction.ipynb`: EDA, cleaning, models, evaluation
- `app.py`: Streamlit app
- `diabetes_model.joblib`: trained pipeline
- `test_scores.csv`, `diabetes_data.csv`: data used by the dashboard

## Limitations
768 women of Pima heritage only. Many insulin and skin thickness values were missing. Not for medical use.

## Dataset
Pima Indians Diabetes Database (NIDDK).
