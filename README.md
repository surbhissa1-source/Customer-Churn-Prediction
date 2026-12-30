# Customer Churn Prediction

## Project Overview
A Machine Learning project that predicts whether a telecom customer is likely to leave the company (churn) or stay.

The project uses customer information, service details, contract type and billing information to predict customer churn.

## Objectives
- Analyse customer churn patterns.
- Identify factors associated with customer churn.
- Train and evaluate Machine Learning models.
- Build an interactive web application for churn prediction.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib

## Dataset
IBM Telco Customer Churn Dataset.

- Original records: 7,043
- Records after cleaning: 7,032
- Original columns: 21
- Features used: 19

## Data Analysis Findings
- Overall churn rate: 26.54%
- Month-to-month contract churn rate: 42.71%
- Fiber optic churn rate: 41.89%
- Average monthly charges of churned customers: $74.44

## Machine Learning Models

### Logistic Regression
- Accuracy: 80.38%
- Churn Precision: 65%
- Churn Recall: 57%
- Churn F1-score: 61%

### Balanced Logistic Regression
- Accuracy: 72.64%
- Churn Precision: 49%
- Churn Recall: 80%
- Churn F1-score: 61%

## Web Application
Built using Streamlit. Users can enter customer details and receive:
- Predicted churn status.
- Estimated churn probability.

## How to Run

1. Clone the repository.
2. Install dependencies.
3. Run the Streamlit application.

```bash
pip install pandas numpy matplotlib seaborn scikit-learn streamlit joblib
streamlit run model/app.py
```

## Project Status
Completed initial EDA, data preprocessing, model training, model evaluation and Streamlit application development.