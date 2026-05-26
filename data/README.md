# Data Dictionary

## Source
Telco Customer Churn dataset from Kaggle:
https://www.kaggle.com/datasets/blastchar/telco-customer-churn

## Download Instructions
1. Sign in to Kaggle
2. Download WA_Fn-UseC_-Telco-Customer-Churn.csv
3. Place it in data/raw/

## Features
| Column | Type | Description |
|--------|------|-------------|
| customerID | string | Unique customer identifier |
| gender | categorical | Male / Female |
| SeniorCitizen | binary | 0 = No, 1 = Yes |
| Partner | categorical | Yes / No |
| Dependents | categorical | Yes / No |
| tenure | numeric | Months with company |
| PhoneService | categorical | Yes / No |
| MultipleLines | categorical | Yes / No / No phone service |
| InternetService | categorical | DSL / Fiber optic / No |
| OnlineSecurity | categorical | Yes / No / No internet service |
| OnlineBackup | categorical | Yes / No / No internet service |
| DeviceProtection | categorical | Yes / No / No internet service |
| TechSupport | categorical | Yes / No / No internet service |
| StreamingTV | categorical | Yes / No / No internet service |
| StreamingMovies | categorical | Yes / No / No internet service |
| Contract | categorical | Month-to-month / One year / Two year |
| PaperlessBilling | categorical | Yes / No |
| PaymentMethod | categorical | Electronic check / Mailed check / Bank transfer / Credit card |
| MonthlyCharges | numeric | Monthly charge — TARGET for regression |
| TotalCharges | numeric | Total charges to date |
| Churn | binary | Yes / No — TARGET for classification |
