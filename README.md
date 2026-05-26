# TeleConnect ML Assignment - Customer Churn Prediction & Revenue Forecasting

## Project Description
End-to-end supervised learning pipeline for TeleConnect, a telecom company with 50,000+ customers. Solves two real-world problems: predicting customer churn (classification) and forecasting monthly revenue per customer (regression).

## Dataset
- **Source**: [Telco Customer Churn - Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Records**: 7,043 customers | **Features**: 21 columns
- **Targets**: Churn (classification) | MonthlyCharges (regression)

## Installation & Setup
```bash
git clone https://github.com/your-username/teleconnect-ml-assignment.git
cd teleconnect-ml-assignment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/Mac
pip install -r requirements.txt
```

## How to Run
1. Download dataset from Kaggle and place CSV in data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv
2. Run notebooks in order:
```bash
jupyter notebook notebooks/01_EDA.ipynb
jupyter notebook notebooks/02_preprocessing.ipynb
jupyter notebook notebooks/03_classification.ipynb
jupyter notebook notebooks/04_regression.ipynb
jupyter notebook notebooks/05_interpretation.ipynb
```

## Results Summary
| Problem | Best Model | Key Metric (Test Set) |
|---------|-----------|------------|
| Churn Classification | Logistic Regression | ROC-AUC: 0.8364, Recall: 80.00%, Accuracy: 73.79% |
| Revenue Regression | Random Forest Regressor | R²: 0.9992, MAE: 0.3647 |

**Key Insight**: Contract type (Month-to-month) and early tenure (<12 months) are the strongest churn predictors. Targeted monthly outreach and transitioning month-to-month contracts to 1-year contracts are the highest ROI levers.

## Project Architecture
`
teleconnect-ml-assignment/
├── data/raw/          # Original Kaggle CSV
├── data/processed/    # Cleaned & feature-engineered data
├── notebooks/         # 5 Jupyter notebooks (run in order)
├── src/               # Reusable Python modules
├── models/            # Saved .pkl model files
├── reports/           # Markdown reports + figures/
└── tests/             # Unit tests
`

## Tech Stack
| Library | Purpose |
|---------|---------|
| pandas, numpy | Data manipulation |
| scikit-learn | ML algorithms, preprocessing, metrics |
| imbalanced-learn | SMOTE, undersampling |
| shap | Model interpretability |
| matplotlib, seaborn | Visualizations |
| joblib | Model serialization |
