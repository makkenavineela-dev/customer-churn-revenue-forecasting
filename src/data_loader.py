"""Load and validate the Telco Customer Churn dataset."""

import os
import pandas as pd
import numpy as np


def load_raw_data(filepath: str) -> pd.DataFrame:
    """Load raw CSV and perform basic type fixes."""
    df = pd.read_csv(filepath)
    # TotalCharges has spaces for new customers; coerce to float
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df


def validate_data(df: pd.DataFrame) -> None:
    """Assert expected columns and row count."""
    expected_cols = {
        "customerID", "gender", "SeniorCitizen", "Partner", "Dependents",
        "tenure", "PhoneService", "MultipleLines", "InternetService",
        "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
        "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling",
        "PaymentMethod", "MonthlyCharges", "TotalCharges", "Churn",
    }
    missing = expected_cols - set(df.columns)
    assert not missing, f"Missing columns: {missing}"
    assert len(df) > 0, "Dataset is empty"


def get_feature_types(df: pd.DataFrame):
    """Return lists of numeric and categorical column names."""
    drop_cols = ["customerID", "Churn", "MonthlyCharges"]
    numeric = [c for c in df.select_dtypes(include=[np.number]).columns if c not in drop_cols]
    categorical = [c for c in df.select_dtypes(include="object").columns if c not in drop_cols]
    return numeric, categorical
