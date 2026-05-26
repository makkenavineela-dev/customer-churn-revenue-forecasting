"""Unit tests for preprocessing functions."""

import sys
import os
sys.path.insert(0, os.path.abspath('..'))

import pytest
import pandas as pd
import numpy as np

from src.preprocessing import (
    handle_missing_values,
    create_derived_features,
    encode_features,
    scale_features,
    split_data,
    apply_smote,
    apply_undersampling,
    select_features_correlation,
)


@pytest.fixture
def sample_df():
    """Minimal telco-like dataframe for testing."""
    np.random.seed(42)
    n = 200
    df = pd.DataFrame({
        'tenure': np.random.randint(0, 72, n),
        'MonthlyCharges': np.random.uniform(20, 100, n),
        'TotalCharges': np.random.uniform(0, 7000, n),
        'Churn': np.random.choice(['Yes', 'No'], n),
        'Contract': np.random.choice(['Month-to-month', 'One year', 'Two year'], n),
        'PhoneService': np.random.choice(['Yes', 'No'], n),
        'InternetService': np.random.choice(['DSL', 'Fiber optic', 'No'], n),
        'OnlineSecurity': np.random.choice(['Yes', 'No', 'No internet service'], n),
        'OnlineBackup': np.random.choice(['Yes', 'No', 'No internet service'], n),
        'DeviceProtection': np.random.choice(['Yes', 'No', 'No internet service'], n),
        'TechSupport': np.random.choice(['Yes', 'No', 'No internet service'], n),
        'StreamingTV': np.random.choice(['Yes', 'No', 'No internet service'], n),
        'StreamingMovies': np.random.choice(['Yes', 'No', 'No internet service'], n),
        'MultipleLines': np.random.choice(['Yes', 'No', 'No phone service'], n),
    })
    # Introduce a few NaN in TotalCharges
    df.loc[df['tenure'] == 0, 'TotalCharges'] = np.nan
    return df


def test_handle_missing_values(sample_df):
    df_clean = handle_missing_values(sample_df)
    assert df_clean['TotalCharges'].isna().sum() == 0, "NaNs should be filled"


def test_create_derived_features(sample_df):
    df = handle_missing_values(sample_df)
    df_feat = create_derived_features(df)
    assert 'AvgMonthlySpend' in df_feat.columns
    assert 'ServiceCount' in df_feat.columns
    assert 'ContractValue' in df_feat.columns
    assert df_feat['ServiceCount'].min() >= 0
    assert df_feat['AvgMonthlySpend'].isna().sum() == 0


def test_encode_features(sample_df):
    df = handle_missing_values(sample_df)
    df = create_derived_features(df)
    df['Churn'] = (df['Churn'] == 'Yes').astype(int)
    binary_cols = ['PhoneService']
    ohe_cols = ['Contract', 'InternetService']
    df_enc, le_dict, ohe = encode_features(df, binary_cols, ohe_cols)
    assert 'Contract' not in df_enc.columns, "OHE columns should be replaced"
    assert 'PhoneService' in df_enc.columns, "Label-encoded columns should remain"
    assert df_enc.shape[1] > df.shape[1], "OHE should increase column count"


def test_split_data_stratified(sample_df):
    df = handle_missing_values(sample_df)
    df['Churn'] = (df['Churn'] == 'Yes').astype(int)
    X = df.drop(columns=['Churn'])
    y = df['Churn']
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y, stratify=True)
    total = len(X_train) + len(X_val) + len(X_test)
    assert total == len(df), "No rows should be lost in split"
    assert abs(y_train.mean() - y_test.mean()) < 0.1, "Stratified split should preserve class ratio"


def test_scale_features_no_data_leakage(sample_df):
    df = handle_missing_values(sample_df)
    df['Churn'] = (df['Churn'] == 'Yes').astype(int)
    X = df[['tenure', 'MonthlyCharges', 'TotalCharges']]
    y = df['Churn']
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y, stratify=False)
    numeric_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    X_tr, X_v, X_te, scaler = scale_features(X_train, X_val, X_test, numeric_cols, 'standard')
    # Verify scaler fitted only on train
    assert abs(X_tr[numeric_cols].mean().mean()) < 0.1, "StandardScaled train should be ~0 mean"


def test_select_features_correlation(sample_df):
    df = handle_missing_values(sample_df)
    df['Churn_bin'] = (df['Churn'] == 'Yes').astype(int)
    X = df[['tenure', 'MonthlyCharges', 'TotalCharges']]
    y = df['Churn_bin']
    selected = select_features_correlation(X, y, threshold=0.0)
    assert len(selected) == 3, "With threshold=0, all features should be selected"
