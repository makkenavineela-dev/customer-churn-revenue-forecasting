"""Feature engineering, encoding, scaling, and train/val/test splitting."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import RFE, mutual_info_classif
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
import joblib
import os

RANDOM_STATE = 42


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Fill TotalCharges NaN with median (new customers with tenure=0)."""
    df = df.copy()
    median_tc = df["TotalCharges"].median()
    df["TotalCharges"] = df["TotalCharges"].fillna(median_tc)
    return df


def create_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create 3 business-relevant derived features."""
    df = df.copy()
    # Avoid division by zero for tenure=0
    df["AvgMonthlySpend"] = df["TotalCharges"] / df["tenure"].replace(0, 1)

    service_cols = [
        "PhoneService", "MultipleLines", "InternetService",
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies",
    ]
    df["ServiceCount"] = df[service_cols].apply(
        lambda row: sum(1 for v in row if v not in ["No", "No phone service", "No internet service"]),
        axis=1,
    )

    contract_months = {"Month-to-month": 1, "One year": 12, "Two year": 24}
    df["ContractValue"] = df["MonthlyCharges"] * df["Contract"].map(contract_months)
    return df


def encode_features(df: pd.DataFrame, binary_cols: list, ohe_cols: list):
    """Label-encode binary columns, OHE multi-category columns.

    Returns (encoded_df, label_encoders_dict, ohe_object)
    """
    df = df.copy()
    le_dict = {}
    for col in binary_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        le_dict[col] = le

    ohe = OneHotEncoder(sparse_output=False, drop="first", handle_unknown="ignore")
    ohe_array = ohe.fit_transform(df[ohe_cols])
    ohe_df = pd.DataFrame(ohe_array, columns=ohe.get_feature_names_out(ohe_cols), index=df.index)
    df = df.drop(columns=ohe_cols)
    df = pd.concat([df, ohe_df], axis=1)
    return df, le_dict, ohe


def scale_features(X_train, X_val, X_test, numeric_cols: list, scaler_type: str = "standard"):
    """Fit scaler on train, transform all splits. Returns scaled arrays and fitted scaler."""
    if scaler_type == "standard":
        scaler = StandardScaler()
    else:
        scaler = MinMaxScaler()

    X_train = X_train.copy()
    X_val = X_val.copy()
    X_test = X_test.copy()

    X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
    X_val[numeric_cols] = scaler.transform(X_val[numeric_cols])
    X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])
    return X_train, X_val, X_test, scaler


def select_features_correlation(X: pd.DataFrame, y: pd.Series, threshold: float = 0.05):
    """Drop features with near-zero correlation with target."""
    corr = X.corrwith(y).abs()
    return corr[corr >= threshold].index.tolist()


def select_features_rfe(X: pd.DataFrame, y: pd.Series, n_features: int = 15):
    """Recursive Feature Elimination using Random Forest estimator."""
    estimator = RandomForestClassifier(n_estimators=50, random_state=RANDOM_STATE)
    rfe = RFE(estimator, n_features_to_select=n_features)
    rfe.fit(X, y)
    return X.columns[rfe.support_].tolist(), rfe


def select_features_mutual_info(X: pd.DataFrame, y: pd.Series, k: int = 15):
    """Select top-k features by mutual information."""
    mi = mutual_info_classif(X, y, random_state=RANDOM_STATE)
    mi_series = pd.Series(mi, index=X.columns).sort_values(ascending=False)
    return mi_series.head(k).index.tolist(), mi_series


def apply_smote(X_train, y_train):
    """Oversample minority class with SMOTE."""
    sm = SMOTE(random_state=RANDOM_STATE)
    return sm.fit_resample(X_train, y_train)


def apply_undersampling(X_train, y_train):
    """Undersample majority class randomly."""
    rus = RandomUnderSampler(random_state=RANDOM_STATE)
    return rus.fit_resample(X_train, y_train)


def split_data(X: pd.DataFrame, y: pd.Series, stratify=True):
    """70 / 15 / 15 stratified split."""
    strat = y if stratify else None
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.15, random_state=RANDOM_STATE, stratify=strat
    )
    val_ratio = 0.15 / 0.85
    strat2 = y_temp if stratify else None
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_ratio, random_state=RANDOM_STATE, stratify=strat2
    )
    return X_train, X_val, X_test, y_train, y_val, y_test
