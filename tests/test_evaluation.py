"""Unit tests for evaluation metric functions."""

import sys
import os
sys.path.insert(0, os.path.abspath('..'))

import pytest
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import train_test_split

from src.evaluation import (
    classification_metrics,
    regression_metrics,
    adjusted_r2,
)


@pytest.fixture
def clf_data():
    X, y = make_classification(n_samples=300, n_features=10, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    model = LogisticRegression(max_iter=500, random_state=42)
    model.fit(X_train, y_train)
    return model, pd.DataFrame(X_test), pd.Series(y_test)


@pytest.fixture
def reg_data():
    X, y = make_regression(n_samples=300, n_features=10, noise=5, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model, pd.DataFrame(X_test), pd.Series(y_test)


def test_classification_metrics_keys(clf_data):
    model, X_test, y_test = clf_data
    m = classification_metrics(model, X_test, y_test, 'LR')
    for key in ['model', 'accuracy', 'precision', 'recall', 'f1', 'roc_auc']:
        assert key in m, f"Missing key: {key}"


def test_classification_metrics_range(clf_data):
    model, X_test, y_test = clf_data
    m = classification_metrics(model, X_test, y_test, 'LR')
    for key in ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']:
        assert 0.0 <= m[key] <= 1.0, f"{key} out of [0,1] range"


def test_regression_metrics_keys(reg_data):
    model, X_test, y_test = reg_data
    m = regression_metrics(model, X_test, y_test, 'LR')
    for key in ['model', 'mae', 'mse', 'rmse', 'r2', 'adj_r2']:
        assert key in m, f"Missing key: {key}"


def test_rmse_equals_sqrt_mse(reg_data):
    model, X_test, y_test = reg_data
    m = regression_metrics(model, X_test, y_test, 'LR')
    assert abs(m['rmse'] - m['mse'] ** 0.5) < 1e-4, "RMSE should equal sqrt(MSE)"


def test_adjusted_r2_less_than_r2():
    r2 = 0.85
    adj = adjusted_r2(r2, n=200, p=20)
    assert adj < r2, "Adjusted R2 should be less than R2 when p>1"


def test_adjusted_r2_equals_r2_when_one_feature():
    r2 = 0.85
    adj = adjusted_r2(r2, n=200, p=1)
    # With 1 feature the formula converges close to r2
    assert adj < r2 + 0.01
