"""Metrics computation and all required plots."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    mean_absolute_error, mean_squared_error, r2_score,
    RocCurveDisplay,
)
import os

FIGURES_DIR = os.path.join(os.path.dirname(__file__), "..", "reports", "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)


# ── Classification metrics ────────────────────────────────────────────────────

def classification_metrics(model, X_test, y_test, model_name: str) -> dict:
    """Return dict of all required classification metrics."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    return {
        "model": model_name,
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_test, y_prob), 4),
    }


def plot_confusion_matrix(model, X_test, y_test, model_name: str, save: bool = True):
    """Plot and optionally save a confusion matrix heatmap."""
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Churn", "Churn"],
                yticklabels=["No Churn", "Churn"], ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {model_name}")
    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(FIGURES_DIR, f"cm_{model_name.replace(' ', '_')}.png"), dpi=120)
    plt.show()


def plot_all_roc_curves(models_dict: dict, X_test, y_test, save: bool = True):
    """Plot ROC curves for all classifiers on one axes."""
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, info in models_dict.items():
        model = info["model"]
        RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax, name=name)
    ax.plot([0, 1], [0, 1], "k--", label="Random")
    ax.set_title("ROC Curves — All Classifiers")
    ax.legend(loc="lower right")
    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(FIGURES_DIR, "roc_curves_all.png"), dpi=120)
    plt.show()


def plot_feature_importance(model, feature_names: list, model_name: str,
                             top_n: int = 10, save: bool = True):
    """Bar chart of top-N feature importances."""
    importances = model.feature_importances_
    idx = np.argsort(importances)[::-1][:top_n]
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(x=importances[idx], y=np.array(feature_names)[idx], ax=ax, palette="viridis")
    ax.set_title(f"Top {top_n} Feature Importances — {model_name}")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(FIGURES_DIR, "feature_importance_best.png"), dpi=120)
    plt.show()


# ── Regression metrics ────────────────────────────────────────────────────────

def adjusted_r2(r2: float, n: int, p: int) -> float:
    return 1 - (1 - r2) * (n - 1) / (n - p - 1)


def regression_metrics(model, X_test, y_test, model_name: str) -> dict:
    """Return dict of all required regression metrics."""
    y_pred = model.predict(X_test)
    n, p = X_test.shape
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    adj_r2 = adjusted_r2(r2, n, p)
    return {
        "model": model_name,
        "mae": round(mae, 4),
        "mse": round(mse, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "adj_r2": round(adj_r2, 4),
    }


def plot_actual_vs_predicted(model, X_test, y_test, model_name: str, save: bool = True):
    """Scatter plot of actual vs predicted values."""
    y_pred = model.predict(X_test)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(y_test, y_pred, alpha=0.3, s=10, color="steelblue")
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    ax.plot(lims, lims, "r--", lw=2)
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.set_title(f"Actual vs Predicted — {model_name}")
    plt.tight_layout()
    if save:
        fname = f"avp_{model_name.replace(' ', '_')}.png"
        fig.savefig(os.path.join(FIGURES_DIR, fname), dpi=120)
    plt.show()


def plot_residuals(model, X_test, y_test, model_name: str, save: bool = True):
    """Residual distribution plot for the best regression model."""
    y_pred = model.predict(X_test)
    residuals = y_test - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].scatter(y_pred, residuals, alpha=0.3, s=10, color="tomato")
    axes[0].axhline(0, color="black", lw=1)
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Residual")
    axes[0].set_title("Residuals vs Predicted")
    sns.histplot(residuals, kde=True, ax=axes[1], color="slateblue")
    axes[1].set_title("Residual Distribution")
    axes[1].set_xlabel("Residual")
    plt.suptitle(f"Residual Analysis — {model_name}", fontsize=13)
    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(FIGURES_DIR, "residuals_best.png"), dpi=120)
    plt.show()
