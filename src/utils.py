"""Shared helper utilities."""

import os
import joblib
import numpy as np

RANDOM_STATE = 42
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
os.makedirs(MODELS_DIR, exist_ok=True)


def set_seeds():
    """Fix numpy random seed for reproducibility."""
    np.random.seed(RANDOM_STATE)


def save_model(obj, filename: str) -> str:
    """Persist any sklearn object to models/ directory."""
    path = os.path.join(MODELS_DIR, filename)
    joblib.dump(obj, path)
    print(f"Saved: {path}")
    return path


def load_model(filename: str):
    """Load a persisted sklearn object from models/."""
    path = os.path.join(MODELS_DIR, filename)
    return joblib.load(path)


def build_comparison_df(metrics_list: list) -> "pd.DataFrame":
    """Convert a list of metric dicts into a display DataFrame."""
    import pandas as pd
    return pd.DataFrame(metrics_list).set_index("model")
