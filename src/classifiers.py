"""Train and tune all 5 classification models."""

import numpy as np
import time
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

RANDOM_STATE = 42


def _timed_fit(model, X_train, y_train):
    start = time.time()
    model.fit(X_train, y_train)
    return model, round(time.time() - start, 3)


def train_logistic_regression(X_train, y_train, X_val, y_val):
    """Tune and return best Logistic Regression."""
    param_grid = {
        "C": [0.01, 0.1, 1, 10],
        "solver": ["lbfgs", "liblinear"],
        "max_iter": [500],
        "class_weight": [None, "balanced"],
    }
    base = LogisticRegression(random_state=RANDOM_STATE)
    gs = GridSearchCV(base, param_grid, cv=5, scoring="roc_auc", n_jobs=-1)
    gs, elapsed = _timed_fit(gs, X_train, y_train)
    return gs.best_estimator_, gs.best_params_, elapsed


def train_decision_tree(X_train, y_train, X_val, y_val):
    """Tune and return best Decision Tree."""
    param_grid = {
        "max_depth": [3, 5, 7, 10, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "class_weight": [None, "balanced"],
    }
    base = DecisionTreeClassifier(random_state=RANDOM_STATE)
    gs = GridSearchCV(base, param_grid, cv=5, scoring="roc_auc", n_jobs=-1)
    gs, elapsed = _timed_fit(gs, X_train, y_train)
    return gs.best_estimator_, gs.best_params_, elapsed


def train_random_forest(X_train, y_train, X_val, y_val):
    """Tune and return best Random Forest."""
    param_dist = {
        "n_estimators": [100, 200, 300],
        "max_depth": [5, 10, 15, None],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2],
        "class_weight": [None, "balanced"],
    }
    base = RandomForestClassifier(random_state=RANDOM_STATE)
    rs = RandomizedSearchCV(base, param_dist, n_iter=20, cv=5,
                            scoring="roc_auc", n_jobs=-1, random_state=RANDOM_STATE)
    rs, elapsed = _timed_fit(rs, X_train, y_train)
    return rs.best_estimator_, rs.best_params_, elapsed


def train_svm(X_train, y_train, X_val, y_val):
    """Tune and return best SVM."""
    param_grid = {
        "C": [0.1, 1, 10],
        "kernel": ["rbf", "linear"],
        "class_weight": [None, "balanced"],
    }
    base = SVC(probability=True, random_state=RANDOM_STATE)
    gs = GridSearchCV(base, param_grid, cv=5, scoring="roc_auc", n_jobs=-1)
    gs, elapsed = _timed_fit(gs, X_train, y_train)
    return gs.best_estimator_, gs.best_params_, elapsed


def train_knn(X_train, y_train, X_val, y_val):
    """Tune and return best KNN."""
    param_grid = {
        "n_neighbors": [3, 5, 7, 11, 15],
        "weights": ["uniform", "distance"],
        "metric": ["euclidean", "manhattan"],
    }
    base = KNeighborsClassifier()
    gs = GridSearchCV(base, param_grid, cv=5, scoring="roc_auc", n_jobs=-1)
    gs, elapsed = _timed_fit(gs, X_train, y_train)
    return gs.best_estimator_, gs.best_params_, elapsed


def get_all_classifiers(X_train, y_train, X_val, y_val):
    """Train all 5 classifiers and return a dict of results."""
    trainers = {
        "Logistic Regression": train_logistic_regression,
        "Decision Tree": train_decision_tree,
        "Random Forest": train_random_forest,
        "SVM": train_svm,
        "KNN": train_knn,
    }
    results = {}
    for name, fn in trainers.items():
        print(f"Training {name}...")
        model, params, elapsed = fn(X_train, y_train, X_val, y_val)
        results[name] = {"model": model, "best_params": params, "train_time": elapsed}
    return results
