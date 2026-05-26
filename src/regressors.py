"""Train and tune all 7 regression models."""

import time
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

RANDOM_STATE = 42


def _timed_fit(model, X_train, y_train):
    start = time.time()
    model.fit(X_train, y_train)
    return model, round(time.time() - start, 3)


def train_linear_regression(X_train, y_train):
    model = LinearRegression()
    model, elapsed = _timed_fit(model, X_train, y_train)
    return model, {}, elapsed


def train_ridge(X_train, y_train):
    param_grid = {"alpha": [0.01, 0.1, 1, 10, 100]}
    gs = GridSearchCV(Ridge(), param_grid, cv=5, scoring="r2", n_jobs=-1)
    gs, elapsed = _timed_fit(gs, X_train, y_train)
    return gs.best_estimator_, gs.best_params_, elapsed


def train_lasso(X_train, y_train):
    param_grid = {"alpha": [0.001, 0.01, 0.1, 1, 10]}
    gs = GridSearchCV(Lasso(max_iter=5000), param_grid, cv=5, scoring="r2", n_jobs=-1)
    gs, elapsed = _timed_fit(gs, X_train, y_train)
    return gs.best_estimator_, gs.best_params_, elapsed


def train_elasticnet(X_train, y_train):
    param_grid = {
        "alpha": [0.001, 0.01, 0.1, 1],
        "l1_ratio": [0.2, 0.5, 0.8],
    }
    gs = GridSearchCV(ElasticNet(max_iter=5000), param_grid, cv=5, scoring="r2", n_jobs=-1)
    gs, elapsed = _timed_fit(gs, X_train, y_train)
    return gs.best_estimator_, gs.best_params_, elapsed


def train_decision_tree_regressor(X_train, y_train):
    param_grid = {
        "max_depth": [3, 5, 7, 10, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
    }
    gs = GridSearchCV(DecisionTreeRegressor(random_state=RANDOM_STATE),
                      param_grid, cv=5, scoring="r2", n_jobs=-1)
    gs, elapsed = _timed_fit(gs, X_train, y_train)
    return gs.best_estimator_, gs.best_params_, elapsed


def train_random_forest_regressor(X_train, y_train):
    param_dist = {
        "n_estimators": [100, 200, 300],
        "max_depth": [5, 10, 15, None],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2],
    }
    rs = RandomizedSearchCV(RandomForestRegressor(random_state=RANDOM_STATE),
                            param_dist, n_iter=20, cv=5,
                            scoring="r2", n_jobs=-1, random_state=RANDOM_STATE)
    rs, elapsed = _timed_fit(rs, X_train, y_train)
    return rs.best_estimator_, rs.best_params_, elapsed


def train_svr(X_train, y_train):
    param_grid = {
        "C": [0.1, 1, 10],
        "kernel": ["rbf", "linear"],
        "epsilon": [0.1, 0.5, 1.0],
    }
    gs = GridSearchCV(SVR(), param_grid, cv=5, scoring="r2", n_jobs=-1)
    gs, elapsed = _timed_fit(gs, X_train, y_train)
    return gs.best_estimator_, gs.best_params_, elapsed


def get_all_regressors(X_train, y_train):
    """Train all 7 regressors and return a dict of results."""
    trainers = {
        "Linear Regression": train_linear_regression,
        "Ridge": train_ridge,
        "Lasso": train_lasso,
        "ElasticNet": train_elasticnet,
        "Decision Tree": train_decision_tree_regressor,
        "Random Forest": train_random_forest_regressor,
        "SVR": train_svr,
    }
    results = {}
    for name, fn in trainers.items():
        print(f"Training {name}...")
        if name == "Linear Regression":
            model, params, elapsed = fn(X_train, y_train)
        else:
            model, params, elapsed = fn(X_train, y_train)
        results[name] = {"model": model, "best_params": params, "train_time": elapsed}
    return results
