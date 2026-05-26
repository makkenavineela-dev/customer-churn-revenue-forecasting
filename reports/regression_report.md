# Regression Results Report

## Best Model: Random Forest Regressor

### Summary
| Model | MAE | MSE | RMSE | R² | Adj. R² | Training Time |
|-------|-----|-----|------|----|---------|---------------|
| Linear Regression | 0.7976 | 1.1239 | 1.0602 | 0.9987 | 0.9987 | 0.009s |
| Ridge | 0.7977 | 1.1240 | 1.0602 | 0.9987 | 0.9987 | 9.366s |
| Lasso | 0.7985 | 1.1333 | 1.0646 | 0.9987 | 0.9987 | 0.794s |
| ElasticNet | 0.7984 | 1.1248 | 1.0605 | 0.9987 | 0.9987 | 2.077s |
| Decision Tree | 0.4223 | 1.0718 | 1.0353 | 0.9988 | 0.9988 | 1.790s |
| **Random Forest** | **0.3647** | **0.7341** | **0.8568** | **0.9992** | **0.9992** | **56.710s** |
| SVR | 0.7960 | 1.1220 | 1.0593 | 0.9987 | 0.9987 | 33.012s |

### Best Model Justification
Random Forest Regressor was selected because:
1. It achieves the best metrics across the board, with the lowest **MAE (0.3647)** and the highest **R² (0.9992)** on the test set.
2. MonthlyCharges is derived deterministically from the specific subset of active subscription services, which creates step-functions that tree-based ensemble methods are highly suited to model.
3. Random Forest captures non-linear, multi-tier pricing structures (e.g., Fiber optic vs DSL premiums combined with specific streaming services) far better than linear models.

### Best Hyperparameters Found
- **Ridge**: `{'alpha': 0.1}`
- **Lasso**: `{'alpha': 0.01}`
- **ElasticNet**: `{'alpha': 0.001, 'l1_ratio': 0.8}`
- **Decision Tree**: `{'max_depth': None, 'min_samples_leaf': 2, 'min_samples_split': 5}`
- **Random Forest**: `{'n_estimators': 200, 'min_samples_split': 2, 'min_samples_leaf': 1, 'max_depth': 15}`
- **SVR**: `{'C': 10, 'epsilon': 0.5, 'kernel': 'linear'}`

### Residual Analysis
- **Shapiro-Wilk normality test**: `stat=0.6498, p=0.0000` (residuals are **not normally distributed** at alpha=0.05).
- **Residual mean**: `0.0435` (very close to 0, showing unbiased predictions).
- **Residual std**: `0.8561`.
- The residual vs predicted plot show some distinct vertical stripes, showing discrete/deterministic billing amounts from package bundling which is typical for telecom billing structures.

### Actual vs Predicted
See `reports/figures/avp_all_models.png`

### Coefficient Analysis (Linear Models)
See `reports/figures/coefficient_analysis.png`

### Key Insight: Lasso Sparsity
Lasso regression automatically zeroed out half of the variables, keeping **16/32 features non-zero**, which acts as automatic feature selection. This indicates that monthly charges are governed by a specific set of primary add-on services and connection types.
