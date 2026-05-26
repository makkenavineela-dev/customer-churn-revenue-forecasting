# Classification Results Report

## Best Model: Logistic Regression

### Summary
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Training Time |
|-------|----------|-----------|--------|----|---------|---------------|
| **Logistic Regression** | **0.7379** | **0.5034** | **0.8000** | **0.6179** | **0.8364** | **6.244s** |
| Decision Tree | 0.7559 | 0.5266 | 0.7786 | 0.6282 | 0.8285 | 1.803s |
| Random Forest | 0.7663 | 0.5495 | 0.6536 | 0.5971 | 0.8269 | 22.054s |
| SVM | 0.7588 | 0.5318 | 0.7464 | 0.6211 | 0.8157 | 94.165s |
| KNN | 0.7436 | 0.5126 | 0.6536 | 0.5746 | 0.7799 | 2.504s |

### Best Model Justification
Logistic Regression was selected as the best classifier because:
1. It achieves the highest overall test set **ROC-AUC (0.8364)**.
2. Under SMOTE balancing, it yields a highly desirable **recall of 80.00%** on the churn class. For TeleConnect, capturing 80% of churners is a much stronger business outcome than optimizing accuracy or precision at the expense of missing churning customers.
3. Training time is fast (6.24s) compared to SVM (94s), allowing rapid retraining and deployment in production.

### Best Hyperparameters Found
- **Logistic Regression**: `{'C': 10, 'class_weight': None, 'max_iter': 500, 'solver': 'liblinear'}`
- **Decision Tree**: `{'class_weight': None, 'max_depth': 7, 'min_samples_leaf': 2, 'min_samples_split': 10}`
- **Random Forest**: `{'n_estimators': 200, 'min_samples_split': 2, 'min_samples_leaf': 1, 'max_depth': None, 'class_weight': 'balanced'}`
- **SVM**: `{'C': 10, 'class_weight': 'balanced', 'kernel': 'rbf'}`
- **KNN**: `{'metric': 'manhattan', 'n_neighbors': 7, 'weights': 'distance'}`

### Top 10 Features (post-run)
See `reports/figures/feature_importance_best.png` for feature importance list.

### ROC Curves
See `reports/figures/roc_curves_all.png`

### Confusion Matrices
See `reports/figures/cm_*.png`
