# Boston Housing Price Prediction: Ensemble Methods Pipeline

This repository contains a complete, production-ready Python pipeline that evaluates and optimizes advanced ensemble learning techniques for regression tasks. Using the classic **Boston Housing dataset**, the script establishes baseline performances using single decision trees and iteratively scales complexity up to advanced boosting frameworks (`GradientBoosting`, `AdaBoost`, and `XGBoost`), tracking overfitting metrics along the way.

---

## Pipeline Architecture & Workflow

The codebase moves systematically through the following machine learning steps:

1. **Data Ingestion & Slicing**: Loads the dataset, separating the features ($X$) from the target median house value vector ($Y = \text{medv}$).
2. **Feature Standardization**: Applies `StandardScaler` to bring all independent continuous variables to a common mean of 0 and variance of 1.
3. **Iterative Cross-Validation Loop**: Implements a custom 100-fold seed shuffle rotation (`random_state=1` to `100`) to guarantee that performance metrics are robust and not artifacts of an advantageous train-test split.
4. **Hyperparameter Grid Optimization**: Conducts an automated hyperparameter sweep over the `GradientBoostingRegressor` using 5-fold cross-validation (`GridSearchCV`).

---

## Model Performance Evaluation Matrix

The script computes the Root Mean Squared Error (RMSE) across both training and test environments to closely monitor the bias-variance tradeoff:

| Model / Algorithm Suite | Metric Measured | Evaluation Framework | Hyperparameter Configuration Highlights |
| :--- | :---: | :---: | :--- |
| **Decision Tree Regressor** | RMSE Error | 100-Fold CV Run | Unconstrained baseline tree growth |
| **Bagging Regressor** | RMSE Error | 100-Fold CV Run | Max Samples: `0.6`, Max Features: `0.7` |
| **Random Forest Regressor** | RMSE Error | 100-Fold CV Run | Max Samples: `0.6`, Max Features: `0.7` |
| **Gradient Boosting Regressor** | RMSE Error | 100-Fold CV Run | Learn Rate: `0.1`, Max Depth: `3`, Estimators: `100` |
| **AdaBoost Regressor** | RMSE Error | 100-Fold CV Run | Learn Rate: `0.1`, Estimators: `100` |
| **XGBoost Regressor** | RMSE Error | 100-Fold CV Run | Gamma: `50`, Lambda: `3`, Estimators: `400` |

### Key Analytical Focus: Overfitting & Variance
The script explicitly calculates the variance threshold using:
$$\text{Variance} = \text{Mean Test Error} - \text{Mean Train Error}$$
* Standalone **Decision Trees** typically exhibit high variance (near-zero train error vs. noticeably higher test error).
* **Ensemble methods** (Bagging, Random Forests, Boosting) are utilized to shrink this delta, stabilizing generalizability across unseen validation splits.

---

## Hyperparameter Optimization Grid

To maximize the performance potential of gradient boosting structures, an automated grid search strategy is deployed over the following tuning space:

```python
param_grid = {
    'n_estimators': [100, 150, 300, 400],
    'learning_rate': [0.01, 0.1, 0.3, 0.5, 0.7, 1],
    'max_depth': [1, 3, 5, 7, 9],
    'max_features': [0.6, 0.8]
}
