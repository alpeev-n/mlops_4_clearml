# MLOps Lab 4 — Experiment Tracking with ClearML

## Models

### Logistic Regression (`model1.py`)
- **Tracked parameters:** `max_iter`, `C` (regularization strength), `penalty` (regularization type), `solver`
- **Tracked metrics:** Accuracy, F1 Score (weighted), AUC-ROC (weighted OvR), Confusion Matrix

### Decision Tree (`model2.py`)
- **Tracked parameters:** `max_depth`, `criterion`, `min_samples_leaf`, `random_state`
- **Tracked metrics:** Accuracy, F1 Score (weighted), AUC-ROC (weighted OvR), Confusion Matrix
- **Post-fit:** actual depth, number of leaves

## Results

| Model               | Accuracy | F1 Score | AUC-ROC |
|---------------------|----------|----------|---------|
| Logistic Regression | 0.9750   | 0.9751   | 0.9991  |
| Decision Tree       | 0.8500   | 0.8496   | 0.9246  |

## ClearML links

- [Logistic Regression](https://app.clear.ml/projects/ecdd060e633044108c6f618759cdcf2d/experiments/0689c566fa7646458c387a1b95dbd41d/output/execution)
- [Decision Tree](https://app.clear.ml/projects/ecdd060e633044108c6f618759cdcf2d/experiments/a3f78b1b16bd4edab77a5b75ec992361/output/execution)