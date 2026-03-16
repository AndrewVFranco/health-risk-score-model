# Environmental Health Risk Predictor

A machine learning regression pipeline for predicting a composite environmental health risk score from multi-variable air quality and meteorological data. The project demonstrates end-to-end ML workflow: data preprocessing, feature importance analysis, dimensionality reduction, hyperparameter tuning, and ensemble model comparison.

---

## Performance

| Model | Features | MSE | R² |
|-------|----------|-----|----|
| Random Forest (full feature set) | 31 | 0.01 | 0.97 |
| Random Forest (top 5 features) | 5 | **0.01** | **0.97** |
| Gradient Boosting (top 5 features) | 5 | 0.02 | 0.96 |

The key result: Random Forest maintained identical MSE and R² after removing ~84% of features. This confirms that 5 features carry essentially all predictive signal in the dataset — a meaningful finding for resource-constrained deployment where input dimensionality directly affects inference overhead. Gradient Boosting showed marginal degradation under the same feature constraint, making Random Forest the stronger choice for the optimized pipeline.

---

## Pipeline Overview

### 1. Data Preprocessing
- Converted boolean features to integer encoding
- Dropped non-predictive temporal index columns (`datetimeEpoch`, `sunriseEpoch`, `sunsetEpoch`)
- 80/20 train-test split with fixed random seed for reproducibility

### 2. Feature Importance Analysis
Trained an initial Random Forest on the full feature set to rank predictive importance. Plotted top features driving health risk score variance.

### 3. Dimensionality Reduction
Selected the top 5 features identified by the importance ranking, reducing dataset dimensionality by ~84%. This step reduces overfitting risk and computational overhead — relevant for deployment on resource-constrained systems.

### 4. Hyperparameter Tuning
GridSearchCV with 5-fold cross-validation over the following parameter space:

| Parameter | Values Tested |
|-----------|--------------|
| `n_estimators` | 90, 100, 110 |
| `max_depth` | None, 5, 10 |
| `min_samples_leaf` | 1, 2, 4 |

### 5. Model Comparison
Optimized Random Forest evaluated against a Gradient Boosting Regressor trained on the same reduced feature set. Both models validated on the held-out test set.

---

## Project Structure

```
environmental-health-risk-predictor/
├── air_quality_model.ipynb     # Full pipeline notebook
├── DQN1 Dataset/
│   └── Data-Table 1.csv        # Source dataset (not tracked in git)
└── README.md
```

---

## Running the Notebook

**Prerequisites**

```bash
pip install pandas numpy scikit-learn matplotlib
```

**Launch**

```bash
jupyter notebook air_quality_model.ipynb
```

---

## Tech Stack

| Component | Detail |
|-----------|--------|
| Language | Python 3.x |
| Models | Random Forest, Gradient Boosting (scikit-learn) |
| Tuning | GridSearchCV (5-fold CV) |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib |

---

*Author: Andrew V. Franco*