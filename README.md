# 🍷 Wine Quality Classification

Predicting the quality of white wines from their physico-chemical properties using machine learning (K-Nearest Neighbors, Random Forest and a Stacking ensemble).

**Author:** Hamza Khayi

## Overview

The goal is to predict wine quality (originally scored 0–10) from 11 measurable characteristics such as acidity, residual sugar, chlorides, sulphur dioxide, density, pH, sulphates and alcohol.

Because the original scores are heavily imbalanced (most wines score 5–7), the target is grouped into three classes:

| Class | Label | Original scores |
|-------|--------|-----------------|
| 0 | Low | 3 – 5 |
| 1 | Medium | 6 – 7 |
| 2 | High | 8 – 9 |

## Dataset

[Wine Quality – White](https://archive.ics.uci.edu/dataset/186/wine+quality) from the UCI Machine Learning Repository (Cortez et al., 2009).
4,898 samples, 11 numeric features, no missing values.

The dataset is included in this repo as `winequality-white.csv` (semicolon-separated), with a short description of the variables in `metadata.txt`. It is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Project structure

```
├── wine_quality_classification.ipynb   # analysis & models
├── winequality-white.csv               # dataset
├── metadata.txt                        # variable descriptions
├── requirements.txt
└── README.md
```

## Workflow

1. **Exploratory analysis** – summary statistics, missing-value check, correlation heatmap, class distribution
2. **Preprocessing** – binning quality into 3 classes, `StandardScaler` feature scaling, 80/20 train/test split
3. **Class imbalance** – tested SMOTE oversampling (did not improve results) and `class_weight='balanced'`
4. **Models**
   - K-Nearest Neighbors (tuned with `GridSearchCV`, 10-fold CV, balanced accuracy)
   - Random Forest (tuned with `GridSearchCV`) + feature importances
   - Stacking Classifier (Random Forest + KNN → Logistic Regression)
5. **Evaluation** – classification reports, train vs. test accuracy, cross-validation score distributions

## Results

| Model | Test accuracy | Best params |
|-------|---------------|-------------|
| K-Nearest Neighbors | 0.815 | `n_neighbors=10`, `weights='distance'` |
| Random Forest | 0.809 | `n_estimators=200`, `max_depth=20`, `min_samples_leaf=2` |
| **Stacking Classifier** | **0.821** | RF + KNN → Logistic Regression |

**Key takeaways**
- The Stacking Classifier performs slightly best.
- All models reach near-perfect training accuracy, which signals overfitting.
- The "High" quality class is hard to predict (recall ≈ 0.40–0.43) because it has very few samples.
- Alcohol content is the most important feature.

## How to run

```bash
git clone https://github.com/HamzaKh46/wine-quality-classification.git
cd wine-quality-classification
pip install -r requirements.txt
jupyter notebook wine_quality_classification.ipynb
```

## Tech stack

Python · pandas · NumPy · scikit-learn · imbalanced-learn · Matplotlib · Seaborn · Jupyter
