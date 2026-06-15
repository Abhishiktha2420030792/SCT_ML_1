# Internship Report
## House Price Prediction using Linear Regression

---

**Submitted by:** [S.LAKSHMI ABHISHIKTHA]  
**Internship Programme:** Data Science / Machine Learning  
**Project Duration:** [1 June 2026 ] – [30 June 2026]
**Date of Submission:** 30 June 2026  

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Introduction & Objectives](#2-introduction--objectives)
3. [Dataset Description](#3-dataset-description)
4. [Methodology](#4-methodology)
5. [Data Preprocessing](#5-data-preprocessing)
6. [Exploratory Data Analysis](#6-exploratory-data-analysis)
7. [Model Development](#7-model-development)
8. [Model Evaluation & Results](#8-model-evaluation--results)
9. [Feature Importance Analysis](#9-feature-importance-analysis)
10. [Prediction Examples](#10-prediction-examples)
11. [Conclusions](#11-conclusions)
12. [Future Improvements](#12-future-improvements)
13. [References](#13-references)

---

## 1. Executive Summary

This report presents the complete development of a **Multiple Linear Regression** model for predicting residential property sale prices. The project was undertaken as part of an internship assignment in Machine Learning and Data Science.

Using the Ames Housing Dataset (1,460 records, 81 attributes), a model was trained on 8 engineered features. The final model achieved an **R² Score of 0.831 on the held-out test set**, explaining 83.1% of the variance in house prices, with a Root Mean Squared Error of **$29,751**.

Key findings include that **Overall Quality** and **Above-Ground Living Area** are the strongest predictors of sale price, followed by **Total Basement Area** and **Garage Area**. The project demonstrated a full industry-standard ML workflow from raw data to evaluation and deployment-ready predictions.

---

## 2. Introduction & Objectives

### Background

Real estate price prediction is one of the most classical and commercially important applications of Machine Learning. Accurate price estimation benefits homebuyers, sellers, real estate agents, and mortgage lenders. Linear Regression provides an interpretable baseline that reveals which features drive value.

### Task Statement

> *"Implement a Linear Regression model to predict the prices of houses based on their square footage and the number of bedrooms and bathrooms."*

### Objectives

1. Load, explore, and clean the Ames Housing Dataset.
2. Identify and engineer the most predictive features.
3. Perform thorough Exploratory Data Analysis (EDA) with visualisations.
4. Implement and train a Multiple Linear Regression model using Scikit-learn.
5. Evaluate the model using industry-standard regression metrics.
6. Interpret feature importance from model coefficients.
7. Demonstrate predictions on new, unseen house data.
8. Produce a well-structured, reproducible Python codebase.

---

## 3. Dataset Description

### Source

**Ames Housing Dataset** — Originally compiled by Dean De Cock for use in data science education. The version used here is from the Kaggle House Prices competition.

- **Training set:** 1,460 rows × 81 columns
- **Test set:** 1,459 rows × 80 columns (no SalePrice, used for submission)
- **Target Variable:** `SalePrice` — the final sale price of the property in US dollars

### Key Columns Selected

| Column | Type | Description |
|--------|------|-------------|
| `SalePrice` | Continuous | Final sale price in USD — **Target** |
| `GrLivArea` | Continuous | Above-ground living area in square feet |
| `BedroomAbvGr` | Discrete | Number of bedrooms above basement level |
| `FullBath` | Discrete | Full bathrooms above grade |
| `HalfBath` | Discrete | Half bathrooms above grade |
| `OverallQual` | Ordinal (1–10) | Overall material and finish quality |
| `TotalBsmtSF` | Continuous | Total basement area in square feet |
| `GarageArea` | Continuous | Garage size in square feet |
| `YearBuilt` | Discrete | Original construction year |
| `LotArea` | Continuous | Total lot size in square feet |

### Column Auto-Detection Logic

The task specified predicting price using "square footage, bedrooms, and bathrooms." The code automatically maps these to the most appropriate Ames dataset columns:

- **Square Footage** → `GrLivArea` (above-ground living area, highest correlation to price)
- **Bedrooms** → `BedroomAbvGr` (bedrooms above basement)
- **Bathrooms** → `FullBath` + `HalfBath` (combined into engineered `TotalBath`)

---

## 4. Methodology

The project follows the standard **CRISP-DM** (Cross-Industry Standard Process for Data Mining) workflow:

```
Business Understanding
        ↓
Data Understanding (EDA)
        ↓
Data Preparation (Preprocessing)
        ↓
Modelling (Linear Regression)
        ↓
Evaluation (MAE, MSE, RMSE, R²)
        ↓
Deployment (Prediction Function)
```

### Algorithm: Multiple Linear Regression

Linear Regression models the relationship between a dependent variable **y** (SalePrice) and multiple independent variables **X** (features) as:

```
ŷ = β₀ + β₁x₁ + β₂x₂ + ... + βₙxₙ + ε
```

Where:
- `ŷ` = predicted sale price
- `β₀` = intercept (base price when all features are zero)
- `β₁...βₙ` = coefficients learned during training
- `x₁...xₙ` = feature values
- `ε` = error term

The model minimises the **Residual Sum of Squares (RSS)** using the Ordinary Least Squares (OLS) method:

```
Minimise: Σ(yᵢ − ŷᵢ)²
```

### Why Linear Regression?

| Advantage | Description |
|-----------|-------------|
| Interpretability | Coefficients directly show each feature's impact |
| Speed | Trains in milliseconds even on large datasets |
| Baseline | Establishes performance floor for comparison |
| Assumptions | Well-understood statistical assumptions |
| No hyperparameters | No tuning required for basic implementation |

---

## 5. Data Preprocessing

### 5.1 Missing Value Analysis

After selecting the 9 key columns, no missing values were found in any column. However, the code includes a general imputation step (median fill) for robustness when applied to other datasets.

### 5.2 Outlier Removal

4 records with `GrLivArea > 4000` sq ft were removed. These were extreme outliers (partial sales or data entry errors per the dataset documentation) that would distort the regression line.

**Before:** 1,460 rows | **After:** 1,456 rows

### 5.3 Feature Engineering

Two new features were created from existing columns:

**TotalBath** — Combines full and half bathrooms into a single numeric value:
```
TotalBath = FullBath + 0.5 × HalfBath
```

**HouseAge** — Captures depreciation as a function of age:
```
HouseAge = 2010 − YearBuilt
```

### 5.4 Feature Scaling

`StandardScaler` was applied to normalise all features to zero mean and unit variance:
```
x_scaled = (x − μ) / σ
```

This ensures no single feature dominates due to scale differences (e.g., `LotArea` in thousands vs `BedroomAbvGr` in single digits).

> **Important:** The scaler was `fit` only on training data, then `transform`-ed on both train and test sets. This prevents **data leakage**.

---

## 6. Exploratory Data Analysis

### 6.1 Target Variable Distribution

The raw `SalePrice` is right-skewed (most houses are mid-range; fewer are very expensive). When log-transformed, it becomes approximately normal — which is a better fit for linear regression assumptions.

**Mean:** $180,151 | **Median:** $163,000 | **Std:** $76,697 | **Range:** $34,900 – $625,000

### 6.2 Correlation Analysis

| Feature | Correlation with SalePrice |
|---------|---------------------------|
| OverallQual | **+0.801** (very strong) |
| GrLivArea | **+0.721** (strong) |
| TotalBsmtSF | +0.647 |
| GarageArea | +0.637 |
| TotalBath | +0.597 |
| LotArea | +0.270 |
| BedroomAbvGr | +0.161 |
| HouseAge | -0.535 (negative — older = cheaper) |

### 6.3 Key Observations from EDA

1. **OverallQual** has the highest linear correlation (+0.80) — quality matters most.
2. **GrLivArea** shows a strong positive linear relationship with price.
3. **HouseAge** is negatively correlated — each additional year of age reduces value.
4. **BedroomAbvGr** has a surprisingly weak correlation — more bedrooms don't always mean higher price when controlling for size.
5. The quality boxplot confirms a monotonic relationship: each quality level has a distinctly higher median price.

---

## 7. Model Development

### 7.1 Feature Selection

Final 8 features selected based on:
- Correlation with SalePrice (above 0.15 threshold)
- Domain knowledge (square footage, quality, age are universally important)
- Feature engineering (TotalBath, HouseAge)

### 7.2 Train-Test Split

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

- **Training:** 1,164 samples (80%)
- **Testing:** 292 samples (20%)
- `random_state=42` ensures reproducibility

### 7.3 Model Training

```python
model = LinearRegression()
model.fit(X_train_scaled, y_train)
```

The model intercept (β₀) learned: **$181,337** — this represents the baseline price when all standardised features equal zero (i.e., the average house).

---

## 8. Model Evaluation & Results

### 8.1 Metrics Explained

| Metric | Formula | Interpretation |
|--------|---------|----------------|
| **MAE** | mean(|y − ŷ|) | Average dollar error; easy to interpret |
| **MSE** | mean((y − ŷ)²) | Penalises large errors more than MAE |
| **RMSE** | √MSE | Same units as target; most commonly used |
| **R²** | 1 − SS_res/SS_tot | % of variance explained; 1.0 = perfect |

### 8.2 Results

| Metric | Training Set | Test Set |
|--------|-------------|----------|
| MAE | $22,349 | **$22,592** |
| MSE | $1,015,833,777 | **$885,148,266** |
| RMSE | $31,872 | **$29,751** |
| R² | 0.832 | **0.831** |

### 8.3 Interpretation

- The **R² of 0.831** means the model captures 83.1% of the variation in house prices using only 8 features out of 80 available.
- The near-identical train/test metrics indicate **no overfitting** — the model generalises well.
- An MAE of **$22,592** means predictions are on average ~$22K off. Given median prices of $163K, this is approximately a **13.8% average error**.
- The RMSE ($29,751) is higher than MAE, confirming some larger errors for extreme-valued properties.

### 8.4 Residual Analysis

- Residuals (Actual − Predicted) are approximately normally distributed around zero — satisfying a core assumption of OLS regression.
- Some heteroscedasticity is visible (larger variance for higher-priced homes), which is typical and expected. This could be addressed with log-transformation of the target.

---

## 9. Feature Importance Analysis

The standardised coefficients reveal each feature's impact on predicted price per 1 standard deviation change:

| Rank | Feature | Coefficient | Direction |
|------|---------|------------|-----------|
| 1 | GrLivArea | **+$36,674** | Positive — bigger = more expensive |
| 2 | OverallQual | **+$24,799** | Positive — higher quality = higher price |
| 3 | TotalBsmtSF | +$13,800 | Positive — larger basement = higher price |
| 4 | GarageArea | +$7,689 | Positive |
| 5 | LotArea | +$7,219 | Positive |
| 6 | TotalBath | −$4,109 | Slight negative (multicollinearity with size) |
| 7 | BedroomAbvGr | −$9,015 | Negative (more bedrooms = smaller rooms) |
| 8 | HouseAge | **−$11,441** | Negative — older homes are cheaper |

**Key insight:** When controlling for all other factors, more bedrooms can actually *reduce* predicted price — this is because adding bedrooms to the same living area results in smaller rooms, which buyers value less.

---

## 10. Prediction Examples

The model was demonstrated on 4 hypothetical new houses:

| House | Key Features | Predicted Price |
|-------|-------------|----------------|
| Modest Starter Home | 3br/2ba, 1,500 sqft, Quality=6, Age=20 | **$169,869** |
| Comfortable Family Home | 4br/3.5ba, 2,500 sqft, Quality=8, Age=5 | **$298,750** |
| Small Older Home | 2br/1ba, 800 sqft, Quality=4, Age=50 | **$58,000** |
| Luxury New Build | 5br/4ba, 3,200 sqft, Quality=9, Age=2 | **$371,713** |

These predictions align well with expected market values for each house type.

---

## 11. Conclusions

This project successfully implemented an end-to-end Multiple Linear Regression pipeline for house price prediction. The key conclusions are:

1. **Model Performance:** An R² of 83.1% on unseen data is strong for a linear model with 8 features. The model is well-calibrated and not overfitted.

2. **Top Predictors:** Living area square footage and overall quality are the dominant drivers of house price — consistent with real-world real estate principles.

3. **Feature Engineering Value:** Creating `TotalBath` and `HouseAge` from raw columns improved model interpretability.

4. **Linear Regression Suitability:** The approximately linear relationships between most features and price make Linear Regression a solid choice for this dataset.

5. **Reproducibility:** The project is fully reproducible — a single `python house_price_prediction.py` command regenerates all results, plots, and outputs.

---

## 12. Future Improvements

| Improvement | Expected Benefit |
|-------------|-----------------|
| Log-transform `SalePrice` | Reduces skewness; better residual normality |
| Add neighbourhood encoding | Captures location premium |
| Ridge / Lasso Regression | Handles multicollinearity; feature selection |
| Polynomial features | Captures non-linear relationships |
| XGBoost / Random Forest | Likely R² > 0.90 |
| Cross-validation (k-fold) | More reliable generalisation estimate |
| Hyperparameter tuning | Optimal regularisation strength |
| SHAP values | Deeper feature importance explanation |

---

## 13. References

1. De Cock, D. (2011). *Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project.* Journal of Statistics Education, 19(3).
2. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python.* JMLR 12, 2825-2830.
3. Kaggle. *House Prices: Advanced Regression Techniques.* https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques
4. James, G., Witten, D., Hastie, T., & Tibshirani, R. (2021). *An Introduction to Statistical Learning.* Springer.
5. McKinney, W. (2010). *Data Structures for Statistical Computing in Python.* Proceedings of the 9th Python in Science Conference.

---

*Report prepared as part of a Data Science Internship Programme.*  
*All code, data, and visualisations are available in the accompanying GitHub repository.*
