# 🏠 House Price Prediction — Linear Regression

> **Internship Project** | Machine Learning | Scikit-learn | Ames Housing Dataset

---

## 📌 Project Overview

This project implements a **Multiple Linear Regression** model to predict residential house sale prices using the well-known [Ames Housing Dataset](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques). It was developed as an internship assignment to demonstrate a complete, production-style Machine Learning workflow — from raw data to model evaluation and new predictions.

**Objective:** Given a house's features (square footage, bedrooms, bathrooms, quality rating, etc.), predict its sale price as accurately as possible.

---

## 📊 Results at a Glance

| Metric | Training | Test |
|--------|----------|------|
| MAE    | $22,349  | $22,592 |
| RMSE   | $31,872  | $29,751 |
| R²     | 83.2%    | **83.1%** |

> The model explains **83.1% of variance** in house prices on unseen data.

---

## 📁 Project Structure

```
house_price_prediction/
│
├── data/
│   ├── train.csv                  # Training dataset (1,460 houses)
│   └── test.csv                   # Test dataset (1,459 houses)
│
├── plots/                         # All generated visualisations
│   ├── 01_saleprice_distribution.png
│   ├── 02_scatter_features_vs_price.png
│   ├── 03_correlation_heatmap.png
│   ├── 04_boxplot_quality_vs_price.png
│   ├── 05_bedroom_distribution.png
│   ├── 06_feature_importance.png
│   ├── 07_actual_vs_predicted.png
│   └── 08_residuals.png
│
├── outputs/
│   ├── test_predictions.csv       # Actual vs Predicted on test split
│   └── feature_coefficients.csv  # Model coefficients per feature
│
├── house_price_prediction.py      # 📌 Main analysis & modelling script
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

---

## 🔧 Features Used

| Feature | Description |
|---------|-------------|
| `GrLivArea` | Above-ground living area (sq ft) — **strongest predictor** |
| `OverallQual` | Overall material & finish quality (1–10) |
| `TotalBsmtSF` | Total basement area (sq ft) |
| `GarageArea` | Garage size (sq ft) |
| `TotalBath` | Engineered: FullBath + 0.5 × HalfBath |
| `BedroomAbvGr` | Number of bedrooms above basement |
| `HouseAge` | Engineered: 2010 − YearBuilt |
| `LotArea` | Total lot size (sq ft) |

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/house-price-prediction.git
cd house-price-prediction
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the project
```bash
python house_price_prediction.py
```

This single command:
- Loads and preprocesses the data
- Performs full EDA and saves 8 plots to `plots/`
- Trains a Linear Regression model
- Evaluates on a 20% held-out test set
- Shows feature importance and prediction examples
- Saves results to `outputs/`

---

## 📈 Visualisations Generated

| Plot | Description |
|------|-------------|
| `01_saleprice_distribution.png` | Raw and log-transformed price distribution |
| `02_scatter_features_vs_price.png` | 8 scatter plots of each feature vs price |
| `03_correlation_heatmap.png` | Pearson correlation matrix |
| `04_boxplot_quality_vs_price.png` | Price distribution by quality rating |
| `05_bedroom_distribution.png` | Bedroom count frequency |
| `06_feature_importance.png` | Standardised model coefficients (bar chart) |
| `07_actual_vs_predicted.png` | Actual vs Predicted for train & test sets |
| `08_residuals.png` | Residuals plot and residual distribution |

---

## 🧠 Key Findings

1. **Overall Quality** and **Living Area** are the two strongest drivers of house price.
2. **House Age** has a significant negative impact — older houses sell for less.
3. The model performs consistently on train and test sets (no overfitting).
4. Residuals are approximately normally distributed — a good sign for linear regression.

---

## 🔮 Future Improvements

- Add more features (neighbourhood, basement quality, porch area)
- Try Ridge/Lasso regularisation to handle multicollinearity
- Implement Gradient Boosting (XGBoost, LightGBM) for higher accuracy
- Use log-transformation on SalePrice to reduce the effect of outliers
- Cross-validation (k-fold) for more robust evaluation

---

## 🛠 Tech Stack

![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python)
![Pandas](https://img.shields.io/badge/Pandas-1.3+-lightgrey?logo=pandas)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.0+-orange?logo=scikit-learn)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.4+-yellow)
![Seaborn](https://img.shields.io/badge/Seaborn-0.11+-teal)

---

## 📄 License

This project is for educational and internship purposes.
