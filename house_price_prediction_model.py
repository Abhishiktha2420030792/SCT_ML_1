"""
=============================================================
  House Price Prediction using Linear Regression
  Dataset: Ames Housing Dataset (Kaggle)
  Author: Internship Project
=============================================================
"""

# ─────────────────────────────────────────────────────────────
# SECTION 1: Import Libraries
# ─────────────────────────────────────────────────────────────
# We import all the libraries we need for this project.
# pandas   → data manipulation and analysis
# numpy    → numerical computations
# matplotlib / seaborn → data visualization
# sklearn  → machine learning (Linear Regression, metrics, split)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# Set a consistent style for all plots
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["figure.dpi"] = 120
plt.rcParams["font.size"] = 11

# Make sure the plots/ output directory exists
os.makedirs("plots", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

print("=" * 60)
print("  HOUSE PRICE PREDICTION — LINEAR REGRESSION")
print("=" * 60)


# ─────────────────────────────────────────────────────────────
# SECTION 2: Load Dataset
# ─────────────────────────────────────────────────────────────
# We load the training CSV file into a pandas DataFrame.
# A DataFrame is like an Excel spreadsheet in Python.

df = pd.read_csv("data/train.csv")

print(f"\n✅ Dataset loaded successfully!")
print(f"   Rows    : {df.shape[0]}")
print(f"   Columns : {df.shape[1]}")


# ─────────────────────────────────────────────────────────────
# SECTION 3: Dataset Exploration & Column Explanation
# ─────────────────────────────────────────────────────────────
# Before building any model, we need to understand our data.
# We automatically identify the most relevant columns for our task:
#   • SalePrice    → Target variable (what we want to predict)
#   • GrLivArea    → Above-grade living area in square feet
#   • BedroomAbvGr → Number of bedrooms above basement
#   • FullBath     → Number of full bathrooms
#   • HalfBath     → Number of half bathrooms
#
# Additional features included for a stronger model:
#   • OverallQual  → Overall material/finish quality (1-10)
#   • TotalBsmtSF  → Total basement area in sq ft
#   • GarageArea   → Garage size in sq ft
#   • YearBuilt    → Year the house was constructed
#   • LotArea      → Total lot size in sq ft

FEATURE_COLS = [
    "GrLivArea",      # Square footage (living area above grade)
    "BedroomAbvGr",   # Number of bedrooms
    "FullBath",       # Full bathrooms
    "HalfBath",       # Half bathrooms
    "OverallQual",    # Overall quality rating
    "TotalBsmtSF",    # Basement square footage
    "GarageArea",     # Garage area in sq ft
    "YearBuilt",      # Year built
    "LotArea",        # Total lot size
]
TARGET_COL = "SalePrice"

print("\n📋 Key Columns Selected for This Project:")
print("-" * 45)
col_info = {
    "GrLivArea"    : "Above-ground living area (sq ft)",
    "BedroomAbvGr" : "Bedrooms above basement",
    "FullBath"     : "Full bathrooms above grade",
    "HalfBath"     : "Half bathrooms above grade",
    "OverallQual"  : "Overall quality score (1-10)",
    "TotalBsmtSF"  : "Total basement area (sq ft)",
    "GarageArea"   : "Garage size (sq ft)",
    "YearBuilt"    : "Year house was built",
    "LotArea"      : "Total lot area (sq ft)",
    "SalePrice"    : "⭐ TARGET — Final sale price ($)",
}
for col, desc in col_info.items():
    print(f"  {col:<16} : {desc}")


# ─────────────────────────────────────────────────────────────
# SECTION 4: Data Preprocessing
# ─────────────────────────────────────────────────────────────

print("\n\n🔧 DATA PREPROCESSING")
print("=" * 60)

# --- 4a. Select only the columns we need ---
data = df[FEATURE_COLS + [TARGET_COL]].copy()

# --- 4b. Handle Missing Values ---
# Check how many missing values exist in each column
missing = data.isnull().sum()
print("\n📌 Missing values per column:")
print(missing[missing > 0] if missing.any() else "   None! ✅ All columns are complete.")

# Fill any missing numeric values with the median of that column.
# We use median (not mean) because it is less affected by outliers.
for col in data.columns:
    if data[col].isnull().sum() > 0:
        median_val = data[col].median()
        data[col].fillna(median_val, inplace=True)
        print(f"   Filled missing values in '{col}' with median = {median_val:.2f}")

print("\n✅ After imputation — missing values:", data.isnull().sum().sum())

# --- 4c. Remove Outliers ---
# A few extreme outliers can damage model performance.
# We remove houses with GrLivArea > 4000 sq ft (very unusual).
before = len(data)
data = data[data["GrLivArea"] <= 4000]
after = len(data)
print(f"\n🗑  Outlier removal (GrLivArea > 4000): {before - after} rows removed.")
print(f"   Remaining rows: {after}")

# --- 4d. Feature Engineering ---
# Create a combined bathroom feature: FullBath + 0.5 * HalfBath
# This gives a single numeric "total bathrooms" value.
data["TotalBath"] = data["FullBath"] + 0.5 * data["HalfBath"]

# Create house age at time of sale (dataset is from ~2010)
data["HouseAge"] = 2010 - data["YearBuilt"]

print("\n✅ New features created:")
print("   TotalBath = FullBath + 0.5 × HalfBath")
print("   HouseAge  = 2010 − YearBuilt")

# Final feature list after engineering
FINAL_FEATURES = [
    "GrLivArea", "BedroomAbvGr", "TotalBath",
    "OverallQual", "TotalBsmtSF", "GarageArea",
    "HouseAge", "LotArea"
]

print(f"\n📊 Final dataset shape: {data.shape}")


# ─────────────────────────────────────────────────────────────
# SECTION 5: Exploratory Data Analysis (EDA)
# ─────────────────────────────────────────────────────────────

print("\n\n📊 EXPLORATORY DATA ANALYSIS (EDA)")
print("=" * 60)

# --- 5a. Summary Statistics ---
print("\n📈 Summary Statistics:")
print(data[FINAL_FEATURES + [TARGET_COL]].describe().round(2).to_string())

# --- 5b. Distribution of SalePrice ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].hist(data[TARGET_COL], bins=50, color="#4C72B0", edgecolor="white")
axes[0].set_title("Distribution of Sale Price", fontsize=13, fontweight="bold")
axes[0].set_xlabel("Sale Price ($)")
axes[0].set_ylabel("Count")

axes[1].hist(np.log1p(data[TARGET_COL]), bins=50, color="#DD8452", edgecolor="white")
axes[1].set_title("Distribution of Log(Sale Price)", fontsize=13, fontweight="bold")
axes[1].set_xlabel("Log(Sale Price)")
axes[1].set_ylabel("Count")

plt.suptitle("Sale Price Distribution (Raw vs Log-Transformed)", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("plots/01_saleprice_distribution.png", bbox_inches="tight")
plt.close()
print("\n💾 Plot saved: plots/01_saleprice_distribution.png")

# --- 5c. Scatter Plots: Key Features vs SalePrice ---
fig, axes = plt.subplots(2, 4, figsize=(18, 10))
axes = axes.flatten()

scatter_features = ["GrLivArea", "OverallQual", "TotalBsmtSF", "GarageArea",
                    "BedroomAbvGr", "TotalBath", "HouseAge", "LotArea"]
colors = ["#4C72B0","#DD8452","#55A868","#C44E52","#8172B2","#937860","#DA8BC3","#8C8C8C"]

for i, (feat, color) in enumerate(zip(scatter_features, colors)):
    axes[i].scatter(data[feat], data[TARGET_COL], alpha=0.35, color=color, s=15)
    axes[i].set_xlabel(feat, fontsize=10)
    axes[i].set_ylabel("Sale Price ($)", fontsize=10)
    axes[i].set_title(f"{feat} vs Sale Price", fontsize=11, fontweight="bold")

plt.suptitle("Feature vs Sale Price — Scatter Plots", fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig("plots/02_scatter_features_vs_price.png", bbox_inches="tight")
plt.close()
print("💾 Plot saved: plots/02_scatter_features_vs_price.png")

# --- 5d. Correlation Heatmap ---
corr_cols = FINAL_FEATURES + [TARGET_COL]
corr_matrix = data[corr_cols].corr()

fig, ax = plt.subplots(figsize=(11, 9))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(
    corr_matrix, mask=mask, annot=True, fmt=".2f",
    cmap="RdYlGn", center=0, linewidths=0.5,
    annot_kws={"size": 9}, ax=ax
)
ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold", pad=15)
plt.tight_layout()
plt.savefig("plots/03_correlation_heatmap.png", bbox_inches="tight")
plt.close()
print("💾 Plot saved: plots/03_correlation_heatmap.png")

# Print top correlations with SalePrice
print("\n🔗 Correlations with SalePrice (sorted):")
corr_with_price = corr_matrix[TARGET_COL].drop(TARGET_COL).sort_values(ascending=False)
for feat, val in corr_with_price.items():
    bar = "█" * int(abs(val) * 20)
    print(f"   {feat:<16} : {val:+.3f}  {bar}")

# --- 5e. Box Plot: OverallQual vs SalePrice ---
fig, ax = plt.subplots(figsize=(12, 6))
qual_groups = [data[data["OverallQual"] == q]["SalePrice"].values
               for q in sorted(data["OverallQual"].unique())]
ax.boxplot(qual_groups, labels=sorted(data["OverallQual"].unique()),
           patch_artist=True,
           boxprops=dict(facecolor="#4C72B0", alpha=0.6))
ax.set_title("Sale Price by Overall Quality Rating", fontsize=13, fontweight="bold")
ax.set_xlabel("Overall Quality (1 = Very Poor → 10 = Very Excellent)")
ax.set_ylabel("Sale Price ($)")
plt.tight_layout()
plt.savefig("plots/04_boxplot_quality_vs_price.png", bbox_inches="tight")
plt.close()
print("💾 Plot saved: plots/04_boxplot_quality_vs_price.png")

# --- 5f. Bedroom count distribution ---
fig, ax = plt.subplots(figsize=(8, 5))
bedroom_counts = data["BedroomAbvGr"].value_counts().sort_index()
ax.bar(bedroom_counts.index.astype(str), bedroom_counts.values, color="#55A868", edgecolor="white")
ax.set_title("Distribution of Bedrooms Above Grade", fontsize=13, fontweight="bold")
ax.set_xlabel("Number of Bedrooms")
ax.set_ylabel("Count of Houses")
plt.tight_layout()
plt.savefig("plots/05_bedroom_distribution.png", bbox_inches="tight")
plt.close()
print("💾 Plot saved: plots/05_bedroom_distribution.png")


# ─────────────────────────────────────────────────────────────
# SECTION 6: Prepare Data for Modeling
# ─────────────────────────────────────────────────────────────

print("\n\n🤖 MODEL PREPARATION")
print("=" * 60)

X = data[FINAL_FEATURES]
y = data[TARGET_COL]

print(f"\n✅ Features (X): {list(X.columns)}")
print(f"✅ Target  (y): {TARGET_COL}")


# ─────────────────────────────────────────────────────────────
# SECTION 7: Train-Test Split
# ─────────────────────────────────────────────────────────────
# We split our data: 80% for training, 20% for testing.
# random_state=42 ensures the split is reproducible.
# test_size=0.2 means 20% of data goes to the test set.

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\n📦 Train-Test Split (80% / 20%):")
print(f"   Training samples : {X_train.shape[0]}")
print(f"   Testing samples  : {X_test.shape[0]}")


# ─────────────────────────────────────────────────────────────
# SECTION 8: Feature Scaling (StandardScaler)
# ─────────────────────────────────────────────────────────────
# Linear Regression doesn't strictly require scaling, but it
# helps with numerical stability and interpreting coefficients.
# StandardScaler transforms each feature to have mean=0, std=1.
# IMPORTANT: We fit ONLY on train data, then transform both sets.

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

print("\n✅ Features scaled using StandardScaler (mean=0, std=1)")


# ─────────────────────────────────────────────────────────────
# SECTION 9: Train the Linear Regression Model
# ─────────────────────────────────────────────────────────────
# LinearRegression finds the best-fit line (hyperplane in
# multiple dimensions) that minimises the sum of squared errors.
# It learns a coefficient (weight) for each feature.

model = LinearRegression()
model.fit(X_train_scaled, y_train)

print("\n✅ Linear Regression model trained successfully!")
print(f"   Intercept (β₀) : ${model.intercept_:,.2f}")


# ─────────────────────────────────────────────────────────────
# SECTION 10: Model Evaluation
# ─────────────────────────────────────────────────────────────
# We evaluate on the TEST set — data the model has never seen.
# This tells us how well the model generalises to new houses.

y_pred_train = model.predict(X_train_scaled)
y_pred_test  = model.predict(X_test_scaled)

def evaluate(y_true, y_pred, label):
    mae  = mean_absolute_error(y_true, y_pred)
    mse  = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2   = r2_score(y_true, y_pred)
    print(f"\n📊 {label} Performance:")
    print(f"   MAE  (Mean Absolute Error)        : ${mae:>12,.2f}")
    print(f"   MSE  (Mean Squared Error)          : ${mse:>12,.2f}")
    print(f"   RMSE (Root Mean Squared Error)     : ${rmse:>12,.2f}")
    print(f"   R²   (Coefficient of Determination): {r2:>12.4f}  ({r2*100:.1f}% variance explained)")
    return mae, mse, rmse, r2

print("\n\n📐 MODEL EVALUATION")
print("=" * 60)
train_metrics = evaluate(y_train, y_pred_train, "Training Set")
test_metrics  = evaluate(y_test,  y_pred_test,  "Test Set")

mae, mse, rmse, r2 = test_metrics
print(f"""
📖 Metric Explanations:
   MAE  = On average, predictions are off by ${mae:,.0f}
   RMSE = Penalises large errors more than MAE: ${rmse:,.0f}
   R²   = The model explains {r2*100:.1f}% of variance in house prices
""")


# ─────────────────────────────────────────────────────────────
# SECTION 11: Feature Importance (Coefficients)
# ─────────────────────────────────────────────────────────────
# In Linear Regression, the coefficient of each feature tells us:
# "If this feature increases by 1 standard deviation, the
#  predicted price changes by [coefficient] dollars."
# Because we scaled features, coefficients are directly comparable.

print("\n\n🏆 FEATURE IMPORTANCE (Standardised Coefficients)")
print("=" * 60)

coeff_df = pd.DataFrame({
    "Feature"    : FINAL_FEATURES,
    "Coefficient": model.coef_
}).sort_values("Coefficient", ascending=False)

print(coeff_df.to_string(index=False))

# Plot feature importance
fig, ax = plt.subplots(figsize=(10, 6))
colors_bar = ["#4C72B0" if c > 0 else "#C44E52" for c in coeff_df["Coefficient"]]
bars = ax.barh(coeff_df["Feature"], coeff_df["Coefficient"], color=colors_bar, edgecolor="white")
ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
ax.set_title("Feature Importance — Linear Regression Coefficients\n(Standardised Features)", 
             fontsize=13, fontweight="bold")
ax.set_xlabel("Coefficient Value (impact on Sale Price, $)")
ax.set_ylabel("Feature")
for bar, val in zip(bars, coeff_df["Coefficient"]):
    ax.text(val + (500 if val >= 0 else -500), bar.get_y() + bar.get_height()/2,
            f"${val:,.0f}", va="center", ha="left" if val >= 0 else "right", fontsize=9)
plt.tight_layout()
plt.savefig("plots/06_feature_importance.png", bbox_inches="tight")
plt.close()
print("\n💾 Plot saved: plots/06_feature_importance.png")


# ─────────────────────────────────────────────────────────────
# SECTION 12: Actual vs Predicted Plot
# ─────────────────────────────────────────────────────────────
# A perfect model would have all points on the diagonal line.
# Scatter around the diagonal tells us where the model is off.

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for ax, (y_true, y_pred, label, color) in zip(axes, [
    (y_train, y_pred_train, "Training Set", "#4C72B0"),
    (y_test,  y_pred_test,  "Test Set",     "#DD8452"),
]):
    ax.scatter(y_true, y_pred, alpha=0.4, s=20, color=color)
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1.5, label="Perfect Prediction")
    ax.set_title(f"Actual vs Predicted ({label})", fontsize=12, fontweight="bold")
    ax.set_xlabel("Actual Sale Price ($)")
    ax.set_ylabel("Predicted Sale Price ($)")
    ax.legend()

plt.suptitle("Actual vs Predicted House Prices", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("plots/07_actual_vs_predicted.png", bbox_inches="tight")
plt.close()
print("💾 Plot saved: plots/07_actual_vs_predicted.png")

# --- Residuals Plot ---
residuals = y_test - y_pred_test

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].scatter(y_pred_test, residuals, alpha=0.4, s=20, color="#55A868")
axes[0].axhline(0, color="red", linewidth=1.5, linestyle="--")
axes[0].set_title("Residuals vs Predicted Values", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Predicted Sale Price ($)")
axes[0].set_ylabel("Residuals (Actual − Predicted)")

axes[1].hist(residuals, bins=50, color="#8172B2", edgecolor="white")
axes[1].axvline(0, color="red", linewidth=1.5, linestyle="--")
axes[1].set_title("Residuals Distribution", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Residual Value ($)")
axes[1].set_ylabel("Frequency")

plt.suptitle("Residual Analysis", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("plots/08_residuals.png", bbox_inches="tight")
plt.close()
print("💾 Plot saved: plots/08_residuals.png")


# ─────────────────────────────────────────────────────────────
# SECTION 13: Prediction Examples for New Houses
# ─────────────────────────────────────────────────────────────
# Let's demonstrate how to use the trained model to predict
# prices for brand-new houses not in the training data.

print("\n\n🏠 PREDICTION EXAMPLES FOR NEW HOUSES")
print("=" * 60)

new_houses = pd.DataFrame({
    # GrLivArea, BedroomAbvGr, TotalBath, OverallQual, TotalBsmtSF, GarageArea, HouseAge, LotArea
    "GrLivArea"    : [1500,  2500,  800,  3200],
    "BedroomAbvGr" : [3,     4,     2,    5   ],
    "TotalBath"    : [2.0,   3.5,   1.0,  4.0 ],
    "OverallQual"  : [6,     8,     4,    9   ],
    "TotalBsmtSF"  : [800,   1500,  400,  1800],
    "GarageArea"   : [400,   600,   0,    700 ],
    "HouseAge"     : [20,    5,     50,   2   ],
    "LotArea"      : [8500,  12000, 6000, 15000],
})

house_labels = [
    "Modest Starter Home (3br/2ba, 1500 sqft)",
    "Comfortable Family Home (4br/3.5ba, 2500 sqft)",
    "Small Older Home (2br/1ba, 800 sqft)",
    "Luxury New Build (5br/4ba, 3200 sqft)",
]

new_scaled = scaler.transform(new_houses)
predictions = model.predict(new_scaled)

print(f"\n{'House Description':<50} {'Predicted Price':>15}")
print("-" * 68)
for label, pred in zip(house_labels, predictions):
    print(f"  {label:<48} ${pred:>13,.0f}")


# ─────────────────────────────────────────────────────────────
# SECTION 14: Save Model Results to CSV
# ─────────────────────────────────────────────────────────────
results_df = pd.DataFrame({
    "Actual_Price"   : y_test.values,
    "Predicted_Price": y_pred_test.round(0),
    "Residual"       : (y_test.values - y_pred_test).round(0),
    "Pct_Error"      : (abs(y_test.values - y_pred_test) / y_test.values * 100).round(2),
})
results_df.to_csv("outputs/test_predictions.csv", index=False)
print("\n\n💾 Test predictions saved to: outputs/test_predictions.csv")

# Save feature coefficients
coeff_df.to_csv("outputs/feature_coefficients.csv", index=False)
print("💾 Feature coefficients saved to: outputs/feature_coefficients.csv")

print("\n" + "=" * 60)
print("  ✅ PROJECT COMPLETE — All plots and outputs saved.")
print("=" * 60)
