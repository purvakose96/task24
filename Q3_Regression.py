# ============================================================
# Assignment 23
# Q3 : Regression Algorithms
# File Name : Q3_Regression.py
# ============================================================

# ==========================
# Import Required Libraries
# ==========================

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor

from sklearn.metrics import r2_score
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error

# ============================================================
# Load Dataset
# ============================================================

ford = pd.read_csv("ford_car_dataset.csv")

print("=" * 70)
print("FORD CAR PRICE PREDICTION DATASET")
print("=" * 70)

print("\nFirst Five Records")
print(ford.head())

# ============================================================
# Check Dataset
# ============================================================

print("\nDataset Shape")
print(ford.shape)

print("\nMissing Values")
print(ford.isnull().sum())

print("\nDuplicate Records")
print(ford.duplicated().sum())

# Remove duplicate rows
ford = ford.drop_duplicates()

# ============================================================
# Encode Categorical Columns
# ============================================================

encoder = LabelEncoder()

ford["model"] = encoder.fit_transform(ford["model"])
ford["transmission"] = encoder.fit_transform(ford["transmission"])
ford["fuelType"] = encoder.fit_transform(ford["fuelType"])

# ============================================================
# Features and Target
# ============================================================

X = ford.drop("price", axis=1)
y = ford["price"]

# ============================================================
# Feature Scaling
# ============================================================

scaler = StandardScaler()
X = scaler.fit_transform(X)

# ============================================================
# Train Test Split
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# ============================================================
# Regression Models
# ============================================================

models = {

    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(random_state=42),

    "Support Vector Regressor": SVR(),

    "K-Nearest Neighbors": KNeighborsRegressor()

}

results = []

print("\n")
print("=" * 70)
print("REGRESSION MODEL COMPARISON")
print("=" * 70)

# ============================================================
# Train and Evaluate Models
# ============================================================

for name, model in models.items():

    print("\n")
    print("=" * 70)
    print(name)
    print("=" * 70)

    # Train Model
    model.fit(X_train, y_train)

    # Prediction
    y_pred = model.predict(X_test)

    # Evaluation Metrics
    r2 = r2_score(y_test, y_pred)

    mae = mean_absolute_error(y_test, y_pred)

    mse = mean_squared_error(y_test, y_pred)

    rmse = mse ** 0.5

    results.append([name, r2, mae, mse, rmse])

    print("R2 Score :", round(r2,4))
    print("MAE      :", round(mae,2))
    print("MSE      :", round(mse,2))
    print("RMSE     :", round(rmse,2))

# ============================================================
# Comparison Table
# ============================================================

comparison = pd.DataFrame(
    results,
    columns=[
        "Algorithm",
        "R2 Score",
        "MAE",
        "MSE",
        "RMSE"
    ]
)

comparison = comparison.sort_values(
    by="R2 Score",
    ascending=False
)

print("\n")
print("=" * 70)
print("MODEL COMPARISON")
print("=" * 70)

print(comparison)

# ============================================================
# Best Model
# ============================================================

best = comparison.iloc[0]

print("\nBest Regression Algorithm :", best["Algorithm"])
print("Best R2 Score :", round(best["R2 Score"],4))

print("\nQ3 Completed Successfully.")