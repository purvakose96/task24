# ============================================================
# Assignment 23
# Q4 : Save Best Models
# File Name : Q4_Save_Model.py
# ============================================================

import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.svm import SVC
from sklearn.tree import DecisionTreeRegressor

# ============================================================
# Create models folder
# ============================================================

os.makedirs("models", exist_ok=True)

# ============================================================
# PART A : Classification Model
# ============================================================

print("=" * 70)
print("Saving Classification Model")
print("=" * 70)

# Load dataset
spam = pd.read_csv("spam.csv", encoding="latin-1")

# Keep required columns
spam = spam[['v1', 'v2']]
spam.columns = ['label', 'message']

# Remove duplicates
spam = spam.drop_duplicates()

# Label Encoding
label_encoder = LabelEncoder()
spam["label"] = label_encoder.fit_transform(spam["label"])

# Features and Target
X = spam["message"]
y = spam["label"]

# TF-IDF
tfidf = TfidfVectorizer(stop_words="english")
X = tfidf.fit_transform(X)

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# Best Classification Model
classification_model = SVC()

classification_model.fit(X_train, y_train)

# Save Files
joblib.dump(classification_model,
            "models/best_classification_model.pkl")

joblib.dump(tfidf,
            "models/tfidf_vectorizer.pkl")

joblib.dump(label_encoder,
            "models/label_encoder.pkl")

print("Classification Model Saved Successfully.")

# ============================================================
# PART B : Regression Model
# ============================================================

print("\n")
print("=" * 70)
print("Saving Regression Model")
print("=" * 70)

# Load Dataset
ford = pd.read_csv("ford_car_dataset.csv")

# Remove duplicates
ford = ford.drop_duplicates()

# Encode categorical columns
encoder = LabelEncoder()

ford["model"] = encoder.fit_transform(ford["model"])
ford["transmission"] = encoder.fit_transform(ford["transmission"])
ford["fuelType"] = encoder.fit_transform(ford["fuelType"])

# Features and Target
X = ford.drop("price", axis=1)
y = ford["price"]

# Scaling
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# Best Regression Model
regression_model = DecisionTreeRegressor(random_state=42)

regression_model.fit(X_train, y_train)

# Save Files
joblib.dump(regression_model,
            "models/best_regression_model.pkl")

joblib.dump(scaler,
            "models/scaler.pkl")

print("Regression Model Saved Successfully.")

print("\n")
print("=" * 70)
print("ALL MODELS SAVED SUCCESSFULLY")
print("=" * 70)