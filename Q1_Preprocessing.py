# ============================================================
# Assignment 23
# Q1: Dataset Selection & Preprocessing
# Name: Q1_Preprocessing.py
#
# Classification Dataset : spam.csv
# Regression Dataset     : ford.csv
#
# Aim:
# Load and preprocess one classification dataset and
# one regression dataset.
# ============================================================

# ==========================
# Import Required Libraries
# ==========================

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer

print("=" * 70)
print("Q1 : DATASET SELECTION & PREPROCESSING")
print("=" * 70)

# ============================================================
# PART A : CLASSIFICATION DATASET (EMAIL SPAM)
# ============================================================

print("\nLoading Classification Dataset (spam.csv)...")

spam = pd.read_csv("spam.csv", encoding="latin-1")

print("\nFirst Five Records")
print(spam.head())

# ------------------------------------------------------------
# Dataset Information
# ------------------------------------------------------------

print("\nDataset Information")
print(spam.info())

print("\nDataset Shape")
print(spam.shape)

# ------------------------------------------------------------
# Missing Values
# ------------------------------------------------------------

print("\nMissing Values")
print(spam.isnull().sum())

# ------------------------------------------------------------
# Duplicate Values
# ------------------------------------------------------------

print("\nDuplicate Records")
print(spam.duplicated().sum())

# ------------------------------------------------------------
# Remove Duplicate Records
# ------------------------------------------------------------

spam = spam.drop_duplicates()

print("\nShape After Removing Duplicates")
print(spam.shape)

# ------------------------------------------------------------
# Keep Required Columns
# ------------------------------------------------------------

spam = spam[['v1', 'v2']]

spam.columns = ['label', 'message']

print("\nColumns Renamed Successfully")
print(spam.head())

# ------------------------------------------------------------
# Encode Target Variable
# ------------------------------------------------------------

encoder = LabelEncoder()

spam['label'] = encoder.fit_transform(spam['label'])

print("\nLabel Encoding Completed")
print("ham = 0")
print("spam = 1")

# ------------------------------------------------------------
# Independent and Dependent Variables
# ------------------------------------------------------------

X_class = spam['message']
y_class = spam['label']

print("\nIndependent Feature (X)")
print(X_class.head())

print("\nDependent Feature (y)")
print(y_class.head())

# ------------------------------------------------------------
# TF-IDF Vectorization
# ------------------------------------------------------------

print("\nApplying TF-IDF Vectorization...")

tfidf = TfidfVectorizer(stop_words='english')

X_class = tfidf.fit_transform(X_class)

print("TF-IDF Completed")

# ------------------------------------------------------------
# Train Test Split
# ------------------------------------------------------------

X_train_class, X_test_class, y_train_class, y_test_class = train_test_split(
    X_class,
    y_class,
    test_size=0.20,
    random_state=42
)

print("\nTrain-Test Split Completed")

print("Training Features :", X_train_class.shape)
print("Testing Features  :", X_test_class.shape)

print("Training Labels   :", y_train_class.shape)
print("Testing Labels    :", y_test_class.shape)

# ============================================================
# PART B : REGRESSION DATASET (FORD CAR PRICE)
# ============================================================

print("\n")
print("=" * 70)
print("Loading Regression Dataset (ford_car_dataset.csv)")
print("=" * 70)

ford = pd.read_csv("ford_car_dataset.csv")

print("\nFirst Five Records")
print(ford.head())

# ------------------------------------------------------------
# Dataset Information
# ------------------------------------------------------------

print("\nDataset Information")
print(ford.info())

print("\nDataset Shape")
print(ford.shape)

# ------------------------------------------------------------
# Missing Values
# ------------------------------------------------------------

print("\nMissing Values")
print(ford.isnull().sum())

# ------------------------------------------------------------
# Duplicate Values
# ------------------------------------------------------------

print("\nDuplicate Records")
print(ford.duplicated().sum())

# ------------------------------------------------------------
# Remove Duplicate Records
# ------------------------------------------------------------

ford = ford.drop_duplicates()

print("\nShape After Removing Duplicates")
print(ford.shape)

# ------------------------------------------------------------
# Encode Categorical Columns
# ------------------------------------------------------------

encoder = LabelEncoder()

ford['model'] = encoder.fit_transform(ford['model'])
ford['transmission'] = encoder.fit_transform(ford['transmission'])
ford['fuelType'] = encoder.fit_transform(ford['fuelType'])

print("\nCategorical Columns Encoded Successfully")

# ------------------------------------------------------------
# Independent and Dependent Variables
# ------------------------------------------------------------

X_reg = ford.drop("price", axis=1)
y_reg = ford["price"]

print("\nIndependent Features (X)")
print(X_reg.head())

print("\nDependent Feature (y)")
print(y_reg.head())

# ------------------------------------------------------------
# Feature Scaling
# ------------------------------------------------------------

print("\nApplying StandardScaler...")

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X_reg)

print("Scaling Completed")

# ------------------------------------------------------------
# Train Test Split
# ------------------------------------------------------------

X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X_scaled,
    y_reg,
    test_size=0.20,
    random_state=42
)

print("\nTrain-Test Split Completed")

print("Training Features :", X_train_reg.shape)
print("Testing Features  :", X_test_reg.shape)

print("Training Labels   :", y_train_reg.shape)
print("Testing Labels    :", y_test_reg.shape)

# ============================================================
# Summary
# ============================================================

print("\n")
print("=" * 70)
print("SUMMARY")
print("=" * 70)

print("✔ Classification Dataset Loaded")
print("✔ Regression Dataset Loaded")

print("✔ Missing Values Checked")
print("✔ Duplicate Records Removed")

print("✔ Label Encoding Completed")
print("✔ TF-IDF Applied (Classification)")

print("✔ Standard Scaling Applied (Regression)")

print("✔ Independent Features (X) Identified")
print("✔ Dependent Feature (y) Identified")

print("✔ Train-Test Split Completed")

print("\nQ1 Completed Successfully.")