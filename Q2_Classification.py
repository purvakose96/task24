# ============================================================
# Assignment 23
# Q2 : Classification Algorithms
# File Name : Q2_Classification.py
# ============================================================

# ==========================
# Import Libraries
# ==========================

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

# ============================================================
# Load Dataset
# ============================================================

spam = pd.read_csv("spam.csv", encoding="latin-1")

# Keep only required columns
spam = spam[['v1','v2']]
spam.columns = ['label','message']

# Remove duplicate rows
spam = spam.drop_duplicates()

# Encode labels
encoder = LabelEncoder()
spam['label'] = encoder.fit_transform(spam['label'])

# Features and Target
X = spam['message']
y = spam['label']

# Convert text to numerical features
tfidf = TfidfVectorizer(stop_words='english')
X = tfidf.fit_transform(X)

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# ============================================================
# Models
# ============================================================

models = {

    "Logistic Regression": LogisticRegression(),

    "Decision Tree": DecisionTreeClassifier(random_state=42),

    "Support Vector Machine": SVC(),

    "K-Nearest Neighbors": KNeighborsClassifier(),

    "Naive Bayes": MultinomialNB()

}

accuracy_list = []

print("="*70)
print("CLASSIFICATION MODEL COMPARISON")
print("="*70)

# ============================================================
# Train and Evaluate Models
# ============================================================

for name, model in models.items():

    print("\n")
    print("="*70)
    print(name)
    print("="*70)

    # Train
    model.fit(X_train, y_train)

    # Prediction
    y_pred = model.predict(X_test)

    # Accuracy
    accuracy = accuracy_score(y_test, y_pred)

    accuracy_list.append([name, accuracy])

    print("Accuracy :", round(accuracy*100,2), "%")

    # Confusion Matrix
    print("\nConfusion Matrix")
    print(confusion_matrix(y_test, y_pred))

    # Classification Report
    print("\nClassification Report")
    print(classification_report(y_test, y_pred))

# ============================================================
# Comparison Table
# ============================================================

comparison = pd.DataFrame(
    accuracy_list,
    columns=["Algorithm","Accuracy"]
)

comparison["Accuracy"] = comparison["Accuracy"]*100

comparison = comparison.sort_values(
    by="Accuracy",
    ascending=False
)

print("\n")
print("="*70)
print("MODEL COMPARISON")
print("="*70)

print(comparison)

# ============================================================
# Best Model
# ============================================================

best = comparison.iloc[0]

print("\nBest Classification Algorithm :", best["Algorithm"])
print("Accuracy :", round(best["Accuracy"],2), "%")