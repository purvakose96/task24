import streamlit as st
import joblib
import pandas as pd

# -----------------------------
# Load Saved Models
# -----------------------------

classification_model = joblib.load("models/best_classification_model.pkl")
regression_model = joblib.load("models/best_regression_model.pkl")

tfidf = joblib.load("models/tfidf_vectorizer.pkl")
scaler = joblib.load("models/scaler.pkl")

# -----------------------------
# Page Title
# -----------------------------

st.set_page_config(page_title="Machine Learning Models")

st.title("Machine Learning Algorithms Comparison")

st.write("### Assignment 23")

choice = st.sidebar.selectbox(
    "Select Model",
    ["Spam Detection", "Ford Car Price Prediction"]
)

# ======================================================
# Spam Detection
# ======================================================

if choice == "Spam Detection":

    st.header("Email Spam Detection")

    message = st.text_area("Enter Email Message")

    if st.button("Predict Spam"):

        data = tfidf.transform([message])

        prediction = classification_model.predict(data)

        if prediction[0] == 1:
            st.error("Spam Email")
        else:
            st.success("Ham Email")

# ======================================================
# Ford Car Price Prediction
# ======================================================

else:

    st.header("Ford Car Price Prediction")

    year = st.number_input("Year", 2000, 2025, 2018)

    model = st.number_input("Model (Encoded Value)", 0, 30, 10)

    transmission = st.number_input("Transmission (Encoded Value)", 0, 5, 1)

    mileage = st.number_input("Mileage", 0, 300000, 50000)

    fuelType = st.number_input("Fuel Type (Encoded Value)", 0, 5, 1)

    tax = st.number_input("Tax", 0, 600, 150)

    mpg = st.number_input("MPG", 0.0, 100.0, 50.0)

    engineSize = st.number_input("Engine Size", 0.8, 5.0, 1.5)

    if st.button("Predict Price"):
       # Create input dataframe in the SAME order as training
        input_data = pd.DataFrame([[
    model,
    year,
    transmission,
    mileage,
    fuelType,
    tax,
    mpg,
    engineSize
]], columns=[
    "model",
    "year",
    "transmission",
    "mileage",
    "fuelType",
    "tax",
    "mpg",
    "engineSize"
])

    # Scale the data
    scaled = scaler.transform(input_data)

    # Predict
    prediction = regression_model.predict(scaled)

    st.success(f"Predicted Price: £ {prediction[0]:,.2f}")
