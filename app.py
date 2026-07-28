import streamlit as st
import pandas as pd
import joblib

model = joblib.load("heart_model.pkl")
scaler = joblib.load("scaler.pkl")
features = joblib.load("features.pkl")

st.title("Heart Disease Prediction")

st.write("Enter Patient Details")

inputs = {}

for feature in features:
    inputs[feature] = st.number_input(feature, value=0.0)

input_df = pd.DataFrame([inputs])

input_scaled = scaler.transform(input_df)

if st.button("Predict"):

    prediction = model.predict(input_scaled)

    if prediction[0] == 1:
        st.error("Heart Disease Detected")
    else:
        st.success("No Heart Disease")