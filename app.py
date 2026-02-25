import streamlit as st
import joblib
import numpy as np

# Load trained model
model = joblib.load("scent_model.pkl")

st.title("Bio-Adaptive Fragrance Recommender")

st.write("Enter your bio-signals to get personalized scent recommendation")

# User inputs (simulated sensors)
hr = st.number_input("Heart Rate (bpm)", min_value=50, max_value=130, value=80)
temp = st.number_input("Body Temperature (°C)", min_value=35.0, max_value=40.0, value=36.5)
sys = st.number_input("Systolic BP", min_value=90, max_value=180, value=120)
dia = st.number_input("Diastolic BP", min_value=60, max_value=120, value=80)

if st.button("Recommend Scent"):
    input_data = np.array([[hr, temp, sys, dia]])
    prediction = model.predict(input_data)[0]

    st.success(f"Recommended Scent Family: **{prediction}**")
