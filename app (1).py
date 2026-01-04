import streamlit as st
import numpy as np
import joblib
import os

# Load model safely
MODEL_PATH = os.path.join(os.path.dirname(__file__), "digits_dt_model.pkl")
model = joblib.load(MODEL_PATH)

st.set_page_config(page_title="Digit Classification (Decision Tree)")
st.title("🔢 Digit Classification using Decision Tree")

st.write("Enter pixel intensity values (0–16):")

# Collect 8 pixel values
inputs = []
for i in range(8):
    val = st.number_input(f"Pixel {i+1}", 0, 16, 8)
    inputs.append(val)

if st.button("Predict"):
    input_data = np.array([inputs])
    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]

    st.success(f"🌳 Predicted Digit: **{prediction}**")

    st.subheader("Prediction Probabilities")
    for i, prob in enumerate(probabilities):
        st.write(f"Digit {i}: {prob:.2f}")
