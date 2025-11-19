import streamlit as st
import pandas as pd
import numpy as np
import joblib
import base64

# ====== LOAD MODEL ======
model = joblib.load("best_model.pkl")
scaler = joblib.load("scaler.pkl")

# ====== PAGE CONFIG ======
st.set_page_config(page_title="COVID-19 Detection", layout="centered")

# ====== BACKGROUND IMAGE ======
def set_background(image_file):
    with open(image_file, "rb") as f:
        encoded_image = base64.b64encode(f.read()).decode()
    st.markdown(
        f"""
        <style>
        [data-testid="stAppViewContainer"] {{
            background: url("data:image/png;base64,{encoded_image}");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
        }}
        [data-testid="stSidebar"] {{
            background-color: rgba(15, 20, 40, 0.85);
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

set_background("background.png")  # change filename if needed

# ====== GRADIENT PURPLE–CYAN THEME ======
st.markdown("""
    <style>
    html, body, [class*="css"] {
        font-family: 'Segoe UI', sans-serif;
    }
    .block-container {
        background: rgba(15, 20, 45, 0.75);
        padding: 3rem 3rem 2rem 3rem;
        border-radius: 25px;
        box-shadow: 0 0 25px rgba(173, 216, 230, 0.15);
        max-width: 800px;
        margin: auto;
        backdrop-filter: blur(10px);
    }
    h1 {
        text-align: center;
        font-weight: 800;
        font-size: 2.4rem;
        letter-spacing: 1px;
        background: linear-gradient(90deg, #7B2FF7, #00C6FF);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-shadow: 0 0 20px rgba(123, 47, 247, 0.4);
    }
    hr {
        border: 0;
        height: 1px;
        background: linear-gradient(90deg, transparent, #7B2FF7, #00C6FF, transparent);
        margin: 1rem 0 2rem 0;
    }
    label {
        color: #B8E4FF !important;
        font-weight: 600;
    }
    .stNumberInput input {
        background: rgba(255,255,255,0.07) !important;
        color: #E0FBFC !important;
        border-radius: 10px;
        border: 1px solid rgba(255,255,255,0.1);
    }
    .stButton button {
        background: linear-gradient(90deg, #7B2FF7, #00C6FF);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.7rem 1.8rem;
        font-size: 18px;
        font-weight: 600;
        transition: all 0.3s ease-in-out;
        box-shadow: 0 0 20px rgba(0,198,255,0.3);
    }
    .stButton button:hover {
        background: linear-gradient(90deg, #00C6FF, #7B2FF7);
        transform: translateY(-2px);
        box-shadow: 0 0 30px rgba(123,47,247,0.4);
    }
    .stSuccess, .stError {
        text-align: center;
        font-size: 1.2rem;
        font-weight: 600;
    }
    .stSuccess > div, .stError > div {
        background: rgba(0,0,0,0.3);
        border-radius: 15px;
        padding: 10px;
    }
    </style>
""", unsafe_allow_html=True)

# ====== APP CONTENT ======
st.title("🩺 Predict C19 Status")
st.markdown("<hr>", unsafe_allow_html=True)
st.markdown(
    "<p style='text-align:center; color:#D7ECFF;'>Enter your physiological readings to predict your COVID-19 status.</p>",
    unsafe_allow_html=True
)

# ====== INPUTS ======
Temperature = st.number_input("Body Temperature (°C)", 30.0, 45.0, 36.5)
Heart_Rate = st.number_input("Heart Rate (bpm)", 40.0, 200.0, 80.0)
Oxygen_Saturation = st.number_input("Oxygen Saturation (%)", 70.0, 100.0, 98.0)
Respiratory_Rate = st.number_input("Respiratory Rate (breaths/min)", 10.0, 40.0, 18.0)
CO2_Level = st.number_input("CO₂ Level (ppm)", 200.0, 2000.0, 400.0)
Activity_Level = st.number_input("Activity Level (steps/min)", 0.0, 200.0, 50.0)
Skin_Temperature = st.number_input("Skin Temperature (°C)", 25.0, 42.0, 33.0)
Cough_Count = st.number_input("Cough Count", 0, 50, 0)
Room_Humidity = st.number_input("Room Humidity (%)", 10.0, 100.0, 45.0)
Air_Quality_Index = st.number_input("Air Quality Index (AQI)", 0.0, 500.0, 100.0)
Noise_Level = st.number_input("Noise Level (dB)", 0.0, 120.0, 40.0)
Proximity = st.number_input("Proximity (cm)", 0.0, 200.0, 50.0)

user_data = np.array([[Temperature, Heart_Rate, Oxygen_Saturation, Respiratory_Rate,
                       CO2_Level, Activity_Level, Skin_Temperature, Cough_Count,
                       Room_Humidity, Air_Quality_Index, Noise_Level, Proximity]])

try:
    user_data_scaled = scaler.transform(user_data)
except:
    user_data_scaled = user_data

# ====== PREDICTION BUTTON ======
if st.button("🔍 Predict COVID-19 Status"):
    prediction = model.predict(user_data_scaled)
    result = "🟢 COVID-Negative" if prediction[0] == 0 else "🔴 COVID-Positive"

    st.markdown("<br>", unsafe_allow_html=True)
    st.subheader("Prediction Result:")

    if prediction[0] == 0:
        st.success(result)
    else:
        st.error(result)

    st.markdown("<hr>", unsafe_allow_html=True)
    st.caption("⚠️ This prediction is for demonstration purposes only and should not replace professional medical advice.")
