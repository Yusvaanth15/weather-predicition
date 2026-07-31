import streamlit as st
import joblib
import numpy as np
from pathlib import Path


# Page Configuration


st.set_page_config(
    page_title="Weather Prediction",
    page_icon="🌦️",
    layout="centered"
)


# Load Model Files


BASE_DIR = Path(__file__).parent

try:
    model = joblib.load(BASE_DIR / "weather_prediction_model.pkl")
    scaler = joblib.load(BASE_DIR / "feature_scaler.pkl")
    label_encoder = joblib.load(BASE_DIR / "label_encoder.pkl")
except Exception as e:
    st.error(f"Error loading model files: {e}")
    st.stop()


# Title


st.title("🌦️ Weather Prediction using Machine Learning")

st.divider()


# Sidebar


st.sidebar.header("Project Information")

st.sidebar.markdown("""
### Technologies Used
- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Joblib

### Machine Learning Model
**Random Forest Classifier**
""")


# Input Section


st.subheader("Enter Weather Parameters")

precipitation = st.number_input(
    "🌧️ Precipitation (mm)",
    min_value=0.0,
    max_value=100.0,
    value=2.0,
    step=0.1
)

temp_max = st.number_input(
    "🌡️ Maximum Temperature (°C)",
    min_value=-30.0,
    max_value=60.0,
    value=20.0,
    step=0.1
)

temp_min = st.number_input(
    "❄️ Minimum Temperature (°C)",
    min_value=-30.0,
    max_value=50.0,
    value=10.0,
    step=0.1
)

wind = st.number_input(
    "💨 Wind Speed",
    min_value=0.0,
    max_value=50.0,
    value=4.0,
    step=0.1
)

st.divider()


# Prediction


if st.button("🔍 Predict Weather"):

    input_data = np.array([[precipitation, temp_max, temp_min, wind]])

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)

    weather = label_encoder.inverse_transform(prediction)[0]

    st.success(f"### Predicted Weather: {weather.upper()}")

    if weather.lower() == "sun":
        st.balloons()
        st.info("☀️ Sunny weather is expected.")

    elif weather.lower() == "rain":
        st.info("🌧️ Rain is expected.")

    elif weather.lower() == "drizzle":
        st.info("🌦️ Drizzle is expected.")

    elif weather.lower() == "fog":
        st.info("🌫️ Foggy weather is expected.")

    elif weather.lower() == "snow":
        st.info("❄️ Snowfall is expected.")


# Footer


st.divider()

st.markdown("""
### 👨‍💻 Developed By

**Yusvaanth A S**

**Weather Prediction using Machine Learning**

Built with ❤️ using Streamlit
""")
