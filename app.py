import streamlit as st
import joblib
import pandas as pd

# Page Configuration
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="centered"
)

# Load Model & Scaler
model = joblib.load("heart_disease_model.pkl")
scaler = joblib.load("scaler.pkl")

# Title
st.title("❤️ Heart Disease Prediction")
st.markdown("### Predict whether a patient is likely to have heart disease.")
st.markdown("---")

# Sidebar
st.sidebar.title("ℹ️ About")

st.sidebar.info("""
**Machine Learning Project**

Model: Logistic Regression

Dataset: Heart Disease UCI

Framework: Streamlit

Library: Scikit-learn
""")

st.sidebar.success("Model Accuracy: 86.41%")

st.write("### Enter Patient Details")

# Input Fields

age = st.number_input("Age", min_value=1, max_value=120, value=55)

sex = st.selectbox("Sex", ["Male", "Female"])

cp = st.selectbox("Chest Pain Type", [0, 1, 2, 3])

trestbps = st.number_input("Resting Blood Pressure", value=130)

chol = st.number_input("Cholesterol", value=250)

fbs = st.selectbox("Fasting Blood Sugar", [0, 1])

restecg = st.selectbox("Resting ECG", [0, 1, 2])

thalch = st.number_input("Maximum Heart Rate", value=150)

exang = st.selectbox("Exercise Induced Angina", [0, 1])

oldpeak = st.number_input("Oldpeak", value=1.2)

slope = st.selectbox("Slope", [0, 1, 2])

ca = st.number_input("CA", min_value=0.0, value=0.0)

thal = st.selectbox("Thal", [0, 1, 2, 3])

# Encoding
sex = 1 if sex == "Male" else 0

# DataFrame
new_data = pd.DataFrame([[
    age,
    sex,
    cp,
    trestbps,
    chol,
    fbs,
    restecg,
    thalch,
    exang,
    oldpeak,
    slope,
    ca,
    thal
]], columns=[
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalch",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal"
])

# Scale
new_data = scaler.transform(new_data)

# Prediction
if st.button("Predict"):

    prediction = model.predict(new_data)

    probability = model.predict_proba(new_data)

    if prediction[0] == 1:
        st.error("⚠️ Heart Disease Detected")
    else:
        st.success("✅ No Heart Disease")

    prob = probability[0][1] * 100

    st.write("### Prediction Probability")

    st.progress(int(prob))

    st.write(f"**{prob:.2f}%** probability of heart disease")

st.markdown("---")

st.markdown("### 👩‍💻 Developed By")
st.write("**Akriti Mishra**")
st.write("BCA (Machine Learning & Data Science)")
st.write("Machine Learning & AI Enthusiast")