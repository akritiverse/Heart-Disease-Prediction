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

# Header
st.title("❤️ Heart Disease Prediction System")
st.markdown("#### Clinical Risk Screening Using Supervised Machine Learning")
st.markdown("---")

# Sidebar
st.sidebar.title("ℹ️ Project Information")
st.sidebar.info("""
**Model:** Logistic Regression  
**Dataset:** Heart Disease UCI (920 Records)  
**Features:** 13 Clinical Parameters  
**Framework:** Streamlit  
**ML Library:** Scikit-learn
""")
st.sidebar.success("Verified Test Accuracy: 80.43%")
st.sidebar.caption("Developed by Akriti Mishra | BCA (ML & DS)")

st.subheader("🩺 Enter Patient Clinical Details")

# Two-column clean layout for inputs
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age (years)", min_value=1, max_value=120, value=55)
    sex = st.selectbox("Sex", ["Male", "Female"])

    cp_options = {
        "0 - Asymptomatic": 0,
        "1 - Atypical Angina": 1,
        "2 - Non-Anginal Pain": 2,
        "3 - Typical Angina": 3
    }
    cp = cp_options[st.selectbox("Chest Pain Type (cp)", list(cp_options.keys()), index=2)]

    trestbps = st.number_input("Resting Blood Pressure (mm Hg)", min_value=50, max_value=250, value=130)
    chol = st.number_input("Serum Cholesterol (mg/dl)", min_value=50, max_value=650, value=250)

    fbs_options = {
        "0 - False (<= 120 mg/dl)": 0,
        "1 - True (> 120 mg/dl)": 1
    }
    fbs = fbs_options[st.selectbox("Fasting Blood Sugar (fbs)", list(fbs_options.keys()))]

    restecg_options = {
        "0 - LV Hypertrophy": 0,
        "1 - Normal": 1,
        "2 - ST-T Wave Abnormality": 2
    }
    restecg = restecg_options[st.selectbox("Resting ECG (restecg)", list(restecg_options.keys()), index=1)]

with col2:
    thalch = st.number_input("Maximum Heart Rate (thalch)", min_value=50, max_value=220, value=150)

    exang_options = {
        "0 - No": 0,
        "1 - Yes": 1
    }
    exang = exang_options[st.selectbox("Exercise-Induced Angina (exang)", list(exang_options.keys()))]

    oldpeak = st.number_input("ST Depression (oldpeak)", min_value=-3.0, max_value=7.0, value=1.2, step=0.1)

    slope_options = {
        "0 - Downsloping": 0,
        "1 - Flat": 1,
        "2 - Upsloping": 2
    }
    slope = slope_options[st.selectbox("Peak Exercise ST Slope (slope)", list(slope_options.keys()), index=1)]

    ca = st.selectbox("Major Vessels Colored by Fluoroscopy (ca)", [0.0, 1.0, 2.0, 3.0])

    thal_options = {
        "0 - Fixed Defect": 0,
        "1 - Normal": 1,
        "2 - Reversable Defect": 2
    }
    thal = thal_options[st.selectbox("Thalassemia Stress Result (thal)", list(thal_options.keys()), index=2)]

# Encode Sex
sex_encoded = 1 if sex == "Male" else 0

# Construct DataFrame in exact training column order
new_data = pd.DataFrame([[
    age, sex_encoded, cp, trestbps, chol, fbs,
    restecg, thalch, exang, oldpeak, slope, ca, thal
]], columns=[
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalch", "exang", "oldpeak", "slope", "ca", "thal"
])

# Standardize features using saved training scaler
new_data_scaled = scaler.transform(new_data)

st.markdown("---")

# Prediction Button
if st.button("🔍 Predict Heart Disease Risk", use_container_width=True):
    prediction = model.predict(new_data_scaled)
    probability = model.predict_proba(new_data_scaled)
    prob_percent = probability[0][1] * 100

    st.subheader("📊 Diagnostic Screening Result")

    if prediction[0] == 1:
        st.error(f"⚠️ **Heart Disease Detected** (Estimated Risk: **{prob_percent:.2f}%**)")
    else:
        st.success(f"✅ **No Heart Disease Detected** (Estimated Risk: **{prob_percent:.2f}%**)")

    st.write("**Probability Risk Meter:**")
    st.progress(int(prob_percent))
    st.caption("Note: This tool is a Machine Learning clinical screening prototype and not a substitute for professional medical diagnosis.")

st.markdown("---")
st.markdown("### 👩‍💻 Developed By")
st.write("**Akriti Mishra** — BCA (Machine Learning & Data Science), 5th Semester")
