import streamlit as st
import pandas as pd
import joblib


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Multiple Disease Prediction",
    page_icon="🩺",
    layout="wide"
)


# ==========================================
# LOAD TRAINED MODELS
# ==========================================

diabetes_model = joblib.load("models/diabetes_model.pkl")
diabetes_scaler = joblib.load("models/diabetes_scaler.pkl")

heart_model = joblib.load("models/heart_model.pkl")
heart_scaler = joblib.load("models/heart_scaler.pkl")


# ==========================================
# TITLE
# ==========================================

st.title("🩺 Multiple Disease Prediction System")

st.write(
    "A machine learning based system for predicting "
    "the likelihood of diabetes and heart disease."
)

st.divider()


# ==========================================
# SELECT DISEASE
# ==========================================

disease = st.selectbox(
    "Select Disease to Predict",
    [
        "Diabetes",
        "Heart Disease"
    ]
)


# ==========================================
# DIABETES
# ==========================================

if disease == "Diabetes":

    st.header("🩸 Diabetes Prediction")

    st.write(
        "Enter the following patient information:"
    )

    col1, col2 = st.columns(2)

    with col1:

        pregnancies = st.number_input(
            "Pregnancies",
            min_value=0,
            max_value=20,
            value=1
        )

        glucose = st.number_input(
            "Glucose Level",
            min_value=0,
            max_value=300,
            value=120
        )

        blood_pressure = st.number_input(
            "Blood Pressure",
            min_value=0,
            max_value=200,
            value=70
        )

        skin_thickness = st.number_input(
            "Skin Thickness",
            min_value=0,
            max_value=100,
            value=20
        )

    with col2:

        insulin = st.number_input(
            "Insulin",
            min_value=0,
            max_value=900,
            value=80
        )

        bmi = st.number_input(
            "BMI",
            min_value=0.0,
            max_value=70.0,
            value=25.0
        )

        diabetes_pedigree = st.number_input(
            "Diabetes Pedigree Function",
            min_value=0.0,
            max_value=3.0,
            value=0.5
        )

        age = st.number_input(
            "Age",
            min_value=1,
            max_value=120,
            value=30
        )

    if st.button("Predict Diabetes", type="primary"):

        diabetes_input = pd.DataFrame(
            [[
                pregnancies,
                glucose,
                blood_pressure,
                skin_thickness,
                insulin,
                bmi,
                diabetes_pedigree,
                age
            ]],
            columns=[
                "Pregnancies",
                "Glucose",
                "BloodPressure",
                "SkinThickness",
                "Insulin",
                "BMI",
                "DiabetesPedigreeFunction",
                "Age"
            ]
        )

        scaled_input = diabetes_scaler.transform(
            diabetes_input
        )

        prediction = diabetes_model.predict(
            scaled_input
        )[0]

        probability = diabetes_model.predict_proba(
            scaled_input
        )[0][1]

        if prediction == 1:

            st.error(
                f"Prediction: Higher likelihood of diabetes "
                f"({probability * 100:.2f}%)"
            )

        else:

            st.success(
                f"Prediction: Lower likelihood of diabetes "
                f"({(1 - probability) * 100:.2f}%)"
            )


# ==========================================
# HEART DISEASE
# ==========================================

else:

    st.header("❤️ Heart Disease Prediction")

    st.write(
        "Enter the patient information:"
    )

    col1, col2 = st.columns(2)

    with col1:

        age = st.number_input(
            "Age",
            min_value=1,
            max_value=120,
            value=50
        )

        sex = st.selectbox(
            "Sex",
            [
                "Male",
                "Female"
            ]
        )

        cp = st.selectbox(
            "Chest Pain Type",
            [
                0,
                1,
                2,
                3
            ]
        )

        trestbps = st.number_input(
            "Resting Blood Pressure",
            min_value=0,
            max_value=250,
            value=120
        )

        chol = st.number_input(
            "Cholesterol",
            min_value=0,
            max_value=600,
            value=200
        )

        fbs = st.selectbox(
            "Fasting Blood Sugar > 120 mg/dl",
            [
                0,
                1
            ]
        )

        restecg = st.selectbox(
            "Resting ECG",
            [
                0,
                1,
                2
            ]
        )

    with col2:

        thalach = st.number_input(
            "Maximum Heart Rate",
            min_value=0,
            max_value=250,
            value=150
        )

        exang = st.selectbox(
            "Exercise Induced Angina",
            [
                0,
                1
            ]
        )

        oldpeak = st.number_input(
            "ST Depression",
            min_value=0.0,
            max_value=10.0,
            value=1.0
        )

        slope = st.selectbox(
            "Slope",
            [
                0,
                1,
                2
            ]
        )

        ca = st.selectbox(
            "Number of Major Vessels",
            [
                0,
                1,
                2,
                3
            ]
        )

        thal = st.selectbox(
            "Thalassemia",
            [
                0,
                1,
                2,
                3
            ]
        )

    if st.button("Predict Heart Disease", type="primary"):

        heart_input = pd.DataFrame(
            [[
                age,
                1 if sex == "Male" else 0,
                cp,
                trestbps,
                chol,
                fbs,
                restecg,
                thalach,
                exang,
                oldpeak,
                slope,
                ca,
                thal
            ]],
            columns=[
                "age",
                "sex",
                "cp",
                "trestbps",
                "chol",
                "fbs",
                "restecg",
                "thalach",
                "exang",
                "oldpeak",
                "slope",
                "ca",
                "thal"
            ]
        )

        scaled_input = heart_scaler.transform(
            heart_input
        )

        prediction = heart_model.predict(
            scaled_input
        )[0]

        probability = heart_model.predict_proba(
            scaled_input
        )[0][1]

        if prediction == 1:

            st.error(
                f"Prediction: Higher likelihood of heart disease "
                f"({probability * 100:.2f}%)"
            )

        else:

            st.success(
                f"Prediction: Lower likelihood of heart disease "
                f"({(1 - probability) * 100:.2f}%)"
            )


# ==========================================
# DISCLAIMER
# ==========================================

st.divider()

st.caption(
    "⚠️ This project is for educational purposes only "
    "and is not a medical diagnostic tool."
)