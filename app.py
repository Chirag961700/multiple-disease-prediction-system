import streamlit as st
import pandas as pd
import joblib
from model_results import results


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Multiple Disease Prediction",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# LOAD MODELS
# ============================================================

diabetes_model = joblib.load("models/diabetes_model.pkl")
diabetes_scaler = joblib.load("models/diabetes_scaler.pkl")

heart_model = joblib.load("models/heart_model.pkl")
heart_scaler = joblib.load("models/heart_scaler.pkl")

breast_model = joblib.load("models/breast_cancer_model.pkl")
breast_scaler = joblib.load("models/breast_cancer_scaler.pkl")

parkinsons_model = joblib.load("models/parkinsons_model.pkl")
parkinsons_scaler = joblib.load("models/parkinsons_scaler.pkl")

liver_model = joblib.load("models/liver_model.pkl")
liver_scaler = joblib.load("models/liver_scaler.pkl")


# ============================================================
# LOAD DATASETS
# ============================================================

breast_data = pd.read_csv("data/breast_cancer.csv")
parkinsons_data = pd.read_csv("data/parkinsons.csv")
liver_data = pd.read_csv("data/liver.csv")


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 44px;
        font-weight: 800;
        text-align: center;
        margin-bottom: 5px;
    }

    .subtitle {
        text-align: center;
        font-size: 19px;
        color: #9aa0a6;
        margin-bottom: 30px;
    }

    .section-title {
        font-size: 28px;
        font-weight: 700;
    }

    div[data-testid="stMetric"] {
        padding: 12px;
        border-radius: 12px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("🩺 Disease Prediction")

st.sidebar.write(
    "Select a disease to use the trained machine-learning model."
)

st.sidebar.divider()

disease = st.sidebar.selectbox(
    "Select Disease",
    [
        "Dashboard",
        "Diabetes",
        "Heart Disease",
        "Breast Cancer",
        "Parkinson's Disease",
        "Liver Disease"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "Multiple Disease Prediction System"
)

st.sidebar.caption(
    "Machine Learning • Python • Streamlit"
)


# ============================================================
# DISEASE INFORMATION
# ============================================================

disease_icons = {
    "Diabetes": "🩸",
    "Heart Disease": "❤️",
    "Breast Cancer": "🎗️",
    "Parkinson's": "🧠",
    "Liver Disease": "🫀"
}

disease_names = [
    "Diabetes",
    "Heart Disease",
    "Breast Cancer",
    "Parkinson's",
    "Liver Disease"
]

algorithms = [
    "Logistic Regression",
    "Decision Tree",
    "Random Forest",
    "K-Nearest Neighbors"
]


# ============================================================
# DASHBOARD
# ============================================================

if disease == "Dashboard":

    st.markdown(
        '<div class="main-title">'
        '🩺 Multiple Disease Prediction System'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Machine Learning Based Multi-Disease Prediction'
        '</div>',
        unsafe_allow_html=True
    )

    st.write(
        """
        A machine-learning based application designed to predict
        the likelihood of multiple diseases using patient-related
        input parameters.
        """
    )

    st.divider()

    # --------------------------------------------------------
    # PROJECT OVERVIEW
    # --------------------------------------------------------

    st.subheader("📌 Project Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Diseases",
            "5"
        )

    with col2:
        st.metric(
            "Algorithms",
            "4"
        )

    with col3:
        st.metric(
            "Datasets",
            "5"
        )

    with col4:
        st.metric(
            "Trained Models",
            "5"
        )

    st.divider()

    # --------------------------------------------------------
    # BEST MODEL PERFORMANCE
    # --------------------------------------------------------

    st.subheader("🏆 Best Model Performance")

    cols = st.columns(5)

    for col, disease_name in zip(
        cols,
        disease_names
    ):

        with col:

            best_model = results[disease_name]["Best Model"]

            best_accuracy = max(
                results[disease_name][algorithm]
                for algorithm in algorithms
            )

            st.metric(
                label=(
                    f"{disease_icons[disease_name]} "
                    f"{disease_name}"
                ),
                value=f"{best_accuracy:.2f}%"
            )

            st.caption(
                f"Best Model: {best_model}"
            )

    st.divider()

    # --------------------------------------------------------
    # ALGORITHM COMPARISON
    # --------------------------------------------------------

    st.subheader("🤖 Algorithm Comparison")

    selected_comparison = st.selectbox(
        "Select a disease",
        disease_names
    )

    comparison_data = pd.DataFrame(
        {
            "Algorithm": algorithms,
            "Accuracy (%)": [
                results[selected_comparison][algorithm]
                for algorithm in algorithms
            ]
        }
    )

    st.bar_chart(
        comparison_data.set_index("Algorithm")
    )

    st.dataframe(
        comparison_data,
        use_container_width=True,
        hide_index=True
    )

    st.success(
        f"🏆 Best model for {selected_comparison}: "
        f"{results[selected_comparison]['Best Model']}"
    )

    st.divider()

    # --------------------------------------------------------
    # COMPLETE RESULTS
    # --------------------------------------------------------

    st.subheader("📊 Complete Model Performance")

    all_results = []

    for disease_name in disease_names:

        all_results.append(
            {
                "Disease": disease_name,
                "Logistic Regression": results[
                    disease_name
                ]["Logistic Regression"],
                "Decision Tree": results[
                    disease_name
                ]["Decision Tree"],
                "Random Forest": results[
                    disease_name
                ]["Random Forest"],
                "KNN": results[
                    disease_name
                ]["K-Nearest Neighbors"],
                "Best Model": results[
                    disease_name
                ]["Best Model"]
            }
        )

    results_df = pd.DataFrame(all_results)

    st.dataframe(
        results_df,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # --------------------------------------------------------
    # TECHNOLOGIES
    # --------------------------------------------------------

    st.subheader("🛠️ Technologies Used")

    tech1, tech2, tech3 = st.columns(3)

    with tech1:

        st.markdown(
            """
            **Programming**

            - Python
            - Pandas
            - NumPy
            """
        )

    with tech2:

        st.markdown(
            """
            **Machine Learning**

            - Scikit-learn
            - Logistic Regression
            - Decision Tree
            - Random Forest
            - KNN
            """
        )

    with tech3:

        st.markdown(
            """
            **Application**

            - Streamlit
            - Joblib
            - VS Code
            - CSV datasets
            """
        )

    st.divider()

    # --------------------------------------------------------
    # WORKFLOW
    # --------------------------------------------------------

    st.subheader("🔄 Machine Learning Workflow")

    st.code(
        """
Dataset
   ↓
Data Cleaning & Preprocessing
   ↓
Train / Test Split
   ↓
Feature Scaling
   ↓
Train Multiple Algorithms
   ↓
Evaluate Algorithms
   ↓
Select Best Model
   ↓
Save Model + Scaler
   ↓
Streamlit Application
   ↓
Disease Prediction
        """
    )

    st.divider()

    st.warning(
        "⚠️ Educational project only. Predictions generated by "
        "this application should not be considered medical "
        "diagnosis or treatment advice."
    )


# ============================================================
# DIABETES
# ============================================================

elif disease == "Diabetes":

    st.title("🩸 Diabetes Prediction")

    st.write(
        "Enter the following patient information."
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

    if st.button(
        "🔍 Predict Diabetes",
        type="primary"
    ):

        input_data = pd.DataFrame(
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

        scaled = diabetes_scaler.transform(
            input_data
        )

        prediction = diabetes_model.predict(
            scaled
        )[0]

        probability = diabetes_model.predict_proba(
            scaled
        )[0]

        if prediction == 1:

            st.error(
                "⚠️ The model predicts a higher likelihood "
                "of diabetes."
            )

        else:

            st.success(
                "✅ The model predicts a lower likelihood "
                "of diabetes."
            )

        st.caption(
            f"Model confidence: "
            f"{max(probability) * 100:.2f}%"
        )


# ============================================================
# HEART DISEASE
# ============================================================

elif disease == "Heart Disease":

    st.title("❤️ Heart Disease Prediction")

    st.write(
        "Enter the patient's cardiovascular parameters."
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
            ["Male", "Female"]
        )

        cp = st.selectbox(
            "Chest Pain Type",
            [0, 1, 2, 3]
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
            [0, 1]
        )

    with col2:

        restecg = st.selectbox(
            "Resting ECG",
            [0, 1, 2]
        )

        thalach = st.number_input(
            "Maximum Heart Rate",
            min_value=0,
            max_value=250,
            value=150
        )

        exang = st.selectbox(
            "Exercise Induced Angina",
            [0, 1]
        )

        oldpeak = st.number_input(
            "ST Depression",
            min_value=0.0,
            max_value=10.0,
            value=1.0
        )

        slope = st.selectbox(
            "Slope",
            [0, 1, 2]
        )

        ca = st.selectbox(
            "Number of Major Vessels",
            [0, 1, 2, 3]
        )

        thal = st.selectbox(
            "Thalassemia",
            [0, 1, 2, 3]
        )

    if st.button(
        "🔍 Predict Heart Disease",
        type="primary"
    ):

        input_data = pd.DataFrame(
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

        scaled = heart_scaler.transform(
            input_data
        )

        prediction = heart_model.predict(
            scaled
        )[0]

        probability = heart_model.predict_proba(
            scaled
        )[0]

        if prediction == 1:

            st.error(
                "⚠️ The model predicts a higher likelihood "
                "of heart disease."
            )

        else:

            st.success(
                "✅ The model predicts a lower likelihood "
                "of heart disease."
            )

        st.caption(
            f"Model confidence: "
            f"{max(probability) * 100:.2f}%"
        )


# ============================================================
# BREAST CANCER
# ============================================================

elif disease == "Breast Cancer":

    st.title("🎗️ Breast Cancer Prediction")

    st.write(
        "Enter the cell nucleus measurements used by the "
        "trained model."
    )

    st.info(
        "Default values are taken from the median of the "
        "training dataset for demonstration purposes."
    )

    feature_names = [
        "mean radius",
        "mean texture",
        "mean perimeter",
        "mean area",
        "mean smoothness",
        "mean compactness",
        "mean concavity",
        "mean concave points",
        "mean symmetry",
        "mean fractal dimension",
        "radius error",
        "texture error",
        "perimeter error",
        "area error",
        "smoothness error",
        "compactness error",
        "concavity error",
        "concave points error",
        "symmetry error",
        "fractal dimension error",
        "worst radius",
        "worst texture",
        "worst perimeter",
        "worst area",
        "worst smoothness",
        "worst compactness",
        "worst concavity",
        "worst concave points",
        "worst symmetry",
        "worst fractal dimension"
    ]

    values = []

    col1, col2 = st.columns(2)

    for i, feature in enumerate(feature_names):

        if i % 2 == 0:
            container = col1
        else:
            container = col2

        with container:

            default_value = float(
                breast_data[feature].median()
            )

            value = st.number_input(
                feature.title(),
                value=default_value,
                format="%.6f",
                key=f"breast_{i}"
            )

            values.append(value)

    if st.button(
        "🔍 Predict Breast Cancer",
        type="primary"
    ):

        input_data = pd.DataFrame(
            [values],
            columns=feature_names
        )

        scaled = breast_scaler.transform(
            input_data
        )

        prediction = breast_model.predict(
            scaled
        )[0]

        probability = breast_model.predict_proba(
            scaled
        )[0]

        if prediction == 0:

            st.error(
                "⚠️ The model predicts a malignant classification."
            )

        else:

            st.success(
                "✅ The model predicts a benign classification."
            )

        st.caption(
            f"Model confidence: "
            f"{max(probability) * 100:.2f}%"
        )


# ============================================================
# PARKINSON'S DISEASE
# ============================================================

elif disease == "Parkinson's Disease":

    st.title("🧠 Parkinson's Disease Prediction")

    st.write(
        "Enter the biomedical voice measurements used by "
        "the trained model."
    )

    st.info(
        "Default values are taken from the median of the "
        "training dataset for demonstration purposes."
    )

    feature_names = [
        "MDVP:Fo",
        "MDVP:Fhi",
        "MDVP:Flo",
        "MDVP:Jitter",
        "MDVP:Jitter.1",
        "MDVP:RAP",
        "MDVP:PPQ",
        "Jitter:DDP",
        "MDVP:Shimmer",
        "MDVP:Shimmer.1",
        "Shimmer:APQ3",
        "Shimmer:APQ5",
        "MDVP:APQ",
        "Shimmer:DDA",
        "NHR",
        "HNR",
        "RPDE",
        "DFA",
        "spread1",
        "spread2",
        "D2",
        "PPE"
    ]

    values = []

    col1, col2 = st.columns(2)

    for i, feature in enumerate(feature_names):

        if i % 2 == 0:
            container = col1
        else:
            container = col2

        with container:

            default_value = float(
                parkinsons_data[feature].median()
            )

            value = st.number_input(
                feature,
                value=default_value,
                format="%.6f",
                key=f"parkinsons_{i}"
            )

            values.append(value)

    if st.button(
        "🔍 Predict Parkinson's",
        type="primary"
    ):

        input_data = pd.DataFrame(
            [values],
            columns=feature_names
        )

        scaled = parkinsons_scaler.transform(
            input_data
        )

        prediction = parkinsons_model.predict(
            scaled
        )[0]

        probability = parkinsons_model.predict_proba(
            scaled
        )[0]

        if prediction == 1:

            st.error(
                "⚠️ The model predicts a higher likelihood "
                "of Parkinson's disease."
            )

        else:

            st.success(
                "✅ The model predicts a lower likelihood "
                "of Parkinson's disease."
            )

        st.caption(
            f"Model confidence: "
            f"{max(probability) * 100:.2f}%"
        )


# ============================================================
# LIVER DISEASE
# ============================================================

elif disease == "Liver Disease":

    st.title("🫀 Liver Disease Prediction")

    st.write(
        "Enter the patient's liver-related parameters."
    )

    st.info(
        "Default values are taken from the median of the "
        "training dataset for demonstration purposes."
    )

    col1, col2 = st.columns(2)

    with col1:

        age = st.number_input(
            "Age",
            min_value=1,
            max_value=120,
            value=int(liver_data["Age"].median())
        )

        gender = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

        total_bilirubin = st.number_input(
            "Total Bilirubin",
            min_value=0.0,
            max_value=100.0,
            value=float(liver_data["TB"].median())
        )

        direct_bilirubin = st.number_input(
            "Direct Bilirubin",
            min_value=0.0,
            max_value=50.0,
            value=float(liver_data["DB"].median())
        )

        alkaline = st.number_input(
            "Alkaline Phosphotase",
            min_value=0,
            max_value=3000,
            value=int(liver_data["Alkphos"].median())
        )

    with col2:

        alt = st.number_input(
            "Alamine Aminotransferase",
            min_value=0,
            max_value=3000,
            value=int(liver_data["Sgpt"].median())
        )

        ast = st.number_input(
            "Aspartate Aminotransferase",
            min_value=0,
            max_value=3000,
            value=int(liver_data["Sgot"].median())
        )

        total_proteins = st.number_input(
            "Total Proteins",
            min_value=0.0,
            max_value=15.0,
            value=float(liver_data["TP"].median())
        )

        albumin = st.number_input(
            "Albumin",
            min_value=0.0,
            max_value=10.0,
            value=float(liver_data["ALB"].median())
        )

        ag_ratio = st.number_input(
            "Albumin and Globulin Ratio",
            min_value=0.0,
            max_value=5.0,
            value=float(liver_data["A/G Ratio"].median())
        )

    if st.button(
        "🔍 Predict Liver Disease",
        type="primary"
    ):

        input_data = pd.DataFrame(
            [[
                age,
                1 if gender == "Male" else 0,
                total_bilirubin,
                direct_bilirubin,
                alkaline,
                alt,
                ast,
                total_proteins,
                albumin,
                ag_ratio
            ]],
            columns=[
                "Age",
                "Gender",
                "TB",
                "DB",
                "Alkphos",
                "Sgpt",
                "Sgot",
                "TP",
                "ALB",
                "A/G Ratio"
            ]
        )

        scaled = liver_scaler.transform(
            input_data
        )

        prediction = liver_model.predict(
            scaled
        )[0]

        probability = liver_model.predict_proba(
            scaled
        )[0]

        if prediction == 1:

            st.error(
                "⚠️ The model predicts a higher likelihood "
                "of liver disease."
            )

        else:

            st.success(
                "✅ The model predicts a lower likelihood "
                "of liver disease."
            )

        st.caption(
            f"Model confidence: "
            f"{max(probability) * 100:.2f}%"
        )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "⚠️ Educational project only. Predictions are generated "
    "by machine-learning models and should not be used as "
    "medical diagnosis or treatment advice."
)