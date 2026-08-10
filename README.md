# Multiple Disease Prediction System

A machine-learning-based web application for predicting the likelihood
of multiple diseases using trained classification models and a Streamlit
interface.

## 📌 Project Overview

The **Multiple Disease Prediction System** is an end-to-end machine
learning project that demonstrates how classification algorithms can be
applied to healthcare-related datasets to generate disease predictions.

The application supports five different disease prediction modules:

-   Diabetes
-   Heart Disease
-   Breast Cancer
-   Parkinson's Disease
-   Liver Disease

For each disease, multiple machine-learning algorithms were trained and
evaluated. The best-performing model based on test-set accuracy was
selected and integrated into the Streamlit web application.

> **Disclaimer:** This project is developed for educational and
> demonstration purposes only. The predictions should not be considered
> a substitute for professional medical diagnosis or treatment.

------------------------------------------------------------------------

## 🚀 Features

-   Prediction for five different diseases
-   Four machine-learning algorithms evaluated for each disease
-   Best-performing model selected for each disease
-   Feature scaling using trained scalers
-   Interactive Streamlit web interface
-   Model performance comparison dashboard
-   Saved trained models using Joblib
-   Disease-specific input forms
-   Prediction results and confidence display where supported
-   Complete machine-learning training workflow

------------------------------------------------------------------------

## 🧠 Machine Learning Algorithms

The following classification algorithms were trained and evaluated:

1.  Logistic Regression
2.  Decision Tree
3.  Random Forest
4.  K-Nearest Neighbors (KNN)

The models were evaluated using classification metrics including:

-   Accuracy
-   Precision
-   Recall
-   F1-score
-   Confusion Matrix

------------------------------------------------------------------------

## 📊 Best Model Results

  Disease               Best Model              Test Accuracy
  --------------------- --------------------- ---------------
  Diabetes              Random Forest                  75.97%
  Heart Disease         Random Forest                  88.52%
  Breast Cancer         Logistic Regression            98.25%
  Parkinson's Disease   Logistic Regression            92.31%
  Liver Disease         Logistic Regression            73.50%

These values represent the performance obtained on the test datasets
used during the project and should not be interpreted as clinical
accuracy.

------------------------------------------------------------------------

## 🗂️ Datasets

The project uses five separate datasets:

  Disease               Dataset
  --------------------- --------------------------
  Diabetes              `data/diabetes.csv`
  Heart Disease         `data/heart.csv`
  Breast Cancer         `data/breast_cancer.csv`
  Parkinson's Disease   `data/parkinsons.csv`
  Liver Disease         `data/liver.csv`

Each dataset contains disease-specific features and a target variable
used for supervised classification.

------------------------------------------------------------------------

## ⚙️ Project Workflow

``` text
Dataset
   ↓
Data Preprocessing
   ↓
Feature / Target Separation
   ↓
Train-Test Split
   ↓
Feature Scaling
   ↓
Train Multiple Algorithms
   ↓
Evaluate Models
   ↓
Select Best Model
   ↓
Save Model + Scaler
   ↓
Streamlit Application
   ↓
Generate Prediction
```

------------------------------------------------------------------------

## 🛠️ Technologies Used

-   Python
-   Pandas
-   NumPy
-   Scikit-learn
-   Joblib
-   Streamlit
-   VS Code
-   Git & GitHub

------------------------------------------------------------------------

## 📁 Project Structure

``` text
multiple-disease-prediction-system/
│
├── data/
│   ├── breast_cancer.csv
│   ├── diabetes.csv
│   ├── heart.csv
│   ├── liver.csv
│   └── parkinsons.csv
│
├── models/
│   ├── breast_cancer_model.pkl
│   ├── breast_cancer_scaler.pkl
│   ├── diabetes_model.pkl
│   ├── diabetes_scaler.pkl
│   ├── heart_model.pkl
│   ├── heart_scaler.pkl
│   ├── liver_model.pkl
│   ├── liver_scaler.pkl
│   ├── parkinsons_model.pkl
│   └── parkinsons_scaler.pkl
│
├── app.py
├── train_models.py
├── train_heart.py
├── train_breast_cancer.py
├── train_parkinsons.py
├── train_liver.py
├── create_breast_dataset.py
├── model_results.py
├── .gitignore
└── README.md
```

------------------------------------------------------------------------

## 💻 Installation

### 1. Clone the Repository

``` bash
git clone https://github.com/Chirag961700/multiple-disease-prediction-system.git
```

### 2. Navigate to the Project Directory

``` bash
cd multiple-disease-prediction-system
```

### 3. Create a Virtual Environment

On Windows:

``` bash
python -m venv venv
```

### 4. Activate the Virtual Environment

``` powershell
venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

``` bash
pip install pandas numpy scikit-learn streamlit joblib
```

------------------------------------------------------------------------

## ▶️ Running the Application

After installing the required dependencies, run:

``` bash
streamlit run app.py
```

The application will open in your web browser.

The default local address is:

``` text
http://localhost:8501
```

------------------------------------------------------------------------

## 🏋️ Training the Models

The project contains separate training scripts for the disease
prediction models.

### Diabetes

``` bash
python train_models.py
```

### Heart Disease

``` bash
python train_heart.py
```

### Breast Cancer

``` bash
python train_breast_cancer.py
```

### Parkinson's Disease

``` bash
python train_parkinsons.py
```

### Liver Disease

``` bash
python train_liver.py
```

The training scripts evaluate multiple classification algorithms and
save the selected model and corresponding feature scaler inside the
`models/` directory.

------------------------------------------------------------------------

## 📈 Model Evaluation

The project compares multiple classification algorithms rather than
relying on a single model.

The evaluation process includes:

-   Accuracy
-   Precision
-   Recall
-   F1-score
-   Confusion Matrix

The best-performing model based on test-set accuracy was selected for
integration into the Streamlit application.

Different algorithms achieved the best results for different datasets,
demonstrating that model performance can vary depending on the
characteristics of the dataset.

------------------------------------------------------------------------

## 🌐 Streamlit Application

The Streamlit application provides:

-   Disease selection
-   Disease-specific input forms
-   Model prediction
-   Prediction confidence where supported
-   Model performance information
-   Educational disclaimer

The interface allows all five disease prediction modules to be accessed
from a single application.

------------------------------------------------------------------------

## 🔄 Prediction Process

When a user enters the required parameters:

1.  The selected disease module receives the input values.
2.  The input values are arranged according to the features used during
    model training.
3.  The corresponding saved scaler is applied to the input data.
4.  The processed input is passed to the trained machine-learning model.
5.  The model generates a prediction.
6.  The application displays the prediction result and confidence where
    supported.

------------------------------------------------------------------------

## 🔮 Future Improvements

Possible future improvements include:

-   Hyperparameter optimization
-   Larger and more diverse datasets
-   Additional machine-learning algorithms
-   Advanced ensemble methods
-   Explainable AI using SHAP or similar techniques
-   Improved data preprocessing
-   Interactive data visualizations
-   Prediction history
-   Cloud deployment
-   Additional disease prediction modules
-   Extensive validation using clinically appropriate datasets
-   Improved security and privacy mechanisms for real-world applications

------------------------------------------------------------------------

## ⚠️ Disclaimer

This project is intended strictly for **educational and demonstration
purposes**.

The predictions generated by this application are produced by
machine-learning models trained on the datasets included in the project.
They are not clinically validated and should not be used for medical
diagnosis, treatment, or healthcare decisions.

Always consult a qualified healthcare professional for medical advice.

------------------------------------------------------------------------

## 👨‍💻 Author

**Chirag Rana**

GitHub:\
https://github.com/Chirag961700
