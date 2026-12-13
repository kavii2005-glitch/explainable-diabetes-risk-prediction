# 🩺 Explainable Artificial Intelligence for Diabetes Risk Prediction

An AI-powered web application that predicts diabetes risk using Machine Learning and explains individual predictions using Explainable Artificial Intelligence (XAI).

The system combines **XGBoost, SHAP, Python, and Django** to provide risk predictions along with interpretable feature-level explanations, helping users understand which input factors influenced a model's prediction.

---

## 📌 Project Overview

Diabetes is a major public health challenge, and identifying potential risk patterns can support awareness and further medical evaluation.

Traditional machine learning models can produce predictions, but understanding why a particular prediction was generated is often difficult.

This project addresses that interpretability challenge by integrating Explainable Artificial Intelligence (XAI) into a diabetes risk prediction system.

Users can enter patient health information and receive:

- Diabetes risk prediction.
- Predicted probability from the trained model.
- Individual feature contribution explanations.
- SHAP-based visualizations.
- Patient records and prediction history.
- A dashboard for monitoring prediction statistics.

**Project Objective:** To develop an interpretable machine learning-based diabetes risk prediction application that combines predictive performance with transparent model explanations.

---

## 🎯 Key Features

### 1. Machine Learning-Based Prediction
- Uses the XGBoost classification algorithm.
- Predicts diabetes risk based on patient health information.
- Calculates prediction probabilities.
- Uses a trained and serialized machine learning model.

### 2. Explainable Artificial Intelligence (XAI)
- Integrates SHAP (SHapley Additive exPlanations).
- Identifies influential input features.
- Displays positive and negative feature contributions.
- Provides individual prediction explanations.
- Visualizes feature contributions using dynamic bars.

### 3. Patient Management
- Patient information collection.
- Patient record storage.
- Individual patient details.
- Prediction history tracking.

### 4. Interactive Dashboard
- Total registered patients.
- Total predictions.
- High-risk predictions.
- Low-risk predictions.
- Recent prediction records.
- Patient name search.

### 5. Authentication and Security
- Django-based login authentication.
- Logout functionality.
- Protected dashboard pages.
- Login-required access to patient and prediction details.

### 6. Web Interface
- User-friendly prediction form.
- Prediction result page.
- Individual AI explanation page.
- Responsive dashboard design.

---

## 🛠️ Technologies Used

| Category | Technology |
|---|---|
| Programming Language | Python |
| Frontend | HTML, CSS, JavaScript |
| Backend Framework | Django |
| Machine Learning | XGBoost |
| Explainable AI | SHAP |
| Data Processing | Pandas, NumPy |
| Machine Learning Utilities | Scikit-learn |
| Model Serialization | Joblib |
| Database | SQLite |
| Development Environment | Visual Studio Code |
| Version Control | Git and GitHub |

---

## 🤖 Machine Learning Model

The project uses the **XGBoost Classifier**, a gradient-boosting algorithm designed for structured data classification tasks.

### Dataset Information

The project uses the Pima Indians Diabetes dataset.

- Total records: 768
- Total input features: 8
- Target variable: Outcome
- Classification type: Binary classification

### Input Features

| Feature | Description |
|---|---|
| Pregnancies | Number of pregnancies |
| Glucose | Plasma glucose concentration |
| BloodPressure | Diastolic blood pressure |
| SkinThickness | Triceps skin fold thickness |
| Insulin | 2-hour serum insulin |
| BMI | Body Mass Index |
| DiabetesPedigreeFunction | Diabetes pedigree function |
| Age | Patient age |

**Target Variable:**

- `0` – Non-diabetic class
- `1` – Diabetic class

### Data Preprocessing

The following preprocessing operations were performed:

1. Dataset loading and inspection.
2. Handling medically invalid zero values in selected health features.
3. Replacing invalid values with missing values.
4. Imputing missing values using median values.
5. Separating input features and target variable.
6. Splitting the dataset into training and testing sets.
7. Feature scaling.
8. Training and evaluating the machine learning model.

### Model Evaluation

The trained XGBoost model achieved the following test results:

| Metric | Result |
|---|---:|
| Accuracy | 76.62% |
| True Negatives | 84 |
| False Positives | 16 |
| False Negatives | 20 |
| True Positives | 34 |

**Confusion Matrix:**

| | Predicted Negative | Predicted Positive |
|---|---:|---:|
| Actual Negative | 84 | 16 |
| Actual Positive | 20 | 34 |

The accuracy is based on the project's current train-test evaluation. It is not a measure of clinical diagnostic performance.

---

## 🧠 Explainable AI Using SHAP

A major component of this project is Explainable Artificial Intelligence.

SHAP is used to explain how individual input features contribute to a model prediction.

### How SHAP Works

SHAP uses Shapley values from cooperative game theory to estimate the contribution of individual features to a model output.

For every prediction, the system calculates feature-level SHAP values.

### Explanation Categories

- **Positive SHAP value:** Pushes the model output toward the positive diabetes class.
- **Negative SHAP value:** Pushes the model output away from the positive diabetes class.
- **Near-zero SHAP value:** Has relatively little influence on that prediction.

### Example Explanation

For an individual patient, the system can display features such as:

- Glucose
- Age
- BMI
- Insulin
- Blood Pressure
- Diabetes Pedigree Function

The explanations are sorted according to the absolute magnitude of their SHAP values.

This helps users understand which features influenced an individual model prediction.

**Important:** SHAP explains the model's behavior. It does not establish medical causation or prove that a feature causes diabetes.

---

## 🏗️ System Architecture

The application follows a Django-based web architecture.

```text
             USER
               |
               v
       Django Web Interface
               |
               v
        Patient Input Form
               |
               v
       Data Preprocessing
               |
               v
       Feature Scaling
               |
               v
        XGBoost Model
               |
               v
       Diabetes Prediction
               |
               v
        SHAP Explainer
               |
               v
       Feature Explanations
               |
               v
       Django Result Page
               |
               v
         SQLite Database
               |
               v
       Patient Dashboard
```

---

## 📂 Project Structure

```text
diabetes_xai/
│
├── config/
│   ├── __init__.py
│   ├── settings.py
│   ├── urls.py
│   ├── asgi.py
│   └── wsgi.py
│
├── diabetes/
│   ├── migrations/
│   │   └── 0001_initial.py
│   │
│   ├── templates/
│   │   └── diabetes/
│   │       ├── home.html
│   │       ├── login.html
│   │       ├── dashboard.html
│   │       ├── result.html
│   │       ├── patient_detail.html
│   │       └── prediction_detail.html
│   │
│   ├── admin.py
│   ├── apps.py
│   ├── models.py
│   ├── views.py
│   └── __init__.py
│
├── ml/
│
├── models/
│   ├── diabetes_model.pkl
│   └── scaler.pkl
│
├── diabetes_data.csv
├── diabetes.csv
├── manage.py
├── requirements.txt
└── README.md
```

*Note: This structure describes the main project components. Some files may differ depending on your current local repository.*

---

## ⚙️ Installation and Setup

Follow these instructions to run the project locally.

### Prerequisites

Install the following:

- Python 3.10 or later (use a Python version compatible with the project's dependencies).
- Git
- Visual Studio Code

### Step 1: Clone the Repository

```bash
git clone https://github.com/kavii2005-glitch/explainable-diabetes-risk-prediction.git
```

### Step 2: Navigate to the Project Directory

```bash
cd explainable-diabetes-risk-prediction
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Virtual Environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Apply Database Migrations

```bash
python manage.py migrate
```

### Step 7: Create an Admin Account

```bash
python manage.py createsuperuser
```

Follow the prompts to create your username and password.

### Step 8: Run the Development Server

```bash
python manage.py runserver
```

### Step 9: Open the Application

Open your browser:

```text
http://127.0.0.1:8000/
```

Login page:

```text
http://127.0.0.1:8000/login/
```

Dashboard:

```text
http://127.0.0.1:8000/dashboard/
```

Django Admin:

```text
http://127.0.0.1:8000/admin/
```

---

## 📊 Application Workflow

1. User accesses the web application.
2. User enters patient health information.
3. Django receives the submitted information.
4. The input data is preprocessed.
5. The trained XGBoost model generates a prediction.
6. SHAP calculates feature contributions.
7. The application displays the prediction and its explanation.
8. Patient and prediction records are stored in SQLite.
9. Authorized users can view the dashboard and prediction history.

---

## 🔐 Security

The application includes basic Django authentication and access protection.

- User authentication.
- Password-based login.
- Logout functionality.
- Login-protected dashboard.
- Login-protected patient and prediction detail pages.
- CSRF protection on the login and prediction forms.

For production deployment, additional security measures are required, including HTTPS, secure secret management, database security, and appropriate access controls.

---

## 🚀 Future Enhancements

The following improvements can be considered in future development:

- Integration with larger and more diverse datasets.
- Evaluation using cross-validation and additional performance metrics.
- Improved model calibration.
- Interactive SHAP plots and global feature importance.
- PDF prediction report generation.
- Advanced patient search and filtering.
- Role-based access control for doctors and administrators.
- Cloud deployment.
- Automated testing and continuous integration.
- External validation using clinically appropriate datasets.

---

## ⚠️ Limitations and Medical Disclaimer

This project is developed for academic, educational, and research purposes.

- The model is trained on the Pima Indians Diabetes dataset.
- Dataset representativeness and generalizability are limited.
- Model predictions may contain errors.
- Prediction probabilities are not necessarily calibrated estimates of actual disease risk.
- SHAP explanations describe model behavior, not medical causation.

**This application is not a medical diagnostic tool. It must not be used to diagnose diabetes, replace professional medical advice, or make treatment decisions. Consult a qualified healthcare professional for medical evaluation.**

---

## 👨‍💻 Developer

**Kaviyarasan V**

- GitHub: [@kavii2005-glitch](https://github.com/kavii2005-glitch)
- Project Repository: [Explainable Diabetes Risk Prediction](https://github.com/kavii2005-glitch/explainable-diabetes-risk-prediction)

---

## 📜 License

This project is intended for academic and educational purposes.

A formal open-source license has not yet been specified. All rights remain with the respective content owners until a license is added.

---

## ⭐ Support

If you find this project useful for learning about Machine Learning, Django, and Explainable Artificial Intelligence, consider giving the repository a star on GitHub.

**Built with Python, Machine Learning, Django, and Explainable AI.**
