import numpy as np
import pandas as pd
import joblib
import shap

from django.shortcuts import render, redirect, get_object_or_404
from django.conf import settings
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.decorators import login_required

from .models import Patient, Prediction


# --------------------------------
# LOAD ML MODEL
# --------------------------------

MODEL_PATH = settings.BASE_DIR / "models" / "diabetes_model.pkl"
SCALER_PATH = settings.BASE_DIR / "models" / "scaler.pkl"

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

explainer = shap.TreeExplainer(model)


# --------------------------------
# LOGIN
# --------------------------------

def login_view(request):

    if request.user.is_authenticated:
        return redirect("dashboard")

    error = None

    if request.method == "POST":

        username = request.POST.get("username")
        password = request.POST.get("password")

        user = authenticate(
            request,
            username=username,
            password=password
        )

        if user is not None:

            login(request, user)

            return redirect("dashboard")

        else:

            error = "Invalid username or password."

    return render(
        request,
        "diabetes/login.html",
        {
            "error": error
        }
    )


# --------------------------------
# LOGOUT
# --------------------------------

def logout_view(request):

    logout(request)

    return redirect("login")


# --------------------------------
# HOME / PREDICTION
# --------------------------------

def home(request):

    if request.method == "POST":

        name = request.POST["name"]

        # Gender validation
        gender = request.POST.get("gender")

        if gender == "male":
            pregnancies = 0.0
        else:
            pregnancies = float(
                request.POST.get("pregnancies", 0)
            )

        glucose = float(request.POST["glucose"])
        blood_pressure = float(request.POST["blood_pressure"])
        skin_thickness = float(request.POST["skin_thickness"])
        insulin = float(request.POST["insulin"])
        bmi = float(request.POST["bmi"])
        pedigree = float(request.POST["pedigree"])
        age = float(request.POST["age"])

        patient = pd.DataFrame([[
            pregnancies,
            glucose,
            blood_pressure,
            skin_thickness,
            insulin,
            bmi,
            pedigree,
            age
        ]], columns=[
            "Pregnancies",
            "Glucose",
            "BloodPressure",
            "SkinThickness",
            "Insulin",
            "BMI",
            "DiabetesPedigreeFunction",
            "Age"
        ])

        invalid_columns = [
            "Glucose",
            "BloodPressure",
            "SkinThickness",
            "Insulin",
            "BMI"
        ]

        patient[invalid_columns] = patient[
            invalid_columns
        ].replace(0, np.nan)

        training_data = pd.read_csv(
            settings.BASE_DIR / "diabetes_data.csv"
        )

        training_data[invalid_columns] = training_data[
            invalid_columns
        ].replace(0, np.nan)

        patient = patient.fillna(
            training_data[invalid_columns].median()
        )

        patient_scaled = scaler.transform(patient)

        prediction = int(
            model.predict(patient_scaled)[0]
        )

        probability = model.predict_proba(
            patient_scaled
        )[0][1] * 100

        shap_values = explainer.shap_values(
            patient_scaled
        )

        shap_array = np.asarray(shap_values)

        if shap_array.ndim == 3:
            feature_shap = shap_array[0, :, 1]
        else:
            feature_shap = shap_array[0]

        explanations = []

        max_value = max(abs(feature_shap))

        for feature, value in zip(
            patient.columns,
            feature_shap
        ):

            if value > 0:

                effect = "increases diabetes risk"
                direction = "positive"

            elif value < 0:

                effect = "decreases diabetes risk"
                direction = "negative"

            else:

                effect = "has little effect"
                direction = "negative"

            bar_width = (
                abs(value) / max_value
            ) * 100

            explanations.append({
                "feature": feature,
                "value": f"{value:.4f} ({effect})",
                "bar_width": round(bar_width, 1),
                "direction": direction
            })

        explanations.sort(
            key=lambda x: abs(
                float(
                    x["value"].split()[0]
                )
            ),
            reverse=True
        )

        # SAVE PATIENT

        patient_record = Patient.objects.create(
            name=name,
            age=int(age)
        )

        # SAVE PREDICTION

        Prediction.objects.create(
            patient=patient_record,
            pregnancies=pregnancies,
            glucose=glucose,
            blood_pressure=blood_pressure,
            skin_thickness=skin_thickness,
            insulin=insulin,
            bmi=bmi,
            diabetes_pedigree=pedigree,
            age=int(age),
            prediction=prediction,
            probability=round(probability, 2)
        )

        return render(
            request,
            "diabetes/result.html",
            {
                "prediction": prediction,
                "probability": round(
                    probability,
                    2
                ),
                "explanations": explanations
            }
        )

    return render(
        request,
        "diabetes/home.html"
    )


# --------------------------------
# DASHBOARD
# LOGIN REQUIRED
# --------------------------------

@login_required(login_url="/login/")
def dashboard(request):

    # Search

    search_query = request.GET.get(
        "search",
        ""
    ).strip()

    # Statistics

    total_patients = Patient.objects.count()

    total_predictions = Prediction.objects.count()

    high_risk = Prediction.objects.filter(
        prediction=1
    ).count()

    low_risk = Prediction.objects.filter(
        prediction=0
    ).count()

    # Risk chart data

    risk_data = {
        "high": high_risk,
        "low": low_risk,
    }

    # Recent predictions

    recent_predictions = Prediction.objects.select_related(
        "patient"
    ).order_by("-created_at")

    # Search by patient name

    if search_query:

        recent_predictions = recent_predictions.filter(
            patient__name__icontains=search_query
        )

    recent_predictions = recent_predictions[:10]

    return render(
        request,
        "diabetes/dashboard.html",
        {
            "total_patients": total_patients,
            "total_predictions": total_predictions,
            "high_risk": high_risk,
            "low_risk": low_risk,
            "recent_predictions": recent_predictions,
            "search_query": search_query,
            "risk_data": risk_data,
        }
    )


# --------------------------------
# PATIENT DETAILS
# LOGIN REQUIRED
# --------------------------------

@login_required(login_url="/login/")
def patient_detail(request, patient_id):

    patient = get_object_or_404(
        Patient,
        id=patient_id
    )

    predictions = Prediction.objects.filter(
        patient=patient
    ).order_by("-created_at")

    return render(
        request,
        "diabetes/patient_detail.html",
        {
            "patient": patient,
            "predictions": predictions,
        }
    )


# --------------------------------
# PREDICTION DETAILS + SHAP
# LOGIN REQUIRED
# --------------------------------

@login_required(login_url="/login/")
def prediction_detail(request, prediction_id):

    prediction_record = get_object_or_404(
        Prediction,
        id=prediction_id
    )

    patient = prediction_record.patient

    patient_data = pd.DataFrame([[
        prediction_record.pregnancies,
        prediction_record.glucose,
        prediction_record.blood_pressure,
        prediction_record.skin_thickness,
        prediction_record.insulin,
        prediction_record.bmi,
        prediction_record.diabetes_pedigree,
        prediction_record.age
    ]], columns=[
        "Pregnancies",
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI",
        "DiabetesPedigreeFunction",
        "Age"
    ])

    invalid_columns = [
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI"
    ]

    patient_data[invalid_columns] = patient_data[
        invalid_columns
    ].replace(0, np.nan)

    training_data = pd.read_csv(
        settings.BASE_DIR / "diabetes_data.csv"
    )

    training_data[invalid_columns] = training_data[
        invalid_columns
    ].replace(0, np.nan)

    patient_data = patient_data.fillna(
        training_data[invalid_columns].median()
    )

    patient_scaled = scaler.transform(
        patient_data
    )

    shap_values = explainer.shap_values(
        patient_scaled
    )

    shap_array = np.asarray(shap_values)

    if shap_array.ndim == 3:
        feature_shap = shap_array[0, :, 1]
    else:
        feature_shap = shap_array[0]

    explanations = []

    max_value = max(abs(feature_shap))

    for feature, value in zip(
        patient_data.columns,
        feature_shap
    ):

        if value > 0:

            effect = "increases diabetes risk"
            direction = "positive"

        elif value < 0:

            effect = "decreases diabetes risk"
            direction = "negative"

        else:

            effect = "has little effect"
            direction = "negative"

        bar_width = (
            abs(value) / max_value
        ) * 100

        explanations.append({
            "feature": feature,
            "value": f"{value:.4f} ({effect})",
            "bar_width": round(
                bar_width,
                1
            ),
            "direction": direction
        })

    explanations.sort(
        key=lambda x: abs(
            float(
                x["value"].split()[0]
            )
        ),
        reverse=True
    )

    return render(
        request,
        "diabetes/prediction_detail.html",
        {
            "patient": patient,
            "prediction": prediction_record,
            "explanations": explanations
        }
    )