import numpy as np
import pandas as pd
import joblib
import shap

from django.shortcuts import render
from django.conf import settings


# Load trained model and scaler
MODEL_PATH = settings.BASE_DIR / "models" / "diabetes_model.pkl"
SCALER_PATH = settings.BASE_DIR / "models" / "scaler.pkl"

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

# SHAP explainer
explainer = shap.TreeExplainer(model)


def home(request):
    error = None
    
    if request.method == "POST":

        pregnancies = float(request.POST["pregnancies"])
        glucose = float(request.POST["glucose"])
        blood_pressure = float(request.POST["blood_pressure"])
        skin_thickness = float(request.POST["skin_thickness"])
        insulin = float(request.POST["insulin"])
        bmi = float(request.POST["bmi"])
        pedigree = float(request.POST["pedigree"])
        age = float(request.POST["age"])

        # Create patient dataframe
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

        # Replace medically invalid zero values
        invalid_columns = [
            "Glucose",
            "BloodPressure",
            "SkinThickness",
            "Insulin",
            "BMI"
        ]

        patient[invalid_columns] = patient[invalid_columns].replace(0, np.nan)

        # Fill missing values using training dataset medians
        training_data = pd.read_csv(
            settings.BASE_DIR / "diabetes_data.csv"
        )

        training_data[invalid_columns] = training_data[
            invalid_columns
        ].replace(0, np.nan)

        patient = patient.fillna(
            training_data[invalid_columns].median()
        )

        # Scale input
        patient_scaled = scaler.transform(patient)

        # Prediction
        prediction = int(model.predict(patient_scaled)[0])

        probability = model.predict_proba(patient_scaled)[0][1] * 100

        # SHAP values
        shap_values = explainer.shap_values(patient_scaled)

        shap_array = np.asarray(shap_values)

        if shap_array.ndim == 3:
            feature_shap = shap_array[0, :, 1]
        else:
            feature_shap = shap_array[0]

        # Create explanations
        explanations = []

        max_value = max(abs(feature_shap))

        for feature, value in zip(patient.columns, feature_shap):
            
            if value > 0:
                effect = "increases diabetes risk"
                direction = "positive"

            elif value < 0:
                effect = "decreases diabetes risk"
                direction = "negative"

            else:
                effect = "has little effect"
                direction = "negative"

            bar_width = (abs(value) / max_value) * 100

            explanations.append({
                "feature": feature,
                "value": f"{value:.4f} ({effect})",
                "bar_width": round(bar_width, 1),
                "direction": direction
            })

        # Show strongest factors first
        explanations.sort(
            key=lambda x: abs(float(x["value"].split()[0])),
            reverse=True
        )

        return render(
            request,
            "diabetes/result.html",
            {
                "prediction": prediction,
                "probability": round(probability, 2),
                "explanations": explanations
            }
        )

    return render(request, "diabetes/home.html")