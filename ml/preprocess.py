import pandas as pd
df = pd.read_csv("diabetes_data.csv")
print(df.shape)
invalid_columns = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

df[invalid_columns] = df[invalid_columns].replace(0, pd.NA)
print(df.isnull().sum())
df[invalid_columns] = df[invalid_columns].fillna(df[invalid_columns].median())

print(df.isnull().sum())
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

print("X shape:", X.shape)
print("y shape:", y.shape)
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("Training data:", X_train.shape, y_train.shape)
print("Testing data:", X_test.shape, y_test.shape)
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("Scaled training data:", X_train.shape)
print("Scaled testing data:", X_test.shape)
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(random_state=42)

model.fit(X_train, y_train)

print("Model training completed!")
from sklearn.metrics import accuracy_score, classification_report

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
from sklearn.ensemble import RandomForestClassifier

rf_model = RandomForestClassifier(
    n_estimators=300,
    class_weight="balanced",
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

rf_accuracy = accuracy_score(y_test, rf_pred)

print("\nRandom Forest Accuracy:", rf_accuracy)
print("\nRandom Forest Classification Report:")
print(classification_report(y_test, rf_pred))
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, rf_pred)

print("\nRandom Forest Confusion Matrix:")
print(cm)
from xgboost import XGBClassifier

xgb_model = XGBClassifier(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    random_state=42,
    eval_metric="logloss"
)

xgb_model.fit(X_train, y_train)

xgb_pred = xgb_model.predict(X_test)

xgb_accuracy = accuracy_score(y_test, xgb_pred)

print("\nXGBoost Accuracy:", xgb_accuracy)
print("\nXGBoost Classification Report:")
print(classification_report(y_test, xgb_pred))
from sklearn.metrics import confusion_matrix

xgb_cm = confusion_matrix(y_test, xgb_pred)

print("\nXGBoost Confusion Matrix:")
print(xgb_cm)
import shap

explainer = shap.TreeExplainer(rf_model)
shap_values = explainer.shap_values(X_test)

print("SHAP values generated!")
print("SHAP values shape:", shap_values.shape)
patient_index = 0

patient_prediction = rf_pred[patient_index]

print("\nPatient prediction:", patient_prediction)

print("\nPatient SHAP values for Diabetes class:")

for feature, value in zip(X.columns, shap_values[patient_index, :, 1]):
    print(feature, ":", round(value, 4))
    import joblib

joblib.dump(rf_model, "models/diabetes_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")

print("Model saved successfully!")
print("Scaler saved successfully!")