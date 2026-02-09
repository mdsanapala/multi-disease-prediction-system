import joblib
import numpy as np
import pandas as pd
import os

# =========================
# PATHS
# =========================
BASE_MODEL_PATH = "models"
BASE_SCALER_PATH = "scalers"

MODEL_CONFIG = {
    "diabetes": {
        "model": "diabetes_model.pkl",
        "scaler": "diabetes_scaler.pkl",
        "features": "diabetes_features.pkl"
    },
    "kidney": {
        "model": "kidney_model.pkl",
        "scaler": "kidney_scaler.pkl",
        "features": "kidney_features.pkl"
    },
    "heart": {
        "model": "heart_model.pkl",
        "scaler": "heart_scaler.pkl",
        "features": "heart_features.pkl"
    },
    "liver": {
        "model": "liver_model.pkl",
        "scaler": "liver_scaler.pkl",
        "features": "liver_features.pkl"
    },
    "thyroid": {
        "model": "thyroid_model.pkl",
        "scaler": "thyroid_scaler.pkl",
        "features": "thyroid_features.pkl"
    },
    "anemia": {
        "model": "anemia_model.pkl",
        "scaler": "anemia_scaler.pkl",
        "features": "anemia_features.pkl"
    },
    "transfusion": {
        "model": "transfusion_model.pkl",
        "scaler": "transfusion_scaler.pkl",
        "features": "transfusion_features.pkl"
    }
}

# =========================
# LOAD ARTIFACTS
# =========================
def load_artifacts(disease_name):
    cfg = MODEL_CONFIG[disease_name]

    model = joblib.load(os.path.join(BASE_MODEL_PATH, cfg["model"]))
    scaler = joblib.load(os.path.join(BASE_SCALER_PATH, cfg["scaler"]))
    features = joblib.load(os.path.join(BASE_MODEL_PATH, cfg["features"]))

    return model, scaler, features

# =========================
# PREDICTION FUNCTION
# =========================
def predict_disease(disease_name: str, input_data: dict):
    disease_name = disease_name.lower()

    if disease_name not in MODEL_CONFIG:
        raise ValueError(f"Unknown disease: {disease_name}")

    model, scaler, feature_names = load_artifacts(disease_name)

    # Create empty dataframe with training features
    df = pd.DataFrame(columns=feature_names)

    # Fill with input data
    for key, value in input_data.items():
        if key in df.columns:
            df.loc[0, key] = value

    # Convert to numeric
    df = df.apply(pd.to_numeric, errors="coerce")

    # Fill missing values
    df = df.fillna(0)

    # Scale
    X_scaled = scaler.transform(df)

    # Predict
    prediction = model.predict(X_scaled)[0]
    probability = model.predict_proba(X_scaled)[0][1]

    return {
        "disease": disease_name,
        "prediction": int(prediction),
        "probability": round(float(probability), 4),
        "interpretation": "Positive" if prediction == 1 else "Negative"
    }

# =========================
# TEST
# =========================
if __name__ == "__main__":
    diabetes_input = {
        "Glucose": 148,
        "BloodPressure": 72,
        "BMI": 33.6,
        "Age": 50
    }

    print(predict_disease("diabetes", diabetes_input))
