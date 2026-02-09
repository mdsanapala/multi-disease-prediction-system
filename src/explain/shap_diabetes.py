# =========================
# FORCE GUI BACKEND (WINDOWS FIX)
# =========================
import matplotlib
matplotlib.use("TkAgg")

import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

# =========================
# PATHS
# =========================
MODEL_PATH = "models/diabetes_model.pkl"
SCALER_PATH = "scalers/diabetes_scaler.pkl"
FEATURES_PATH = "models/diabetes_features.pkl"
DATA_PATH = "data/diabetes.csv"

TARGET = "Outcome"

# =========================
# LOAD MODEL ARTIFACTS
# =========================
print("Loading model, scaler, and features...")
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
feature_names = joblib.load(FEATURES_PATH)

# =========================
# LOAD DATA
# =========================
print("Loading dataset...")
df = pd.read_csv(DATA_PATH)

X = df.drop(columns=[TARGET])
y = df[TARGET]

# Ensure correct feature order
X = X[feature_names]

# Scale data (same as training)
X_scaled = scaler.transform(X)

# Convert back to DataFrame (SHAP needs this)
X_scaled_df = pd.DataFrame(X_scaled, columns=feature_names)

# =========================
# CREATE SHAP EXPLAINER
# =========================
print("Creating SHAP explainer...")
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_scaled_df)

# =========================
# GLOBAL EXPLANATION (BAR)
# =========================
print("Showing GLOBAL feature importance (bar plot)...")
shap.summary_plot(
    shap_values,
    X_scaled_df,
    plot_type="bar",
    show=True
)

# =========================
# GLOBAL EXPLANATION (BEESWARM)
# =========================
print("Showing detailed SHAP summary plot...")
shap.summary_plot(
    shap_values,
    X_scaled_df,
    show=True
)

# =========================
# LOCAL EXPLANATION (ONE PATIENT)
# =========================
patient_index = 0  # change this if you want

print(f"Explaining prediction for patient index {patient_index}...")
shap.force_plot(
    explainer.expected_value,
    shap_values[patient_index],
    X_scaled_df.iloc[patient_index],
    matplotlib=True
)

plt.show()
