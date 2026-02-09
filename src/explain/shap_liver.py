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
MODEL_PATH = "models/liver_model.pkl"
SCALER_PATH = "scalers/liver_scaler.pkl"
FEATURES_PATH = "models/liver_features.pkl"
DATA_PATH = "data/indian_liver_patient.csv"

TARGET = "Dataset"   # 1 = Liver disease, 0 = No disease

# =========================
# LOAD MODEL ARTIFACTS
# =========================
print("Loading liver model, scaler, and features...")
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
feature_names = joblib.load(FEATURES_PATH)

# =========================
# LOAD DATA
# =========================
print("Loading liver dataset...")
df = pd.read_csv(DATA_PATH)
df.columns = df.columns.str.strip()

# Encode Gender (same as training)
df["Gender"] = df["Gender"].map({"Male": 1, "Female": 0})

# Binary target (same as training)
df[TARGET] = df[TARGET].apply(lambda x: 1 if x == 1 else 0)

# Handle missing values
df = df.fillna(df.median())

# =========================
# FEATURES
# =========================
X = df.drop(columns=[TARGET])

# Ensure correct feature order
X = X[feature_names]

# Scale (same as training)
X_scaled = scaler.transform(X)

# Convert to DataFrame for SHAP
X_scaled_df = pd.DataFrame(X_scaled, columns=feature_names)

# =========================
# SHAP EXPLAINER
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
patient_index = 0

print(f"Explaining liver disease prediction for patient index {patient_index}...")
shap.force_plot(
    explainer.expected_value,
    shap_values[patient_index],
    X_scaled_df.iloc[patient_index],
    matplotlib=True
)

plt.show()
