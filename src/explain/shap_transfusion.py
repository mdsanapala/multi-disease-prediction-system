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
MODEL_PATH = "models/transfusion_model.pkl"
SCALER_PATH = "scalers/transfusion_scaler.pkl"
FEATURES_PATH = "models/transfusion_features.pkl"
DATA_PATH = "data/transfusion.csv"

TARGET = "whether he/she donated blood in March 2007"

# =========================
# LOAD MODEL ARTIFACTS
# =========================
print("Loading blood transfusion model, scaler, and features...")
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
feature_names = joblib.load(FEATURES_PATH)

# =========================
# LOAD DATA
# =========================
print("Loading blood transfusion dataset...")
df = pd.read_csv(DATA_PATH)
df.columns = df.columns.str.strip()

# Convert all columns to numeric
df = df.apply(pd.to_numeric, errors="coerce")

# Drop rows with missing target
df = df.dropna(subset=[TARGET])

# Ensure binary target
df[TARGET] = df[TARGET].astype(int)

# =========================
# FEATURES
# =========================
X = df.drop(columns=[TARGET])

# Fill missing values
X = X.fillna(X.median())

# Ensure correct feature order
X = X[feature_names]

# Scale (same as training)
X_scaled = scaler.transform(X)

# Convert to DataFrame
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
# LOCAL EXPLANATION (ONE DONOR)
# =========================
patient_index = 0

print(f"Explaining transfusion prediction for patient index {patient_index}...")
shap.force_plot(
    explainer.expected_value,
    shap_values[patient_index],
    X_scaled_df.iloc[patient_index],
    matplotlib=True
)

plt.show()
