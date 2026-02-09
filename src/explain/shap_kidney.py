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
MODEL_PATH = "models/kidney_model.pkl"
SCALER_PATH = "scalers/kidney_scaler.pkl"
FEATURES_PATH = "models/kidney_features.pkl"
DATA_PATH = "data/kidney_disease.csv"

TARGET = "classification"

# =========================
# LOAD MODEL ARTIFACTS
# =========================
print("Loading kidney model, scaler, and features...")
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
feature_names = joblib.load(FEATURES_PATH)

# =========================
# LOAD DATA
# =========================
print("Loading kidney dataset...")
df = pd.read_csv(DATA_PATH)
df.columns = df.columns.str.strip()

# Clean target column (same logic as training)
df[TARGET] = (
    df[TARGET]
    .astype(str)
    .str.lower()
    .str.strip()
    .str.replace(" ", "")
)

df[TARGET] = df[TARGET].apply(
    lambda x: 1 if "ckd" in x and "not" not in x else
              0 if "notckd" in x else np.nan
)

df = df.dropna(subset=[TARGET])

# Replace ? with NaN
df = df.replace("?", np.nan)

# =========================
# FEATURES
# =========================
X = df.drop(columns=[TARGET])

# Convert to numeric
X = X.apply(pd.to_numeric, errors="coerce")
X = X.fillna(X.median())

# Ensure correct feature order
X = X[feature_names]

# Scale (same as training)
X_scaled = scaler.transform(X)

# Convert back to DataFrame for SHAP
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
# LOCAL EXPLANATION
# =========================
patient_index = 0

print(f"Explaining kidney prediction for patient index {patient_index}...")
shap.force_plot(
    explainer.expected_value,
    shap_values[patient_index],
    X_scaled_df.iloc[patient_index],
    matplotlib=True
)

plt.show()
