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
MODEL_PATH = "models/anemia_model.pkl"
SCALER_PATH = "scalers/anemia_scaler.pkl"
FEATURES_PATH = "models/anemia_features.pkl"
DATA_PATH = "data/anemia.csv"

# =========================
# LOAD MODEL ARTIFACTS
# =========================
print("Loading anemia model, scaler, and features...")
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
feature_names = joblib.load(FEATURES_PATH)

# =========================
# LOAD DATA
# =========================
print("Loading anemia dataset...")
df = pd.read_csv(DATA_PATH)
df.columns = df.columns.str.strip()

# Identify target column (same logic as training)
POSSIBLE_TARGETS = ["Result", "Anemia", "target", "class", "label"]
TARGET = None
for col in POSSIBLE_TARGETS:
    if col in df.columns:
        TARGET = col
        break

if TARGET is None:
    raise ValueError("Target column not found in anemia dataset")

# Convert to numeric
df = df.apply(pd.to_numeric, errors="coerce")

# Drop rows with missing target
df = df.dropna(subset=[TARGET])

# Binary target
df[TARGET] = df[TARGET].apply(lambda x: 1 if x > 0 else 0)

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

print(f"Explaining anemia prediction for patient index {patient_index}...")
shap.force_plot(
    explainer.expected_value,
    shap_values[patient_index],
    X_scaled_df.iloc[patient_index],
    matplotlib=True
)

plt.show()
