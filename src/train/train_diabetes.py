import pandas as pd
import numpy as np
import os
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from xgboost import XGBClassifier, plot_importance

# =========================
# PATHS
# =========================
DATA_PATH = "data/diabetes.csv"
MODEL_PATH = "models/diabetes_model.pkl"
SCALER_PATH = "scalers/diabetes_scaler.pkl"
FEATURE_PATH = "models/diabetes_features.pkl"

# =========================
# LOAD DATA
# =========================
df = pd.read_csv(DATA_PATH)

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# 🔑 SAVE FEATURE NAMES (VERY IMPORTANT)
os.makedirs("models", exist_ok=True)
joblib.dump(X.columns.tolist(), FEATURE_PATH)

# =========================
# TRAIN-TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =========================
# HANDLE CLASS IMBALANCE
# =========================
scale_pos_weight = len(y_train[y_train == 0]) / len(y_train[y_train == 1])
print(f"Scale Pos Weight: {scale_pos_weight:.2f}")

# =========================
# FEATURE SCALING
# =========================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =========================
# XGBOOST MODEL (TUNED)
# =========================
model = XGBClassifier(
    n_estimators=400,
    max_depth=3,
    learning_rate=0.03,
    min_child_weight=5,
    subsample=0.85,
    colsample_bytree=0.85,
    scale_pos_weight=scale_pos_weight,
    eval_metric="logloss",
    random_state=42
)

# =========================
# TRAIN MODEL
# =========================
model.fit(X_train_scaled, y_train)

# =========================
# PREDICTION
# =========================
y_pred = model.predict(X_test_scaled)
y_proba = model.predict_proba(X_test_scaled)[:, 1]

# =========================
# EVALUATION
# =========================
accuracy = accuracy_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_proba)

print("\n========== DIABETES MODEL RESULTS ==========")
print(f"Accuracy  : {accuracy:.4f}")
print(f"ROC-AUC   : {roc_auc:.4f}\n")
print("Classification Report:")
print(classification_report(y_test, y_pred))

# =========================
# CROSS VALIDATION (SCALED)
# =========================
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

X_scaled_full = scaler.fit_transform(X)
cv_scores = cross_val_score(
    model,
    X_scaled_full,
    y,
    cv=cv,
    scoring="accuracy"
)

print(f"Cross-Validation Accuracy: {cv_scores.mean():.4f}")

# =========================
# FEATURE IMPORTANCE
# =========================
plot_importance(model, max_num_features=10)
plt.title("Top 10 Important Features - Diabetes")
plt.show()

# =========================
# SAVE MODEL & SCALER
# =========================
os.makedirs("scalers", exist_ok=True)

joblib.dump(model, MODEL_PATH)
joblib.dump(scaler, SCALER_PATH)

print("\nModel, scaler, and feature metadata saved successfully!")
