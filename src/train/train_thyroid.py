import pandas as pd
import numpy as np
import os
import joblib
import warnings

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=RuntimeWarning)

DATA_PATH = "data/cleaned_dataset_Thyroid1.csv"
MODEL_PATH = "models/thyroid_model.pkl"
SCALER_PATH = "scalers/thyroid_scaler.pkl"
FEATURES_PATH = "models/thyroid_features.pkl"

TARGET = "binaryClass"

# =========================
# LOAD DATA
# =========================
df = pd.read_csv(DATA_PATH)
df.columns = df.columns.str.strip()

# Convert all columns to numeric
df = df.apply(pd.to_numeric, errors="coerce")

# Drop rows with missing target
df = df.dropna(subset=[TARGET])

# Ensure binary target
df[TARGET] = df[TARGET].apply(lambda x: 1 if x > 0 else 0)

# =========================
# FEATURES / TARGET
# =========================
X = df.drop(columns=[TARGET])
y = df[TARGET]

# Fill missing values
X = X.fillna(X.median())

# ✅ Save feature names
joblib.dump(X.columns.tolist(), FEATURES_PATH)

print("Dataset shape:", X.shape)
print("Class distribution:\n", y.value_counts())

# =========================
# TRAIN–TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# =========================
# SCALING
# =========================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =========================
# MODEL
# =========================
model = XGBClassifier(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.85,
    colsample_bytree=0.85,
    eval_metric="logloss",
    random_state=42
)

model.fit(X_train_scaled, y_train)

# =========================
# EVALUATION
# =========================
y_pred = model.predict(X_test_scaled)
y_prob = model.predict_proba(X_test_scaled)[:, 1]

print("\n========== THYROID DISEASE RESULTS ==========")
print("Accuracy :", accuracy_score(y_test, y_pred))
print("ROC-AUC  :", roc_auc_score(y_test, y_prob))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# =========================
# CROSS-VALIDATION
# =========================
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        eval_metric="logloss",
        random_state=42
    ))
])

cv_score = cross_val_score(pipeline, X, y, cv=5, scoring="accuracy").mean()
print("Cross-Validation Accuracy:", cv_score)

# =========================
# SAVE ARTIFACTS
# =========================
os.makedirs("models", exist_ok=True)
os.makedirs("scalers", exist_ok=True)

joblib.dump(model, MODEL_PATH)
joblib.dump(scaler, SCALER_PATH)

print("\nThyroid model, scaler, and features saved successfully!")
