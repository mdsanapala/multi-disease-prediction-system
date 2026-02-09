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

DATA_PATH = "data/indian_liver_patient.csv"
MODEL_PATH = "models/liver_model.pkl"
SCALER_PATH = "scalers/liver_scaler.pkl"
FEATURES_PATH = "models/liver_features.pkl"

TARGET = "Dataset"  # 1 = Liver disease, 2 = No disease

# =========================
# LOAD DATA
# =========================
df = pd.read_csv(DATA_PATH)
df.columns = df.columns.str.strip()

# Encode Gender
df["Gender"] = df["Gender"].map({"Male": 1, "Female": 0})

# Binary target (1 = disease, 0 = no disease)
df[TARGET] = df[TARGET].apply(lambda x: 1 if x == 1 else 0)

# Handle missing values
df = df.fillna(df.median())

# =========================
# FEATURES / TARGET
# =========================
X = df.drop(columns=[TARGET])
y = df[TARGET]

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

print("\n========== LIVER DISEASE RESULTS ==========")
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

print("\nLiver model, scaler, and features saved successfully!")
