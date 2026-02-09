import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from xgboost import XGBClassifier

DATA_PATH = "data/anemia.csv"
MODEL_PATH = "models/anemia_model.pkl"
SCALER_PATH = "scalers/anemia_scaler.pkl"
FEATURES_PATH = "models/anemia_features.pkl"

# =========================
# LOAD DATA
# =========================
df = pd.read_csv(DATA_PATH)
df.columns = df.columns.str.strip()

print("Columns:", df.columns)

POSSIBLE_TARGETS = ["Result", "Anemia", "target", "class", "label"]
TARGET = None
for col in POSSIBLE_TARGETS:
    if col in df.columns:
        TARGET = col
        break

if TARGET is None:
    raise ValueError("Target column not found in anemia dataset")

print("Target column:", TARGET)

# Convert to numeric
df = df.apply(pd.to_numeric, errors="coerce")

# Drop missing target rows
df = df.dropna(subset=[TARGET])

# Binary target
df[TARGET] = df[TARGET].apply(lambda x: 1 if x > 0 else 0)

# =========================
# FEATURES / TARGET
# =========================
X = df.drop(columns=[TARGET])
y = df[TARGET]

X = X.fillna(X.median())

# ✅ Save feature names
joblib.dump(X.columns.tolist(), FEATURES_PATH)

print("Dataset shape:", X.shape)
print("Class distribution:\n", y.value_counts())

# =========================
# SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# =========================
# SCALE
# =========================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =========================
# MODEL
# =========================
model = XGBClassifier(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.9,
    colsample_bytree=0.9,
    eval_metric="logloss",
    random_state=42
)

model.fit(X_train_scaled, y_train)

# =========================
# EVALUATION
# =========================
y_pred = model.predict(X_test_scaled)
y_prob = model.predict_proba(X_test_scaled)[:, 1]

print("\n========== ANEMIA RESULTS ==========")
print("Accuracy :", accuracy_score(y_test, y_pred))
print("ROC-AUC  :", roc_auc_score(y_test, y_prob))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# =========================
# CROSS VALIDATION
# =========================
cv_score = cross_val_score(
    model,
    scaler.fit_transform(X),
    y,
    cv=5,
    scoring="accuracy"
).mean()

print("Cross-Validation Accuracy:", cv_score)

# =========================
# SAVE ARTIFACTS
# =========================
os.makedirs("models", exist_ok=True)
os.makedirs("scalers", exist_ok=True)

joblib.dump(model, MODEL_PATH)
joblib.dump(scaler, SCALER_PATH)

print("\nAnemia model, scaler, and features saved successfully!")
