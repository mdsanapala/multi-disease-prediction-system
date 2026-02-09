import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from xgboost import XGBClassifier

DATA_PATH = "data/kidney_disease.csv"
MODEL_PATH = "models/kidney_model.pkl"
SCALER_PATH = "scalers/kidney_scaler.pkl"
FEATURES_PATH = "models/kidney_features.pkl"

TARGET = "classification"

# Load dataset
df = pd.read_csv(DATA_PATH)

# Clean column names
df.columns = df.columns.str.strip()

# Clean target column thoroughly
df[TARGET] = (
    df[TARGET]
    .astype(str)
    .str.lower()
    .str.strip()
    .str.replace(" ", "")
    .str.replace("\t", "")
)

print("Target labels found:", df[TARGET].unique())

# Robust mapping
df[TARGET] = df[TARGET].apply(
    lambda x: 1 if "ckd" in x and "not" not in x else
              0 if "notckd" in x else
              np.nan
)

# Drop rows with invalid target
df = df.dropna(subset=[TARGET])

# Replace ? with NaN
df = df.replace("?", np.nan)

# Split features and target
X = df.drop(columns=[TARGET])
y = df[TARGET]

# ✅ Save feature names
joblib.dump(X.columns.tolist(), FEATURES_PATH)

# Convert all features to numeric
X = X.apply(pd.to_numeric, errors="coerce")

# Fill missing values
X = X.fillna(X.median())

print("Final dataset shape:", X.shape)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Model
model = XGBClassifier(
    n_estimators=400,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.9,
    colsample_bytree=0.9,
    eval_metric="logloss",
    random_state=42
)

# Train
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)

print("\n========== KIDNEY DISEASE RESULTS ==========")
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Save artifacts
os.makedirs("models", exist_ok=True)
os.makedirs("scalers", exist_ok=True)

joblib.dump(model, MODEL_PATH)
joblib.dump(scaler, SCALER_PATH)

print("\nKidney model, scaler, and features saved successfully!")
