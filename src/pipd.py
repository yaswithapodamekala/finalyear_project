# -----------------------------
# pipd.py
# FINAL WORKING XGBoost PIPELINE
# -----------------------------

import pandas as pd
import numpy as np
import os
import sys
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
from xgboost import XGBClassifier

print("\n🚀 XGBoost")

# -----------------------------
# Dataset path
# -----------------------------
DATA_PATH = r"D:\finalyear_project\dataset\job_market_analytics_final_with_certificates.csv"

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"❌ Dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)
print(f"✅ Dataset loaded | Shape: {df.shape}")

# -----------------------------
# Target column
# -----------------------------
TARGET_COLUMN = "demand_label"

# -----------------------------
# Split features & target
# -----------------------------
X = df.drop(TARGET_COLUMN, axis=1)
y_raw = df[TARGET_COLUMN]

# -----------------------------
# Encode target (MULTI-CLASS)
# -----------------------------
target_encoder = LabelEncoder()
y = target_encoder.fit_transform(y_raw)

print("🎯 Target class mapping:")
for cls, enc in zip(target_encoder.classes_, range(len(target_encoder.classes_))):
    print(f"   {cls} → {enc}")

# -----------------------------
# Encode categorical FEATURES
# -----------------------------
print("🔄 Encoding categorical feature columns...")

feature_encoders = {}
for col in X.columns:
    if X[col].dtype == "object":
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        feature_encoders[col] = le

print("✅ Feature encoding completed")

# -----------------------------
# Train-test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -----------------------------
# XGBoost MULTI-CLASS MODEL
# -----------------------------
model = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="multi:softmax",
    num_class=len(target_encoder.classes_),
    eval_metric="mlogloss",
    random_state=42
)

# -----------------------------
# Train model
# -----------------------------
model.fit(X_train, y_train)

# -----------------------------
# Evaluate
# -----------------------------
y_pred = model.predict(X_test)

print("\n✅ XGBoost Accuracy:", accuracy_score(y_test, y_pred))
print("\n📊 Classification Report:\n")
print(classification_report(y_test, y_pred))
