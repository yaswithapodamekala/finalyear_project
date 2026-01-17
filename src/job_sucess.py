# =====================================================
# JOB MARKET PREDICTION – BINARY JOB_SUCCESS (FINAL SAFE)
# =====================================================

# -----------------------------
# 1. IMPORTS
# -----------------------------
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

# -----------------------------
# 2. FIND DATASET
# -----------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
DATASET_NAME = "job_market_analytics_final_with_certificates.csv"

dataset_path = None
for root, _, files in os.walk(PROJECT_ROOT):
    if DATASET_NAME in files:
        dataset_path = os.path.join(root, DATASET_NAME)
        break

if dataset_path is None:
    raise FileNotFoundError("❌ Dataset not found")

print("✅ Dataset found:", dataset_path)

# -----------------------------
# 3. LOAD DATASET
# -----------------------------
df = pd.read_csv(dataset_path)

print("Columns:", df.columns.tolist())

# -----------------------------
# 4. CREATE BINARY TARGET
# -----------------------------
df["job_success"] = df["salary_range"].apply(
    lambda x: 1 if "high" in str(x).lower() else 0
)

print("\njob_success distribution (FULL DATA):")
print(df["job_success"].value_counts())

# -----------------------------
# 5. FEATURES & TARGET
# -----------------------------
X = df.drop(["job_success", "salary_range"], axis=1)
y = df["job_success"]

X.fillna("Unknown", inplace=True)

# -----------------------------
# 6. ENCODING
# -----------------------------
for col in X.select_dtypes(include="object").columns:
    X[col] = LabelEncoder().fit_transform(X[col])

# -----------------------------
# 7. TRAIN–TEST SPLIT
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("\njob_success distribution (TRAIN):")
print(y_train.value_counts())

# -----------------------------
# 8. SCALING
# -----------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -----------------------------
# 9. RANDOM FOREST (SAFE MODEL)
# -----------------------------
print("\n🚀 Training Random Forest")

rf = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced"
)

rf.fit(X_train, y_train)
y_pred = rf.predict(X_test)

print("\nRandom Forest Results")
print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, zero_division=0))
print("Recall   :", recall_score(y_test, y_pred, zero_division=0))
print("F1 Score :", f1_score(y_test, y_pred, zero_division=0))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Report:\n", classification_report(y_test, y_pred, zero_division=0))

# -----------------------------
# 10. OPTIONAL LOGISTIC REGRESSION (ONLY IF POSSIBLE)
# -----------------------------
if y_train.nunique() == 2:
    print("\n🚀 Training Logistic Regression")

    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_train, y_train)
    lr_pred = lr.predict(X_test)

    print("Logistic Regression Accuracy:",
          accuracy_score(y_test, lr_pred))
else:
    print("\n⚠ Logistic Regression skipped (only one class in training data)")

# -----------------------------
# 11. FEATURE IMPORTANCE
# -----------------------------
importance = pd.Series(
    rf.feature_importances_,
    index=X.columns
).sort_values()

importance.plot(kind="barh", title="Feature Importance – Job Success")
plt.show()

print("\n✅ FINAL PIPELINE EXECUTED SUCCESSFULLY")
