# --------------------------------------------------
# Job Market Analytics & Prediction - Full Pipeline
# --------------------------------------------------

# 1️⃣ IMPORTS
import pandas as pd
import numpy as np
import os

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import learning_curve
import matplotlib.pyplot as plt

# --------------------------------------------------
# 2️⃣ CONFIGURATION
# --------------------------------------------------
FILE_PATH = r"D:\finalyear_project\dataset\job_market_analytics_final_with_certificates.csv"
TARGET_COLUMN = "job_title"   # ✅ change if your target is different
TEST_SIZE = 0.2
RANDOM_STATE = 42

# --------------------------------------------------
# 3️⃣ LOAD DATASET (EXTRACT)
# --------------------------------------------------
if not os.path.exists(FILE_PATH):
    raise FileNotFoundError(f"❌ Dataset not found at {FILE_PATH}")

df = pd.read_csv(FILE_PATH)

print("✅ Dataset Loaded Successfully")
print("Shape:", df.shape)

# --------------------------------------------------
# 4️⃣ BASIC DATA CLEANING (TRANSFORM)
# --------------------------------------------------
df.drop_duplicates(inplace=True)
df.fillna("Unknown", inplace=True)

if TARGET_COLUMN not in df.columns:
    raise KeyError(f"❌ Target column '{TARGET_COLUMN}' not found")

# --------------------------------------------------
# 5️⃣ FEATURE / TARGET SPLIT
# --------------------------------------------------
X = df.drop(TARGET_COLUMN, axis=1)
y = df[TARGET_COLUMN]

# --------------------------------------------------
# 6️⃣ ENCODE CATEGORICAL FEATURES
# --------------------------------------------------
label_encoders = {}

for col in X.select_dtypes(include="object").columns:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    label_encoders[col] = le

target_encoder = LabelEncoder()
y = target_encoder.fit_transform(y)

# --------------------------------------------------
# 7️⃣ TRAIN TEST SPLIT
# --------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

# --------------------------------------------------
# 8️⃣ FEATURE SCALING
# --------------------------------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# --------------------------------------------------
# 9️⃣ MODEL TRAINING
# --------------------------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE)
}

for name, model in models.items():
    print(f"\n🚀 Training {name}")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))

# --------------------------------------------------
# 🔟 CROSS VALIDATION
# --------------------------------------------------
print("\n📊 Cross Validation (Random Forest)")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
scores = cross_val_score(models["Random Forest"], X_train, y_train, cv=cv)

print("CV Scores:", scores)
print("Mean CV Accuracy:", scores.mean())

# --------------------------------------------------
# 1️⃣1️⃣ LEARNING CURVE
# --------------------------------------------------
train_sizes, train_scores, test_scores = learning_curve(
    models["Random Forest"],
    X_train,
    y_train,
    cv=5,
    scoring="accuracy",
    n_jobs=-1,
    train_sizes=np.linspace(0.1, 1.0, 5)
)

plt.figure()
plt.plot(train_sizes, train_scores.mean(axis=1), label="Training Score")
plt.plot(train_sizes, test_scores.mean(axis=1), label="Validation Score")
plt.xlabel("Training Size")
plt.ylabel("Accuracy")
plt.title("Learning Curve - Random Forest")
plt.legend()
plt.grid(True)
plt.show()

print("\n✅ FULL PIPELINE EXECUTED SUCCESSFULLY")
