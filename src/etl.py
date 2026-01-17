# -----------------------------
# etl_job_market.py
# -----------------------------

import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import LabelEncoder

# 1️⃣ Extract: Load dataset
file_path = r"D:\finalyear_project\dataset\job_market_analytics_final_with_certificates.csv"

if not os.path.exists(file_path):
    print(f"❌ Error: File not found at {file_path}")
    exit()  # Stop execution if file is missing

try:
    df = pd.read_csv(file_path)
    print("✅ Dataset loaded successfully!")
    print(f"Shape: {df.shape}\n")
except Exception as e:
    print(f"❌ Error loading dataset: {e}")
    exit()

# 2️⃣ Transform: Data cleaning

# a) Fill missing numeric values with median
numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
for col in numeric_cols:
    median_value = df[col].median()
    df[col] = pd.to_numeric(df[col], errors='coerce').fillna(median_value)

# b) Fill missing categorical values with mode
categorical_cols = df.select_dtypes(include=['object']).columns
for col in categorical_cols:
    mode_value = df[col].mode()[0]
    df[col] = df[col].fillna(mode_value)

# c) Encode categorical columns using LabelEncoder
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le  # Save encoder if needed later

# d) Optional: Add certificates column if missing
if 'certificates' not in df.columns:
    print("ℹ️ Adding empty 'certificates' column")
    df['certificates'] = np.nan  # or fill with default value

# 3️⃣ Load: Save cleaned dataset
output_path = r"D:\finalyear_project\dataset\job_market_cleaned.csv"
try:
    df.to_csv(output_path, index=False)
    print(f"✅ Cleaned dataset saved at {output_path}")
except Exception as e:
    print(f"❌ Error saving cleaned dataset: {e}")

# 4️⃣ Optional: Quick summary
print("\nData types after transformation:")
print(df.dtypes)
print("\nFirst 5 rows of cleaned dataset:")
print(df.head())
