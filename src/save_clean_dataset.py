import pandas as pd
import numpy as np
import os
import sys

# --------------------------
# 1️⃣ Load RAW Dataset
# --------------------------
raw_path = r"D:\finalyear_project\dataset\job_market_analytics_final_with_certificates.csv"

try:
    df = pd.read_csv(raw_path)
    print("✅ Raw dataset loaded!")
except Exception as e:
    print(f"❌ Error loading raw dataset: {e}")
    sys.exit()

# --------------------------
# 2️⃣ Basic Cleaning
# --------------------------

# Handle missing values
numeric_cols = df.select_dtypes(include=np.number).columns
categorical_cols = df.select_dtypes(include='object').columns

df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
df[categorical_cols] = df[categorical_cols].fillna(df[categorical_cols].mode().iloc[0])

# Remove duplicates
df = df.drop_duplicates()

# Standardize text
for col in categorical_cols:
    df[col] = df[col].astype(str).str.strip().str.lower()

print("✅ Data cleaned successfully!")

# --------------------------
# 3️⃣ Save CLEAN Dataset Separately
# --------------------------
clean_path = r"D:\finalyear_project\dataset\job_market_analytics_cleaned.csv"
df.to_csv(clean_path, index=False)

# --------------------------
# 4️⃣ Save Log Report
# --------------------------
reports_dir = r"D:\finalyear_project\reports"
os.makedirs(reports_dir, exist_ok=True)

log_path = os.path.join(reports_dir, "clean_data_saved_log.txt")

with open(log_path, "w", encoding="utf-8") as f:
    f.write("CLEAN DATASET SAVED SUCCESSFULLY\n")
    f.write("=" * 50 + "\n")
    f.write(f"Raw Dataset Path:\n{raw_path}\n\n")
    f.write(f"Clean Dataset Path:\n{clean_path}\n\n")
    f.write("Cleaning Steps Applied:\n")
    f.write("- Missing values handled\n")
    f.write("- Duplicate records removed\n")
    f.write("- Text standardized\n")

print("📁 Clean dataset saved separately!")
print(f"📄 Log saved at: {log_path}")
