import pandas as pd
import numpy as np
import os
import sys

# --------------------------
# 1️⃣ Load Dataset
# --------------------------
input_path = r"D:\finalyear_project\dataset\job_market_analytics_final_with_certificates.csv"

try:
    df = pd.read_csv(input_path)
    print("✅ Dataset loaded successfully!")
except Exception as e:
    print(f"❌ Error loading dataset: {e}")
    sys.exit()

# --------------------------
# 2️⃣ Create Reports Folder
# --------------------------
reports_dir = r"D:\finalyear_project\reports"
os.makedirs(reports_dir, exist_ok=True)

report_path = os.path.join(reports_dir, "missing_values_report.txt")

# --------------------------
# 3️⃣ Missing Values Analysis (Before)
# --------------------------
missing_before = df.isnull().sum()

# --------------------------
# 4️⃣ Handle Missing Values
# --------------------------
numeric_cols = df.select_dtypes(include=np.number).columns
categorical_cols = df.select_dtypes(include='object').columns

# Fill numeric columns with median
for col in numeric_cols:
    median_value = df[col].median()
    df[col] = df[col].fillna(median_value)

# Fill categorical columns with mode
for col in categorical_cols:
    mode_value = df[col].mode()[0]
    df[col] = df[col].fillna(mode_value)

# --------------------------
# 5️⃣ Missing Values Analysis (After)
# --------------------------
missing_after = df.isnull().sum()

# --------------------------
# 6️⃣ Save Cleaned Dataset
# --------------------------
output_path = r"D:\finalyear_project\dataset\job_market_analytics_no_missing.csv"
df.to_csv(output_path, index=False)

# --------------------------
# 7️⃣ Write Report
# --------------------------
with open(report_path, "w", encoding="utf-8") as f:
    f.write("MISSING VALUES HANDLING REPORT\n")
    f.write("=" * 50 + "\n\n")

    f.write("1. MISSING VALUES BEFORE HANDLING\n")
    f.write(str(missing_before[missing_before > 0]))
    f.write("\n\n")

    f.write("2. HANDLING STRATEGY\n")
    f.write("- Numerical columns filled with MEDIAN\n")
    f.write("- Categorical columns filled with MODE\n\n")

    f.write("3. MISSING VALUES AFTER HANDLING\n")
    f.write(str(missing_after[missing_after > 0]))
    f.write("\n\n")

    f.write("4. CONCLUSION\n")
    f.write("All missing values have been handled appropriately without data loss.\n")

print("✅ Missing values handled successfully!")
print(f"📄 Report saved at: {report_path}")
print(f"📁 Clean dataset saved at: {output_path}")
