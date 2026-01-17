import pandas as pd
import numpy as np
import os
import sys
import re

# --------------------------
# 1️⃣ Load Dataset
# --------------------------
input_path = r"D:\finalyear_project\dataset\job_market_analytics_no_missing.csv"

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

log_path = os.path.join(reports_dir, "datatype_conversion_log.txt")

conversion_log = []

# --------------------------
# 3️⃣ Helper Function for Salary
# --------------------------
def parse_salary(value):
    """
    Converts salary ranges like '3-17 LPA' into numeric average value
    """
    if isinstance(value, str):
        numbers = re.findall(r"\d+", value)
        if len(numbers) >= 2:
            return (float(numbers[0]) + float(numbers[1])) / 2
        elif len(numbers) == 1:
            return float(numbers[0])
    return np.nan

# --------------------------
# 4️⃣ Data Type Conversion
# --------------------------
for col in df.columns:
    col_lower = col.lower()

    # Experience → int
    if 'experience' in col_lower:
        old = df[col].dtype
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(int)
        conversion_log.append(f"{col}: {old} → int")

    # Salary → numeric (LPA average)
    elif 'salary' in col_lower:
        old = df[col].dtype
        df[col] = df[col].apply(parse_salary)
        median_salary = df[col].median()
        df[col] = df[col].fillna(median_salary)
        conversion_log.append(f"{col}: {old} → float (LPA avg)")

    # Date → datetime
    elif 'date' in col_lower:
        old = df[col].dtype
        df[col] = pd.to_datetime(df[col], errors='coerce')
        conversion_log.append(f"{col}: {old} → datetime")

# --------------------------
# 5️⃣ Save Converted Dataset
# --------------------------
output_path = r"D:\finalyear_project\dataset\job_market_analytics_typed.csv"
df.to_csv(output_path, index=False)

# --------------------------
# 6️⃣ Write Log
# --------------------------
with open(log_path, "w", encoding="utf-8") as f:
    f.write("DATA TYPE CONVERSION LOG\n")
    f.write("=" * 50 + "\n\n")
    for line in conversion_log:
        f.write(line + "\n")

print("✅ Data type conversion completed successfully!")
print(f"📁 Typed dataset saved at: {output_path}")
print(f"📄 Log saved at: {log_path}")
