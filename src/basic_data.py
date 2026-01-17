import pandas as pd
import numpy as np
import os
import sys

# --------------------------
# 1️⃣ Load Dataset (FEATURED or CLEANED)
# --------------------------
file_path = r"D:\finalyear_project\dataset\job_market_analytics_featured.csv"

try:
    df = pd.read_csv(file_path)
    print("✅ Dataset loaded successfully!")
except Exception as e:
    print(f"❌ Error loading dataset: {e}")
    sys.exit()

# --------------------------
# 2️⃣ Create Reports Folder
# --------------------------
reports_dir = r"D:\finalyear_project\reports"
os.makedirs(reports_dir, exist_ok=True)

summary_path = os.path.join(reports_dir, "basic_data_summary.txt")

# --------------------------
# 3️⃣ Generate Basic Summary
# --------------------------
with open(summary_path, "w", encoding="utf-8") as f:

    f.write("BASIC DATA SUMMARY REPORT\n")
    f.write("=" * 50 + "\n\n")

    # Dataset Shape
    f.write("1. DATASET SHAPE\n")
    f.write(f"Rows (Records): {df.shape[0]}\n")
    f.write(f"Columns (Features): {df.shape[1]}\n\n")

    # Column Names
    f.write("2. COLUMN NAMES\n")
    for col in df.columns:
        f.write(f"- {col}\n")
    f.write("\n")

    # Data Types
    f.write("3. DATA TYPES\n")
    f.write(str(df.dtypes))
    f.write("\n\n")

    # Missing Values
    f.write("4. MISSING VALUES COUNT\n")
    f.write(str(df.isnull().sum()))
    f.write("\n\n")

    # Duplicate Rows
    f.write("5. DUPLICATE RECORDS\n")
    f.write(f"Number of duplicate rows: {df.duplicated().sum()}\n\n")

    # Statistical Summary
    f.write("6. STATISTICAL SUMMARY (NUMERICAL FEATURES)\n")
    f.write(str(df.describe()))
    f.write("\n\n")

    # Categorical Summary (if any)
    categorical_cols = df.select_dtypes(include='object').columns
    if len(categorical_cols) > 0:
        f.write("7. CATEGORICAL FEATURES SUMMARY\n")
        f.write(str(df.describe(include='object')))
        f.write("\n\n")

    # Final Note
    f.write("8. SUMMARY NOTE\n")
    f.write(
        "The dataset has been successfully loaded and summarized. "
        "Basic structure, missing values, duplicates, and statistical "
        "properties have been analyzed, making the data ready for further EDA and modeling."
    )

print("✅ Basic data summary generated successfully!")
print(f"📄 Saved at: {summary_path}")
