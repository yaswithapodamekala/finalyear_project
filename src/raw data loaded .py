# -----------------------------
# raw data loaded .py
# -----------------------------

import pandas as pd
import os

# 1️⃣ Define the dataset path
file_path = r"D:\finalyear_project\dataset\job_market_analytics_final_with_certificates.csv"

# 2️⃣ Check if the file exists before loading
if not os.path.exists(file_path):
    print(f"❌ Error: File not found at {file_path}")
else:
    try:
        # 3️⃣ Load the dataset
        df = pd.read_csv(file_path)
        print("✅ Dataset loaded successfully!")
        print(f"Shape: {df.shape}\n")  # Number of rows and columns

        # 4️⃣ Preview the first 5 rows
        print("Preview of dataset:")
        print(df.head(), "\n")

        # 5️⃣ Optional: Check column names
        print("Columns in the dataset:")
        print(df.columns.tolist())

    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
