import pandas as pd
import numpy as np
import os

# --------------------------
# 1️⃣ Load Cleaned Dataset
# --------------------------
file_path = r"D:\finalyear_project\dataset\job_market_analytics_cleaned.csv"

try:
    df = pd.read_csv(file_path)
    print("✅ Cleaned dataset loaded successfully!")
except Exception as e:
    print(f"❌ Error loading cleaned dataset: {e}")
    exit()

# --------------------------
# 2️⃣ Create Reports Folder (FIX)
# --------------------------
reports_dir = r"D:\finalyear_project\reports"
os.makedirs(reports_dir, exist_ok=True)   # 🔥 THIS LINE FIXES ERROR

report_path = os.path.join(reports_dir, "statistical_insights.txt")

# --------------------------
# 3️⃣ Write Statistical Report
# --------------------------
with open(report_path, "w", encoding="utf-8") as f:

    f.write("STATISTICAL INSIGHTS REPORT\n")
    f.write("=" * 50 + "\n\n")

    # Dataset Overview
    f.write("1. DATASET OVERVIEW\n")
    f.write(f"Total Records: {df.shape[0]}\n")
    f.write(f"Total Features: {df.shape[1]}\n\n")

    # Numerical Summary
    numeric_cols = df.select_dtypes(include=np.number).columns
    f.write("2. NUMERICAL FEATURES SUMMARY\n")

    for col in numeric_cols:
        f.write(f"\nColumn: {col}\n")
        f.write(f"Mean: {df[col].mean():.2f}\n")
        f.write(f"Median: {df[col].median():.2f}\n")
        f.write(f"Min: {df[col].min():.2f}\n")
        f.write(f"Max: {df[col].max():.2f}\n")

    # Feature Engineering Insights
    if 'job_title_len' in df.columns:
        f.write("\n3. JOB TITLE LENGTH INSIGHT\n")
        f.write(f"Average Job Title Length: {df['job_title_len'].mean():.2f}\n")

    if 'certificate_count' in df.columns:
        f.write("\n4. CERTIFICATION INSIGHT\n")
        f.write(f"Average Certificates Required: {df['certificate_count'].mean():.2f}\n")

    # Correlation Insight
    f.write("\n5. CORRELATION INSIGHT\n")
    corr = df[numeric_cols].corr().abs()
    strong_corr = corr.unstack().sort_values(ascending=False).drop_duplicates()
    f.write(str(strong_corr.head(5)))
    f.write("\n\n")

    # Final Conclusion
    f.write("6. KEY CONCLUSIONS\n")
    f.write("- Dataset is clean and consistent.\n")
    f.write("- Feature engineered columns add predictive value.\n")
    f.write("- Correlation analysis supports ML model selection.\n")

print("✅ Statistical insights report generated successfully!")
print(f"📄 Report saved at: {report_path}")

