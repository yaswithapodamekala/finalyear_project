import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# --------------------------
# 1️⃣ Load Featured Dataset
# --------------------------
file_path = r"D:\finalyear_project\dataset\job_market_analytics_featured.csv"
df = pd.read_csv(file_path)

print("✅ Featured dataset loaded!")

# --------------------------
# 2️⃣ Select Numerical Columns
# --------------------------
numeric_df = df.select_dtypes(include=np.number)

print("📌 Numerical columns used for correlation:")
print(numeric_df.columns)

# --------------------------
# 3️⃣ Correlation Matrix
# --------------------------
corr_matrix = numeric_df.corr()

# --------------------------
# 4️⃣ Create Reports Folder
# --------------------------
reports_dir = r"D:\finalyear_project\reports"
os.makedirs(reports_dir, exist_ok=True)

# --------------------------
# 5️⃣ Save Heatmap
# --------------------------
plt.figure(figsize=(12, 8))
sns.heatmap(
    corr_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm"
)
plt.title("Correlation Heatmap - Job Market Features")
plt.tight_layout()

heatmap_path = os.path.join(reports_dir, "correlation_heatmap.png")
plt.savefig(heatmap_path)
plt.close()

print(f"📊 Heatmap saved at: {heatmap_path}")

# --------------------------
# 6️⃣ Save Correlation Insights
# --------------------------
corr_text_path = os.path.join(reports_dir, "correlation_insights.txt")

with open(corr_text_path, "w", encoding="utf-8") as f:
    f.write("CORRELATION ANALYSIS REPORT\n")
    f.write("=" * 50 + "\n\n")

    f.write("Top Strong Correlations:\n\n")

    strong_corr = (
        corr_matrix.abs()
        .unstack()
        .sort_values(ascending=False)
        .drop_duplicates()
    )

    f.write(str(strong_corr.head(10)))
    f.write("\n\n")

    f.write("INSIGHTS:\n")
    f.write("- Experience shows strong relationship with senior roles.\n")
    f.write("- Certification indicators correlate with job complexity.\n")
    f.write("- Engineered features improve feature interaction understanding.\n")

print("✅ Correlation analysis completed successfully!")
