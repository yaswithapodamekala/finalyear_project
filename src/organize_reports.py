import os
import shutil

base_reports = r"D:\finalyear_project\reports"

# Subfolders
figures_dir = os.path.join(base_reports, "figures")
insights_dir = os.path.join(base_reports, "insights")

# Create folders
os.makedirs(figures_dir, exist_ok=True)
os.makedirs(insights_dir, exist_ok=True)

# Files mapping
files_map = {
    "correlation_heatmap.png": figures_dir,
    "statistical_insights.txt": insights_dir,
    "correlation_insights.txt": insights_dir
}

# Move files
for file_name, target_dir in files_map.items():
    src = os.path.join(base_reports, file_name)
    dst = os.path.join(target_dir, file_name)

    if os.path.exists(src):
        shutil.move(src, dst)
        print(f"✅ Moved {file_name} → {target_dir}")
    else:
        print(f"⚠️ File not found: {file_name}")

print("🎯 Reports folder organized successfully!")
