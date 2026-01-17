import pandas as pd
import numpy as np
import os

# --------------------------
# 1️⃣ Load Cleaned Dataset
# --------------------------
input_path = r"D:\finalyear_project\dataset\job_market_analytics_cleaned.csv"

df = pd.read_csv(input_path)
print("✅ Cleaned dataset loaded!")

print("📌 Available columns:")
print(df.columns)

# --------------------------
# 2️⃣ Feature Engineering
# --------------------------

# 🔹 Feature 1: Job Title Length
if 'job_title' in df.columns:
    df['job_title_length'] = df['job_title'].astype(str).apply(len)
else:
    df['job_title_length'] = 0

# 🔹 Feature 2: Certificate Presence (SAFE)
certificate_cols = [col for col in df.columns if 'cert' in col]

if certificate_cols:
    cert_col = certificate_cols[0]  # take first matching column
    df['certificate_flag'] = df[cert_col].apply(lambda x: 1 if x > 0 else 0)
else:
    df['certificate_flag'] = 0

# 🔹 Feature 3: Skill Count
skill_cols = [col for col in df.columns if 'skill' in col]

if skill_cols:
    skill_col = skill_cols[0]
    df['skill_count'] = df[skill_col].apply(lambda x: x if isinstance(x, (int, float)) else 1)
else:
    df['skill_count'] = 1

# 🔹 Feature 4: Experience Category
if 'experience' in df.columns:
    df['experience_category'] = pd.cut(
        df['experience'],
        bins=[0, 2, 5, 10, 30],
        labels=[0, 1, 2, 3]
    )
else:
    df['experience_category'] = 0

# 🔹 Feature 5: Senior Role Indicator
if 'experience' in df.columns:
    df['senior_role'] = df['experience'].apply(lambda x: 1 if x >= 5 else 0)
else:
    df['senior_role'] = 0

print("✅ Feature engineering completed successfully!")

# --------------------------
# 3️⃣ Save Featured Dataset
# --------------------------
output_path = r"D:\finalyear_project\dataset\job_market_analytics_featured.csv"
df.to_csv(output_path, index=False)

print(f"📁 Featured dataset saved at: {output_path}")

# --------------------------
# 4️⃣ Preview New Features
# --------------------------
print(
    df[
        [
            'job_title_length',
            'certificate_flag',
            'skill_count',
            'experience_category',
            'senior_role'
        ]
    ].head()
)
