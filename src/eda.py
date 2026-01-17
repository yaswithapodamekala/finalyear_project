# -----------------------------
# eda_job_market.py
# -----------------------------

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# 1️⃣ Load cleaned dataset
file_path = r"D:\finalyear_project\dataset\job_market_cleaned.csv"

if not os.path.exists(file_path):
    print(f"❌ Error: File not found at {file_path}")
    exit()

try:
    df = pd.read_csv(file_path)
    print("✅ Cleaned dataset loaded successfully!")
    print(f"Shape: {df.shape}\n")
except Exception as e:
    print(f"❌ Error loading dataset: {e}")
    exit()

# 2️⃣ Quick overview
print("Columns in dataset:")
print(df.columns.tolist(), "\n")

print("Data types:")
print(df.dtypes, "\n")

print("First 5 rows:")
print(df.head(), "\n")

# 3️⃣ Missing values check
print("Missing values per column:")
print(df.isnull().sum(), "\n")

# 4️⃣ Summary statistics

# Numeric columns
numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
print("Numeric column statistics:")
print(df[numeric_cols].describe(), "\n")

# Categorical columns
categorical_cols = df.select_dtypes(include=['object']).columns
if len(categorical_cols) > 0:
    print("Categorical column statistics:")
    print(df[categorical_cols].describe(), "\n")
else:
    print("No categorical columns left (all encoded).")

# 5️⃣ Visualization

# a) Distribution of numeric columns
for col in numeric_cols:
    plt.figure(figsize=(6,4))
    sns.histplot(df[col], kde=True, bins=30)
    plt.title(f"Distribution of {col}")
    plt.show()

# b) Count plots for categorical columns (if any)
for col in categorical_cols:
    plt.figure(figsize=(6,4))
    sns.countplot(data=df, x=col)
    plt.title(f"Count plot of {col}")
    plt.xticks(rotation=45)
    plt.show()

# c) Correlation heatmap for numeric columns
if len(numeric_cols) > 1:
    plt.figure(figsize=(10,8))
    corr = df[numeric_cols].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm")
    plt.title("Correlation Heatmap")
    plt.show()

# 6️⃣ Optional: Pairplot for selected numeric columns
if len(numeric_cols) > 1 and len(numeric_cols) <= 10:
    sns.pairplot(df[numeric_cols])
    plt.show()
