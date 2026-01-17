import pandas as pd
import numpy as np
import os
import sys

# --------------------------
# CONFIGURATION
# --------------------------
RAW_DATA_PATH = r"D:\finalyear_project\dataset\job_market_analytics_final_with_certificates.csv"
CLEAN_DATA_PATH = r"D:\finalyear_project\dataset\job_market_analytics_cleaned.csv"
REPORTS_DIR = r"D:\finalyear_project\reports"

os.makedirs(REPORTS_DIR, exist_ok=True)

LOG_PATH = os.path.join(REPORTS_DIR, "data_cleaning_log.txt")

# --------------------------
# PIPELINE FUNCTIONS
# --------------------------

def load_data(path):
    """Load raw dataset"""
    try:
        df = pd.read_csv(path)
        return df
    except Exception as e:
        print("❌ Failed to load data:", e)
        sys.exit()


def handle_missing_values(df):
    """Fill missing values"""
    numeric_cols = df.select_dtypes(include=np.number).columns
    categorical_cols = df.select_dtypes(include='object').columns

    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
    df[categorical_cols] = df[categorical_cols].fillna(df[categorical_cols].mode().iloc[0])

    return df


def remove_duplicates(df):
    """Remove duplicate rows"""
    before = df.shape[0]
    df = df.drop_duplicates()
    after = df.shape[0]
    return df, before - after


def standardize_text(df):
    """Lowercase and strip text columns"""
    categorical_cols = df.select_dtypes(include='object').columns
    for col in categorical_cols:
        df[col] = df[col].astype(str).str.strip().str.lower()
    return df


def validate_data(df):
    """Basic validation checks"""
    issues = []

    if df.isnull().sum().sum() > 0:
        issues.append("Missing values still exist")

    if df.duplicated().sum() > 0:
        issues.append("Duplicate records still exist")

    return issues


def save_clean_data(df, path):
    df.to_csv(path, index=False)


# --------------------------
# PIPELINE EXECUTION
# --------------------------

with open(LOG_PATH, "w", encoding="utf-8") as log:

    log.write("DATA CLEANING PIPELINE LOG\n")
    log.write("=" * 50 + "\n\n")

    # Load
    df = load_data(RAW_DATA_PATH)
    log.write(f"Initial Shape: {df.shape}\n")

    # Missing values
    df = handle_missing_values(df)
    log.write("✔ Missing values handled\n")

    # Duplicates
    df, removed = remove_duplicates(df)
    log.write(f"✔ Duplicates removed: {removed}\n")

    # Text standardization
    df = standardize_text(df)
    log.write("✔ Text standardized\n")

    # Validation
    issues = validate_data(df)
    if issues:
        log.write("⚠ Validation Issues:\n")
        for issue in issues:
            log.write(f"- {issue}\n")
    else:
        log.write("✔ Data validation passed\n")

    # Save
    save_clean_data(df, CLEAN_DATA_PATH)
    log.write(f"\nCleaned dataset saved to:\n{CLEAN_DATA_PATH}\n")

print("✅ Data cleaning pipeline executed successfully!")
print(f"📄 Cleaning log saved at: {LOG_PATH}")
