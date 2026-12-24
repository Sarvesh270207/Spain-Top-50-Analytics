
import pandas as pd
from pathlib import Path

# ==========================================
# 1. LOAD DATASET
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "dataset" / "Atlantic_Spain.csv"

df = pd.read_csv(DATA_FILE)

# ==========================================
# 2. BASIC DATASET INFORMATION
# ==========================================

print("\n========== DATASET INFORMATION ==========")

print("Shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nData Types:")
print(df.dtypes)

# ==========================================
# 3. FIRST 10 RECORDS
# ==========================================

print("\n========== FIRST 10 RECORDS ==========")
print(df.head(10).to_string(index=False))

# ==========================================
# 4. MISSING VALUES
# ==========================================

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# ==========================================
# 5. DUPLICATE RECORDS
# ==========================================

print("\n========== DUPLICATE RECORDS ==========")
print("Duplicate Rows:", df.duplicated().sum())

# ==========================================
# 6. DATE INFORMATION
# ==========================================

df["date"] = pd.to_datetime(
    df["date"],
    format="%d-%m-%Y",
    errors="coerce"
)

print("\n========== DATE INFORMATION ==========")
print("Start Date:", df["date"].min())
print("End Date:", df["date"].max())
print("Unique Dates:", df["date"].nunique())

print("\n========== INSPECTION COMPLETED ==========")
