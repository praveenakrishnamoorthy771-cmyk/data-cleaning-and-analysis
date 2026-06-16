"""
generate_data.py
Generates a realistic, messy 'raw' retail sales dataset to use for the
Data Cleaning & Visualization project. Introduces missing values,
duplicates, outliers, and inconsistent formatting on purpose.
"""
 
import numpy as np
import pandas as pd
 
np.random.seed(42)
 
n = 1000
 
regions = ["North", "South", "East", "West", "north", "SOUTH", " East "]
categories = ["Electronics", "Clothing", "Grocery", "Furniture", "Toys"]
payment_methods = ["Credit Card", "Cash", "UPI", "Debit Card", "credit card", "CASH"]
 
dates = pd.date_range("2024-01-01", "2024-12-31", periods=n)
 
df = pd.DataFrame({
    "OrderID": np.arange(1001, 1001 + n),
    "OrderDate": dates,
    "Region": np.random.choice(regions, n),
    "Category": np.random.choice(categories, n),
    "Quantity": np.random.randint(1, 15, n),
    "UnitPrice": np.round(np.random.uniform(5, 500, n), 2),
    "PaymentMethod": np.random.choice(payment_methods, n),
    "CustomerAge": np.random.randint(18, 70, n),
})
 
df["Sales"] = (df["Quantity"] * df["UnitPrice"]).round(2)
 
# Inject missing values
for col in ["UnitPrice", "Region", "CustomerAge", "PaymentMethod", "Sales"]:
    missing_idx = np.random.choice(df.index, size=int(n * 0.04), replace=False)
    df.loc[missing_idx, col] = np.nan
 
# Inject outliers
outlier_idx = np.random.choice(df.index, size=8, replace=False)
df.loc[outlier_idx, "Sales"] = df.loc[outlier_idx, "Sales"] * np.random.uniform(15, 30)
 
age_outlier_idx = np.random.choice(df.index, size=5, replace=False)
df.loc[age_outlier_idx, "CustomerAge"] = np.random.choice([150, -5, 200], 5)
 
# Inject duplicate rows
dup_rows = df.sample(20, random_state=1)
df = pd.concat([df, dup_rows], ignore_index=True)
 
# Shuffle
df = df.sample(frac=1, random_state=7).reset_index(drop=True)
 
df.to_csv("/home/claude/project/raw_sales_data.csv", index=False)
print(f"Generated {len(df)} rows -> raw_sales_data.csv")
print(df.isna().sum())