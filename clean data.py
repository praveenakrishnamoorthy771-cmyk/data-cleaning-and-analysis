"""
clean_and_visualize.py
Data Cleaning & Visualization Project
-------------------------------------
Pipeline:
  1. Load raw dataset
  2. Inspect & profile data quality issues
  3. Clean: standardize text, handle duplicates, missing values, outliers
  4. Visualize key insights (dashboard of charts)
  5. Export cleaned dataset + summary report
"""
 
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
 
sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110
 
RAW_PATH = "/home/claude/project/raw_sales_data.csv"
CLEAN_PATH = "/home/claude/project/cleaned_sales_data.csv"
REPORT_PATH = "/home/claude/project/cleaning_report.txt"
DASHBOARD_PATH = "/home/claude/project/dashboard.png"
EXTRA_CHART_PATH = "/home/claude/project/outlier_analysis.png"
 
log_lines = []
 
 
def log(msg):
    print(msg)
    log_lines.append(msg)
 
 
# ----------------------------------------------------------------------
# 1. LOAD
# ----------------------------------------------------------------------
df = pd.read_csv(RAW_PATH, parse_dates=["OrderDate"])
log("=" * 60)
log("DATA CLEANING REPORT")
log("=" * 60)
log(f"\nInitial shape: {df.shape[0]} rows, {df.shape[1]} columns")
 
# ----------------------------------------------------------------------
# 2. INITIAL PROFILING
# ----------------------------------------------------------------------
log("\n--- Missing values (before cleaning) ---")
log(str(df.isna().sum()[df.isna().sum() > 0]))
 
n_dupes = df.duplicated(subset=["OrderID"]).sum()
log(f"\nDuplicate OrderIDs found: {n_dupes}")
 
# ----------------------------------------------------------------------
# 3. CLEANING
# ----------------------------------------------------------------------
 
# --- 3a. Remove exact/ID duplicates ---
before = len(df)
df = df.drop_duplicates(subset=["OrderID"], keep="first")
log(f"\nRemoved {before - len(df)} duplicate rows (by OrderID).")
 
# --- 3b. Standardize text columns ---
df["Region"] = df["Region"].astype(str).str.strip().str.title()
df["Region"] = df["Region"].replace("Nan", np.nan)
 
df["PaymentMethod"] = df["PaymentMethod"].astype(str).str.strip().str.title()
df["PaymentMethod"] = df["PaymentMethod"].replace("Nan", np.nan)
 
log("\nStandardized 'Region' and 'PaymentMethod' text (trimmed whitespace, fixed casing).")
log(f"Region categories now: {sorted(df['Region'].dropna().unique())}")
log(f"PaymentMethod categories now: {sorted(df['PaymentMethod'].dropna().unique())}")
 
# --- 3c. Handle invalid values (impossible ages) ---
invalid_age_mask = (df["CustomerAge"] < 10) | (df["CustomerAge"] > 100)
n_invalid_age = invalid_age_mask.sum()
df.loc[invalid_age_mask, "CustomerAge"] = np.nan
log(f"\nFlagged {n_invalid_age} impossible CustomerAge values (e.g. negative or >100) as missing.")
 
# --- 3d. Handle missing values ---
# Numeric: impute with median (robust to skew/outliers)
for col in ["UnitPrice", "CustomerAge"]:
    median_val = df[col].median()
    n_missing = df[col].isna().sum()
    df[col] = df[col].fillna(median_val)
    log(f"Filled {n_missing} missing '{col}' values with median ({median_val:.1f}).")
 
# Categorical: impute with mode
for col in ["Region", "PaymentMethod"]:
    mode_val = df[col].mode()[0]
    n_missing = df[col].isna().sum()
    df[col] = df[col].fillna(mode_val)
    log(f"Filled {n_missing} missing '{col}' values with mode ('{mode_val}').")
 
# Sales: recompute from Quantity * UnitPrice where missing (more reliable than imputing)
n_missing_sales = df["Sales"].isna().sum()
recompute_mask = df["Sales"].isna()
df.loc[recompute_mask, "Sales"] = (df.loc[recompute_mask, "Quantity"] * df.loc[recompute_mask, "UnitPrice"]).round(2)
log(f"Recomputed {n_missing_sales} missing 'Sales' values as Quantity x UnitPrice.")
 
# --- 3e. Outlier detection & treatment (IQR method on Sales) ---
Q1, Q3 = df["Sales"].quantile([0.25, 0.75])
IQR = Q3 - Q1
lower_bound, upper_bound = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
outlier_mask = (df["Sales"] < lower_bound) | (df["Sales"] > upper_bound)
n_outliers = outlier_mask.sum()
 
df["Sales_IsOutlier"] = outlier_mask  # keep flag rather than silently dropping
# Cap (winsorize) outliers instead of deleting rows, to preserve sample size
df["Sales_Capped"] = df["Sales"].clip(lower=lower_bound, upper=upper_bound)
 
log(f"\nOutlier detection (IQR method) on 'Sales':")
log(f"  Bounds: [{lower_bound:.2f}, {upper_bound:.2f}]")
log(f"  Outliers found: {n_outliers} ({n_outliers/len(df)*100:.1f}% of data)")
log("  Action: flagged in 'Sales_IsOutlier' and capped in 'Sales_Capped' (original 'Sales' preserved).")
 
# --- 3f. Final dtype / sanity pass ---
df["Quantity"] = df["Quantity"].astype(int)
df = df.sort_values("OrderDate").reset_index(drop=True)
 
log(f"\nFinal shape: {df.shape[0]} rows, {df.shape[1]} columns")
log("\n--- Missing values (after cleaning) ---")
remaining_na = df.isna().sum()
log(str(remaining_na[remaining_na > 0]) if remaining_na.sum() > 0 else "None remaining.")
 
df.to_csv(CLEAN_PATH, index=False)
log(f"\nCleaned dataset saved to: {CLEAN_PATH}")
 
# ----------------------------------------------------------------------
# 4. VISUALIZATION DASHBOARD
# ----------------------------------------------------------------------
df["Month"] = df["OrderDate"].dt.to_period("M").astype(str)
monthly_sales = df.groupby("Month")["Sales_Capped"].sum()
category_sales = df.groupby("Category")["Sales_Capped"].sum().sort_values(ascending=False)
region_sales = df.groupby("Region")["Sales_Capped"].sum().sort_values(ascending=False)
payment_counts = df["PaymentMethod"].value_counts()
 
fig = plt.figure(figsize=(16, 11))
fig.suptitle("Retail Sales — Cleaned Data Dashboard", fontsize=18, fontweight="bold", y=0.99)
gs = fig.add_gridspec(3, 2, hspace=0.45, wspace=0.3)
 
# 1. Monthly sales trend
ax1 = fig.add_subplot(gs[0, :])
ax1.plot(monthly_sales.index, monthly_sales.values, marker="o", color="#2563eb", linewidth=2)
ax1.set_title("Monthly Sales Trend (outlier-capped)", fontweight="bold")
ax1.set_ylabel("Total Sales ($)")
ax1.tick_params(axis="x", rotation=45)
ax1.fill_between(range(len(monthly_sales)), monthly_sales.values, alpha=0.1, color="#2563eb")
 
# 2. Sales by category
ax2 = fig.add_subplot(gs[1, 0])
sns.barplot(x=category_sales.values, y=category_sales.index, ax=ax2, palette="Blues_r")
ax2.set_title("Total Sales by Category", fontweight="bold")
ax2.set_xlabel("Total Sales ($)")
 
# 3. Sales by region
ax3 = fig.add_subplot(gs[1, 1])
sns.barplot(x=region_sales.index, y=region_sales.values, ax=ax3, palette="Greens_r")
ax3.set_title("Total Sales by Region", fontweight="bold")
ax3.set_ylabel("Total Sales ($)")
 
# 4. Payment method distribution
ax4 = fig.add_subplot(gs[2, 0])
ax4.pie(payment_counts.values, labels=payment_counts.index, autopct="%1.0f%%",
        colors=sns.color_palette("pastel"), startangle=90)
ax4.set_title("Payment Method Share", fontweight="bold")
 
# 5. Sales distribution (before vs after capping) to show outlier handling
ax5 = fig.add_subplot(gs[2, 1])
sns.kdeplot(df["Sales"], ax=ax5, label="Original (with outliers)", color="#ef4444", fill=True, alpha=0.2)
sns.kdeplot(df["Sales_Capped"], ax=ax5, label="Cleaned (capped)", color="#2563eb", fill=True, alpha=0.2)
ax5.set_title("Sales Distribution: Before vs After Outlier Treatment", fontweight="bold")
ax5.set_xlabel("Sales ($)")
ax5.legend(fontsize=8)
 
plt.savefig(DASHBOARD_PATH, bbox_inches="tight")
plt.close()
log(f"\nDashboard saved to: {DASHBOARD_PATH}")
 
# ----------------------------------------------------------------------
# 5. EXTRA CHART: Outlier / Age boxplots
# ----------------------------------------------------------------------
fig2, axes = plt.subplots(1, 2, figsize=(12, 5))
fig2.suptitle("Outlier Inspection", fontsize=14, fontweight="bold")
 
sns.boxplot(y=df["Sales"], ax=axes[0], color="#fca5a5")
axes[0].set_title("Sales — Raw (shows outliers)")
 
sns.boxplot(y=df["CustomerAge"], ax=axes[1], color="#93c5fd")
axes[1].set_title("Customer Age — After Cleaning")
 
plt.tight_layout()
plt.savefig(EXTRA_CHART_PATH, bbox_inches="tight")
plt.close()
log(f"Outlier analysis chart saved to: {EXTRA_CHART_PATH}")
 
# ----------------------------------------------------------------------
# Key findings summary
# ----------------------------------------------------------------------
log("\n" + "=" * 60)
log("KEY FINDINGS")
log("=" * 60)
log(f"Top category by sales: {category_sales.idxmax()} (${category_sales.max():,.0f})")
log(f"Top region by sales:   {region_sales.idxmax()} (${region_sales.max():,.0f})")
log(f"Most common payment method: {payment_counts.idxmax()} ({payment_counts.max()} orders)")
log(f"Average order value (capped): ${df['Sales_Capped'].mean():,.2f}")
log(f"Best month: {monthly_sales.idxmax()} (${monthly_sales.max():,.0f})")
 
with open(REPORT_PATH, "w") as f:
    f.write("\n".join(log_lines))
 
print(f"\nReport saved to: {REPORT_PATH}")
 