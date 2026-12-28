import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load the dataset file
df = pd.read_csv("online_shoppers_intention.csv")

# Make sure column names have no extra spaces and Revenue is 1 (buy) or 0 (no buy)
df.columns = df.columns.str.strip()
df["Revenue"] = (
    df["Revenue"].astype(str).str.strip().str.lower().isin(["true", "1"]).astype(int)
)

# 2. Print basic facts about the data
print("=== BASIC FACTS ===")
print(f"Total visitor sessions : {len(df)}")
print(f"Total columns          : {df.shape[1]}")
print(f"Missing/blank cells    : {df.isna().sum().sum()}")
print(f"Exact duplicate rows   : {df.duplicated().sum()}")

print("\n=== BUYERS VS NON-BUYERS ===")
counts = df["Revenue"].value_counts()
print(f"Did NOT buy (0): {counts.get(0, 0)}")
print(f"DID buy     (1): {counts.get(1, 0)}")
print(f"Purchase rate  : {df['Revenue'].mean() * 100:.1f}%")

# 3. Chart 1: Bar chart of buyers vs non-buyers
plt.figure(figsize=(6, 4))
plt.bar(
    ["No Purchase", "Purchase"],
    [counts.get(0, 0), counts.get(1, 0)],
    color=["#94a3b8", "#0f766e"],
)
plt.title("Total Sessions: No Purchase vs Purchase")
plt.ylabel("Number of Sessions")
plt.tight_layout()
plt.savefig("chart_buyers.png")
plt.close()

# 4. Chart 2: Purchase rate by month
month_order = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
available_months = [m for m in month_order if m in df["Month"].unique()]
monthly_rate = df.groupby("Month")["Revenue"].mean().reindex(available_months) * 100

plt.figure(figsize=(8, 4))
sns.barplot(x=monthly_rate.index, y=monthly_rate.values, color="#2563eb")
plt.title("Purchase Rate by Month (%)")
plt.ylabel("Percent of Visitors Who Bought")
plt.xlabel("Month")
plt.tight_layout()
plt.savefig("chart_monthly.png")
plt.close()

print("\nDone! Check your folder for chart_buyers.png and chart_monthly.png.")