import pandas as pd

df = pd.read_csv(
    "data/processed/daily_product_demand.csv"
)

df["Date"] = pd.to_datetime(df["Date"])

# Select the same top 20 products by total demand
top_products = (
    df.groupby("StockCode")["Daily_Demand"]
    .sum()
    .nlargest(20)
    .index
)

top_data = df[df["StockCode"].isin(top_products)]

# Analyse product demand patterns
summary = top_data.groupby("StockCode").agg(
    Total_Demand=("Daily_Demand", "sum"),
    Active_Days=("Date", "nunique"),
    Average_Daily_Demand=("Daily_Demand", "mean"),
    Maximum_Daily_Demand=("Daily_Demand", "max")
)

summary["Peak_Demand_Share"] = (
    summary["Maximum_Daily_Demand"]
    / summary["Total_Demand"]
) * 100

summary = summary.sort_values(
    "Active_Days", ascending=True
)

print("\n========== PRODUCT FREQUENCY ANALYSIS ==========\n")

print(summary.round(2).to_string())

print("\n========== ANALYSIS COMPLETED ==========")