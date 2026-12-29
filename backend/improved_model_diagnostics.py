import pandas as pd
import numpy as np
import joblib

print("\n========== INVENTRA MODEL DIAGNOSTICS ==========\n")

# 1. Load data
df = pd.read_csv("data/processed/daily_product_demand.csv")
df["Date"] = pd.to_datetime(df["Date"])
df["StockCode"] = df["StockCode"].astype(str)

selected = pd.read_csv("data/processed/selected_products.csv")
selected_products = selected["StockCode"].astype(str).tolist()

df = df[df["StockCode"].isin(selected_products)].copy()

# 2. Recreate complete daily product histories
all_dates = pd.date_range(
    df["Date"].min(),
    df["Date"].max(),
    freq="D"
)

products = df["StockCode"].unique()

full_index = pd.MultiIndex.from_product(
    [products, all_dates],
    names=["StockCode", "Date"]
)

df = (
    df.set_index(["StockCode", "Date"])
    .reindex(full_index)
    .reset_index()
)

for col in ["Daily_Demand", "Daily_Revenue", "Transactions"]:
    df[col] = df[col].fillna(0)

df = df.sort_values(["StockCode", "Date"])

# 3. Recreate forecasting features
df["Day"] = df["Date"].dt.day
df["Month"] = df["Date"].dt.month
df["Weekday"] = df["Date"].dt.day_of_week

grouped = df.groupby("StockCode")["Daily_Demand"]

df["Lag_1"] = grouped.shift(1)
df["Lag_7"] = grouped.shift(7)
df["Lag_14"] = grouped.shift(14)

df["Rolling_Mean_7"] = grouped.transform(
    lambda x: x.shift(1).rolling(7).mean()
)

df["Rolling_Mean_14"] = grouped.transform(
    lambda x: x.shift(1).rolling(14).mean()
)

df["Rolling_Std_7"] = grouped.transform(
    lambda x: x.shift(1).rolling(7).std()
)

df = df.dropna().copy()

# 4. Load saved model, features and encoder
model = joblib.load("models/improved_best_demand_model.pkl")
features = joblib.load("models/improved_model_features.pkl")
encoder = joblib.load("models/improved_product_encoder.pkl")

df["Product_ID"] = encoder.transform(df["StockCode"])

# 5. Recreate original test split
split_date = df["Date"].max() - pd.Timedelta(days=30)

test = df[df["Date"] > split_date].copy()

# 6. Generate predictions
X_test = test[features]

test["Prediction"] = np.maximum(
    model.predict(X_test), 0
)

test["Absolute_Error"] = abs(
    test["Daily_Demand"] - test["Prediction"]
)

# 7. Product-level evaluation
results = test.groupby("StockCode").agg(
    Actual_Demand=("Daily_Demand", "sum"),
    Predicted_Demand=("Prediction", "sum"),
    MAE=("Absolute_Error", "mean"),
    Total_Error=("Absolute_Error", "sum")
)

results["WAPE"] = (
    results["Total_Error"]
    / results["Actual_Demand"].replace(0, np.nan)
) * 100

results["Demand_Bias"] = (
    results["Predicted_Demand"]
    - results["Actual_Demand"]
)

results = results.sort_values("WAPE", ascending=False)

print("PRODUCT-LEVEL PERFORMANCE")
print("----------------------------------")
print(results.round(2).to_string())

# 8. Overall performance
overall_wape = (
    test["Absolute_Error"].sum()
    / test["Daily_Demand"].sum()
) * 100

print("\nOVERALL WAPE:", round(overall_wape, 2), "%")

# 9. Best and worst products
print("\nTOP 5 HARDEST PRODUCTS TO FORECAST")
print("----------------------------------")
print(results.head(5).round(2).to_string())

print("\nTOP 5 BEST PRODUCTS TO FORECAST")
print("----------------------------------")
print(
    results[results["Actual_Demand"] > 0]
    .sort_values("WAPE")
    .head(5)
    .round(2)
    .to_string()
)

# 10. Save results
results.to_csv(
    "models/improved_product_diagnostics.csv"
)

print("\nResults saved to models/improved_product_diagnostics.csv")

print("\n========== DIAGNOSTICS COMPLETED ==========\n")