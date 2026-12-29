import pandas as pd
import numpy as np
import joblib

from sklearn.metrics import mean_absolute_error, mean_squared_error

print("\n========== INVENTRA BASELINE COMPARISON ==========\n")

# Load data
df = pd.read_csv("data/processed/daily_product_demand.csv")
df["Date"] = pd.to_datetime(df["Date"])
df["StockCode"] = df["StockCode"].astype(str)

selected = pd.read_csv("data/processed/selected_products.csv")
selected_products = selected["StockCode"].astype(str).tolist()

df = df[df["StockCode"].isin(selected_products)].copy()

# Create complete daily history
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

df["Daily_Demand"] = df["Daily_Demand"].fillna(0)

df = df.sort_values(["StockCode", "Date"])

# Generate all features required by the trained model
df = df.sort_values(["StockCode", "Date"])

grouped = df.groupby("StockCode")["Daily_Demand"]

df["Day"] = df["Date"].dt.day
df["Month"] = df["Date"].dt.month
df["Weekday"] = df["Date"].dt.day_of_week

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

# Load trained Linear Regression model
model = joblib.load("models/improved_best_demand_model.pkl")
features = joblib.load("models/improved_model_features.pkl")
encoder = joblib.load("models/improved_product_encoder.pkl")

df["Product_ID"] = encoder.transform(df["StockCode"])

# Recreate test split
split_date = df["Date"].max() - pd.Timedelta(days=30)

test = df[df["Date"] > split_date].copy()

actual = test["Daily_Demand"]

# Generate predictions
test["Linear_Regression"] = np.maximum(
    model.predict(test[features]), 0
)

test["Last_Day"] = test["Lag_1"]

test["Seasonal_Naive"] = test["Lag_7"]

test["Moving_Average"] = test["Rolling_Mean_7"]

# Evaluate all methods
prediction_columns = [
    "Linear_Regression",
    "Last_Day",
    "Seasonal_Naive",
    "Moving_Average"
]

results = []

for name in prediction_columns:

    pred = test[name]

    mae = mean_absolute_error(actual, pred)

    rmse = np.sqrt(
        mean_squared_error(actual, pred)
    )

    wape = (
        np.abs(actual - pred).sum()
        / actual.sum()
    ) * 100

    results.append({
        "Method": name,
        "MAE": mae,
        "RMSE": rmse,
        "WAPE": wape
    })

results_df = pd.DataFrame(results)

results_df = results_df.sort_values("WAPE")

print("\nBASELINE MODEL COMPARISON")
print("----------------------------------")

print(results_df.round(2).to_string(index=False))

print("\nBest forecasting method:",
      results_df.iloc[0]["Method"])

results_df.to_csv(
    "models/baseline_comparison.csv",
    index=False
)

print("\nResults saved successfully.")

print("\n========== COMPARISON COMPLETED ==========\n")