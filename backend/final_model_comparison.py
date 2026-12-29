import os
import pandas as pd
import numpy as np

from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

print("\n========== INVENTRA FINAL MODEL COMPARISON ==========\n")

# 1. Load data
df = pd.read_csv("data/processed/daily_product_demand.csv")

df["Date"] = pd.to_datetime(df["Date"])
df["StockCode"] = df["StockCode"].astype(str)

selected = pd.read_csv("data/processed/selected_products.csv")

products = selected["StockCode"].astype(str).tolist()

df = df[df["StockCode"].isin(products)].copy()

# 2. Create complete daily history
dates = pd.date_range(
    df["Date"].min(),
    df["Date"].max(),
    freq="D"
)

index = pd.MultiIndex.from_product(
    [sorted(df["StockCode"].unique()), dates],
    names=["StockCode", "Date"]
)

df = (
    df.set_index(["StockCode", "Date"])
    .reindex(index)
    .reset_index()
)

df["Daily_Demand"] = df["Daily_Demand"].fillna(0)

df = df.sort_values(["StockCode", "Date"])

# 3. Feature engineering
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

encoder = LabelEncoder()

df["Product_ID"] = encoder.fit_transform(df["StockCode"])

features = [
    "Day", "Month", "Weekday",
    "Lag_1", "Lag_7", "Lag_14",
    "Rolling_Mean_7", "Rolling_Mean_14",
    "Rolling_Std_7", "Product_ID"
]

df = df.dropna(subset=features).copy()

# 4. Common chronological split
split_date = df["Date"].max() - pd.Timedelta(days=30)

train = df[df["Date"] <= split_date].copy()
test = df[df["Date"] > split_date].copy()

X_train = train[features]
X_test = test[features]

y_train = train["Daily_Demand"]
y_test = test["Daily_Demand"]

print("Training records:", len(train))
print("Testing records:", len(test))

# 5. Train both candidates
linear = LinearRegression()

linear.fit(X_train, y_train)

linear_predictions = np.maximum(
    linear.predict(X_test), 0
)

log_rf = RandomForestRegressor(
    n_estimators=200,
    max_depth=12,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

log_rf.fit(X_train, np.log1p(y_train))

log_rf_predictions = np.maximum(
    np.expm1(log_rf.predict(X_test)), 0
)

# 6. Build product-level results
test["Linear_Prediction"] = linear_predictions
test["Log_RF_Prediction"] = log_rf_predictions

test["Linear_Error"] = abs(
    test["Daily_Demand"] - test["Linear_Prediction"]
)

test["Log_RF_Error"] = abs(
    test["Daily_Demand"] - test["Log_RF_Prediction"]
)

results = []

for product, group in test.groupby("StockCode"):

    actual = group["Daily_Demand"].sum()

    linear_error = group["Linear_Error"].sum()
    log_rf_error = group["Log_RF_Error"].sum()

    linear_wape = (
        linear_error / actual * 100
        if actual > 0 else np.nan
    )

    log_rf_wape = (
        log_rf_error / actual * 100
        if actual > 0 else np.nan
    )

    results.append({
        "StockCode": product,
        "Actual_Demand": actual,
        "Linear_WAPE": linear_wape,
        "Log_RF_WAPE": log_rf_wape,
        "Linear_MAE": group["Linear_Error"].mean(),
        "Log_RF_MAE": group["Log_RF_Error"].mean()
    })

results_df = pd.DataFrame(results)

results_df["Better_Model"] = np.where(
    results_df["Linear_WAPE"] <
    results_df["Log_RF_WAPE"],
    "Linear Regression",
    "Log Random Forest"
)

print("\nPRODUCT-LEVEL COMPARISON")
print("----------------------------------")

print(results_df.round(2).to_string(index=False))

print("\nMODEL WINS")
print("----------------------------------")

print(results_df["Better_Model"].value_counts())

# 7. Overall comparison on identical test rows
for name, predictions in [
    ("Linear Regression", linear_predictions),
    ("Log Random Forest", log_rf_predictions)
]:

    wape = (
        np.abs(y_test.to_numpy() - predictions).sum()
        / y_test.sum()
    ) * 100

    mae = mean_absolute_error(y_test, predictions)

    print(f"\n{name}")
    print("MAE:", round(mae, 2))
    print("WAPE:", round(wape, 2), "%")

# 8. Save results
os.makedirs("models", exist_ok=True)

results_df.to_csv(
    "models/final_product_comparison.csv",
    index=False
)

print("\nResults saved successfully.")

print("\n========== COMPARISON COMPLETED ==========\n")