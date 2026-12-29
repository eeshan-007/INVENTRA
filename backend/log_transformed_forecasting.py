import os
import joblib
import pandas as pd
import numpy as np

from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

print("\n========== INVENTRA LOG TRANSFORM EXPERIMENT ==========\n")

# 1. Load data
df = pd.read_csv("data/processed/daily_product_demand.csv")
df["Date"] = pd.to_datetime(df["Date"])
df["StockCode"] = df["StockCode"].astype(str)

selected = pd.read_csv("data/processed/selected_products.csv")
products = selected["StockCode"].astype(str).tolist()

df = df[df["StockCode"].isin(products)].copy()

# 2. Complete daily history
dates = pd.date_range(df["Date"].min(), df["Date"].max(), freq="D")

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

# 3. Original features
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

# 4. Chronological split
split_date = df["Date"].max() - pd.Timedelta(days=30)

train = df[df["Date"] <= split_date]
test = df[df["Date"] > split_date]

X_train = train[features]
X_test = test[features]

y_train = train["Daily_Demand"]
y_test = test["Daily_Demand"]

print("Training records:", len(train))
print("Testing records:", len(test))

# 5. Models
models = {
    "Standard Linear Regression": LinearRegression(),
    "Log Linear Regression": LinearRegression(),
    "Standard Random Forest": RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ),
    "Log Random Forest": RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
}

results = []
trained_models = {}

# 6. Train and evaluate
for name, model in models.items():

    print("\nTraining:", name)

    if name.startswith("Log"):
        model.fit(X_train, np.log1p(y_train))
        predictions = np.expm1(model.predict(X_test))
    else:
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

    predictions = np.maximum(predictions, 0)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    wape = (
        np.abs(y_test - predictions).sum()
        / y_test.sum()
    ) * 100

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "WAPE": wape
    })

    trained_models[name] = model

    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("WAPE:", round(wape, 2), "%")

# 7. Comparison
results_df = pd.DataFrame(results).sort_values("WAPE")

print("\n========== LOG TRANSFORM COMPARISON ==========\n")
print(results_df.round(2).to_string(index=False))

best_name = results_df.iloc[0]["Model"]

print("\nBEST MODEL:", best_name)

# 8. Save results
os.makedirs("models", exist_ok=True)

joblib.dump(
    trained_models[best_name],
    "models/log_best_demand_model.pkl"
)

joblib.dump(
    features,
    "models/log_model_features.pkl"
)

joblib.dump(
    encoder,
    "models/log_product_encoder.pkl"
)

results_df.to_csv(
    "models/log_model_comparison.csv",
    index=False
)

print("\nResults saved successfully.")
print("\n========== EXPERIMENT COMPLETED ==========\n")