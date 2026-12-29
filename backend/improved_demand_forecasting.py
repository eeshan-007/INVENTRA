
import os
import joblib
import pandas as pd
import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from xgboost import XGBRegressor


# ==========================================
# 1. LOAD DATA
# ==========================================

print("\n========== INVENTRA IMPROVED FORECASTING ==========\n")

df = pd.read_csv("data/processed/daily_product_demand.csv")
df["Date"] = pd.to_datetime(df["Date"])

selected = pd.read_csv(
    "data/processed/selected_products.csv"
)

selected_products = selected["StockCode"].astype(str).tolist()

df["StockCode"] = df["StockCode"].astype(str)

df = df[df["StockCode"].isin(selected_products)].copy()

print("Selected products:", df["StockCode"].nunique())


# ==========================================
# 2. CREATE COMPLETE DAILY HISTORY
# ==========================================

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
df["Daily_Revenue"] = df["Daily_Revenue"].fillna(0)
df["Transactions"] = df["Transactions"].fillna(0)


# ==========================================
# 3. FEATURE ENGINEERING
# ==========================================

df = df.sort_values(["StockCode", "Date"])

df["Day"] = df["Date"].dt.day
df["Month"] = df["Date"].dt.month
df["Weekday"] = df["Date"].dt.day_of_week

df["Lag_1"] = df.groupby("StockCode")["Daily_Demand"].shift(1)
df["Lag_7"] = df.groupby("StockCode")["Daily_Demand"].shift(7)
df["Lag_14"] = df.groupby("StockCode")["Daily_Demand"].shift(14)

df["Rolling_Mean_7"] = (
    df.groupby("StockCode")["Daily_Demand"]
    .transform(lambda x: x.shift(1).rolling(7).mean())
)

df["Rolling_Mean_14"] = (
    df.groupby("StockCode")["Daily_Demand"]
    .transform(lambda x: x.shift(1).rolling(14).mean())
)

df["Rolling_Std_7"] = (
    df.groupby("StockCode")["Daily_Demand"]
    .transform(lambda x: x.shift(1).rolling(7).std())
)

df = df.dropna().copy()


# ==========================================
# 4. ENCODE PRODUCTS
# ==========================================

from sklearn.preprocessing import LabelEncoder

encoder = LabelEncoder()

df["Product_ID"] = encoder.fit_transform(df["StockCode"])


features = [
    "Day",
    "Month",
    "Weekday",
    "Lag_1",
    "Lag_7",
    "Lag_14",
    "Rolling_Mean_7",
    "Rolling_Mean_14",
    "Rolling_Std_7",
    "Product_ID"
]

target = "Daily_Demand"


# ==========================================
# 5. CHRONOLOGICAL TRAIN-TEST SPLIT
# ==========================================

split_date = df["Date"].max() - pd.Timedelta(days=30)

train = df[df["Date"] <= split_date]
test = df[df["Date"] > split_date]

X_train = train[features]
y_train = train[target]

X_test = test[features]
y_test = test[target]

print("\nTraining records:", len(train))
print("Testing records:", len(test))


# ==========================================
# 6. TRAIN MODELS
# ==========================================

models = {

    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBRegressor(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1
    )
}


# ==========================================
# 7. MODEL EVALUATION
# ==========================================

results = []
trained_models = {}

for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    predictions = np.maximum(
        model.predict(X_test), 0
    )

    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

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

    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"WAPE: {wape:.2f}%")


# ==========================================
# 8. COMPARE MODELS
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values("WAPE")

print("\n========== MODEL COMPARISON ==========\n")
print(results_df.to_string(index=False))

best_model_name = results_df.iloc[0]["Model"]

best_model = trained_models[best_model_name]

print("\nBest Model:", best_model_name)


# ==========================================
# 9. SAVE MODEL AND RESULTS
# ==========================================

os.makedirs("models", exist_ok=True)

joblib.dump(
    best_model,
    "models/improved_best_demand_model.pkl"
)

joblib.dump(
    features,
    "models/improved_model_features.pkl"
)

joblib.dump(
    encoder,
    "models/improved_product_encoder.pkl"
)

results_df.to_csv(
    "models/improved_model_comparison.csv",
    index=False
)

print("\nImproved model and results saved successfully.")

print("\n========== FORECASTING COMPLETED ==========\n")
