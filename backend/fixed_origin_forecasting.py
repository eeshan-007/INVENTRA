
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


print("\n========== INVENTRA FIXED-ORIGIN FORECASTING ==========\n")


# ==========================================
# 1. LOAD DATA
# ==========================================

df = pd.read_csv(
    "data/processed/daily_product_demand.csv"
)

df["Date"] = pd.to_datetime(df["Date"])
df["StockCode"] = df["StockCode"].astype(str)

selected = pd.read_csv(
    "data/processed/selected_products.csv"
)

selected_products = sorted(
    selected["StockCode"].astype(str).tolist()
)

df = df[
    df["StockCode"].isin(selected_products)
].copy()

print("Selected products:", len(selected_products))


# ==========================================
# 2. CREATE COMPLETE DAILY HISTORY
# ==========================================

dates = pd.date_range(
    df["Date"].min(),
    df["Date"].max(),
    freq="D"
)

index = pd.MultiIndex.from_product(
    [selected_products, dates],
    names=["StockCode", "Date"]
)

df = (
    df.set_index(["StockCode", "Date"])
    .reindex(index)
    .reset_index()
)

df["Daily_Demand"] = df["Daily_Demand"].fillna(0)

df = df.sort_values(
    ["StockCode", "Date"]
).reset_index(drop=True)


# ==========================================
# 3. DEFINE FORECASTING FEATURES
# ==========================================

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


# ==========================================
# 4. CHOOSE FORECAST ORIGIN
# ==========================================

max_date = df["Date"].max()

forecast_end = max_date

forecast_start = (
    forecast_end - pd.Timedelta(days=29)
)

forecast_origin = (
    forecast_start - pd.Timedelta(days=1)
)

print("\nFORECAST DETAILS")
print("----------------------------------")
print("Forecast origin:", forecast_origin.date())
print("Forecast start:", forecast_start.date())
print("Forecast end:", forecast_end.date())
print("Forecast horizon: 30 days")


# ==========================================
# 5. ENCODE PRODUCTS
# ==========================================

encoder = LabelEncoder()

encoder.fit(selected_products)

df["Product_ID"] = encoder.transform(
    df["StockCode"]
)


# ==========================================
# 6. CREATE TRAINING FEATURES
# ==========================================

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

df = df.dropna(
    subset=features
).copy()

train = df[
    df["Date"] <= forecast_origin
].copy()

X_train = train[features]
y_train = train["Daily_Demand"]

print("\nTraining records:", len(train))


# ==========================================
# 7. TRAIN BOTH MODELS
# ==========================================

print("\nTraining Log Random Forest...")

log_rf = RandomForestRegressor(
    n_estimators=200,
    max_depth=12,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

log_rf.fit(
    X_train,
    np.log1p(y_train)
)

print("Log Random Forest trained.")

print("\nTraining Linear Regression...")

linear = LinearRegression()

linear.fit(
    X_train,
    y_train
)

print("Linear Regression trained.")


# ==========================================
# 8. RECURSIVE FORECAST FUNCTION
# ==========================================

def recursive_forecast(model, log_transform=False):

    predictions = []

    # Each product gets its own historical demand sequence
    histories = {}

    for product in selected_products:

        product_data = df[
            (df["StockCode"] == product) &
            (df["Date"] <= forecast_origin)
        ].sort_values("Date")

        histories[product] = (
            product_data["Daily_Demand"].tolist()
        )

    # Predict one day at a time
    future_dates = pd.date_range(
        forecast_start,
        forecast_end,
        freq="D"
    )

    for current_date in future_dates:

        for product in selected_products:

            history = histories[product]

            # Construct the same features used during training
            row = pd.DataFrame([{
                "Day": current_date.day,
                "Month": current_date.month,
                "Weekday": current_date.day_of_week,
                "Lag_1": history[-1],
                "Lag_7": history[-7],
                "Lag_14": history[-14],
                "Rolling_Mean_7": np.mean(history[-7:]),
                "Rolling_Mean_14": np.mean(history[-14:]),
                "Rolling_Std_7": np.std(history[-7:], ddof=1),
                "Product_ID": encoder.transform([product])[0]
            }])

            prediction = model.predict(
                row[features]
            )[0]

            if log_transform:
                prediction = np.expm1(prediction)

            prediction = max(float(prediction), 0)

            predictions.append({
                "Date": current_date,
                "StockCode": product,
                "Prediction": prediction
            })

            # Add prediction to history instead of actual demand
            history.append(prediction)

    return pd.DataFrame(predictions)


# ==========================================
# 9. GENERATE 30-DAY FORECASTS
# ==========================================

print("\nGenerating Log Random Forest forecasts...")

log_predictions = recursive_forecast(
    log_rf,
    log_transform=True
)

print("Log Random Forest forecasts generated.")

print("\nGenerating Linear Regression forecasts...")

linear_predictions = recursive_forecast(
    linear,
    log_transform=False
)

print("Linear Regression forecasts generated.")


# ==========================================
# 10. PREPARE ACTUAL TEST DATA
# ==========================================

actual = df[
    (df["Date"] >= forecast_start) &
    (df["Date"] <= forecast_end)
][
    ["Date", "StockCode", "Daily_Demand"]
].copy()


# ==========================================
# 11. EVALUATE BOTH MODELS
# ==========================================

def evaluate_model(name, predictions):

    comparison = actual.merge(
        predictions,
        on=["Date", "StockCode"]
    )

    y_true = comparison["Daily_Demand"].to_numpy()
    y_pred = comparison["Prediction"].to_numpy()

    mae = mean_absolute_error(
        y_true,
        y_pred
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_true,
            y_pred
        )
    )

    wape = (
        np.abs(y_true - y_pred).sum()
        / y_true.sum()
    ) * 100

    print(f"\n{name}")
    print("----------------------------------")
    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("WAPE:", round(wape, 2), "%")

    comparison["Model"] = name

    return comparison, {
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "WAPE": wape
    }


print("\n========== MODEL EVALUATION ==========")

log_comparison, log_metrics = evaluate_model(
    "Log Random Forest",
    log_predictions
)

linear_comparison, linear_metrics = evaluate_model(
    "Linear Regression",
    linear_predictions
)


# ==========================================
# 12. FINAL COMPARISON
# ==========================================

results = pd.DataFrame([
    log_metrics,
    linear_metrics
])

results = results.sort_values("WAPE")

print("\n========== FINAL MODEL COMPARISON ==========\n")
print(results.round(2).to_string(index=False))

print("\nBest model:", results.iloc[0]["Model"])


# ==========================================
# 13. SAVE RESULTS
# ==========================================

os.makedirs("models", exist_ok=True)

all_predictions = pd.concat(
    [log_comparison, linear_comparison],
    ignore_index=True
)

all_predictions.to_csv(
    "models/fixed_origin_predictions.csv",
    index=False
)

results.to_csv(
    "models/fixed_origin_comparison.csv",
    index=False
)

log_predictions.to_csv(
    "models/log_rf_30_day_forecast.csv",
    index=False
)

print("\nForecasts and evaluation results saved.")

print("\n========== FIXED-ORIGIN VALIDATION COMPLETED ==========\n")
