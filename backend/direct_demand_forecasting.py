import os
import numpy as np
import pandas as pd

from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


print("\n========== INVENTRA DIRECT MULTI-STEP FORECASTING ==========\n")


# ==========================================
# 1. CONFIGURATION
# ==========================================

DATA_PATH = "data/processed/daily_product_demand.csv"
PRODUCT_PATH = "data/processed/selected_products.csv"

MODEL_DIR = "models"

HORIZON = 30

RANDOM_STATE = 42


# ==========================================
# 2. LOAD DATA
# ==========================================

df = pd.read_csv(DATA_PATH)

df["Date"] = pd.to_datetime(df["Date"])
df["StockCode"] = df["StockCode"].astype(str)

selected = pd.read_csv(PRODUCT_PATH)

products = sorted(
    selected["StockCode"].astype(str).tolist()
)

df = df[df["StockCode"].isin(products)].copy()

dates = pd.date_range(
    df["Date"].min(),
    df["Date"].max(),
    freq="D"
)

index = pd.MultiIndex.from_product(
    [products, dates],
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

print("Products:", len(products))
print("Historical dates:", len(dates))


# ==========================================
# 3. DEFINE FORECAST ORIGIN
# ==========================================

max_date = df["Date"].max()

forecast_origin = max_date - pd.Timedelta(days=30)

forecast_start = forecast_origin + pd.Timedelta(days=1)

forecast_end = max_date

print("\nFORECAST DETAILS")
print("----------------------------------")
print("Forecast origin:", forecast_origin.date())
print("Forecast start:", forecast_start.date())
print("Forecast end:", forecast_end.date())
print("Forecast horizon:", HORIZON, "days")


# ==========================================
# 4. ENCODE PRODUCTS
# ==========================================

encoder = LabelEncoder()

encoder.fit(products)

df["Product_ID"] = encoder.transform(
    df["StockCode"]
)


# ==========================================
# 5. CREATE TRAINING DATA FOR DIRECT MODEL
# ==========================================

print("\nPreparing direct forecasting training data...")

direct_rows = []

for product in products:

    product_data = df[
        df["StockCode"] == product
    ].sort_values("Date").reset_index(drop=True)

    demand = product_data["Daily_Demand"].to_numpy()
    product_dates = product_data["Date"].to_numpy()

    product_id = encoder.transform([product])[0]

    cutoff_position = np.where(
        product_data["Date"] <= forecast_origin
    )[0][-1]

    for origin in range(13, cutoff_position):

        history = demand[:origin + 1]

        for horizon in range(1, HORIZON + 1):

            target_position = origin + horizon

            if target_position > cutoff_position:
                break

            target_date = pd.Timestamp(
                product_dates[target_position]
            )

            origin_date = pd.Timestamp(
                product_dates[origin]
            )

            direct_rows.append({

                "Product_ID": product_id,

                "Horizon": horizon,

                "Target_Day": target_date.day,

                "Target_Month": target_date.month,

                "Target_Weekday": target_date.day_of_week,

                "Lag_1": history[-1],

                "Lag_7": history[-7],

                "Lag_14": history[-14],

                "Rolling_Mean_7": np.mean(history[-7:]),

                "Rolling_Mean_14": np.mean(history[-14:]),

                "Rolling_Std_7": np.std(
                    history[-7:],
                    ddof=1
                ),

                "Daily_Demand": demand[target_position]

            })


direct_train = pd.DataFrame(direct_rows)

direct_features = [
    "Product_ID",
    "Horizon",
    "Target_Day",
    "Target_Month",
    "Target_Weekday",
    "Lag_1",
    "Lag_7",
    "Lag_14",
    "Rolling_Mean_7",
    "Rolling_Mean_14",
    "Rolling_Std_7"
]

print("Direct training records:", len(direct_train))


# ==========================================
# 6. TRAIN DIRECT RANDOM FOREST
# ==========================================

print("\nTraining Direct Random Forest...")

direct_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=12,
    min_samples_leaf=2,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

direct_model.fit(
    direct_train[direct_features],
    np.log1p(direct_train["Daily_Demand"])
)

print("Direct Random Forest trained.")


# ==========================================
# 7. TRAIN RECURSIVE RANDOM FOREST
# ==========================================

print("\nPreparing recursive training data...")

recursive_df = df.copy()

grouped = recursive_df.groupby("StockCode")["Daily_Demand"]

recursive_df["Day"] = recursive_df["Date"].dt.day
recursive_df["Month"] = recursive_df["Date"].dt.month
recursive_df["Weekday"] = recursive_df["Date"].dt.day_of_week

recursive_df["Lag_1"] = grouped.shift(1)
recursive_df["Lag_7"] = grouped.shift(7)
recursive_df["Lag_14"] = grouped.shift(14)

recursive_df["Rolling_Mean_7"] = grouped.transform(
    lambda x: x.shift(1).rolling(7).mean()
)

recursive_df["Rolling_Mean_14"] = grouped.transform(
    lambda x: x.shift(1).rolling(14).mean()
)

recursive_df["Rolling_Std_7"] = grouped.transform(
    lambda x: x.shift(1).rolling(7).std()
)

recursive_features = [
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

recursive_train = recursive_df[
    recursive_df["Date"] <= forecast_origin
].dropna(subset=recursive_features).copy()

print("Recursive training records:", len(recursive_train))

recursive_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=12,
    min_samples_leaf=2,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

recursive_model.fit(
    recursive_train[recursive_features],
    np.log1p(recursive_train["Daily_Demand"])
)

print("Recursive Random Forest trained.")


# ==========================================
# 8. PREPARE FORECAST HISTORY
# ==========================================

histories = {}

for product in products:

    product_data = df[
        (df["StockCode"] == product) &
        (df["Date"] <= forecast_origin)
    ].sort_values("Date")

    histories[product] = (
        product_data["Daily_Demand"].tolist()
    )

future_dates = pd.date_range(
    forecast_start,
    forecast_end,
    freq="D"
)


# ==========================================
# 9. DIRECT FORECAST
# ==========================================

print("\nGenerating direct forecasts...")

direct_predictions = []

for horizon, current_date in enumerate(future_dates, start=1):

    for product in products:

        history = histories[product]

        row = pd.DataFrame([{

            "Product_ID": encoder.transform([product])[0],

            "Horizon": horizon,

            "Target_Day": current_date.day,

            "Target_Month": current_date.month,

            "Target_Weekday": current_date.day_of_week,

            "Lag_1": history[-1],

            "Lag_7": history[-7],

            "Lag_14": history[-14],

            "Rolling_Mean_7": np.mean(history[-7:]),

            "Rolling_Mean_14": np.mean(history[-14:]),

            "Rolling_Std_7": np.std(
                history[-7:],
                ddof=1
            )

        }])

        log_prediction = direct_model.predict(
            row[direct_features]
        )[0]

        prediction = max(
            float(np.expm1(log_prediction)),
            0
        )

        direct_predictions.append({

            "Date": current_date,

            "StockCode": product,

            "Prediction": prediction

        })


direct_predictions = pd.DataFrame(direct_predictions)


# ==========================================
# 10. RECURSIVE FORECAST
# ==========================================

print("Generating recursive forecasts...")

recursive_predictions = []

recursive_histories = {
    product: history.copy()
    for product, history in histories.items()
}

for current_date in future_dates:

    for product in products:

        history = recursive_histories[product]

        row = pd.DataFrame([{

            "Day": current_date.day,

            "Month": current_date.month,

            "Weekday": current_date.day_of_week,

            "Lag_1": history[-1],

            "Lag_7": history[-7],

            "Lag_14": history[-14],

            "Rolling_Mean_7": np.mean(history[-7:]),

            "Rolling_Mean_14": np.mean(history[-14:]),

            "Rolling_Std_7": np.std(
                history[-7:],
                ddof=1
            ),

            "Product_ID": encoder.transform([product])[0]

        }])

        log_prediction = recursive_model.predict(
            row[recursive_features]
        )[0]

        prediction = max(
            float(np.expm1(log_prediction)),
            0
        )

        recursive_predictions.append({

            "Date": current_date,

            "StockCode": product,

            "Prediction": prediction

        })

        history.append(prediction)


recursive_predictions = pd.DataFrame(
    recursive_predictions
)


# ==========================================
# 11. SEASONAL NAIVE FORECAST
# ==========================================

print("Generating seasonal naive forecasts...")

seasonal_predictions = []

for horizon, current_date in enumerate(future_dates):

    for product in products:

        history = histories[product]

        prediction = history[-7 + (horizon % 7)]

        seasonal_predictions.append({

            "Date": current_date,

            "StockCode": product,

            "Prediction": prediction

        })


seasonal_predictions = pd.DataFrame(
    seasonal_predictions
)


# ==========================================
# 12. PREPARE ACTUAL VALUES
# ==========================================

actual = df[
    (df["Date"] >= forecast_start) &
    (df["Date"] <= forecast_end)
][
    ["Date", "StockCode", "Daily_Demand"]
].copy()


# ==========================================
# 13. EVALUATION FUNCTION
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


# ==========================================
# 14. COMPARE ALL THREE MODELS
# ==========================================

print("\n========== MODEL EVALUATION ==========")

direct_comparison, direct_metrics = evaluate_model(
    "Direct Random Forest",
    direct_predictions
)

recursive_comparison, recursive_metrics = evaluate_model(
    "Recursive Random Forest",
    recursive_predictions
)

seasonal_comparison, seasonal_metrics = evaluate_model(
    "Seasonal Naive",
    seasonal_predictions
)


# ==========================================
# 15. FINAL COMPARISON
# ==========================================

results = pd.DataFrame([
    direct_metrics,
    recursive_metrics,
    seasonal_metrics
])

results = results.sort_values("WAPE")

print("\n========== DIRECT FORECAST COMPARISON ==========\n")

print(results.round(2).to_string(index=False))

print("\nBEST MODEL:", results.iloc[0]["Model"])


# ==========================================
# 16. SAVE RESULTS
# ==========================================

os.makedirs(MODEL_DIR, exist_ok=True)

results.to_csv(
    os.path.join(
        MODEL_DIR,
        "direct_forecast_comparison.csv"
    ),
    index=False
)

all_predictions = pd.concat(
    [
        direct_comparison,
        recursive_comparison,
        seasonal_comparison
    ],
    ignore_index=True
)

all_predictions.to_csv(
    os.path.join(
        MODEL_DIR,
        "direct_forecast_predictions.csv"
    ),
    index=False
)

direct_predictions.to_csv(
    os.path.join(
        MODEL_DIR,
        "direct_30_day_forecast.csv"
    ),
    index=False
)

print("\nAll results saved successfully.")

print("\n========== DIRECT FORECASTING COMPLETED ==========\n")