import os
import numpy as np
import pandas as pd

from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


print("\n========== INVENTRA TARGET TRANSFORMATION COMPARISON ==========\n")


# ==========================================
# 1. CONFIGURATION
# ==========================================

DATA_PATH = "data/processed/daily_product_demand.csv"
PRODUCT_PATH = "data/processed/selected_products.csv"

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
    selected["StockCode"].astype(str).unique()
)

df = df[
    df["StockCode"].isin(products)
].copy()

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


# ==========================================
# 3. HISTORICAL FORECAST SPLIT
# ==========================================

max_date = df["Date"].max()

forecast_origin = max_date - pd.Timedelta(days=30)

forecast_start = forecast_origin + pd.Timedelta(days=1)

forecast_end = max_date

print("Forecast origin:", forecast_origin.date())
print("Forecast start:", forecast_start.date())
print("Forecast end:", forecast_end.date())


# ==========================================
# 4. PRODUCT ENCODING
# ==========================================

encoder = LabelEncoder()

encoder.fit(products)

df["Product_ID"] = encoder.transform(
    df["StockCode"]
)


# ==========================================
# 5. DIRECT TRAINING DATA
# ==========================================

print("\nPreparing training data...")

rows = []

for product in products:

    product_data = df[
        df["StockCode"] == product
    ].sort_values("Date").reset_index(drop=True)

    demand = product_data["Daily_Demand"].to_numpy()

    dates_list = product_data["Date"].tolist()

    product_id = encoder.transform([product])[0]

    cutoff_position = np.where(
        product_data["Date"] <= forecast_origin
    )[0][-1]

    for origin in range(13, cutoff_position):

        history = demand[:origin + 1]

        max_horizon = min(
            HORIZON,
            cutoff_position - origin
        )

        for horizon in range(1, max_horizon + 1):

            target_position = origin + horizon

            target_date = dates_list[target_position]

            rows.append({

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


train_df = pd.DataFrame(rows)

FEATURES = [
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

X_train = train_df[FEATURES]

y_train = train_df["Daily_Demand"]

print("Training records:", len(train_df))


# ==========================================
# 6. PREPARE HISTORICAL TEST DATA
# ==========================================

actual = df[
    (df["Date"] >= forecast_start) &
    (df["Date"] <= forecast_end)
][
    ["Date", "StockCode", "Daily_Demand"]
].copy()

test_rows = []

for product in products:

    product_data = df[
        (df["StockCode"] == product) &
        (df["Date"] <= forecast_origin)
    ].sort_values("Date")

    history = product_data["Daily_Demand"].tolist()

    product_id = encoder.transform([product])[0]

    for horizon, target_date in enumerate(
        pd.date_range(
            forecast_start,
            forecast_end,
            freq="D"
        ),
        start=1
    ):

        test_rows.append({

            "Date": target_date,

            "StockCode": product,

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
            )

        })


test_df = pd.DataFrame(test_rows)


# ==========================================
# 7. TRAIN AND EVALUATE MODELS
# ==========================================

def evaluate_model(name, model, transform):

    print(f"\nTraining {name}...")

    model.fit(
        X_train,
        transform(y_train)
    )

    raw_predictions = model.predict(
        test_df[FEATURES]
    )

    if name == "Log Direct Random Forest":

        predictions = np.expm1(raw_predictions)

    else:

        predictions = raw_predictions

    predictions = np.maximum(
        predictions,
        0
    )

    comparison = actual.merge(
        test_df[["Date", "StockCode"]],
        on=["Date", "StockCode"]
    )

    comparison["Prediction"] = predictions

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

    bias = (
        (y_pred.sum() / y_true.sum()) - 1
    ) * 100

    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("WAPE:", round(wape, 2), "%")
    print("Forecast Bias:", round(bias, 2), "%")

    return {

        "Model": name,

        "MAE": mae,

        "RMSE": rmse,

        "WAPE": wape,

        "Forecast_Bias": bias

    }, comparison


# ==========================================
# 8. LOG DIRECT RANDOM FOREST
# ==========================================

log_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=12,
    min_samples_leaf=2,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

log_results, log_predictions = evaluate_model(
    "Log Direct Random Forest",
    log_model,
    np.log1p
)


# ==========================================
# 9. STANDARD DIRECT RANDOM FOREST
# ==========================================

standard_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=12,
    min_samples_leaf=2,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

standard_results, standard_predictions = evaluate_model(
    "Standard Direct Random Forest",
    standard_model,
    lambda x: x
)


# ==========================================
# 10. FINAL COMPARISON
# ==========================================

results = pd.DataFrame([
    log_results,
    standard_results
])

results = results.sort_values("WAPE")

print("\n========== TARGET TRANSFORMATION COMPARISON ==========\n")

print(results.round(2).to_string(index=False))

print("\nBEST MODEL BY WAPE:", results.iloc[0]["Model"])


# ==========================================
# 11. SAVE RESULTS
# ==========================================

os.makedirs("models", exist_ok=True)

results.to_csv(
    "models/target_transformation_comparison.csv",
    index=False
)

all_predictions = pd.concat(
    [
        log_predictions.assign(
            Model="Log Direct Random Forest"
        ),
        standard_predictions.assign(
            Model="Standard Direct Random Forest"
        )
    ],
    ignore_index=True
)

all_predictions.to_csv(
    "models/target_transformation_predictions.csv",
    index=False
)

print("\nResults saved successfully.")

print("\n========== EXPERIMENT COMPLETED ==========\n")