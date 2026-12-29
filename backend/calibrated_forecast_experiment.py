import os
import numpy as np
import pandas as pd

from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


print("\n========== INVENTRA CALIBRATED FORECAST EXPERIMENT ==========\n")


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
# 3. DEFINE VALIDATION AND TEST PERIODS
# ==========================================

max_date = df["Date"].max()

test_end = max_date
test_start = test_end - pd.Timedelta(days=29)
test_origin = test_start - pd.Timedelta(days=1)

validation_end = test_origin
validation_start = validation_end - pd.Timedelta(days=29)
validation_origin = validation_start - pd.Timedelta(days=1)

print("VALIDATION PERIOD")
print(validation_start.date(), "to", validation_end.date())

print("\nFINAL TEST PERIOD")
print(test_start.date(), "to", test_end.date())


# ==========================================
# 4. PRODUCT ENCODING
# ==========================================

encoder = LabelEncoder()
encoder.fit(products)

df["Product_ID"] = encoder.transform(
    df["StockCode"]
)


# ==========================================
# 5. FEATURE CONFIGURATION
# ==========================================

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


# ==========================================
# 6. BUILD DIRECT TRAINING DATA
# ==========================================

def build_training_data(cutoff_date):

    rows = []

    for product in products:

        product_data = df[
            df["StockCode"] == product
        ].sort_values("Date").reset_index(drop=True)

        demand = product_data["Daily_Demand"].to_numpy()
        product_dates = product_data["Date"].tolist()

        product_id = int(
            encoder.transform([product])[0]
        )

        cutoff_positions = np.where(
            product_data["Date"] <= cutoff_date
        )[0]

        if len(cutoff_positions) == 0:
            continue

        cutoff_position = cutoff_positions[-1]

        for origin in range(13, cutoff_position):

            history = demand[:origin + 1]

            max_horizon = min(
                HORIZON,
                cutoff_position - origin
            )

            for horizon in range(1, max_horizon + 1):

                target_position = origin + horizon

                target_date = product_dates[target_position]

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
                    "Rolling_Std_7": np.std(history[-7:], ddof=1),
                    "Daily_Demand": demand[target_position]

                })

    return pd.DataFrame(rows)


# ==========================================
# 7. GENERATE DIRECT PREDICTIONS
# ==========================================

def generate_predictions(
    model,
    origin_date,
    start_date,
    end_date,
    log_transform=True
):

    results = []

    future_dates = pd.date_range(
        start_date,
        end_date,
        freq="D"
    )

    for product in products:

        product_data = df[
            (df["StockCode"] == product) &
            (df["Date"] <= origin_date)
        ].sort_values("Date")

        history = product_data["Daily_Demand"].tolist()

        if len(history) < 14:
            continue

        product_id = int(
            encoder.transform([product])[0]
        )

        for horizon, target_date in enumerate(
            future_dates,
            start=1
        ):

            row = pd.DataFrame([{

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
                "Rolling_Std_7": np.std(history[-7:], ddof=1)

            }])

            raw_prediction = float(
                model.predict(row[FEATURES])[0]
            )

            if log_transform:

                # Convert logarithmic prediction to demand
                raw_prediction = np.clip(
                    raw_prediction,
                    0,
                    20
                )

                prediction = float(
                    np.expm1(raw_prediction)
                )

            else:

                # Standard model already predicts actual demand
                prediction = raw_prediction

            prediction = max(prediction, 0)

            results.append({

                "Date": target_date,
                "StockCode": product,
                "Prediction": prediction

            })

    return pd.DataFrame(results)


# ==========================================
# 8. PREPARE ACTUAL VALUES
# ==========================================

def get_actual(start_date, end_date):

    return df[
        (df["Date"] >= start_date) &
        (df["Date"] <= end_date)
    ][
        ["Date", "StockCode", "Daily_Demand"]
    ].copy()


# ==========================================
# 9. TRAIN CALIBRATION MODEL
# ==========================================

print("\nPreparing calibration training data...")

validation_train = build_training_data(
    validation_origin
)

print(
    "Calibration training records:",
    len(validation_train)
)

calibration_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=12,
    min_samples_leaf=2,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

calibration_model.fit(
    validation_train[FEATURES],
    np.log1p(validation_train["Daily_Demand"])
)


# ==========================================
# 10. ESTIMATE CALIBRATION FACTOR
# ==========================================

print("\nGenerating validation predictions...")

validation_predictions = generate_predictions(
    calibration_model,
    validation_origin,
    validation_start,
    validation_end,
    log_transform=True
)

validation_actual = get_actual(
    validation_start,
    validation_end
)

validation_comparison = validation_actual.merge(
    validation_predictions,
    on=["Date", "StockCode"],
    how="inner"
)

actual_total = validation_comparison["Daily_Demand"].sum()

predicted_total = validation_comparison["Prediction"].sum()

if predicted_total <= 0:
    raise ValueError(
        "Cannot calculate calibration factor: "
        "validation predictions total zero."
    )

calibration_factor = actual_total / predicted_total

# Limit extreme corrections to avoid unstable calibration.
calibration_factor = float(
    np.clip(calibration_factor, 0.5, 2.0)
)

print("\nCALIBRATION RESULTS")
print("----------------------------------")

print("Actual validation demand:", round(actual_total, 2))
print("Predicted validation demand:", round(predicted_total, 2))
print("Calibration factor:", round(calibration_factor, 4))


# ==========================================
# 11. TRAIN FINAL MODELS
# ==========================================

print("\nPreparing final training data...")

final_train = build_training_data(
    test_origin
)

print(
    "Final training records:",
    len(final_train)
)

log_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=12,
    min_samples_leaf=2,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

standard_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=12,
    min_samples_leaf=2,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

print("\nTraining Log Direct Random Forest...")

log_model.fit(
    final_train[FEATURES],
    np.log1p(final_train["Daily_Demand"])
)

print("Training Standard Direct Random Forest...")

standard_model.fit(
    final_train[FEATURES],
    final_train["Daily_Demand"]
)


# ==========================================
# 12. GENERATE FINAL TEST PREDICTIONS
# ==========================================

print("\nGenerating final test predictions...")

log_predictions = generate_predictions(
    log_model,
    test_origin,
    test_start,
    test_end,
    log_transform=True
)

standard_predictions = generate_predictions(
    standard_model,
    test_origin,
    test_start,
    test_end,
    log_transform=False
)

calibrated_predictions = log_predictions.copy()

calibrated_predictions["Prediction"] *= calibration_factor


# ==========================================
# 13. EVALUATION
# ==========================================

actual = get_actual(
    test_start,
    test_end
)


def evaluate_model(name, predictions):

    comparison = actual.merge(
        predictions,
        on=["Date", "StockCode"],
        how="inner"
    )

    y_true = comparison["Daily_Demand"].to_numpy()
    y_pred = comparison["Prediction"].to_numpy()

    mae = mean_absolute_error(y_true, y_pred)

    rmse = np.sqrt(
        mean_squared_error(y_true, y_pred)
    )

    wape = (
        np.abs(y_true - y_pred).sum()
        / y_true.sum()
    ) * 100

    bias = (
        (y_pred.sum() / y_true.sum()) - 1
    ) * 100

    return {

        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "WAPE": wape,
        "Forecast_Bias": bias

    }, comparison


# ==========================================
# 14. COMPARE MODELS
# ==========================================

log_results, log_comparison = evaluate_model(
    "Log Direct Random Forest",
    log_predictions
)

standard_results, standard_comparison = evaluate_model(
    "Standard Direct Random Forest",
    standard_predictions
)

calibrated_results, calibrated_comparison = evaluate_model(
    "Calibrated Log Random Forest",
    calibrated_predictions
)

results = pd.DataFrame([
    log_results,
    standard_results,
    calibrated_results
])

results = results.sort_values("WAPE")

print("\n========== CALIBRATED MODEL COMPARISON ==========\n")

print(results.round(2).to_string(index=False))

print("\nBEST MODEL BY WAPE:", results.iloc[0]["Model"])


# ==========================================
# 15. SAVE RESULTS
# ==========================================

os.makedirs("models", exist_ok=True)

results.to_csv(
    "models/calibrated_forecast_comparison.csv",
    index=False
)

all_predictions = pd.concat(
    [
        log_comparison.assign(
            Model="Log Direct Random Forest"
        ),
        standard_comparison.assign(
            Model="Standard Direct Random Forest"
        ),
        calibrated_comparison.assign(
            Model="Calibrated Log Random Forest"
        )
    ],
    ignore_index=True
)

all_predictions.to_csv(
    "models/calibrated_forecast_predictions.csv",
    index=False
)

print("\nResults saved successfully.")

print("\n========== CALIBRATION EXPERIMENT COMPLETED ==========\n")