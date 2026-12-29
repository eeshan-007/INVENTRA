import os
import joblib
import numpy as np
import pandas as pd

from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor


# ==========================================
# 1. CONFIGURATION
# ==========================================

DATA_PATH = "data/processed/daily_product_demand.csv"
PRODUCT_PATH = "data/processed/selected_products.csv"

MODEL_DIR = "models"

MODEL_PATH = os.path.join(
    MODEL_DIR, "inventra_direct_model.pkl"
)

ENCODER_PATH = os.path.join(
    MODEL_DIR, "inventra_direct_encoder.pkl"
)

FEATURES_PATH = os.path.join(
    MODEL_DIR, "inventra_direct_features.pkl"
)

MAX_HORIZON = 30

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
# 2. LOAD DATA
# ==========================================

def load_data():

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

    df["Daily_Demand"] = (
        df["Daily_Demand"].fillna(0)
    )

    df = df.sort_values(
        ["StockCode", "Date"]
    ).reset_index(drop=True)

    return df, products


# ==========================================
# 3. TRAINING DATA GENERATION
# ==========================================

def prepare_training_data(df, encoder):

    print("\nPreparing direct forecasting training data...")

    rows = []

    for product in sorted(df["StockCode"].unique()):

        product_data = df[
            df["StockCode"] == product
        ].sort_values("Date").reset_index(drop=True)

        demand = product_data[
            "Daily_Demand"
        ].to_numpy()

        dates = product_data["Date"].tolist()

        product_id = int(
            encoder.transform([product])[0]
        )

        # Each origin uses only demand available up to that date
        for origin in range(13, len(demand) - 1):

            history = demand[:origin + 1]

            max_horizon = min(
                MAX_HORIZON,
                len(demand) - origin - 1
            )

            for horizon in range(1, max_horizon + 1):

                target_position = origin + horizon

                target_date = dates[target_position]

                rows.append({

                    "Product_ID": product_id,

                    "Horizon": horizon,

                    "Target_Day": target_date.day,

                    "Target_Month": target_date.month,

                    "Target_Weekday": target_date.day_of_week,

                    "Lag_1": history[-1],

                    "Lag_7": history[-7],

                    "Lag_14": history[-14],

                    "Rolling_Mean_7": np.mean(
                        history[-7:]
                    ),

                    "Rolling_Mean_14": np.mean(
                        history[-14:]
                    ),

                    "Rolling_Std_7": np.std(
                        history[-7:],
                        ddof=1
                    ),

                    "Daily_Demand": demand[target_position]

                })

    training_df = pd.DataFrame(rows)

    if training_df.empty:
        raise ValueError(
            "Not enough historical data to train the model."
        )

    print(
        "Training records:",
        len(training_df)
    )

    return training_df


# ==========================================
# 4. TRAIN AND SAVE MODEL
# ==========================================

def train_model():

    print("\n========== INVENTRA DIRECT MODEL TRAINING ==========")

    df, products = load_data()

    encoder = LabelEncoder()

    encoder.fit(products)

    training_df = prepare_training_data(
        df,
        encoder
    )

    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=12,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    X = training_df[FEATURES]

    y = training_df["Daily_Demand"]

    print("\nTraining Direct Random Forest...")

    model.fit(
        X,
        np.log1p(y)
    )

    os.makedirs(MODEL_DIR, exist_ok=True)

    joblib.dump(model, MODEL_PATH)

    joblib.dump(encoder, ENCODER_PATH)

    joblib.dump(FEATURES, FEATURES_PATH)

    print("\nModel trained and saved successfully.")

    print("Model:", MODEL_PATH)

    return model, encoder, df, products


# ==========================================
# 5. LOAD SAVED MODEL
# ==========================================

def load_model():

    required_files = [
        MODEL_PATH,
        ENCODER_PATH,
        FEATURES_PATH
    ]

    if not all(
        os.path.exists(path)
        for path in required_files
    ):

        print("\nSaved model not found. Training new model...")

        return train_model()

    model = joblib.load(MODEL_PATH)

    encoder = joblib.load(ENCODER_PATH)

    saved_features = joblib.load(FEATURES_PATH)

    if saved_features != FEATURES:

        raise ValueError(
            "Model features do not match. Retrain the model."
        )

    df, products = load_data()

    print("\nSaved Direct Random Forest loaded successfully.")

    return model, encoder, df, products


# ==========================================
# 6. GENERATE DIRECT FORECAST
# ==========================================

def generate_forecast(days=30):

    if days not in [7, 14, 30]:

        raise ValueError(
            "Choose a forecast horizon of 7, 14 or 30 days."
        )

    model, encoder, df, products = load_model()

    print("\nGenerating direct demand forecasts...")

    last_date = df["Date"].max()

    future_dates = pd.date_range(
        start=last_date + pd.Timedelta(days=1),
        periods=days,
        freq="D"
    )

    results = []

    for product in products:

        product_data = df[
            df["StockCode"] == product
        ].sort_values("Date")

        history = (
            product_data["Daily_Demand"].tolist()
        )

        if len(history) < 14:

            print(
                "Insufficient history for product:",
                product
            )

            continue

        product_id = int(
            encoder.transform([product])[0]
        )

        # History remains fixed for all forecast horizons.
        # No predictions are fed back into subsequent predictions.

        for horizon, current_date in enumerate(
            future_dates,
            start=1
        ):

            row = pd.DataFrame([{

                "Product_ID": product_id,

                "Horizon": horizon,

                "Target_Day": current_date.day,

                "Target_Month": current_date.month,

                "Target_Weekday": current_date.day_of_week,

                "Lag_1": history[-1],

                "Lag_7": history[-7],

                "Lag_14": history[-14],

                "Rolling_Mean_7": np.mean(
                    history[-7:]
                ),

                "Rolling_Mean_14": np.mean(
                    history[-14:]
                ),

                "Rolling_Std_7": np.std(
                    history[-7:],
                    ddof=1
                )

            }])

            log_prediction = float(
                model.predict(row[FEATURES])[0]
            )

            prediction = float(
                np.expm1(log_prediction)
            )

            prediction = max(prediction, 0)

            results.append({

                "Date": current_date,

                "StockCode": product,

                "Predicted_Demand": round(
                    prediction, 2
                )

            })

    forecast_df = pd.DataFrame(results)

    os.makedirs(
        "data/processed",
        exist_ok=True
    )

    output_path = (
        f"data/processed/direct_forecast_{days}_days.csv"
    )

    forecast_df.to_csv(
        output_path,
        index=False
    )

    print("\n========== FORECAST SUMMARY ==========")

    print("Forecast horizon:", days, "days")

    print(
        "Products forecasted:",
        forecast_df["StockCode"].nunique()
    )

    print(
        "Total predictions:",
        len(forecast_df)
    )

    print(
        "Total predicted demand:",
        round(
            forecast_df["Predicted_Demand"].sum(),
            2
        )
    )

    print(
        "Average daily demand:",
        round(
            forecast_df.groupby("Date")[
                "Predicted_Demand"
            ].sum().mean(),
            2
        )
    )

    print("Saved to:", output_path)

    return forecast_df


# ==========================================
# 7. RUN SERVICE
# ==========================================

if __name__ == "__main__":

    forecast_30 = generate_forecast(days=30)

    # Generate shorter forecast views from the same model
    forecast_7 = forecast_30[
        forecast_30["Date"] <=
        forecast_30["Date"].min() + pd.Timedelta(days=6)
    ]

    forecast_14 = forecast_30[
        forecast_30["Date"] <=
        forecast_30["Date"].min() + pd.Timedelta(days=13)
    ]

    forecast_7.to_csv(
        "data/processed/direct_forecast_7_days.csv",
        index=False
    )

    forecast_14.to_csv(
        "data/processed/direct_forecast_14_days.csv",
        index=False
    )

    print("\nSAMPLE FORECAST")

    print(
        forecast_30.head(20).to_string(index=False)
    )

    print(
        "\n7-day, 14-day and 30-day forecasts saved."
    )

    print(
        "\n========== INVENTRA DIRECT FORECAST SERVICE READY ==========\n"
    )