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
    MODEL_DIR, "inventra_forecast_model.pkl"
)

ENCODER_PATH = os.path.join(
    MODEL_DIR, "inventra_product_encoder.pkl"
)

FEATURES_PATH = os.path.join(
    MODEL_DIR, "inventra_model_features.pkl"
)

FEATURES = [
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
# 2. LOAD AND PREPARE DATA
# ==========================================

def load_data():

    df = pd.read_csv(DATA_PATH)

    df["Date"] = pd.to_datetime(df["Date"])
    df["StockCode"] = df["StockCode"].astype(str)

    selected = pd.read_csv(PRODUCT_PATH)

    products = sorted(
        selected["StockCode"].astype(str).tolist()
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

    return df, products


# ==========================================
# 3. FEATURE ENGINEERING
# ==========================================

def create_features(df):

    df = df.copy()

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

    return df


# ==========================================
# 4. TRAIN AND SAVE MODEL
# ==========================================

def train_model():

    print("Loading INVENTRA demand data...")

    df, products = load_data()

    encoder = LabelEncoder()

    encoder.fit(products)

    df["Product_ID"] = encoder.transform(
        df["StockCode"]
    )

    df = create_features(df)

    df = df.dropna(
        subset=FEATURES
    ).copy()

    X = df[FEATURES]
    y = df["Daily_Demand"]

    print("Training records:", len(df))
    print("Products:", len(products))

    print("\nTraining Log Random Forest...")

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    model.fit(
        X,
        np.log1p(y)
    )

    os.makedirs(MODEL_DIR, exist_ok=True)

    joblib.dump(model, MODEL_PATH)
    joblib.dump(encoder, ENCODER_PATH)
    joblib.dump(FEATURES, FEATURES_PATH)

    print("\nModel training completed.")
    print("Model saved:", MODEL_PATH)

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

    if not all(os.path.exists(path) for path in required_files):

        print("Saved model files missing. Training model...")

        return train_model()

    model = joblib.load(MODEL_PATH)

    encoder = joblib.load(ENCODER_PATH)

    saved_features = joblib.load(FEATURES_PATH)

    if saved_features != FEATURES:
        raise ValueError(
            "Saved model features do not match forecasting features. "
            "Please retrain the model."
        )

    df, products = load_data()

    print("Saved INVENTRA model loaded successfully.")

    return model, encoder, df, products


# ==========================================
# 6. GENERATE FUTURE FORECASTS
# ==========================================

def generate_forecast(days=30):

    if days < 1 or days > 30:

        raise ValueError(
            "Forecast horizon must be between 1 and 30 days."
        )

    model, encoder, df, products = load_model()

    print("\nGenerating INVENTRA forecasts...")

    histories = {}

    for product in products:

        product_data = df[
            df["StockCode"] == product
        ].sort_values("Date")

        histories[product] = (
            product_data["Daily_Demand"].tolist()
        )

    last_date = df["Date"].max()

    future_dates = pd.date_range(
        start=last_date + pd.Timedelta(days=1),
        periods=days,
        freq="D"
    )

    results = []

    for current_date in future_dates:

        for product in products:

            history = histories[product]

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

            # Generate log-scale prediction
            log_prediction = float(
                model.predict(row[FEATURES])[0]
            )

            # Convert prediction back to original demand scale
            prediction = float(
                np.expm1(log_prediction)
            )

            # Debug information for the first forecast day
            if current_date == future_dates[0]:

                print(
                    f"Product: {product} | "
                    f"Raw log prediction: {log_prediction:.4f} | "
                    f"Converted demand: {prediction:.2f}"
                )

            # Demand cannot be negative
            prediction = max(prediction, 0)

            results.append({

                "Date": current_date,

                "StockCode": product,

                "Predicted_Demand": round(prediction, 2)

            })

            # Use predicted demand for the next forecast day
            history.append(prediction)

    # Convert results to DataFrame
    forecast_df = pd.DataFrame(results)

    # Save forecasts
    os.makedirs("data/processed", exist_ok=True)

    output_path = (
        f"data/processed/forecast_{days}_days.csv"
    )

    forecast_df.to_csv(
        output_path,
        index=False
    )

    print("\nForecast generated successfully!")

    print("Forecast period:", days, "days")

    print("Products forecasted:", len(products))

    print("Total predictions:", len(forecast_df))

    print(
        "Total predicted demand:",
        round(forecast_df["Predicted_Demand"].sum(), 2)
    )

    print("Saved to:", output_path)

    return forecast_df


# ==========================================
# 7. RUN SERVICE
# ==========================================

if __name__ == "__main__":

    forecast = generate_forecast(days=30)

    print("\nSAMPLE FORECAST")

    print("----------------------------------")

    print(
        forecast.head(20).to_string(index=False)
    )

    print("\n========== INVENTRA FORECAST SERVICE READY ==========\n")