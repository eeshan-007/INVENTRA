import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import LabelEncoder

from xgboost import XGBRegressor


# ==========================================
# INVENTRA - DEMAND FORECASTING ENGINE
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

DATA_FILE = ROOT / "data/processed/daily_product_demand.csv"

MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)


def load_data():

    print("\n[1] Loading demand data...")

    df = pd.read_csv(DATA_FILE)

    df["Date"] = pd.to_datetime(df["Date"])

    return df


def prepare_data(df):

    print("\n[2] Preparing product demand histories...")

    top_products = (
        df.groupby("StockCode")["Daily_Demand"]
        .sum()
        .nlargest(20)
        .index
    )

    df = df[df["StockCode"].isin(top_products)].copy()

    dates = pd.date_range(
        df["Date"].min(),
        df["Date"].max(),
        freq="D"
    )

    products = df["StockCode"].unique()

    complete_index = pd.MultiIndex.from_product(
        [products, dates],
        names=["StockCode", "Date"]
    )

    df = (
        df.set_index(["StockCode", "Date"])
        .reindex(complete_index, fill_value=0)
        .reset_index()
    )

    df = df.sort_values(["StockCode", "Date"])

    return df


def create_features(df):

    print("\n[3] Engineering forecasting features...")

    df["Day"] = df["Date"].dt.day
    df["Month"] = df["Date"].dt.month
    df["Weekday"] = df["Date"].dt.dayofweek

    grouped = df.groupby("StockCode")["Daily_Demand"]

    df["Lag_1"] = grouped.shift(1)
    df["Lag_7"] = grouped.shift(7)
    df["Lag_14"] = grouped.shift(14)

    df["Rolling_Mean_7"] = (
        df.groupby("StockCode")["Daily_Demand"]
        .transform(
            lambda x: x.shift(1).rolling(7).mean()
        )
    )

    df["Rolling_Mean_14"] = (
        df.groupby("StockCode")["Daily_Demand"]
        .transform(
            lambda x: x.shift(1).rolling(14).mean()
        )
    )

    encoder = LabelEncoder()

    df["Product_ID"] = encoder.fit_transform(
        df["StockCode"].astype(str)
    )

    df = df.dropna().copy()

    return df, encoder


def train_models(df):

    print("\n[4] Splitting data chronologically...")

    features = [
        "Product_ID",
        "Day",
        "Month",
        "Weekday",
        "Lag_1",
        "Lag_7",
        "Lag_14",
        "Rolling_Mean_7",
        "Rolling_Mean_14"
    ]

    target = "Daily_Demand"

    split_date = (
        df["Date"].max() - pd.Timedelta(days=30)
    )

    train = df[df["Date"] <= split_date]
    test = df[df["Date"] > split_date]

    X_train = train[features]
    y_train = train[target]

    X_test = test[features]
    y_test = test[target]

    print("Training records:", len(train))
    print("Testing records:", len(test))

    models = {

        "Linear Regression": LinearRegression(),

        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            max_depth=12,
            random_state=42,
            n_jobs=-1
        ),

        "XGBoost": XGBRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.05,
            random_state=42,
            n_jobs=-1,
            objective="reg:squarederror"
        )
    }

    results = {}

    trained_models = {}

    for name, model in models.items():

        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        predictions = np.maximum(predictions, 0)

        mae = mean_absolute_error(
            y_test,
            predictions
        )

        rmse = np.sqrt(
            mean_squared_error(
                y_test,
                predictions
            )
        )

        wape = (
            np.abs(y_test - predictions).sum()
            / np.abs(y_test).sum()
        ) * 100

        results[name] = {
            "MAE": mae,
            "RMSE": rmse,
            "WAPE": wape
        }

        trained_models[name] = model

        print("MAE:", round(mae, 3))
        print("RMSE:", round(rmse, 3))
        print("WAPE:", round(wape, 2), "%")

    return results, trained_models, features


def main():

    print("\n===================================")
    print(" INVENTRA DEMAND FORECASTING ENGINE")
    print("===================================")

    df = load_data()

    df = prepare_data(df)

    df, encoder = create_features(df)

    results, models, features = train_models(df)

    results_df = pd.DataFrame(results).T

    results_df = results_df.sort_values("WAPE")

    print("\n========== MODEL COMPARISON ==========")

    print(results_df)

    best_name = results_df.index[0]

    print("\nBest Model:", best_name)

    joblib.dump(
        models[best_name],
        MODEL_DIR / "best_demand_model.pkl"
    )

    joblib.dump(
        encoder,
        MODEL_DIR / "product_encoder.pkl"
    )

    joblib.dump(
        features,
        MODEL_DIR / "model_features.pkl"
    )

    results_df.to_csv(
        MODEL_DIR / "model_comparison.csv"
    )

    print("\nBest model saved successfully!")

    print("\n===================================")
    print(" FORECASTING ENGINE COMPLETED")
    print("===================================")


if __name__ == "__main__":
    main()