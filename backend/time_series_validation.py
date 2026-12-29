import os
import pandas as pd
import numpy as np

from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


print("\n========== INVENTRA TIME-SERIES VALIDATION ==========\n")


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

selected_products = selected["StockCode"].astype(str).tolist()

df = df[
    df["StockCode"].isin(selected_products)
].copy()

print("Selected products:", df["StockCode"].nunique())


# ==========================================
# 2. CREATE COMPLETE DAILY HISTORY
# ==========================================

dates = pd.date_range(
    df["Date"].min(),
    df["Date"].max(),
    freq="D"
)

products = sorted(df["StockCode"].unique())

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
# 3. FEATURE ENGINEERING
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

# Stable product encoding
encoder = LabelEncoder()

df["Product_ID"] = encoder.fit_transform(
    df["StockCode"]
)


# ==========================================
# 4. DEFINE FEATURES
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

df = df.dropna(
    subset=features
).copy()


# ==========================================
# 5. DEFINE THREE VALIDATION WINDOWS
# ==========================================

max_date = df["Date"].max()

# Three consecutive 30-day test periods
folds = []

for i in range(3):

    test_end = max_date - pd.Timedelta(days=30 * i)

    test_start = test_end - pd.Timedelta(days=29)

    folds.append({
        "Fold": i + 1,
        "Start": test_start,
        "End": test_end
    })

folds = list(reversed(folds))

print("\nVALIDATION PERIODS")
print("----------------------------------")

for fold in folds:
    print(
        f"Fold {fold['Fold']}: "
        f"{fold['Start'].date()} to {fold['End'].date()}"
    )


# ==========================================
# 6. DEFINE MODELS
# ==========================================

def create_models():

    return {
        "Linear Regression": LinearRegression(),

        "Log Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
    }


# ==========================================
# 7. RUN VALIDATION
# ==========================================

fold_results = []

all_predictions = []

for fold in folds:

    print(f"\n========== FOLD {fold['Fold']} ==========")

    train = df[
        df["Date"] < fold["Start"]
    ].copy()

    test = df[
        (df["Date"] >= fold["Start"]) &
        (df["Date"] <= fold["End"])
    ].copy()

    X_train = train[features]
    X_test = test[features]

    y_train = train["Daily_Demand"]
    y_test = test["Daily_Demand"]

    print("Training records:", len(train))
    print("Testing records:", len(test))

    for name, model in create_models().items():

        print("\nTraining:", name)

        if name == "Log Random Forest":

            model.fit(
                X_train,
                np.log1p(y_train)
            )

            predictions = np.expm1(
                model.predict(X_test)
            )

        else:

            model.fit(X_train, y_train)

            predictions = model.predict(X_test)

        predictions = np.maximum(
            predictions,
            0
        )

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
            np.abs(
                y_test.to_numpy() - predictions
            ).sum()
            / y_test.sum()
        ) * 100

        fold_results.append({
            "Fold": fold["Fold"],
            "Model": name,
            "MAE": mae,
            "RMSE": rmse,
            "WAPE": wape
        })

        print("MAE:", round(mae, 2))
        print("RMSE:", round(rmse, 2))
        print("WAPE:", round(wape, 2), "%")

        fold_predictions = test[
            ["Date", "StockCode", "Daily_Demand"]
        ].copy()

        fold_predictions["Model"] = name
        fold_predictions["Prediction"] = predictions

        all_predictions.append(fold_predictions)


# ==========================================
# 8. FOLD-WISE COMPARISON
# ==========================================

results_df = pd.DataFrame(fold_results)

print("\n========== FOLD-WISE RESULTS ==========\n")

print(
    results_df.round(2).to_string(index=False)
)


# ==========================================
# 9. AGGREGATE PERFORMANCE
# ==========================================

predictions_df = pd.concat(
    all_predictions,
    ignore_index=True
)

summary = []

for name, group in predictions_df.groupby("Model"):

    actual = group["Daily_Demand"].to_numpy()
    predicted = group["Prediction"].to_numpy()

    mae = mean_absolute_error(
        actual,
        predicted
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual,
            predicted
        )
    )

    wape = (
        np.abs(actual - predicted).sum()
        / actual.sum()
    ) * 100

    summary.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "WAPE": wape
    })

summary_df = pd.DataFrame(summary)

summary_df = summary_df.sort_values("WAPE")

print("\n========== AGGREGATE VALIDATION RESULTS ==========\n")

print(
    summary_df.round(2).to_string(index=False)
)


# ==========================================
# 10. SAVE RESULTS
# ==========================================

os.makedirs("models", exist_ok=True)

results_df.to_csv(
    "models/time_series_fold_results.csv",
    index=False
)

summary_df.to_csv(
    "models/time_series_validation_summary.csv",
    index=False
)

predictions_df.to_csv(
    "models/time_series_validation_predictions.csv",
    index=False
)

print("\nAll validation results saved successfully.")

print("\n========== VALIDATION COMPLETED ==========\n")