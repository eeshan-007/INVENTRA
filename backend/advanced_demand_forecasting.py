import os
import joblib
import pandas as pd
import numpy as np

from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from xgboost import XGBRegressor


print("\n========== INVENTRA ADVANCED FORECASTING ==========\n")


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

products = sorted(df["StockCode"].unique())

full_index = pd.MultiIndex.from_product(
    [products, all_dates],
    names=["StockCode", "Date"]
)

df = (
    df.set_index(["StockCode", "Date"])
    .reindex(full_index)
    .reset_index()
)

for col in ["Daily_Demand", "Daily_Revenue", "Transactions"]:
    df[col] = df[col].fillna(0)

df = df.sort_values(
    ["StockCode", "Date"]
).reset_index(drop=True)


# ==========================================
# 3. CALENDAR FEATURES
# ==========================================

df["Day"] = df["Date"].dt.day
df["Month"] = df["Date"].dt.month
df["Weekday"] = df["Date"].dt.day_of_week

df["Is_Weekend"] = (
    df["Weekday"] >= 5
).astype(int)

df["Is_Month_Start"] = (
    df["Date"].dt.is_month_start
).astype(int)

df["Is_Month_End"] = (
    df["Date"].dt.is_month_end
).astype(int)


# ==========================================
# 4. LAG FEATURES
# ==========================================

grouped = df.groupby("StockCode")["Daily_Demand"]

df["Lag_1"] = grouped.shift(1)
df["Lag_7"] = grouped.shift(7)
df["Lag_14"] = grouped.shift(14)


# ==========================================
# 5. ROLLING FEATURES
# ==========================================

df["Rolling_Mean_7"] = grouped.transform(
    lambda x: x.shift(1).rolling(7).mean()
)

df["Rolling_Mean_14"] = grouped.transform(
    lambda x: x.shift(1).rolling(14).mean()
)

df["Rolling_Std_7"] = grouped.transform(
    lambda x: x.shift(1).rolling(7).std()
)

df["Rolling_Mean_30"] = grouped.transform(
    lambda x: x.shift(1).rolling(30).mean()
)

df["Rolling_Std_30"] = grouped.transform(
    lambda x: x.shift(1).rolling(30).std()
)


# ==========================================
# 6. EXPONENTIALLY WEIGHTED DEMAND
# ==========================================

df["EWM_7"] = grouped.transform(
    lambda x: x.shift(1).ewm(
        span=7,
        adjust=False
    ).mean()
)

df["EWM_14"] = grouped.transform(
    lambda x: x.shift(1).ewm(
        span=14,
        adjust=False
    ).mean()
)


# ==========================================
# 7. PRODUCT ENCODING
# ==========================================

encoder = LabelEncoder()

df["Product_ID"] = encoder.fit_transform(
    df["StockCode"]
)


# ==========================================
# 8. DEFINE FEATURES
# ==========================================

original_features = [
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

advanced_features = original_features + [
    "Is_Weekend",
    "Is_Month_Start",
    "Is_Month_End",
    "Rolling_Mean_30",
    "Rolling_Std_30",
    "EWM_7",
    "EWM_14"
]


# ==========================================
# 9. PREPARE COMMON DATASET
# ==========================================

df = df.dropna(
    subset=advanced_features
).copy()

target = "Daily_Demand"

split_date = (
    df["Date"].max()
    - pd.Timedelta(days=30)
)

train = df[df["Date"] <= split_date].copy()
test = df[df["Date"] > split_date].copy()

X_train_original = train[original_features]
X_test_original = test[original_features]

X_train_advanced = train[advanced_features]
X_test_advanced = test[advanced_features]

y_train = train[target]
y_test = test[target]

print("\nTraining records:", len(train))
print("Testing records:", len(test))
print("Test starting date:", test["Date"].min())
print("Test ending date:", test["Date"].max())


# ==========================================
# 10. DEFINE MODELS
# ==========================================

models = {

    "Current Linear Regression": (
        LinearRegression(),
        "original"
    ),

    "Advanced Linear Regression": (
        LinearRegression(),
        "advanced"
    ),

    "Advanced Random Forest": (
        RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ),
        "advanced"
    ),

    "Advanced XGBoost": (
        XGBRegressor(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1
        ),
        "advanced"
    )
}


# ==========================================
# 11. TRAIN AND EVALUATE
# ==========================================

results = []
trained_models = {}

for name, (model, feature_type) in models.items():

    print(f"\nTraining {name}...")

    if feature_type == "original":

        X_train = X_train_original
        X_test = X_test_original

    else:

        X_train = X_train_advanced
        X_test = X_test_advanced

    model.fit(X_train, y_train)

    predictions = np.maximum(
        model.predict(X_test),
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


# ==========================================
# 12. MODEL COMPARISON
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "WAPE"
)

print("\n========== ADVANCED MODEL COMPARISON ==========\n")

print(
    results_df.round(2).to_string(index=False)
)

best_model_name = results_df.iloc[0]["Model"]

best_model = trained_models[best_model_name]

print("\nBEST MODEL:", best_model_name)


# ==========================================
# 13. SAVE RESULTS
# ==========================================

os.makedirs("models", exist_ok=True)

joblib.dump(
    best_model,
    "models/advanced_best_demand_model.pkl"
)

best_features = (
    original_features
    if best_model_name == "Current Linear Regression"
    else advanced_features
)

joblib.dump(
    best_features,
    "models/advanced_model_features.pkl"
)

joblib.dump(
    encoder,
    "models/advanced_product_encoder.pkl"
)

results_df.to_csv(
    "models/advanced_model_comparison.csv",
    index=False
)

print("\nModels and comparison results saved.")

print("\n========== ADVANCED FORECASTING COMPLETED ==========\n")