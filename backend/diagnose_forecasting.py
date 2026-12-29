import pandas as pd
import numpy as np
import joblib

from demand_forecasting import load_data, prepare_data, create_features

print("\n========== INVENTRA FORECAST DIAGNOSTICS ==========\n")

# 1. Recreate the same dataset and features
df = load_data()
df = prepare_data(df)
df, _ = create_features(df)

# 2. Load the saved model and feature list
model = joblib.load("models/best_demand_model.pkl")
features = joblib.load("models/model_features.pkl")

# 3. Recreate the original chronological test split
split_date = df["Date"].max() - pd.Timedelta(days=30)

test = df[df["Date"] > split_date].copy()

# 4. Generate predictions
X_test = test[features]
y_test = test["Daily_Demand"]

predictions = model.predict(X_test)
predictions = np.maximum(predictions, 0)

test["Prediction"] = predictions
test["Absolute_Error"] = abs(
    test["Daily_Demand"] - test["Prediction"]
)

# 5. Overall test-set statistics
print("TEST DATA SUMMARY")
print("------------------------------")
print("Test records:", len(test))
print("Total actual demand:", round(y_test.sum(), 2))
print("Total predicted demand:", round(test["Prediction"].sum(), 2))
print("Average actual demand:", round(y_test.mean(), 2))
print("Maximum actual demand:", round(y_test.max(), 2))
print("99th percentile demand:", round(y_test.quantile(0.99), 2))

# 6. Product-wise error analysis
print("\nPRODUCT-WISE PERFORMANCE")
print("------------------------------")

product_metrics = test.groupby("StockCode").agg(
    Actual_Total=("Daily_Demand", "sum"),
    Predicted_Total=("Prediction", "sum"),
    Total_Error=("Absolute_Error", "sum"),
    MAE=("Absolute_Error", "mean")
)

product_metrics["WAPE"] = (
    product_metrics["Total_Error"]
    / product_metrics["Actual_Total"].replace(0, np.nan)
) * 100

product_metrics = product_metrics.sort_values(
    "Total_Error", ascending=False
)

print(product_metrics.head(15).round(2))

# 7. Largest individual forecasting errors
print("\nTOP 15 LARGEST INDIVIDUAL ERRORS")
print("------------------------------")

largest_errors = test.sort_values(
    "Absolute_Error", ascending=False
)

print(
    largest_errors[
        ["Date", "StockCode", "Daily_Demand",
         "Prediction", "Absolute_Error"]
    ].head(15).to_string(index=False)
)

# 8. Overall WAPE
overall_wape = (
    test["Absolute_Error"].sum() / y_test.sum()
) * 100

print("\nOVERALL TEST WAPE:", round(overall_wape, 2), "%")

print("\n========== DIAGNOSTICS COMPLETED ==========\n")