import pandas as pd
import numpy as np

print("\n========== INVENTRA PRODUCT CALIBRATION ANALYSIS ==========\n")

df = pd.read_csv(
    "models/calibrated_forecast_predictions.csv"
)

actual = df[df["Model"] == "Log Direct Random Forest"].copy()

calibrated = df[
    df["Model"] == "Calibrated Log Random Forest"
].copy()

actual_summary = actual.groupby("StockCode").agg(
    Actual_Demand=("Daily_Demand", "sum"),
    Original_Forecast=("Prediction", "sum")
)

calibrated_summary = calibrated.groupby("StockCode").agg(
    Calibrated_Forecast=("Prediction", "sum")
)

result = actual_summary.join(calibrated_summary)

result["Original_Bias_%"] = (
    result["Original_Forecast"] /
    result["Actual_Demand"] - 1
) * 100

result["Calibrated_Bias_%"] = (
    result["Calibrated_Forecast"] /
    result["Actual_Demand"] - 1
) * 100

result["Bias_Improvement"] = (
    result["Original_Bias_%"].abs() -
    result["Calibrated_Bias_%"].abs()
)

print("PRODUCT-LEVEL CALIBRATION RESULTS\n")

print(
    result.round(2).to_string()
)

print("\nPRODUCTS WITH IMPROVED BIAS:")

print(
    (result["Bias_Improvement"] > 0).sum()
)

print("\nPRODUCTS WITH WORSE BIAS:")

print(
    (result["Bias_Improvement"] < 0).sum()
)

result.to_csv(
    "models/calibration_product_analysis.csv"
)

print("\nResults saved successfully.")

print("\n========== ANALYSIS COMPLETED ==========\n")