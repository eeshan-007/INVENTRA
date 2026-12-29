import pandas as pd
import numpy as np

print("\n========== INVENTRA FORECAST QUALITY CHECK ==========\n")

df = pd.read_csv(
    "data/processed/forecast_30_days.csv"
)

df["Date"] = pd.to_datetime(df["Date"])

# Daily demand
daily = df.groupby("Date")["Predicted_Demand"].sum()

print("DAILY DEMAND:")
print(daily.round(2).to_string())

# Weekly comparison
print("\nWEEKLY FORECAST SUMMARY:")

df["Week"] = (
    ((df["Date"] - df["Date"].min()).dt.days // 7) + 1
)

weekly = df.groupby("Week")["Predicted_Demand"].agg(
    ["sum", "mean", "min", "max"]
)

print(weekly.round(2).to_string())

# Zero prediction analysis
zero_count = (
    df["Predicted_Demand"] == 0
).sum()

print("\nZERO PREDICTIONS:", zero_count)

print(
    "ZERO PREDICTION RATE:",
    round(zero_count / len(df) * 100, 2),
    "%"
)

# First and last week comparison
first_week = weekly.iloc[0]["sum"]
last_week = weekly.iloc[-1]["sum"]

print("\nFIRST WEEK TOTAL:", round(first_week, 2))
print("LAST WEEK TOTAL:", round(last_week, 2))

if first_week > 0:

    decline = (
        (first_week - last_week) / first_week
    ) * 100

    print("FORECAST CHANGE:", round(decline, 2), "%")
    
print("\n========== QUALITY CHECK COMPLETED ==========\n")