import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


# ==========================================
# INVENTRA - EXPLORATORY DATA ANALYSIS
# ==========================================

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = (
    ROOT_DIR /
    "data" /
    "processed" /
    "daily_product_demand.csv"
)

OUTPUT_DIR = ROOT_DIR / "docs" / "eda_results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_data():

    print("\n[1] Loading processed data...")

    df = pd.read_csv(DATA_FILE)

    df["Date"] = pd.to_datetime(df["Date"])

    print("Records loaded:", len(df))

    return df


def basic_analysis(df):

    print("\n[2] BASIC DATA ANALYSIS")

    print("\nDataset Information:")
    print(df.info())

    print("\nStatistical Summary:")
    print(df.describe())

    print("\nUnique Products:")
    print(df["StockCode"].nunique())

    print("\nDate Range:")
    print(df["Date"].min())
    print("to")
    print(df["Date"].max())


def top_products(df):

    print("\n[3] TOP 10 PRODUCTS BY DEMAND")

    products = (
        df.groupby("StockCode")["Daily_Demand"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
    )

    print(products)

    products.plot(
        kind="bar",
        figsize=(12, 6),
        title="Top 10 Products by Total Demand"
    )

    plt.xlabel("Product Code")
    plt.ylabel("Total Demand")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "top_products.png"
    )

    plt.close()


def daily_trend(df):

    print("\n[4] DAILY DEMAND TREND")

    trend = (
        df.groupby("Date")["Daily_Demand"]
        .sum()
    )

    trend.plot(
        figsize=(14, 6),
        title="Daily Retail Demand Over Time"
    )

    plt.xlabel("Date")
    plt.ylabel("Total Daily Demand")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "daily_demand_trend.png"
    )

    plt.close()

    print("\nAverage Daily Demand:", trend.mean())


def monthly_analysis(df):

    print("\n[5] MONTHLY DEMAND ANALYSIS")

    df["Month"] = df["Date"].dt.month

    monthly = (
        df.groupby("Month")["Daily_Demand"]
        .sum()
    )

    print(monthly)

    monthly.plot(
        kind="bar",
        figsize=(12, 6),
        title="Monthly Product Demand"
    )

    plt.xlabel("Month")
    plt.ylabel("Total Demand")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "monthly_demand.png"
    )

    plt.close()


def weekday_analysis(df):

    print("\n[6] WEEKDAY DEMAND ANALYSIS")

    df["Weekday"] = df["Date"].dt.day_name()

    weekday = (
        df.groupby("Weekday")["Daily_Demand"]
        .sum()
    )

    weekday = weekday.reindex([
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday"
    ])

    print(weekday)

    weekday.plot(
        kind="bar",
        figsize=(12, 6),
        title="Demand by Weekday"
    )

    plt.xlabel("Weekday")
    plt.ylabel("Total Demand")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "weekday_demand.png"
    )

    plt.close()


def revenue_analysis(df):

    print("\n[7] REVENUE ANALYSIS")

    revenue = (
        df.groupby("StockCode")["Daily_Revenue"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
    )

    print("\nTop 10 Revenue-Generating Products:")
    print(revenue)

    revenue.plot(
        kind="bar",
        figsize=(12, 6),
        title="Top 10 Products by Revenue"
    )

    plt.xlabel("Product Code")
    plt.ylabel("Revenue")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "top_revenue_products.png"
    )

    plt.close()


def main():

    print("\n====================================")
    print("       INVENTRA - EDA ENGINE")
    print("====================================")

    df = load_data()

    basic_analysis(df)

    top_products(df)

    daily_trend(df)

    monthly_analysis(df)

    weekday_analysis(df)

    revenue_analysis(df)

    print("\n====================================")
    print("       EDA COMPLETED SUCCESSFULLY")
    print("====================================")

    print("\nCharts saved inside:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()