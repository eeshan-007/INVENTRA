import pandas as pd
import numpy as np
from pathlib import Path


# ==========================================
# INVENTRA - DATA PREPROCESSING ENGINE
# ==========================================

ROOT_DIR = Path(__file__).resolve().parent.parent

RAW_FILE = ROOT_DIR / "data" / "raw" / "Online Retail.xlsx"

PROCESSED_DIR = ROOT_DIR / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def load_data():

    print("\n[1] Loading raw dataset...")

    if not RAW_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {RAW_FILE}"
        )

    df = pd.read_excel(RAW_FILE)

    print(f"Original records: {len(df):,}")

    return df


def clean_data(df):

    print("\n[2] Cleaning dataset...")

    df.columns = df.columns.str.strip()

    # Remove duplicate records
    df = df.drop_duplicates()

    # Remove cancelled transactions
    df = df[
        ~df["InvoiceNo"]
        .astype(str)
        .str.upper()
        .str.startswith("C")
    ]

    # Remove invalid quantities and prices
    df = df[
        (df["Quantity"] > 0) &
        (df["UnitPrice"] > 0)
    ]

    # Remove records without essential information
    df = df.dropna(
        subset=[
            "StockCode",
            "InvoiceDate",
            "Quantity",
            "UnitPrice"
        ]
    )

    # Convert date column
    df["InvoiceDate"] = pd.to_datetime(
        df["InvoiceDate"]
    )

    # Standardize product codes
    df["StockCode"] = (
        df["StockCode"].astype(str).str.strip()
    )

    # Calculate transaction revenue
    df["Revenue"] = (
        df["Quantity"] * df["UnitPrice"]
    )

    print(f"Cleaned records: {len(df):,}")

    return df


def create_features(df):

    print("\n[3] Creating features...")

    df["Date"] = df["InvoiceDate"].dt.normalize()

    df["Year"] = df["InvoiceDate"].dt.year

    df["Month"] = df["InvoiceDate"].dt.month

    df["Day"] = df["InvoiceDate"].dt.day

    df["DayOfWeek"] = df["InvoiceDate"].dt.dayofweek

    df["WeekOfYear"] = (
        df["InvoiceDate"].dt.isocalendar().week
        .astype(int)
    )

    return df


def aggregate_demand(df):

    print("\n[4] Aggregating daily product demand...")

    daily_demand = (
        df.groupby(
            ["Date", "StockCode"],
            as_index=False
        )
        .agg(
            Daily_Demand=("Quantity", "sum"),
            Daily_Revenue=("Revenue", "sum"),
            Transactions=("InvoiceNo", "nunique")
        )
    )

    daily_demand = daily_demand.sort_values(
        ["StockCode", "Date"]
    )

    return daily_demand


def save_data(cleaned_df, daily_demand):

    print("\n[5] Saving processed datasets...")

    cleaned_df.to_csv(
        PROCESSED_DIR / "cleaned_retail_data.csv",
        index=False
    )

    daily_demand.to_csv(
        PROCESSED_DIR / "daily_product_demand.csv",
        index=False
    )

    print("Files saved successfully!")


def main():

    print("\n===================================")
    print("       INVENTRA DATA ENGINE")
    print("===================================")

    df = load_data()

    df = clean_data(df)

    df = create_features(df)

    daily_demand = aggregate_demand(df)

    save_data(df, daily_demand)

    print("\n===================================")
    print("       PROCESSING COMPLETED")
    print("===================================")

    print(f"Total cleaned transactions: {len(df):,}")

    print(
        "Unique products:",
        df["StockCode"].nunique()
    )

    print(
        "Daily demand records:",
        len(daily_demand)
    )

    print("\nSample output:")

    print(daily_demand.head(10))


if __name__ == "__main__":
    main()