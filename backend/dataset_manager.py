import io
from pathlib import Path

import numpy as np
import pandas as pd


# ==========================================
# 1. CONFIGURATION
# ==========================================

REQUIRED_COLUMNS = [
    "InvoiceNo",
    "StockCode",
    "Quantity",
    "InvoiceDate",
    "UnitPrice"
]

SUPPORTED_EXTENSIONS = {".xlsx", ".csv"}


# ==========================================
# 2. READ UPLOADED DATASET
# ==========================================

def read_uploaded_dataset(file_bytes: bytes, filename: str):

    extension = Path(filename).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            "Unsupported file format. Upload an Excel (.xlsx) "
            "or CSV (.csv) file."
        )

    if not file_bytes:
        raise ValueError("The uploaded file is empty.")

    try:
        file_buffer = io.BytesIO(file_bytes)

        if extension == ".xlsx":
            df = pd.read_excel(file_buffer, engine="openpyxl")

        else:
            try:
                df = pd.read_csv(
                    file_buffer,
                    encoding="utf-8-sig"
                )
            except UnicodeDecodeError:
                file_buffer.seek(0)
                df = pd.read_csv(
                    file_buffer,
                    encoding="latin1"
                )

    except Exception as error:
        raise ValueError(
            f"Unable to read uploaded dataset: {str(error)}"
        )

    if df.empty:
        raise ValueError("The uploaded dataset contains no records.")

    return df


# ==========================================
# 3. VALIDATE DATASET STRUCTURE
# ==========================================

def validate_dataset(df: pd.DataFrame):

    if df.empty:
        raise ValueError("Dataset contains no records.")

    df = df.copy()

    df.columns = (
        df.columns.astype(str)
        .str.strip()
    )

    if df.columns.duplicated().any():
        raise ValueError(
            "Dataset contains duplicate column names."
        )

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(missing_columns)
        )

    return df


# ==========================================
# 4. CLEAN DATASET
# ==========================================

def clean_dataset(df: pd.DataFrame):

    df = validate_dataset(df)

    original_records = len(df)

    # Remove exact duplicate records
    df = df.drop_duplicates().copy()

    duplicates_removed = (
        original_records - len(df)
    )

    # Remove cancelled invoices
    cancellation_mask = (
        df["InvoiceNo"]
        .astype(str)
        .str.strip()
        .str.upper()
        .str.startswith("C")
    )

    cancelled_records = int(cancellation_mask.sum())

    df = df[~cancellation_mask].copy()

    # Convert numeric columns
    df["Quantity"] = pd.to_numeric(
        df["Quantity"],
        errors="coerce"
    )

    df["UnitPrice"] = pd.to_numeric(
        df["UnitPrice"],
        errors="coerce"
    )

    # Convert dates
    df["InvoiceDate"] = pd.to_datetime(
        df["InvoiceDate"],
        errors="coerce"
    )

    # Remove records with missing essential information
    before_missing_removal = len(df)

    df = df.dropna(
        subset=[
            "InvoiceNo",
            "StockCode",
            "Quantity",
            "InvoiceDate",
            "UnitPrice"
        ]
    ).copy()

    missing_records_removed = (
        before_missing_removal - len(df)
    )

    # Remove invalid quantities and prices
    before_invalid_removal = len(df)

    df = df[
        (df["Quantity"] > 0)
        & (df["UnitPrice"] > 0)
    ].copy()

    invalid_records_removed = (
        before_invalid_removal - len(df)
    )

    # Standardize product codes
    df["StockCode"] = (
        df["StockCode"]
        .astype(str)
        .str.strip()
    )

    df = df[
        df["StockCode"].notna()
        & (df["StockCode"] != "")
    ].copy()

    if df.empty:
        raise ValueError(
            "No valid records remain after cleaning. "
            "Please check your uploaded dataset."
        )

    # Calculate revenue
    df["Revenue"] = (
        df["Quantity"] * df["UnitPrice"]
    )

    df = df.sort_values(
        "InvoiceDate"
    ).reset_index(drop=True)

    cleaning_report = {
        "original_records": int(original_records),
        "duplicates_removed": int(duplicates_removed),
        "cancelled_records_removed": int(cancelled_records),
        "missing_records_removed": int(missing_records_removed),
        "invalid_records_removed": int(invalid_records_removed),
        "cleaned_records": int(len(df))
    }

    return df, cleaning_report


# ==========================================
# 5. CREATE DAILY DEMAND DATA
# ==========================================

def create_daily_demand(df: pd.DataFrame):

    df = df.copy()

    df["Date"] = (
        df["InvoiceDate"].dt.normalize()
    )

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
    ).reset_index(drop=True)

    return daily_demand


# ==========================================
# 6. PROCESS UPLOADED DATASET
# ==========================================

def process_uploaded_dataset(
    file_bytes: bytes,
    filename: str
):

    raw_df = read_uploaded_dataset(
        file_bytes,
        filename
    )

    cleaned_df, cleaning_report = clean_dataset(
        raw_df
    )

    daily_demand = create_daily_demand(
        cleaned_df
    )

    statistics = {
        "filename": filename,
        "original_records": cleaning_report["original_records"],
        "cleaned_records": cleaning_report["cleaned_records"],
        "products_detected": int(
            cleaned_df["StockCode"].nunique()
        ),
        "unique_invoices": int(
            cleaned_df["InvoiceNo"].nunique()
        ),
        "total_revenue": round(
            float(cleaned_df["Revenue"].sum()), 2
        ),
        "total_quantity": round(
            float(cleaned_df["Quantity"].sum()), 2
        ),
        "first_transaction": (
            cleaned_df["InvoiceDate"].min().strftime("%Y-%m-%d")
        ),
        "last_transaction": (
            cleaned_df["InvoiceDate"].max().strftime("%Y-%m-%d")
        ),
        "daily_demand_records": int(len(daily_demand)),
        "cleaning_report": cleaning_report
    }

    return {
        "cleaned_data": cleaned_df,
        "daily_demand": daily_demand,
        "statistics": statistics
    }