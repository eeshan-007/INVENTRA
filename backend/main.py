import os
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from datetime import datetime, timezone
from threading import Lock
from backend.dataset_manager import process_uploaded_dataset
from backend.improved_product_selection import select_products
from pydantic import BaseModel, Field
import math
# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data" / "processed"

FORECAST_FILE = DATA_DIR / "direct_forecast_30_days.csv"
INVENTORY_FILE = DATA_DIR / "inventory_recommendations.csv"
DEMAND_FILE = DATA_DIR / "daily_product_demand.csv"
HISTORY_FILE = DATA_DIR / "inventory_adjustment_history.csv"

inventory_lock = Lock()


class StockUpdate(BaseModel):
    quantity: float = Field(ge=0)
    reason: str = Field(min_length=2, max_length=200)

# ==========================================
# 2. APPLICATION
# ==========================================

app = FastAPI(
    title="INVENTRA API",
    description="Inventory and Demand Intelligence Platform",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# ==========================================
# 3. DATA LOADING
# ==========================================

def load_csv(file_path):

    if not file_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Data file not found: {file_path.name}"
        )

    try:
        return pd.read_csv(file_path)

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to read {file_path.name}: {str(error)}"
        )


def clean_records(df):

    result = df.copy()

    result = result.astype(object).where(
        pd.notna(result),
        None
    )

    return result.to_dict(orient="records")


# ==========================================
# 4. HEALTH CHECK
# ==========================================

@app.get("/")
def home():

    return {
        "application": "INVENTRA",
        "status": "online",
        "message": "Inventory Intelligence API is running"
    }


@app.get("/api/health")
def health():

    return {
        "status": "healthy",
        "backend": "FastAPI",
        "application": "INVENTRA"
    }


# ==========================================
# 5. FORECAST DATA
# ==========================================

@app.get("/api/forecast")
def get_forecast():

    df = load_csv(FORECAST_FILE)

    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(
            df["Date"],
            errors="coerce"
        ).dt.strftime("%Y-%m-%d")

    return {
        "total_records": len(df),
        "data": clean_records(df)
    }


# ==========================================
# 6. INVENTORY DATA
# ==========================================

@app.get("/api/inventory")
def get_inventory():

    df = load_csv(INVENTORY_FILE)

    return {
        "total_products": len(df),
        "columns": list(df.columns),
        "data": clean_records(df)
    }

# ==========================================
# INVENTORY STOCK MANAGEMENT
# ==========================================

@app.patch("/api/inventory/{stock_code}/stock")
def update_inventory_stock(
    stock_code: str,
    update: StockUpdate
):

    with inventory_lock:

        df = load_csv(INVENTORY_FILE)

        required_columns = [
            "StockCode",
            "Current_Stock",
            "Average_Daily_Forecast",
            "Historical_Demand_Std",
            "Lead_Time_Days",
            "Lead_Time_Demand",
            "Safety_Stock",
            "Reorder_Point",
            "Target_Stock",
            "Recommended_Order_Quantity",
            "Days_of_Cover",
            "Inventory_Status"
        ]

        missing = [
            column for column in required_columns
            if column not in df.columns
        ]

        if missing:
            raise HTTPException(
                status_code=500,
                detail=f"Missing inventory columns: {missing}"
            )

        matches = (
            df["StockCode"].astype(str) == stock_code
        )

        if not matches.any():
            raise HTTPException(
                status_code=404,
                detail="Product not found"
            )

        index = df.index[matches][0]

        old_stock = float(df.at[index, "Current_Stock"])
        new_stock = float(update.quantity)

        # ----------------------------------
        # LOAD EXISTING INVENTORY PARAMETERS
        # ----------------------------------

        average_daily_demand = float(
            df.at[index, "Average_Daily_Forecast"]
        )

        demand_std = float(
            df.at[index, "Historical_Demand_Std"]
        )

        lead_time = float(
            df.at[index, "Lead_Time_Days"]
        )

        if lead_time <= 0:
            raise HTTPException(
                status_code=400,
                detail="Lead time must be greater than zero"
            )

        # ----------------------------------
        # RECALCULATE INVENTORY METRICS
        # Using original INVENTRA formulas
        # ----------------------------------

        Z_SCORE = 1.645
        REVIEW_PERIOD = 7

        lead_time_demand = (
            average_daily_demand * lead_time
        )

        safety_stock = (
            Z_SCORE
            * demand_std
            * math.sqrt(lead_time)
        )

        reorder_point = (
            lead_time_demand + safety_stock
        )

        target_stock = (
            average_daily_demand
            * (lead_time + REVIEW_PERIOD)
            + safety_stock
        )

        reorder_quantity = max(
            target_stock - new_stock,
            0
        )

        if average_daily_demand > 0:
            days_of_cover = (
                new_stock / average_daily_demand
            )
        else:
            days_of_cover = float("inf")

        # ----------------------------------
        # UPDATE INVENTORY STATUS
        # ----------------------------------

        if new_stock <= lead_time_demand:
            status = "HIGH STOCKOUT RISK"

        elif new_stock <= reorder_point:
            status = "REORDER REQUIRED"

        elif new_stock <= target_stock:
            status = "STOCK BELOW TARGET"

        else:
            status = "HEALTHY STOCK"

        # ----------------------------------
        # UPDATE INVENTORY DATAFRAME
        # ----------------------------------

        df.at[index, "Current_Stock"] = round(new_stock, 2)

        df.at[index, "Lead_Time_Demand"] = round(
            lead_time_demand, 2
        )

        df.at[index, "Safety_Stock"] = round(
            safety_stock, 2
        )

        df.at[index, "Reorder_Point"] = round(
            reorder_point, 2
        )

        df.at[index, "Target_Stock"] = round(
            target_stock, 2
        )

        df.at[index, "Recommended_Order_Quantity"] = round(
            reorder_quantity, 2
        )

        df.at[index, "Days_of_Cover"] = (
            round(days_of_cover, 2)
            if math.isfinite(days_of_cover)
            else float("inf")
        )

        df.at[index, "Inventory_Status"] = status

        # ----------------------------------
        # SAVE UPDATED INVENTORY
        # ----------------------------------

        try:
            temp_file = INVENTORY_FILE.with_suffix(".tmp")

            df.to_csv(temp_file, index=False)

            os.replace(temp_file, INVENTORY_FILE)

        except Exception as error:
            raise HTTPException(
                status_code=500,
                detail=f"Unable to save inventory: {str(error)}"
            )

        # ----------------------------------
        # RECORD STOCK ADJUSTMENT
        # ----------------------------------

        history_record = pd.DataFrame([{
            "StockCode": stock_code,
            "Previous_Stock": old_stock,
            "New_Stock": new_stock,
            "Change": new_stock - old_stock,
            "Reason": update.reason,
            "Timestamp": datetime.now(
                timezone.utc
            ).isoformat()
        }])

        try:
            history_record.to_csv(
                HISTORY_FILE,
                mode="a",
                header=not HISTORY_FILE.exists(),
                index=False
            )

        except Exception as error:
            raise HTTPException(
                status_code=500,
                detail=(
                    "Stock and calculations saved, "
                    f"but history logging failed: {str(error)}"
                )
            )

        return {
            "success": True,
            "message": "Inventory and recommendations recalculated successfully",

            "StockCode": stock_code,

            "Previous_Stock": old_stock,
            "Current_Stock": new_stock,

            "Days_of_Cover": round(days_of_cover, 2)
                if math.isfinite(days_of_cover)
                else None,

            "Lead_Time_Demand": round(lead_time_demand, 2),
            "Safety_Stock": round(safety_stock, 2),
            "Reorder_Point": round(reorder_point, 2),
            "Target_Stock": round(target_stock, 2),
            "Recommended_Order_Quantity": round(
                reorder_quantity, 2
            ),

            "Inventory_Status": status
        }


@app.get("/api/inventory/{stock_code}/history")
def get_stock_history(stock_code: str):

    if not HISTORY_FILE.exists():
        return {
            "StockCode": stock_code,
            "total_records": 0,
            "data": []
        }

    history = pd.read_csv(HISTORY_FILE)

    history = history[
        history["StockCode"].astype(str) == stock_code
    ]

    return {
        "StockCode": stock_code,
        "total_records": len(history),
        "data": clean_records(history)
    }


def get_stock_history(stock_code: str):

    if not HISTORY_FILE.exists():
        return {
            "StockCode": stock_code,
            "total_records": 0,
            "data": []
        }

    history = pd.read_csv(HISTORY_FILE)

    history = history[
        history["StockCode"].astype(str) == stock_code
    ]

    return {
        "StockCode": stock_code,
        "total_records": len(history),
        "data": clean_records(history)
    }
# ==========================================
# 7. HISTORICAL DEMAND
# ==========================================

@app.get("/api/demand")
def get_demand():

    df = load_csv(DEMAND_FILE)

    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(
            df["Date"],
            errors="coerce"
        ).dt.strftime("%Y-%m-%d")

    return {
        "total_records": len(df),
        "data": clean_records(df)
    }

@app.get("/api/demand/summary")
def get_demand_summary():

    df = load_csv(DEMAND_FILE)

    selected = load_csv(
        DATA_DIR / "selected_products.csv"
    )

    df["Date"] = pd.to_datetime(
        df["Date"],
        errors="coerce"
    )

    df["StockCode"] = df["StockCode"].astype(str)

    selected_products = (
        selected["StockCode"].astype(str).unique()
    )

    # Use the same 20 products as the forecast
    df = df[
        df["StockCode"].isin(selected_products)
    ].copy()

    # Aggregate historical demand by date
    summary = (
        df.groupby("Date")["Daily_Demand"]
        .sum()
        .sort_index()
    )

    if summary.empty:
        return {
            "total_records": 0,
            "data": []
        }

    # Last 30 calendar days of historical data
    end_date = summary.index.max()

    start_date = (
        end_date - pd.Timedelta(days=29)
    )

    date_range = pd.date_range(
        start=start_date,
        end=end_date,
        freq="D"
    )

    # Explicitly include dates with no recorded transactions
    summary = summary.reindex(
        date_range,
        fill_value=0
    )

    result = summary.rename_axis(
        "Date"
    ).reset_index()

    result["Date"] = (
        result["Date"].dt.strftime("%Y-%m-%d")
    )

    return {
        "total_records": len(result),
        "products_included": len(selected_products),
        "data": clean_records(result)
    }
# ==========================================
# 8. DASHBOARD SUMMARY
# ==========================================

@app.get("/api/dashboard")
def dashboard():

    forecast = load_csv(FORECAST_FILE)
    inventory = load_csv(INVENTORY_FILE)

    total_products = (
        inventory["StockCode"].nunique()
        if "StockCode" in inventory.columns
        else len(inventory)
    )

    total_forecast = (
        round(float(forecast["Predicted_Demand"].sum()), 2)
        if "Predicted_Demand" in forecast.columns
        else 0
    )

    status_column = next(
        (
            column for column in inventory.columns
            if "status" in column.lower()
        ),
        None
    )

    high_risk = 0
    reorder_required = 0

    if status_column:

        statuses = (
            inventory[status_column]
            .astype(str)
            .str.upper()
        )

        high_risk = int(
            statuses.str.contains("HIGH STOCKOUT RISK").sum()
        )

        reorder_required = int(
            statuses.str.contains("REORDER REQUIRED").sum()
        )

    replenishment_column = next(
        (
            column for column in inventory.columns
            if "replenishment" in column.lower()
            or "recommended" in column.lower()
        ),
        None
    )

    replenishment = (
        round(
            float(
                pd.to_numeric(
                    inventory[replenishment_column],
                    errors="coerce"
                ).fillna(0).sum()
            ),
            2
        )
        if replenishment_column
        else None
    )

    return {
        "products_monitored": int(total_products),
        "forecasted_demand": total_forecast,
        "high_stockout_risk": high_risk,
        "reorder_required": reorder_required,
        "total_replenishment": replenishment
    }


# ==========================================
# 9. RUN DIRECTLY
# ==========================================
# ==========================================
# 10. DATASET UPLOAD AND PREVIEW
# ==========================================

@app.post("/api/datasets/preview")
async def preview_dataset(file: UploadFile = File(...)):

    allowed_extensions = {".xlsx", ".csv"}

    filename = file.filename or ""
    extension = Path(filename).suffix.lower()

    if extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail="Only Excel (.xlsx) and CSV (.csv) files are supported."
        )

    try:
        file_bytes = await file.read()

        if len(file_bytes) > 50 * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail="File size cannot exceed 50 MB."
            )

        result = process_uploaded_dataset(
            file_bytes,
            filename
        )

        preview = clean_records(
            result["cleaned_data"].head(10)
        )

        return {
            "success": True,
            "message": "Dataset processed successfully.",
            "statistics": result["statistics"],
            "preview": preview
        }

    except HTTPException:
        raise

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Dataset processing failed: {str(error)}"
        )

    finally:
        await file.close()
    # ==========================================
# 11. DATASET ACTIVATION
# ==========================================

@app.post("/api/datasets/activate")
async def activate_dataset(file: UploadFile = File(...)):

    from backend.services.direct_forecast_service import (
        train_model,
        generate_forecast
    )
    from backend.inventory_management import generate_recommendations

    filename = file.filename or ""
    extension = Path(filename).suffix.lower()

    if extension not in {".xlsx", ".csv"}:
        raise HTTPException(
            status_code=400,
            detail="Upload an XLSX or CSV file."
        )

    file_bytes = await file.read()

    if not file_bytes or len(file_bytes) > 50 * 1024 * 1024:
        raise HTTPException(
            status_code=400,
            detail="Invalid file or file exceeds 50 MB."
        )

    backup_files = [
        DEMAND_FILE,
        DATA_DIR / "selected_products.csv",
        FORECAST_FILE,
        INVENTORY_FILE,
        ROOT_DIR / "models" / "inventra_direct_model.pkl",
        ROOT_DIR / "models" / "inventra_direct_encoder.pkl",
        ROOT_DIR / "models" / "inventra_direct_features.pkl"
    ]

    backups = {}

    try:
        # Validate uploaded dataset
        result = process_uploaded_dataset(file_bytes, filename)

        # Back up existing working files
        for path in backup_files:
            if path.exists():
                backups[path] = path.read_bytes()

        DATA_DIR.mkdir(parents=True, exist_ok=True)

        # Generate new daily demand
        result["daily_demand"].to_csv(
            DEMAND_FILE,
            index=False
        )

        # Select products
        selected = select_products()

        # Validate inventory inputs before training
        inventory_path = DATA_DIR / "inventory_inputs.csv"

        if not inventory_path.exists():
            raise ValueError(
                "Inventory inputs file is missing."
            )

        inventory_inputs = pd.read_csv(inventory_path)

        required_columns = [
            "StockCode",
            "Current_Stock",
            "Lead_Time_Days"
        ]

        if not all(
            column in inventory_inputs.columns
            for column in required_columns
        ):
            raise ValueError(
                "Inventory inputs file has missing columns."
            )

        selected_codes = set(
            selected["StockCode"].astype(str)
        )

        inventory_inputs["StockCode"] = (
            inventory_inputs["StockCode"].astype(str)
        )

        inventory_inputs = inventory_inputs.drop_duplicates(
            subset=["StockCode"],
            keep="last"
        )

        available_codes = set(
            inventory_inputs["StockCode"]
        )

        new_products = selected_codes - available_codes

        if new_products:
            raise ValueError(
                f"{len(new_products)} new products detected. "
                "Add their stock and lead-time values to "
                "inventory_inputs.csv before activation."
            )

        selected_inventory = inventory_inputs[
            inventory_inputs["StockCode"].isin(selected_codes)
        ]

        if selected_inventory[
            ["Current_Stock", "Lead_Time_Days"]
        ].isna().any().any():
            raise ValueError(
                "Some selected products have missing stock "
                "or lead-time values in inventory_inputs.csv."
            )

        if (selected_inventory["Current_Stock"] < 0).any():
            raise ValueError(
                "Current stock cannot be negative."
            )

        if (
            (selected_inventory["Lead_Time_Days"] <= 0).any()
            or (selected_inventory["Lead_Time_Days"] > 30).any()
        ):
            raise ValueError(
                "Lead time must be between 1 and 30 days."
            )

        # Retrain model
        train_model()

        # Generate 30-day forecast
        forecast = generate_forecast(days=30)

        # Recalculate inventory recommendations
        recommendations = generate_recommendations()

        if recommendations.empty:
            raise ValueError(
                "Inventory recommendations are empty."
            )

        # Save uploaded raw dataset
        raw_dir = ROOT_DIR / "data" / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)

        raw_file = raw_dir / f"active_dataset{extension}"
        raw_file.write_bytes(file_bytes)

        return {
            "success": True,
            "message": "Dataset activated successfully!",
            "statistics": result["statistics"],
            "products_selected": len(selected),
            "forecast_records": len(forecast),
            "inventory_products_updated": len(recommendations)
        }

    except Exception as error:

        # Restore previous working files
        for path in backup_files:
            if path in backups:
                path.parent.mkdir(
                    parents=True,
                    exist_ok=True
                )
                path.write_bytes(backups[path])

            elif path.exists():
                path.unlink()

        raise HTTPException(
            status_code=500,
            detail=(
                "Activation failed. "
                f"Previous files restored: {str(error)}"
            )
        )

    finally:
        await file.close()
if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "backend.main:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )