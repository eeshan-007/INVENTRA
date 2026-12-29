import os
import numpy as np
import pandas as pd


# ==================================================
# 1. CONFIGURATION
# ==================================================

FORECAST_PATH = "data/processed/direct_forecast_30_days.csv"
HISTORY_PATH = "data/processed/daily_product_demand.csv"
PRODUCT_PATH = "data/processed/selected_products.csv"

INVENTORY_PATH = "data/processed/inventory_inputs.csv"

OUTPUT_PATH = "data/processed/inventory_recommendations.csv"

# Experimental calibration factor from our validation experiment.
# This is configurable and should be revalidated before production use.
CALIBRATION_FACTOR = 2.0

# Target service level: 95%
SERVICE_LEVEL = 0.95

Z_SCORE = 1.645

# Review period: days between inventory reviews.
REVIEW_PERIOD = 7


# ==================================================
# 2. CREATE INVENTORY INPUT TEMPLATE
# ==================================================

def create_inventory_template():

    products = pd.read_csv(PRODUCT_PATH)

    products["StockCode"] = (
        products["StockCode"].astype(str)
    )

    inventory = pd.DataFrame({

        "StockCode": products["StockCode"],

        # Fill these two columns with actual inventory data.
        "Current_Stock": np.nan,

        "Lead_Time_Days": np.nan

    })

    inventory.to_csv(
        INVENTORY_PATH,
        index=False
    )

    print("\nINVENTORY INPUT TEMPLATE CREATED")

    print("----------------------------------")

    print("Products:", len(inventory))

    print("File:", INVENTORY_PATH)

    print("\nYou must fill in:")

    print("1. Current_Stock")
    print("2. Lead_Time_Days")

    print("\nUse actual business data where available.")
    print("Do not treat placeholder values as actual inventory.")

    return inventory


# ==================================================
# 3. LOAD INVENTORY INPUTS
# ==================================================

def load_inventory():

    products = pd.read_csv(PRODUCT_PATH)

    products["StockCode"] = (
        products["StockCode"].astype(str)
    )

    if not os.path.exists(INVENTORY_PATH):

        create_inventory_template()

        raise ValueError(
            "Inventory inputs need to be completed before recommendations can be generated."
        )

    inventory = pd.read_csv(INVENTORY_PATH)

    required = [
        "StockCode",
        "Current_Stock",
        "Lead_Time_Days"
    ]

    if not all(column in inventory.columns for column in required):
        raise ValueError("Inventory input file has missing columns.")

    inventory["StockCode"] = inventory["StockCode"].astype(str)

    # Preserve existing inventory information
    inventory = inventory.drop_duplicates(
        subset=["StockCode"],
        keep="last"
    )

    # Include newly selected products
    inventory = (
        products[["StockCode"]]
        .merge(inventory, on="StockCode", how="left")
    )

    if inventory[["Current_Stock", "Lead_Time_Days"]].isna().any().any():
        raise ValueError(
            "New products detected. Please enter their Current_Stock "
            "and Lead_Time_Days in inventory_inputs.csv before activation."
        )

    if (inventory["Current_Stock"] < 0).any():
        raise ValueError("Current stock cannot be negative.")

    if (inventory["Lead_Time_Days"] <= 0).any():
        raise ValueError("Lead time must be greater than zero.")

    if (inventory["Lead_Time_Days"] > 30).any():
        raise ValueError("Lead time cannot exceed 30 days.")

    return inventory

# ==================================================
# 4. LOAD DEMAND FORECAST
# ==================================================

def load_forecast():

    if not os.path.exists(FORECAST_PATH):

        raise FileNotFoundError(
            "Run the direct forecasting service first."
        )

    forecast = pd.read_csv(FORECAST_PATH)

    forecast["Date"] = pd.to_datetime(
        forecast["Date"]
    )

    forecast["StockCode"] = (
        forecast["StockCode"].astype(str)
    )

    forecast["Predicted_Demand"] = (
        forecast["Predicted_Demand"].clip(lower=0)
    )

    # Apply experimental global calibration.
    forecast["Adjusted_Demand"] = (
        forecast["Predicted_Demand"]
        * CALIBRATION_FACTOR
    )

    return forecast


# ==================================================
# 5. LOAD HISTORICAL DEMAND
# ==================================================

def load_history():

    history = pd.read_csv(HISTORY_PATH)

    history["Date"] = pd.to_datetime(
        history["Date"]
    )

    history["StockCode"] = (
        history["StockCode"].astype(str)
    )

    return history


# ==================================================
# 6. INVENTORY CALCULATIONS
# ==================================================

def calculate_inventory_metrics(
    forecast,
    history,
    inventory
):

    results = []

    for _, item in inventory.iterrows():

        product = item["StockCode"]

        current_stock = float(
            item["Current_Stock"]
        )

        lead_time = int(
            item["Lead_Time_Days"]
        )

        product_forecast = forecast[
            forecast["StockCode"] == product
        ].sort_values("Date")

        product_history = history[
            history["StockCode"] == product
        ].sort_values("Date")

        if product_forecast.empty:

            print(
                "Skipping product without forecast:",
                product
            )

            continue

        if len(product_history) < 2:

            print(
                "Skipping product without sufficient history:",
                product
            )

            continue

        # Average predicted daily demand.
        average_daily_demand = (
            product_forecast["Adjusted_Demand"].mean()
        )

        # Historical daily demand variability.
        demand_std = (
            product_history["Daily_Demand"].tail(90).std()
        )

        if pd.isna(demand_std):

            demand_std = 0

        # Safety stock based on historical variability.
        safety_stock = (
            Z_SCORE
            * demand_std
            * np.sqrt(lead_time)
        )

        # Expected demand during supplier lead time.
        lead_time_demand = (
            average_daily_demand * lead_time
        )

        # Reorder point.
        reorder_point = (
            lead_time_demand + safety_stock
        )

        # Target inventory level.
        target_stock = (
            average_daily_demand
            * (lead_time + REVIEW_PERIOD)
            + safety_stock
        )

        # Replenishment quantity.
        reorder_quantity = max(
            target_stock - current_stock,
            0
        )

        # Estimated days of stock coverage.
        if average_daily_demand > 0:

            days_of_cover = (
                current_stock / average_daily_demand
            )

        else:

            days_of_cover = np.inf

        # Inventory status.
        if current_stock <= lead_time_demand:

            status = "HIGH STOCKOUT RISK"

        elif current_stock <= reorder_point:

            status = "REORDER REQUIRED"

        elif current_stock <= target_stock:

            status = "STOCK BELOW TARGET"

        else:

            status = "HEALTHY STOCK"

        results.append({

            "StockCode": product,

            "Current_Stock": round(
                current_stock, 2
            ),

            "Average_Daily_Forecast": round(
                average_daily_demand, 2
            ),

            "Historical_Demand_Std": round(
                demand_std, 2
            ),

            "Lead_Time_Days": lead_time,

            "Lead_Time_Demand": round(
                lead_time_demand, 2
            ),

            "Safety_Stock": round(
                safety_stock, 2
            ),

            "Reorder_Point": round(
                reorder_point, 2
            ),

            "Target_Stock": round(
                target_stock, 2
            ),

            "Recommended_Order_Quantity": round(
                reorder_quantity, 2
            ),

            "Days_of_Cover": (
                round(days_of_cover, 2)
                if np.isfinite(days_of_cover)
                else np.inf
            ),

            "Inventory_Status": status

        })

    return pd.DataFrame(results)


# ==================================================
# 7. GENERATE INVENTORY RECOMMENDATIONS
# ==================================================

def generate_recommendations():

    print("\n========== INVENTRA INVENTORY INTELLIGENCE ==========\n")

    print("Loading inventory inputs...")

    inventory = load_inventory()

    print("Loading demand forecasts...")

    forecast = load_forecast()

    print("Loading historical demand...")

    history = load_history()

    print("\nCalculating inventory metrics...")

    results = calculate_inventory_metrics(
        forecast,
        history,
        inventory
    )

    if results.empty:

        print("No inventory recommendations generated.")

        return results

    results = results.sort_values(
        "Recommended_Order_Quantity",
        ascending=False
    )

    os.makedirs(
        "data/processed",
        exist_ok=True
    )

    results.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\n========== INVENTORY RECOMMENDATIONS ==========\n")

    print(
        results.to_string(index=False)
    )

    print("\n========== INVENTORY SUMMARY ==========\n")

    print(
        results["Inventory_Status"].value_counts().to_string()
    )

    print(
        "\nTotal recommended replenishment:",
        round(
            results["Recommended_Order_Quantity"].sum(),
            2
        )
    )

    print("\nResults saved to:", OUTPUT_PATH)

    print("\n========== INVENTRA INVENTORY ENGINE READY ==========\n")

    return results


# ==================================================
# 8. RUN APPLICATION
# ==================================================

if __name__ == "__main__":

    generate_recommendations()