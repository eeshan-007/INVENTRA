import pandas as pd
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT_DIR / "data" / "processed" / "daily_product_demand.csv"
OUTPUT_PATH = ROOT_DIR / "data" / "processed" / "selected_products.csv"


def select_products():

    df = pd.read_csv(DATA_PATH)

    df["Date"] = pd.to_datetime(df["Date"])
    df["StockCode"] = df["StockCode"].astype(str)

    summary = df.groupby("StockCode").agg(
        Total_Demand=("Daily_Demand", "sum"),
        Active_Days=("Date", "nunique"),
        Average_Daily_Demand=("Daily_Demand", "mean"),
        Maximum_Daily_Demand=("Daily_Demand", "max"),
        Demand_Std=("Daily_Demand", "std")
    )

    summary["Peak_Demand_Share"] = (
        summary["Maximum_Daily_Demand"]
        / summary["Total_Demand"]
    ) * 100

    selected = summary[
        (summary["Active_Days"] >= 100) &
        (summary["Peak_Demand_Share"] < 20)
    ].copy()

    selected = selected.sort_values(
        "Total_Demand",
        ascending=False
    ).head(20)

    if selected.empty:
        raise ValueError(
            "No products meet the selection criteria. "
            "The uploaded dataset may not contain enough history."
        )

    selected = selected.reset_index()

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    selected.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("Selected products:", len(selected))

    return selected


if __name__ == "__main__":
    select_products()