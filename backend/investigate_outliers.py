import pandas as pd

# Load cleaned transaction data
df = pd.read_csv(
    "data/processed/cleaned_retail_data.csv"
)

df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

print("\n========== OUTLIER INVESTIGATION ==========\n")

# Investigate product 23843
product = "23843"

product_data = df[
    df["StockCode"].astype(str) == product
].copy()

print("PRODUCT 23843 TRANSACTION SUMMARY")
print("----------------------------------")

print("Total transactions:", len(product_data))
print("Total quantity:", product_data["Quantity"].sum())
print("Maximum quantity:", product_data["Quantity"].max())
print("Average quantity:", product_data["Quantity"].mean())

print("\nLARGEST TRANSACTIONS")
print("----------------------------------")

print(
    product_data.sort_values(
        "Quantity", ascending=False
    )[
        ["InvoiceNo", "InvoiceDate", "StockCode",
         "Description", "Quantity", "UnitPrice"]
    ].head(15).to_string(index=False)
)

print("\nTRANSACTIONS ON 9 DECEMBER 2011")
print("----------------------------------")

day_data = product_data[
    product_data["InvoiceDate"].dt.date
    == pd.Timestamp("2011-12-09").date()
]

print(day_data.to_string(index=False))

print("\n========== INVESTIGATION COMPLETED ==========")