"""
Data Processing Module
Cleans raw retail sales and inventory datasets and exports processed CSV files.
"""

from pathlib import Path
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"


def clean_sales_data(raw_sales_path: Path = RAW_DATA_DIR / "retail_sales_ml_apl.csv") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load and clean the raw retail sales dataset, returning all sales, net sales, and returns."""
    sales = pd.read_csv(raw_sales_path)

    # 1. Drop completely empty column if present
    if "Reason of Return" in sales.columns:
        sales = sales.drop(columns=["Reason of Return"])

    # 2. Convert Transaction Date to datetime
    sales["Transaction Date"] = pd.to_datetime(sales["Transaction Date"])

    # 3. Strip extra whitespace from text columns
    text_cols = sales.select_dtypes(include=["object", "string"]).columns
    for col in text_cols:
        sales[col] = sales[col].str.strip()

    # 4. Create derived business metrics
    sales["Gross Profit"] = sales["Sales Amount"] - sales["Cogs"]
    sales["Profit Margin (%)"] = np.where(
        sales["Sales Amount"] != 0,
        (sales["Gross Profit"] / sales["Sales Amount"]) * 100,
        0.0,
    )

    # 5. Extract time helper columns for EDA & Power BI
    sales["Year_Month"] = sales["Transaction Date"].dt.to_period("M").astype(str)
    sales["Day_of_Week"] = sales["Transaction Date"].dt.day_name()

    # 6. Separate Net Sales (non-returns) vs Returns
    sales_net = sales[sales["Is Return"] == 0].copy()
    returns = sales[sales["Is Return"] == 1].copy()

    return sales, sales_net, returns


def clean_inventory_data(
    max_sales_date: str,
    raw_inventory_path: Path = RAW_DATA_DIR / "retail_inventory_ml_apl.csv",
) -> pd.DataFrame:
    """Load and clean the raw retail inventory dataset, filtering out negative stock and invalid prices."""
    inv = pd.read_csv(raw_inventory_path)

    # 1. Flag open-ended active records (9999-12-31) before converting dates
    inv["Is_Active_Stock"] = (inv["End Date"] == "9999-12-31").astype(int)

    # 2. Replace 9999-12-31 with the dataset's latest sales date
    inv["End Date"] = inv["End Date"].replace("9999-12-31", max_sales_date)

    # 3. Convert dates to datetime and calculate holding days
    inv["Start Date"] = pd.to_datetime(inv["Start Date"])
    inv["End Date"] = pd.to_datetime(inv["End Date"])
    inv["Holding_Days"] = (inv["End Date"] - inv["Start Date"]).dt.days + 1

    # 4. Flag data quality anomalies
    inv["Has_Negative_Stock"] = (inv["Qty on hand"] < 0).astype(int)
    inv["Has_Invalid_Price"] = (
        (inv["Stock Unit Cost Price"] <= 0) | (inv["Stock Unit Selling Price"] <= 0)
    ).astype(int)

    # 5. Keep only valid rows for inventory valuation & optimization
    inv_valid = inv[(inv["Qty on hand"] >= 0) & (inv["Has_Invalid_Price"] == 0)].copy()

    return inv_valid


def run_data_cleaning_pipeline(
    raw_dir: Path = RAW_DATA_DIR,
    output_dir: Path = PROCESSED_DATA_DIR,
) -> None:
    """Execute the full sales and inventory cleaning pipeline and save processed CSVs."""
    output_dir.mkdir(parents=True, exist_ok=True)

    sales_all, sales_net, returns = clean_sales_data(raw_dir / "retail_sales_ml_apl.csv")
    max_date = sales_all["Transaction Date"].max().strftime("%Y-%m-%d")
    inv_valid = clean_inventory_data(max_date, raw_dir / "retail_inventory_ml_apl.csv")

    sales_all.to_csv(output_dir / "sales_all_clean.csv", index=False)
    sales_net.to_csv(output_dir / "sales_net_clean.csv", index=False)
    returns.to_csv(output_dir / "returns_clean.csv", index=False)
    inv_valid.to_csv(output_dir / "inventory_clean.csv", index=False)

    print(f"Total cleaned sales rows: {len(sales_all):,}")
    print(f"Regular sales rows (Is Return == 0): {len(sales_net):,}")
    print(f"Return rows (Is Return == 1): {len(returns):,}")
    print(f"Valid clean inventory rows: {len(inv_valid):,}")
    print(f"All cleaned datasets saved successfully to {output_dir}")


if __name__ == "__main__":
    run_data_cleaning_pipeline()