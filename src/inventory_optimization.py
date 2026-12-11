"""
Inventory Optimization Module
Calculates EOQ, Safety Stock, Reorder Points (ROP), and replenishment quantities per product.

Note: ordering_cost ($50), holding_rate (20%), lead_time (7 days), and service_level (95%, Z=1.65)
are simulated business assumptions used for optimization modeling, not observed historical data.
"""

from pathlib import Path
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

# Operations Management Parameters
ORDERING_COST = 50.0   # S: fixed cost per replenishment order ($)
HOLDING_RATE = 0.20    # h: annual holding cost rate (20% of unit cost)
LEAD_TIME_DAYS = 7     # L: supplier lead time (days)
SERVICE_LEVEL = 0.95   # Target cycle service level
Z_SCORE = 1.65         # Z-score corresponding to 95% service level


def prepare_inventory_demand(
    sales_net_path: Path = PROCESSED_DATA_DIR / "sales_net_clean.csv",
    inventory_path: Path = PROCESSED_DATA_DIR / "inventory_clean.csv",
) -> pd.DataFrame:
    """Aggregate product-level demand velocity and merge with active stock levels."""
    sales_net = pd.read_csv(sales_net_path, parse_dates=["Transaction Date"])
    inv = pd.read_csv(inventory_path, parse_dates=["Start Date", "End Date"])

    total_days = (sales_net["Transaction Date"].max() - sales_net["Transaction Date"].min()).days + 1

    # 1. Daily demand per Product No
    daily_prod = (
        sales_net.groupby(["Product No", "Transaction Date"])["Qty Sold"]
        .sum()
        .reset_index()
    )
    prod_demand = (
        daily_prod.groupby("Product No")["Qty Sold"]
        .agg(Total_Units_Sold="sum", Demand_Std_Daily="std")
        .reset_index()
    )
    prod_demand["Demand_Std_Daily"] = prod_demand["Demand_Std_Daily"].fillna(0.0)
    prod_demand["Avg_Daily_Demand"] = prod_demand["Total_Units_Sold"] / total_days
    prod_demand["Annual_Demand"] = prod_demand["Avg_Daily_Demand"] * 365

    # 2. Active stock and average unit cost per Product No
    active_inv = inv[inv["Is_Active_Stock"] == 1]
    prod_stock = (
        active_inv.groupby("Product No")
        .agg(
            Product_Category=("Product Category", "first"),
            Supplier=("Supplier", "first"),
            Current_Stock=("Qty on hand", "sum"),
            Unit_Cost=("Stock Unit Cost Price", "mean"),
        )
        .reset_index()
    )

    # 3. Merge demand and current stock
    return pd.merge(prod_stock, prod_demand, on="Product No", how="inner")


def classify_stock(row: pd.Series) -> str:
    """Classify inventory status based on Current Stock, Reorder Point, and EOQ."""
    if row["Current_Stock"] < row["Reorder_Point"]:
        return "Understocked (Reorder Now)"
    if row["Current_Stock"] > (row["Reorder_Point"] + row["EOQ"]):
        return "Overstocked"
    return "Optimal"


def compute_inventory_policy(
    inv_opt: pd.DataFrame,
    ordering_cost: float = ORDERING_COST,
    holding_rate: float = HOLDING_RATE,
    lead_time_days: int = LEAD_TIME_DAYS,
    z_score: float = Z_SCORE,
) -> pd.DataFrame:
    """Apply EOQ, Safety Stock, Reorder Point, and replenishment order quantities."""
    df = inv_opt.copy()

    # Annual Holding Cost per Unit (H = h * C)
    df["Holding_Cost_Unit"] = df["Unit_Cost"] * holding_rate

    # Economic Order Quantity: EOQ = sqrt((2 * D * S) / H)
    df["EOQ"] = np.ceil(
        np.sqrt((2 * df["Annual_Demand"] * ordering_cost) / df["Holding_Cost_Unit"])
    )

    # Safety Stock: SS = Z * sigma_d * sqrt(L)
    df["Safety_Stock"] = np.ceil(
        z_score * df["Demand_Std_Daily"] * np.sqrt(lead_time_days)
    )

    # Reorder Point: ROP = (d_avg * L) + SS
    df["Reorder_Point"] = np.ceil(
        (df["Avg_Daily_Demand"] * lead_time_days) + df["Safety_Stock"]
    )

    # Stock Status & Recommended Order Quantity
    df["Stock_Status"] = df.apply(classify_stock, axis=1)
    df["Recommended_Order_Qty"] = np.where(
        df["Stock_Status"] == "Understocked (Reorder Now)",
        df["EOQ"],
        0.0,
    )

    return df


def build_inventory_parameters(
    inv_opt: pd.DataFrame,
    lead_time_days: int = LEAD_TIME_DAYS,
    ordering_cost: float = ORDERING_COST,
    service_level: float = SERVICE_LEVEL,
) -> pd.DataFrame:
    """Build the standardized inventory parameters table for documentation and modeling."""
    return pd.DataFrame(
        {
            "item": inv_opt["Product No"],
            "store": "ALL_STORES",
            "unit_cost": inv_opt["Unit_Cost"],
            "lead_time": lead_time_days,
            "ordering_cost": ordering_cost,
            "holding_cost": inv_opt["Holding_Cost_Unit"],
            "service_level": service_level,
        }
    )


def run_inventory_optimization(
    processed_dir: Path = PROCESSED_DATA_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Execute the full inventory optimization pipeline and export processed CSVs."""
    inv_base = prepare_inventory_demand(
        processed_dir / "sales_net_clean.csv",
        processed_dir / "inventory_clean.csv",
    )
    inv_opt = compute_inventory_policy(inv_base)
    params = build_inventory_parameters(inv_opt)

    inv_opt.to_csv(processed_dir / "inventory_optimization_results.csv", index=False)
    params.to_csv(processed_dir / "inventory_parameters.csv", index=False)

    est_holding_cost = (
        ((inv_opt["EOQ"] / 2) + inv_opt["Safety_Stock"]) * inv_opt["Holding_Cost_Unit"]
    ).sum()

    print(f"Products ready for Inventory Optimization: {len(inv_opt):,}")
    print("\n=== INVENTORY OPTIMIZATION SUMMARY ===")
    print(inv_opt["Stock_Status"].value_counts().to_string())
    print(f"\nTotal Recommended Units to Order: {inv_opt['Recommended_Order_Qty'].sum():,.0f}")
    print(f"Total Estimated Annual Holding Cost: ${est_holding_cost:,.2f}")
    print(f"Saved inventory_optimization_results.csv and inventory_parameters.csv to {processed_dir}")

    return inv_opt, params


if __name__ == "__main__":
    run_inventory_optimization()