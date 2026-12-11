"""
Sales Analysis Module
Computes executive retail KPIs, aggregates sales trends, and generates EDA visualizations.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"

DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def load_processed_data(
    processed_dir: Path = PROCESSED_DATA_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load cleaned sales, returns, and inventory datasets."""
    sales_net = pd.read_csv(processed_dir / "sales_net_clean.csv", parse_dates=["Transaction Date"])
    returns = pd.read_csv(processed_dir / "returns_clean.csv", parse_dates=["Transaction Date"])
    inv = pd.read_csv(processed_dir / "inventory_clean.csv", parse_dates=["Start Date", "End Date"])
    return sales_net, returns, inv


def compute_executive_kpis(
    sales_net: pd.DataFrame,
    returns: pd.DataFrame,
    inv: pd.DataFrame,
) -> dict[str, float]:
    """Calculate core executive KPIs from cleaned retail datasets."""
    total_revenue = float(sales_net["Sales Amount"].sum())
    total_profit = float(sales_net["Gross Profit"].sum())
    profit_margin = (total_profit / total_revenue) * 100 if total_revenue else 0.0
    total_units_sold = float(sales_net["Qty Sold"].sum())
    total_txns = len(sales_net) + len(returns)
    return_rate = (len(returns) / total_txns) * 100 if total_txns else 0.0
    active_stock_value = float(inv[inv["Is_Active_Stock"] == 1]["Cost of Stocks"].sum())

    return {
        "total_net_revenue": total_revenue,
        "total_gross_profit": total_profit,
        "profit_margin_pct": profit_margin,
        "total_units_sold": total_units_sold,
        "return_rate_pct": return_rate,
        "active_stock_value": active_stock_value,
    }


def get_monthly_trend(sales_net: pd.DataFrame) -> pd.DataFrame:
    """Aggregate monthly net revenue and gross profit."""
    return (
        sales_net.groupby("Year_Month")[["Sales Amount", "Gross Profit"]]
        .sum()
        .reset_index()
    )


def get_day_of_week_sales(sales_net: pd.DataFrame) -> pd.DataFrame:
    """Aggregate units sold and revenue by day of the week (Mon–Sun)."""
    return (
        sales_net.groupby("Day_of_Week")[["Qty Sold", "Sales Amount"]]
        .sum()
        .reindex(DAY_ORDER)
    )


def generate_sales_charts(
    sales_net: pd.DataFrame,
    output_dir: Path = FIGURES_DIR,
    show: bool = False,
) -> None:
    """Generate and save core sales EDA charts."""
    sns.set_theme(style="whitegrid")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Monthly Revenue vs. Gross Profit Trend
    monthly = get_monthly_trend(sales_net)
    plt.figure(figsize=(11, 5))
    plt.plot(monthly["Year_Month"], monthly["Sales Amount"], marker="o", linewidth=2.5, label="Revenue")
    plt.plot(monthly["Year_Month"], monthly["Gross Profit"], marker="s", linewidth=2.5, label="Gross Profit")
    plt.title("Monthly Revenue vs. Gross Profit Trend", fontsize=14, fontweight="bold")
    plt.xlabel("Month")
    plt.ylabel("Amount ($)")
    plt.xticks(rotation=45)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "monthly_revenue_profit_trend.png", dpi=150)
    if show:
        plt.show()
    plt.close()

    # 2. Top 10 Product Categories & Sales Type Breakdown
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    top_cats = sales_net.groupby("Product Category")["Sales Amount"].sum().nlargest(10).sort_values()
    top_cats.plot(kind="barh", ax=axes[0], color="#2b5c8f")
    axes[0].set_title("Top 10 Product Categories by Revenue", fontweight="bold")
    axes[0].set_xlabel("Total Revenue ($)")

    sales_type = sales_net.groupby("Sales Type")["Sales Amount"].sum().sort_values(ascending=False)
    sales_type.plot(kind="bar", ax=axes[1], color="#e07a5f")
    axes[1].set_title("Revenue by Sales Type", fontweight="bold")
    axes[1].set_ylabel("Total Revenue ($)")
    axes[1].tick_params(axis="x", rotation=30)
    plt.tight_layout()
    plt.savefig(output_dir / "category_and_sales_type.png", dpi=150)
    if show:
        plt.show()
    plt.close()

    # 3. Top 10 Performing Stores by Net Revenue
    top_stores = sales_net.groupby("Store")["Sales Amount"].sum().nlargest(10).sort_values()
    plt.figure(figsize=(10, 5))
    top_stores.plot(kind="barh", color="#2a9d8f")
    plt.title("Top 10 Performing Stores by Net Revenue", fontsize=14, fontweight="bold")
    plt.xlabel("Total Net Revenue ($)")
    plt.ylabel("Store")
    plt.tight_layout()
    plt.savefig(output_dir / "top_10_stores.png", dpi=150)
    if show:
        plt.show()
    plt.close()

    # 4. Total Units Sold by Day of the Week
    dow_sales = get_day_of_week_sales(sales_net)
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(x=dow_sales.index, y=dow_sales["Qty Sold"], color="#1E4D3B", ax=ax)
    ax.set_title("Total Units Sold by Day of the Week", fontweight="bold")
    ax.set_xlabel("Day of the Week")
    ax.set_ylabel("Total Units Sold")
    plt.grid(axis="y", linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(output_dir / "day_of_week_units_sold.png", dpi=150)
    if show:
        plt.show()
    plt.close()


def run_sales_analysis(save_charts: bool = True) -> dict[str, float]:
    """Run the full sales analysis pipeline and print executive KPIs."""
    sales_net, returns, inv = load_processed_data()
    kpis = compute_executive_kpis(sales_net, returns, inv)

    print("=== EXECUTIVE BUSINESS KPIs ===")
    print(f"Total Net Revenue:      ${kpis['total_net_revenue']:,.2f}")
    print(f"Total Gross Profit:     ${kpis['total_gross_profit']:,.2f}")
    print(f"Overall Profit Margin:  {kpis['profit_margin_pct']:.2f}%")
    print(f"Total Units Sold:       {kpis['total_units_sold']:,.0f}")
    print(f"Return Rate (by txns):  {kpis['return_rate_pct']:.2f}%")
    print(f"Current Active Stock $: ${kpis['active_stock_value']:,.2f}")

    if save_charts:
        generate_sales_charts(sales_net)
        print(f"Charts saved to {FIGURES_DIR}")

    return kpis


if __name__ == "__main__":
    run_sales_analysis()