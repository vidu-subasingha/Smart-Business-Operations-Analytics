"""
Transportation Optimization Module
Solves a Linear Programming (LP) transportation problem using PuLP (HiGHS)
to minimize supplier-to-store shipping costs while meeting store restock demand.

Note: Unit shipping costs ($2.50–$12.00) and the 15% supplier capacity buffer
are simulated assumptions used for optimization modeling, not observed freight rates.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pulp


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

TOP_N_SUPPLIERS = 5
SUPPLY_BUFFER = 1.15
MIN_UNIT_COST = 2.50
MAX_UNIT_COST = 12.00
RANDOM_SEED = 42


def prepare_transportation_inputs(
    sales_net_path: Path = PROCESSED_DATA_DIR / "sales_net_clean.csv",
    inv_opt_path: Path = PROCESSED_DATA_DIR / "inventory_optimization_results.csv",
    top_n_suppliers: int = TOP_N_SUPPLIERS,
    supply_buffer: float = SUPPLY_BUFFER,
    min_unit_cost: float = MIN_UNIT_COST,
    max_unit_cost: float = MAX_UNIT_COST,
    seed: int = RANDOM_SEED,
) -> tuple[dict[str, int], dict[str, int], dict[tuple[str, str], float]]:
    """Build store restock demand, supplier capacity, and simulated unit shipping cost matrix."""
    sales_net = pd.read_csv(sales_net_path)
    inv_opt = pd.read_csv(inv_opt_path)

    # 1. Total units needed to reorder
    total_reorder_units = int(inv_opt["Recommended_Order_Qty"].sum())

    # 2. Allocate restock demand across stores proportional to sales volume
    store_sales = sales_net.groupby("Store")["Qty Sold"].sum()
    store_shares = store_sales / store_sales.sum()
    store_demand = (store_shares * total_reorder_units).round().astype(int).to_dict()

    # 3. Select Top N suppliers by volume with capacity buffer above total demand
    top_suppliers = inv_opt.groupby("Supplier")["Total_Units_Sold"].sum().nlargest(top_n_suppliers)
    supplier_shares = top_suppliers / top_suppliers.sum()
    total_supply_pool = int(sum(store_demand.values()) * supply_buffer)
    supplier_capacity = (supplier_shares * total_supply_pool).round().astype(int).to_dict()

    # 4. Reproducible unit shipping cost matrix
    np.random.seed(seed)
    suppliers = list(supplier_capacity.keys())
    stores = list(store_demand.keys())
    cost_matrix = {
        (sup, st): round(float(np.random.uniform(min_unit_cost, max_unit_cost)), 2)
        for sup in suppliers
        for st in stores
    }

    return store_demand, supplier_capacity, cost_matrix


def solve_transportation_lp(
    store_demand: dict[str, int],
    supplier_capacity: dict[str, int],
    cost_matrix: dict[tuple[str, str], float],
) -> tuple[pd.DataFrame, dict[str, float | int | str]]:
    """Formulate and solve the minimum-cost transportation LP using HiGHS."""
    suppliers = list(supplier_capacity.keys())
    stores = list(store_demand.keys())
    routes = [(sup, st) for sup in suppliers for st in stores]

    prob = pulp.LpProblem("Retail_Transportation_Optimization", pulp.LpMinimize)
    ship_vars = prob.add_variable_dict("Ship", (suppliers, stores), lowBound=0, cat="Continuous")

    # Objective: Minimize Total Transportation Cost
    prob += (
        pulp.lpSum([ship_vars[sup, st] * cost_matrix[(sup, st)] for (sup, st) in routes]),
        "Total_Shipping_Cost",
    )

    # Supply constraints
    for sup in suppliers:
        prob += (
            pulp.lpSum([ship_vars[sup, st] for st in stores]) <= supplier_capacity[sup],
            f"Supply_{sup}",
        )

    # Demand constraints
    for st in stores:
        prob += (
            pulp.lpSum([ship_vars[sup, st] for sup in suppliers]) == store_demand[st],
            f"Demand_{st}",
        )

    stats = prob.solve(pulp.HiGHS(msg=False))

    plan_rows = []
    for sup, st in routes:
        qty = ship_vars[sup, st].varValue
        if qty and qty > 0:
            unit_cost = cost_matrix[(sup, st)]
            plan_rows.append(
                {
                    "Supplier": sup,
                    "Store": st,
                    "Units_Shipped": round(qty),
                    "Unit_Shipping_Cost": unit_cost,
                    "Total_Route_Cost": round(qty * unit_cost, 2),
                }
            )

    transport_df = (
        pd.DataFrame(plan_rows)
        .sort_values("Total_Route_Cost", ascending=False)
        .reset_index(drop=True)
    )

    optimal_cost = float(transport_df["Total_Route_Cost"].sum())
    avg_unit_cost = float(np.mean(list(cost_matrix.values())))
    baseline_cost = float(sum(store_demand.values()) * avg_unit_cost)
    savings = baseline_cost - optimal_cost
    savings_pct = (savings / baseline_cost) * 100 if baseline_cost else 0.0

    summary = {
        "solver_status": stats.status_str,
        "total_demand_units": sum(store_demand.values()),
        "total_supply_capacity": sum(supplier_capacity.values()),
        "baseline_cost": baseline_cost,
        "optimal_cost": optimal_cost,
        "savings": savings,
        "savings_pct": savings_pct,
        "active_routes": len(transport_df),
    }

    return transport_df, summary


def run_transportation_optimization(
    processed_dir: Path = PROCESSED_DATA_DIR,
) -> tuple[pd.DataFrame, dict[str, float | int | str]]:
    """Run the full transportation optimization pipeline and export transportation_plan.csv."""
    store_demand, supplier_capacity, cost_matrix = prepare_transportation_inputs(
        processed_dir / "sales_net_clean.csv",
        processed_dir / "inventory_optimization_results.csv",
    )
    transport_df, summary = solve_transportation_lp(store_demand, supplier_capacity, cost_matrix)

    transport_df.to_csv(processed_dir / "transportation_plan.csv", index=False)

    print(f"Total Store Restock Demand: {summary['total_demand_units']:,} units across {len(store_demand)} stores")
    print(f"Total Supplier Capacity:    {summary['total_supply_capacity']:,} units across {len(supplier_capacity)} suppliers")
    print("\n=== TRANSPORTATION OPTIMIZATION RESULTS ===")
    print(f"Solver Status:          {summary['solver_status']}")
    print(f"Baseline Shipping Cost: ${summary['baseline_cost']:,.2f}")
    print(f"Optimal Shipping Cost:  ${summary['optimal_cost']:,.2f}")
    print(f"Estimated Cost Savings: ${summary['savings']:,.2f} ({summary['savings_pct']:.1f}%)")
    print(f"Active Shipping Routes: {summary['active_routes']}")
    print(f"Saved transportation_plan.csv to {processed_dir}")

    return transport_df, summary


if __name__ == "__main__":
    run_transportation_optimization()