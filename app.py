import io
import zipfile

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.demand_forecasting import (
    FEATURES,
    TARGET,
    build_models,
    evaluate_models,
    generate_future_forecast,
    prepare_daily_features,
)
from src.inventory_optimization import (
    HOLDING_RATE,
    LEAD_TIME_DAYS,
    ORDERING_COST,
    compute_inventory_policy,
    prepare_inventory_demand,
)
from src.sales_analysis import (
    compute_executive_kpis,
    get_day_of_week_sales,
    get_monthly_trend,
    load_processed_data,
)
from src.transportation_optimization import (
    MAX_UNIT_COST,
    MIN_UNIT_COST,
    RANDOM_SEED,
    SUPPLY_BUFFER,
    TOP_N_SUPPLIERS,
    solve_transportation_lp,
)

# ---------------------------------------------------------------------------
# PAGE CONFIGURATION & MODERN ENTERPRISE THEME TOKENS
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Smart Business Operations",
    layout="wide",
    initial_sidebar_state="expanded",
)

THEME = {
    "navy": "#142B3B",          # Primary headings, actual sales, bold KPI values
    "teal": "#1D7370",          # Forecasts, positive indicators, active selection accent
    "teal_light": "#5BA3A0",    # Secondary comparisons (Gross Profit, Safety Stock, Capacity)
    "teal_soft": "#E7F2F1",     # Subtle teal active sidebar & hover background
    "teal_tint": "#B8D8D6",     # Supporting chart tone
    "bg": "#F4F7F8",            # Page background canvas
    "card": "#FFFFFF",          # Elevated card surface
    "border": "#DCE4E8",        # Subtle 1px card border
    "text": "#263746",          # Primary body text
    "muted": "#5C6F7E",         # Secondary descriptions & axis labels
    "green": "#15803D",         # Meaningful positive status (Optimal, Online)
    "green_bg": "#DCFCE7",      # Soft green status pill background
    "amber": "#B45309",         # Meaningful caution status (Overstocked, Moderate Return Rate)
    "red": "#B91C1C",           # Meaningful alert status (Understocked / Reorder Now)
}

st.markdown(
    f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"], .stMarkdown, p, li, label, input, select, textarea {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
    color: {THEME["text"]};
}}
body, p, .stMarkdown p {{
    font-size: 14px;
    font-weight: 400;
    line-height: 1.55;
}}
.stApp {{
    background-color: {THEME["bg"]};
}}
.block-container {{
    padding-top: 1.35rem;
    padding-bottom: 2.5rem;
    max-width: 1420px;
}}

/* Main Header (Consistent Across All Modules) */
.enterprise-header {{
    background-color: {THEME["card"]};
    border: 1px solid {THEME["border"]};
    border-radius: 10px;
    padding: 18px 24px;
    margin-bottom: 1.25rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 14px;
}}
.header-brand-group {{
    display: flex;
    align-items: center;
    gap: 14px;
}}
.app-main-title {{
    font-size: 24px;
    font-weight: 700;
    line-height: 1.2;
    letter-spacing: -0.02em;
    color: {THEME["navy"]};
    margin: 0;
}}
.header-subtitle {{
    font-size: 13.5px;
    font-weight: 400;
    color: {THEME["muted"]};
    margin: 3px 0 0 0;
}}
.header-meta-group {{
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
}}
.source-pill {{
    display: inline-flex;
    align-items: center;
    height: 30px;
    background-color: {THEME["bg"]};
    border: 1px solid {THEME["border"]};
    color: {THEME["text"]};
    font-size: 12px;
    font-weight: 500;
    padding: 0 12px;
    border-radius: 999px;
}}
.status-pill-online {{
    display: inline-flex;
    align-items: center;
    gap: 7px;
    height: 30px;
    background-color: {THEME["green_bg"]};
    color: {THEME["green"]};
    font-size: 12px;
    font-weight: 600;
    padding: 0 12px;
    border-radius: 999px;
}}
.status-dot-green {{
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background-color: {THEME["green"]};
    display: inline-block;
}}

/* Section Headings */
.section-eyebrow {{
    font-size: 11.5px;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: {THEME["teal"]};
    margin-bottom: 3px;
}}
.section-heading {{
    font-size: 20px;
    font-weight: 600;
    line-height: 1.3;
    letter-spacing: -0.015em;
    color: {THEME["navy"]};
    margin: 0;
}}
.section-subtext {{
    font-size: 13.5px;
    font-weight: 400;
    color: {THEME["muted"]};
    margin: 2px 0 0 0;
}}
h4 {{
    font-size: 15.5px !important;
    font-weight: 600 !important;
    color: {THEME["navy"]} !important;
    margin-top: 0.4rem !important;
    margin-bottom: 0.6rem !important;
}}

/* Uniform KPI Cards */
.kpi-card {{
    background-color: {THEME["card"]};
    border: 1px solid {THEME["border"]};
    border-radius: 10px;
    padding: 18px 20px;
    margin-bottom: 0.85rem;
    height: 126px;
    box-sizing: border-box;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
}}
.kpi-label {{
    font-size: 12.5px;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: {THEME["muted"]};
    margin: 0;
}}
.kpi-value {{
    font-size: 26px;
    font-weight: 700;
    line-height: 1.2;
    font-variant-numeric: tabular-nums;
    color: {THEME["navy"]};
    margin: 4px 0;
}}
.kpi-footer {{
    font-size: 12.5px;
    font-weight: 500;
    margin: 0;
}}
.kpi-tone-teal {{ color: {THEME["teal"]}; }}
.kpi-tone-green {{ color: {THEME["green"]}; }}
.kpi-tone-amber {{ color: {THEME["amber"]}; }}
.kpi-tone-red {{ color: {THEME["red"]}; }}
.kpi-tone-muted {{ color: {THEME["muted"]}; }}

/* Uniform Card Styling for Charts, Expanders & Tables */
div[data-testid="stPlotlyChart"],
div[data-testid="stExpander"],
div[data-testid="stDataFrame"] {{
    background-color: {THEME["card"]};
    border: 1px solid {THEME["border"]};
    border-radius: 10px;
}}
div[data-testid="stPlotlyChart"] {{
    padding: 12px 14px 6px 14px;
    margin-bottom: 0.65rem;
}}

/* Sidebar Redesign */
section[data-testid="stSidebar"] {{
    background-color: {THEME["card"]};
    border-right: 1px solid {THEME["border"]};
}}
.sidebar-brand-card {{
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 8px 6px 16px 6px;
    border-bottom: 1px solid {THEME["border"]};
    margin-bottom: 14px;
}}
.sidebar-brand-name {{
    font-size: 17.5px;
    font-weight: 700;
    letter-spacing: -0.015em;
    color: {THEME["navy"]};
    line-height: 1.2;
    margin: 0;
}}
.sidebar-brand-role {{
    font-size: 12.5px;
    font-weight: 500;
    color: {THEME["muted"]};
    margin: 3px 0 0 0;
}}
.sidebar-nav-heading {{
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: {THEME["muted"]};
    margin: 4px 0 8px 6px;
}}
section[data-testid="stSidebar"] div[role="radiogroup"] {{
    gap: 6px;
}}
section[data-testid="stSidebar"] div[role="radiogroup"] > label {{
    padding: 10px 12px;
    border-radius: 8px;
    margin-bottom: 2px;
    border: 1px solid transparent;
    transition: background-color 0.15s ease, border-color 0.15s ease;
}}
section[data-testid="stSidebar"] div[role="radiogroup"] > label p {{
    font-size: 14px !important;
    font-weight: 500 !important;
    color: {THEME["text"]} !important;
}}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {{
    background-color: {THEME["bg"]};
}}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {{
    background-color: {THEME["teal_soft"]} !important;
    border-color: rgba(29, 115, 112, 0.25) !important;
}}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {{
    color: {THEME["teal"]} !important;
    font-weight: 600 !important;
}}
.sidebar-meta-card {{
    background-color: {THEME["bg"]};
    border: 1px solid {THEME["border"]};
    border-radius: 10px;
    padding: 12px 14px;
    font-size: 12.5px;
    line-height: 1.65;
    color: {THEME["muted"]};
}}

/* Structured Insight Cards */
.insight-card {{
    background-color: {THEME["card"]};
    border: 1px solid {THEME["border"]};
    border-left: 3px solid {THEME["teal"]};
    border-radius: 10px;
    padding: 16px 18px;
    margin-bottom: 0.75rem;
}}
.insight-card-positive {{ border-left-color: {THEME["green"]}; }}
.insight-card-warning {{ border-left-color: {THEME["red"]}; }}
.insight-title {{
    font-size: 14.5px;
    font-weight: 600;
    color: {THEME["navy"]};
    margin: 0 0 6px 0;
}}
.insight-body {{
    font-size: 13.5px;
    color: {THEME["text"]};
    line-height: 1.55;
    margin: 0;
}}

/* Buttons */
.stButton > button[kind="primary"],
.stDownloadButton > button[kind="primary"] {{
    background-color: {THEME["navy"]} !important;
    border-color: {THEME["navy"]} !important;
    color: #FFFFFF !important;
    font-size: 13.5px !important;
    font-weight: 500 !important;
    border-radius: 8px !important;
}}
.stButton > button[kind="primary"]:hover,
.stDownloadButton > button[kind="primary"]:hover {{
    background-color: {THEME["teal"]} !important;
    border-color: {THEME["teal"]} !important;
}}
.stButton > button,
.stDownloadButton > button {{
    border-radius: 8px !important;
    font-size: 13.5px !important;
    font-weight: 500 !important;
}}

/* Responsive Adjustments */
@media (max-width: 768px) {{
    .block-container {{
        padding-left: 0.9rem;
        padding-right: 0.9rem;
        padding-top: 0.9rem;
    }}
    .app-main-title {{
        font-size: 21px;
    }}
    .enterprise-header {{
        padding: 14px 16px;
    }}
    .kpi-card {{
        height: auto;
        min-height: 110px;
        padding: 14px 16px;
    }}
    .kpi-value {{
        font-size: 23px;
    }}
}}
</style>""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# REUSABLE UI COMPONENTS (BRAND MARK, SECTION HEADER, KPI CARD, PLOTLY STYLE)
# ---------------------------------------------------------------------------
def get_brand_mark_svg(size: int = 40) -> str:
    """Return a clean geometric SVG brand mark in Navy and Teal."""
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 40 40" fill="none" xmlns="http://www.w3.org/2000/svg">'
        '<rect width="40" height="40" rx="9" fill="#142B3B"/>'
        '<rect x="9" y="21" width="5" height="10" rx="1.5" fill="#5BA3A0"/>'
        '<rect x="17.5" y="15" width="5" height="16" rx="1.5" fill="#1D7370"/>'
        '<rect x="26" y="9" width="5" height="22" rx="1.5" fill="#FFFFFF"/>'
        "</svg>"
    )


def render_section_header(eyebrow: str, title: str, subtitle: str) -> None:
    """Render a standardized enterprise section header."""
    st.markdown(
        f'<div style="margin: 0.1rem 0 1rem 0;">'
        f'<div class="section-eyebrow">{eyebrow}</div>'
        f'<h2 class="section-heading">{title}</h2>'
        f'<p class="section-subtext">{subtitle}</p>'
        "</div>",
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtext: str, tone: str = "teal") -> None:
    """Render a uniform KPI card with dark navy bold values and semantic subtext."""
    tone_class = f"kpi-tone-{tone}"
    st.markdown(
        f'<div class="kpi-card">'
        f'<p class="kpi-label">{label}</p>'
        f'<div class="kpi-value">{value}</div>'
        f'<p class="kpi-footer {tone_class}">{subtext}</p>'
        "</div>",
        unsafe_allow_html=True,
    )


def format_compact_currency(amount: float) -> str:
    """Format large dollar figures cleanly (e.g., $11.22M) while preserving precision."""
    abs_val = abs(amount)
    if abs_val >= 1_000_000:
        return f"${amount / 1_000_000:,.2f}M"
    if abs_val >= 100_000:
        return f"${amount:,.0f}"
    return f"${amount:,.2f}"


def style_plotly_fig(
    fig: go.Figure,
    height: int = 370,
    is_heatmap: bool = False,
    x_tickformat: str | None = None,
    y_tickformat: str | None = None,
) -> go.Figure:
    """Standardize chart typography, Navy/Teal hierarchy, number formats, and clean grid-free axes."""
    fig.update_layout(
        font=dict(family="Inter, sans-serif", size=12.5, color=THEME["text"]),
        title=dict(
            font=dict(family="Inter, sans-serif", size=15.5, color=THEME["navy"]),
            x=0.01,
            xanchor="left",
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=16, r=16, t=52, b=18),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            font=dict(size=12, color=THEME["muted"]),
        ),
        hoverlabel=dict(
            bgcolor=THEME["card"],
            bordercolor=THEME["border"],
            font=dict(family="Inter, sans-serif", size=12.5, color=THEME["text"]),
        ),
    )
    if not is_heatmap:
        fig.update_xaxes(
            showgrid=False,
            showline=True,
            linecolor=THEME["border"],
            tickformat=x_tickformat,
            tickfont=dict(color=THEME["muted"], size=11.5),
            title_font=dict(color=THEME["muted"], size=12),
        )
        fig.update_yaxes(
            showgrid=False,
            showline=True,
            linecolor=THEME["border"],
            zeroline=False,
            tickformat=y_tickformat,
            tickfont=dict(color=THEME["muted"], size=11.5),
            title_font=dict(color=THEME["muted"], size=12),
        )
    return fig


# ---------------------------------------------------------------------------
# CACHED DATA & MODEL PIPELINE HELPERS
# ---------------------------------------------------------------------------
@st.cache_data
def get_base_datasets() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load and cache cleaned datasets from data/processed/."""
    return load_processed_data()


def get_active_datasets() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return uploaded datasets if loaded in session state, otherwise default processed data."""
    if "custom_datasets" in st.session_state:
        return st.session_state["custom_datasets"]
    return get_base_datasets()


@st.cache_data
def get_forecast_features_from_df(sales_net: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build daily aggregate features from an in-memory sales DataFrame."""
    daily = sales_net.groupby("Transaction Date")[TARGET].sum().reset_index()
    daily = daily.sort_values("Transaction Date").reset_index(drop=True)

    daily["day_of_week"] = daily["Transaction Date"].dt.day_of_week
    daily["day_of_month"] = daily["Transaction Date"].dt.day
    daily["month"] = daily["Transaction Date"].dt.month
    daily["is_weekend"] = daily["day_of_week"].isin([5, 6]).astype(int)

    daily["lag_1"] = daily[TARGET].shift(1)
    daily["lag_7"] = daily[TARGET].shift(7)
    daily["lag_14"] = daily[TARGET].shift(14)
    daily["rolling_7"] = daily[TARGET].shift(1).rolling(window=7).mean()
    daily["rolling_14"] = daily[TARGET].shift(1).rolling(window=14).mean()

    daily_model = daily.dropna().reset_index(drop=True)
    return daily, daily_model


@st.cache_data
def run_cached_forecasting(
    test_days: int,
    horizon_days: int,
    override_model: str | None,
    use_custom: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, str, str]:
    """Run model benchmarking and recursive multi-day demand forecasting."""
    if use_custom and "custom_datasets" in st.session_state:
        sales_net, _, _ = st.session_state["custom_datasets"]
        daily, daily_model = get_forecast_features_from_df(sales_net)
    else:
        daily, daily_model = prepare_daily_features()

    results_df, test_df, best_model_name = evaluate_models(daily_model, test_days=test_days)
    active_model = override_model if override_model else best_model_name

    if active_model != best_model_name:
        train = daily_model.iloc[:-test_days]
        model_obj = build_models()[active_model]
        model_obj.fit(train[FEATURES], train[TARGET])
        test_df = test_df.copy()
        test_df["Predicted_Qty"] = model_obj.predict(test_df[FEATURES])

    future_df = generate_future_forecast(
        daily, daily_model, active_model, horizon_days=horizon_days
    )
    return daily, results_df, test_df, future_df, best_model_name, active_model


@st.cache_data
def get_inventory_base(use_custom: bool) -> pd.DataFrame:
    """Aggregate product-level demand velocity and active stock levels."""
    if use_custom and "custom_datasets" in st.session_state:
        sales_net, _, inv = st.session_state["custom_datasets"]
        total_days = (
            sales_net["Transaction Date"].max() - sales_net["Transaction Date"].min()
        ).days + 1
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
        return pd.merge(prod_stock, prod_demand, on="Product No", how="inner")

    return prepare_inventory_demand()


def build_transport_inputs_from_dfs(
    sales_net: pd.DataFrame,
    inv_opt: pd.DataFrame,
    top_n_suppliers: int,
    supply_buffer: float,
    min_unit_cost: float,
    max_unit_cost: float,
    seed: int = RANDOM_SEED,
) -> tuple[dict[str, int], dict[str, int], dict[tuple[str, str], float]]:
    """Construct store demand, supplier capacity, and seeded unit shipping costs."""
    total_reorder_units = int(inv_opt["Recommended_Order_Qty"].sum())

    store_sales = sales_net.groupby("Store")["Qty Sold"].sum()
    store_shares = store_sales / store_sales.sum()
    store_demand = (store_shares * total_reorder_units).round().astype(int).to_dict()

    top_suppliers = inv_opt.groupby("Supplier")["Total_Units_Sold"].sum().nlargest(top_n_suppliers)
    supplier_shares = top_suppliers / top_suppliers.sum()
    total_supply_pool = int(sum(store_demand.values()) * supply_buffer)
    supplier_capacity = (supplier_shares * total_supply_pool).round().astype(int).to_dict()

    np.random.seed(seed)
    suppliers = list(supplier_capacity.keys())
    stores = list(store_demand.keys())
    cost_matrix = {
        (sup, st): round(float(np.random.uniform(min_unit_cost, max_unit_cost)), 2)
        for sup in suppliers
        for st in stores
    }
    return store_demand, supplier_capacity, cost_matrix


def validate_and_process_uploaded_data(
    raw_sales: pd.DataFrame,
    raw_inv: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Validate schemas, audit data quality anomalies, and clean uploaded sales & inventory CSVs."""
    required_sales = {
        "Transaction Date",
        "Store",
        "Product No",
        "Product Category",
        "Qty Sold",
        "Sales Amount",
    }
    required_inv = {
        "Product No",
        "Product Category",
        "Supplier",
        "Qty on hand",
        "Stock Unit Cost Price",
    }

    missing_sales_cols = sorted(required_sales - set(raw_sales.columns))
    missing_inv_cols = sorted(required_inv - set(raw_inv.columns))

    if missing_sales_cols:
        raise ValueError(f"Sales CSV is missing required columns: {', '.join(missing_sales_cols)}")
    if missing_inv_cols:
        raise ValueError(
            f"Inventory CSV is missing required columns: {', '.join(missing_inv_cols)}"
        )

    sales = raw_sales.copy()
    if "Reason of Return" in sales.columns:
        sales = sales.drop(columns=["Reason of Return"])

    sales["Transaction Date"] = pd.to_datetime(sales["Transaction Date"], errors="coerce")
    invalid_sales_dates = int(sales["Transaction Date"].isna().sum())
    sales = sales.dropna(subset=["Transaction Date"]).copy()

    for col in ["Store", "Product No", "Product Category", "Sales Type"]:
        if col in sales.columns:
            sales[col] = sales[col].astype(str).str.strip()

    if "Sales Type" not in sales.columns:
        sales["Sales Type"] = np.where(sales["Qty Sold"] < 0, "Return", "Full Price")

    sales["Qty Sold"] = pd.to_numeric(sales["Qty Sold"], errors="coerce").fillna(0)
    sales["Sales Amount"] = pd.to_numeric(sales["Sales Amount"], errors="coerce").fillna(0.0)

    if "Gross Profit" not in sales.columns:
        if "Cost of Goods Sold" in sales.columns:
            cogs = pd.to_numeric(sales["Cost of Goods Sold"], errors="coerce").fillna(0.0)
            sales["Gross Profit"] = sales["Sales Amount"] - cogs
        elif "COGS" in sales.columns:
            cogs = pd.to_numeric(sales["COGS"], errors="coerce").fillna(0.0)
            sales["Gross Profit"] = sales["Sales Amount"] - cogs
        else:
            sales["Gross Profit"] = sales["Sales Amount"] * 0.44
    else:
        sales["Gross Profit"] = pd.to_numeric(sales["Gross Profit"], errors="coerce").fillna(0.0)

    sales["Year_Month"] = sales["Transaction Date"].dt.to_period("M").astype(str)
    sales["Day_of_Week"] = sales["Transaction Date"].dt.day_name()

    is_return_mask = (
        (sales["Qty Sold"] < 0)
        | (sales["Sales Amount"] < 0)
        | (sales["Sales Type"].str.lower() == "return")
    )
    returns_clean = sales[is_return_mask].copy().reset_index(drop=True)
    sales_net_clean = sales[~is_return_mask].copy().reset_index(drop=True)

    latest_sales_date = sales_net_clean["Transaction Date"].max()

    inv = raw_inv.copy()
    raw_inv_count = len(inv)

    for col in ["Product No", "Product Category", "Supplier", "Store"]:
        if col in inv.columns:
            inv[col] = inv[col].astype(str).str.strip()

    inv["Qty on hand"] = pd.to_numeric(inv["Qty on hand"], errors="coerce")
    inv["Stock Unit Cost Price"] = pd.to_numeric(inv["Stock Unit Cost Price"], errors="coerce")

    neg_stock_count = int((inv["Qty on hand"] < 0).sum())
    invalid_price_count = int(
        (inv["Stock Unit Cost Price"].isna() | (inv["Stock Unit Cost Price"] <= 0)).sum()
    )

    open_ended_count = 0
    if "End Date" in inv.columns:
        end_str = inv["End Date"].astype(str).str.strip()
        open_ended_mask = end_str.str.startswith("9999") | end_str.isin(["", "nan", "NaT", "None"])
        open_ended_count = int(open_ended_mask.sum())
        inv["End Date"] = pd.to_datetime(
            end_str.where(~open_ended_mask, str(latest_sales_date.date())),
            errors="coerce",
        ).fillna(latest_sales_date)
        inv["Is_Active_Stock"] = np.where(
            open_ended_mask | (inv["End Date"] >= latest_sales_date), 1, 0
        )
    else:
        inv["End Date"] = latest_sales_date
        inv["Is_Active_Stock"] = 1

    if "Start Date" in inv.columns:
        inv["Start Date"] = pd.to_datetime(inv["Start Date"], errors="coerce").fillna(
            latest_sales_date
        )
    else:
        inv["Start Date"] = latest_sales_date

    inv_clean = inv[
        (inv["Qty on hand"].notna())
        & (inv["Qty on hand"] >= 0)
        & (inv["Stock Unit Cost Price"].notna())
        & (inv["Stock Unit Cost Price"] > 0)
    ].copy().reset_index(drop=True)

    inv_clean["Cost of Stocks"] = inv_clean["Qty on hand"] * inv_clean["Stock Unit Cost Price"]

    audit_df = pd.DataFrame(
        [
            {"Dataset": "Sales", "Check": "Raw Records Uploaded", "Count": len(raw_sales)},
            {"Dataset": "Sales", "Check": "Invalid / Unparseable Dates Dropped", "Count": invalid_sales_dates},
            {"Dataset": "Sales", "Check": "Clean Net Sales Records", "Count": len(sales_net_clean)},
            {"Dataset": "Sales", "Check": "Separated Return Records", "Count": len(returns_clean)},
            {"Dataset": "Inventory", "Check": "Raw Stock Records Uploaded", "Count": raw_inv_count},
            {"Dataset": "Inventory", "Check": "Open-Ended Active Dates (9999-12-31) Standardized", "Count": open_ended_count},
            {"Dataset": "Inventory", "Check": "Negative Stock Records Filtered", "Count": neg_stock_count},
            {"Dataset": "Inventory", "Check": "Invalid Unit-Price Records Filtered", "Count": invalid_price_count},
            {"Dataset": "Inventory", "Check": "Valid Clean Inventory Records", "Count": len(inv_clean)},
        ]
    )

    return sales_net_clean, returns_clean, inv_clean, audit_df


# ---------------------------------------------------------------------------
# SIDEBAR & PERSISTENT APPLICATION HEADER
# ---------------------------------------------------------------------------
st.sidebar.markdown(
    f'<div class="sidebar-brand-card">{get_brand_mark_svg(40)}'
    '<div><p class="sidebar-brand-name">Smart Operations</p>'
    '<p class="sidebar-brand-role">Enterprise Analytics Suite</p></div></div>'
    '<div class="sidebar-nav-heading">Analytics Modules</div>',
    unsafe_allow_html=True,
)

NAV_MAP = {
    "▣  Executive Dashboard": "Executive Dashboard",
    "◷  Demand Forecasting": "Demand Forecasting",
    "◫  Inventory Management": "Inventory Management",
    "⇄  Transportation": "Transportation",
    "⛁  Data Management": "Data Management",
    "▤  Reports & Insights": "Reports & Insights",
}

selected_nav_label = st.sidebar.radio(
    "Analytics Modules",
    list(NAV_MAP.keys()),
    label_visibility="collapsed",
)
selected_page = NAV_MAP[selected_nav_label]

st.sidebar.divider()
active_source_label = (
    "Custom CSV Dataset" if "custom_datasets" in st.session_state else "Retail Benchmark Dataset"
)
st.sidebar.markdown(
    f'<div class="sidebar-meta-card">'
    f'<div><strong style="color:{THEME["navy"]};">Data Source:</strong> {active_source_label}</div>'
    f'<div><strong style="color:{THEME["navy"]};">ML Engine:</strong> Scikit-learn</div>'
    f'<div><strong style="color:{THEME["navy"]};">OR Solver:</strong> PuLP / HiGHS</div>'
    "</div>",
    unsafe_allow_html=True,
)

st.markdown(
    f'<div class="enterprise-header">'
    f'<div class="header-brand-group">{get_brand_mark_svg(38)}'
    '<div><h1 class="app-main-title">Smart Business Operations</h1>'
    '<p class="header-subtitle">Retail Commercial Intelligence, Machine Learning Forecasting &amp; Supply Chain Optimization</p></div></div>'
    f'<div class="header-meta-group"><span class="source-pill">{active_source_label}</span>'
    '<span class="status-pill-online"><span class="status-dot-green"></span>System online</span></div>'
    "</div>",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# MODULE 01: EXECUTIVE DASHBOARD
# ---------------------------------------------------------------------------
if selected_page == "Executive Dashboard":
    render_section_header(
        "Business Performance Overview",
        "Executive Dashboard",
        "Net revenue, gross profit margin, sales volume, inventory valuation, and store-level trends.",
    )

    sales_net, returns, inv = get_active_datasets()

    with st.expander("Filter Dashboard Data", expanded=True):
        f_col1, f_col2, f_col3 = st.columns([1.2, 1.4, 1.4])

        min_date = sales_net["Transaction Date"].min().date()
        max_date = sales_net["Transaction Date"].max().date()

        with f_col1:
            date_range = st.date_input(
                "Transaction Date Range",
                value=(min_date, max_date),
                min_value=min_date,
                max_value=max_date,
            )

        with f_col2:
            all_stores = sorted(sales_net["Store"].dropna().unique().tolist())
            selected_stores = st.multiselect(
                "Stores (all included by default)",
                options=all_stores,
                default=[],
            )

        with f_col3:
            all_categories = sorted(sales_net["Product Category"].dropna().unique().tolist())
            selected_categories = st.multiselect(
                "Product Categories (all included by default)",
                options=all_categories,
                default=[],
            )

    sales_filtered = sales_net.copy()
    returns_filtered = returns.copy()
    inv_filtered = inv.copy()

    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_dt, end_dt = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
        sales_filtered = sales_filtered[
            (sales_filtered["Transaction Date"] >= start_dt)
            & (sales_filtered["Transaction Date"] <= end_dt)
        ]
        if "Transaction Date" in returns_filtered.columns:
            returns_filtered = returns_filtered[
                (returns_filtered["Transaction Date"] >= start_dt)
                & (returns_filtered["Transaction Date"] <= end_dt)
            ]

    if selected_stores:
        sales_filtered = sales_filtered[sales_filtered["Store"].isin(selected_stores)]
        if "Store" in returns_filtered.columns:
            returns_filtered = returns_filtered[returns_filtered["Store"].isin(selected_stores)]
        if "Store" in inv_filtered.columns:
            inv_filtered = inv_filtered[inv_filtered["Store"].isin(selected_stores)]

    if selected_categories:
        sales_filtered = sales_filtered[
            sales_filtered["Product Category"].isin(selected_categories)
        ]
        if "Product Category" in returns_filtered.columns:
            returns_filtered = returns_filtered[
                returns_filtered["Product Category"].isin(selected_categories)
            ]
        if "Product Category" in inv_filtered.columns:
            inv_filtered = inv_filtered[
                inv_filtered["Product Category"].isin(selected_categories)
            ]

    if sales_filtered.empty:
        st.warning("No sales records match the selected filters. Adjust or clear filters above.")
        st.stop()

    kpis = compute_executive_kpis(sales_filtered, returns_filtered, inv_filtered)

    # 5 Distinct KPI Cards (Separating Sales Volume from Active Stock Value)
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card(
            "Net Revenue",
            format_compact_currency(kpis["total_net_revenue"]),
            f"Exact: ${kpis['total_net_revenue']:,.2f}",
            tone="teal",
        )
    with k2:
        render_kpi_card(
            "Gross Profit",
            format_compact_currency(kpis["total_gross_profit"]),
            f"↗ {kpis['profit_margin_pct']:.2f}% profit margin",
            tone="teal",
        )
    with k3:
        render_kpi_card(
            "Units Sold",
            f"{kpis['total_units_sold']:,.0f}",
            f"{len(sales_filtered):,} net sales records",
            tone="muted",
        )
    with k4:
        ret_rate = kpis["return_rate_pct"]
        ret_tone = "red" if ret_rate > 8.0 else ("amber" if ret_rate > 5.0 else "green")
        render_kpi_card(
            "Return Transaction Rate",
            f"{ret_rate:.2f}%",
            f"{len(returns_filtered):,} return transactions",
            tone=ret_tone,
        )
    with k5:
        render_kpi_card(
            "Active Stock Value",
            format_compact_currency(kpis["active_stock_value"]),
            f"Exact: ${kpis['active_stock_value']:,.2f}",
            tone="teal",
        )

    # Monthly Revenue & Gross Profit Trend (Navy = Actual Sales, Lighter Teal = Secondary Comparison)
    monthly_df = get_monthly_trend(sales_filtered)
    fig_monthly = go.Figure()
    fig_monthly.add_trace(
        go.Scatter(
            x=monthly_df["Year_Month"],
            y=monthly_df["Sales Amount"],
            mode="lines+markers",
            name="Net Revenue (Actual Sales)",
            line=dict(color=THEME["navy"], width=2.8, shape="spline"),
            fill="tozeroy",
            fillcolor="rgba(20, 43, 59, 0.07)",
            hovertemplate="$%{y:,.2f}<extra>Net Revenue</extra>",
        )
    )
    fig_monthly.add_trace(
        go.Scatter(
            x=monthly_df["Year_Month"],
            y=monthly_df["Gross Profit"],
            mode="lines+markers",
            name="Gross Profit",
            line=dict(color=THEME["teal_light"], width=2.6, shape="spline"),
            fill="tozeroy",
            fillcolor="rgba(91, 163, 160, 0.10)",
            hovertemplate="$%{y:,.2f}<extra>Gross Profit</extra>",
        )
    )
    fig_monthly.update_layout(
        title="Revenue Performance — Monthly Trend",
        xaxis_title="Month",
        yaxis_title="Amount ($)",
        hovermode="x unified",
    )
    st.plotly_chart(
        style_plotly_fig(fig_monthly, height=370, y_tickformat="$,.0f"),
        use_container_width=True,
    )

    # Category & Sales Type Row
    c_left, c_right = st.columns([1.3, 1])

    with c_left:
        top_cats = (
            sales_filtered.groupby("Product Category")["Sales Amount"]
            .sum()
            .nlargest(10)
            .sort_values(ascending=True)
            .reset_index()
        )
        fig_cats = px.bar(
            top_cats,
            x="Sales Amount",
            y="Product Category",
            orientation="h",
            title="Top 10 Product Categories by Net Revenue",
            color_discrete_sequence=[THEME["navy"]],
            labels={"Sales Amount": "Net Revenue ($)", "Product Category": ""},
        )
        fig_cats.update_traces(hovertemplate="%{y}: $%{x:,.2f}<extra></extra>")
        st.plotly_chart(
            style_plotly_fig(fig_cats, height=380, x_tickformat="$,.0f"),
            use_container_width=True,
        )

    with c_right:
        sales_type_df = (
            sales_filtered.groupby("Sales Type")["Sales Amount"]
            .sum()
            .reset_index()
            .sort_values("Sales Amount", ascending=False)
        )
        fig_type = px.pie(
            sales_type_df,
            names="Sales Type",
            values="Sales Amount",
            hole=0.58,
            title="Revenue Share by Sales Type",
            color_discrete_sequence=[
                THEME["navy"],
                THEME["teal"],
                THEME["teal_light"],
                THEME["teal_tint"],
                "#DCE4E8",
            ],
        )
        fig_type.update_traces(
            textposition="inside",
            textinfo="percent+label",
            hovertemplate="%{label}: $%{value:,.2f} (%{percent})<extra></extra>",
        )
        st.plotly_chart(
            style_plotly_fig(fig_type, height=380, is_heatmap=True),
            use_container_width=True,
        )

    # Store & Day-of-Week Row
    s_left, s_right = st.columns(2)

    with s_left:
        top_stores = (
            sales_filtered.groupby("Store")["Sales Amount"]
            .sum()
            .nlargest(10)
            .sort_values(ascending=True)
            .reset_index()
        )
        fig_stores = px.bar(
            top_stores,
            x="Sales Amount",
            y="Store",
            orientation="h",
            title="Top 10 Performing Stores by Net Revenue",
            color_discrete_sequence=[THEME["teal_light"]],
            labels={"Sales Amount": "Net Revenue ($)", "Store": ""},
        )
        fig_stores.update_traces(hovertemplate="%{y}: $%{x:,.2f}<extra></extra>")
        st.plotly_chart(
            style_plotly_fig(fig_stores, height=380, x_tickformat="$,.0f"),
            use_container_width=True,
        )

    with s_right:
        dow_df = get_day_of_week_sales(sales_filtered).reset_index()
        fig_dow = px.bar(
            dow_df,
            x="Day_of_Week",
            y="Qty Sold",
            title="Units Sold by Day of the Week",
            color_discrete_sequence=[THEME["navy"]],
            labels={"Day_of_Week": "Day of Week", "Qty Sold": "Units Sold"},
        )
        fig_dow.update_traces(hovertemplate="%{x}: %{y:,.0f} units<extra></extra>")
        st.plotly_chart(
            style_plotly_fig(fig_dow, height=380, y_tickformat=",.0f"),
            use_container_width=True,
        )

    with st.expander("Store Performance Breakdown Table", expanded=False):
        store_summary = (
            sales_filtered.groupby("Store")
            .agg(
                Net_Revenue=("Sales Amount", "sum"),
                Gross_Profit=("Gross Profit", "sum"),
                Units_Sold=("Qty Sold", "sum"),
                Transactions=("Sales Amount", "count"),
            )
            .reset_index()
            .sort_values("Net_Revenue", ascending=False)
        )
        store_summary["Profit_Margin_%"] = (
            store_summary["Gross_Profit"] / store_summary["Net_Revenue"] * 100
        ).round(2)
        st.dataframe(
            store_summary.style.format(
                {
                    "Net_Revenue": "${:,.2f}",
                    "Gross_Profit": "${:,.2f}",
                    "Units_Sold": "{:,.0f}",
                    "Transactions": "{:,}",
                    "Profit_Margin_%": "{:.2f}%",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

# ---------------------------------------------------------------------------
# MODULE 02: DEMAND FORECASTING
# ---------------------------------------------------------------------------
elif selected_page == "Demand Forecasting":
    render_section_header(
        "Predictive Analytics",
        "Demand Forecasting",
        "Chronological machine learning model benchmarking and multi-day recursive retail demand projection.",
    )

    with st.expander("Forecasting Configuration", expanded=True):
        fc1, fc2, fc3 = st.columns(3)
        with fc1:
            test_days = st.slider(
                "Chronological Holdout Window (Days)",
                min_value=14,
                max_value=60,
                value=30,
                step=1,
            )
        with fc2:
            horizon_days = st.slider(
                "Future Forecast Horizon (Days)",
                min_value=7,
                max_value=60,
                value=30,
                step=1,
            )
        with fc3:
            model_choice = st.selectbox(
                "Forecasting Model",
                options=["Auto (Best by RMSE)", "Gradient Boosting", "Random Forest", "Linear Regression"],
                index=0,
            )

    override_model = None if model_choice == "Auto (Best by RMSE)" else model_choice
    use_custom = "custom_datasets" in st.session_state

    with st.spinner("Training regression models and generating forecast..."):
        daily_df, results_df, test_df, future_df, best_model_name, active_model = (
            run_cached_forecasting(test_days, horizon_days, override_model, use_custom)
        )

    st.session_state["forecast_results_df"] = results_df
    st.session_state["forecast_future_df"] = future_df
    st.session_state["forecast_active_model"] = active_model

    active_metrics = results_df[results_df["Model"] == active_model].iloc[0]
    total_forecast_units = float(future_df["Forecasted_Qty"].sum())
    avg_daily_forecast = float(future_df["Forecasted_Qty"].mean())

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi_card(
            "Selected Model",
            active_model,
            f"Best by RMSE: {best_model_name}",
            tone="teal",
        )
    with m2:
        render_kpi_card(
            "Holdout RMSE",
            f"{active_metrics['RMSE']:.2f}",
            f"MAE: {active_metrics['MAE']:.2f} units",
            tone="muted",
        )
    with m3:
        mape_val = active_metrics["MAPE (%)"]
        mape_tone = "green" if mape_val <= 20.0 else ("amber" if mape_val <= 25.0 else "red")
        render_kpi_card(
            "Holdout MAPE",
            f"{mape_val:.2f}%",
            f"{test_days}-day chronological holdout",
            tone=mape_tone,
        )
    with m4:
        render_kpi_card(
            f"{horizon_days}-Day Forecast",
            f"{total_forecast_units:,.0f}",
            f"↗ {avg_daily_forecast:,.1f} units / day avg",
            tone="teal",
        )

    st.markdown("#### Model Benchmark Comparison")
    st.dataframe(
        results_df.style.format({"MAE": "{:.2f}", "RMSE": "{:.2f}", "MAPE (%)": "{:.2f}%"}),
        use_container_width=True,
        hide_index=True,
    )

    # Navy = Actual Sales, Teal = Forecast / Predicted
    fig_val = go.Figure()
    fig_val.add_trace(
        go.Scatter(
            x=test_df["Transaction Date"],
            y=test_df[TARGET],
            mode="lines+markers",
            name="Actual Daily Sales",
            line=dict(color=THEME["navy"], width=2.5),
            hovertemplate="%{y:,.0f} units<extra>Actual Sales</extra>",
        )
    )
    fig_val.add_trace(
        go.Scatter(
            x=test_df["Transaction Date"],
            y=test_df["Predicted_Qty"],
            mode="lines+markers",
            name=f"Forecast ({active_model})",
            line=dict(color=THEME["teal"], width=2.5, dash="dash"),
            hovertemplate="%{y:,.1f} units<extra>Forecast</extra>",
        )
    )
    fig_val.update_layout(
        title=f"{test_days}-Day Holdout Validation — Actual Sales vs. Forecast",
        xaxis_title="Date",
        yaxis_title="Units Sold",
        hovermode="x unified",
    )
    st.plotly_chart(
        style_plotly_fig(fig_val, height=370, y_tickformat=",.0f"),
        use_container_width=True,
    )

    recent_history = daily_df.tail(60)
    fig_future = go.Figure()
    fig_future.add_trace(
        go.Scatter(
            x=recent_history["Transaction Date"],
            y=recent_history[TARGET],
            mode="lines",
            name="Actual Sales (Last 60 Recorded Days)",
            line=dict(color=THEME["navy"], width=2.2),
            hovertemplate="%{y:,.0f} units<extra>Actual Sales</extra>",
        )
    )
    fig_future.add_trace(
        go.Scatter(
            x=future_df["Transaction Date"],
            y=future_df["Forecasted_Qty"],
            mode="lines+markers",
            name=f"{horizon_days}-Day Forecast ({active_model})",
            line=dict(color=THEME["teal"], width=2.8),
            fill="tozeroy",
            fillcolor="rgba(29, 115, 112, 0.12)",
            hovertemplate="%{y:,.1f} units<extra>Forecast</extra>",
        )
    )
    fig_future.update_layout(
        title=f"{horizon_days}-Day Future Daily Demand Forecast",
        xaxis_title="Date",
        yaxis_title="Units",
        hovermode="x unified",
    )
    st.plotly_chart(
        style_plotly_fig(fig_future, height=370, y_tickformat=",.0f"),
        use_container_width=True,
    )

    with st.expander(f"View {horizon_days}-Day Forecast Schedule Table", expanded=False):
        schedule_df = future_df.copy()
        schedule_df["Day of Week"] = pd.to_datetime(schedule_df["Transaction Date"]).dt.day_name()
        schedule_df["Transaction Date"] = pd.to_datetime(
            schedule_df["Transaction Date"]
        ).dt.strftime("%Y-%m-%d")
        schedule_df = schedule_df[["Transaction Date", "Day of Week", "Forecasted_Qty"]]
        st.dataframe(
            schedule_df.style.format({"Forecasted_Qty": "{:,.1f}"}),
            use_container_width=True,
            hide_index=True,
        )

# ---------------------------------------------------------------------------
# MODULE 03: INVENTORY MANAGEMENT
# ---------------------------------------------------------------------------
elif selected_page == "Inventory Management":
    render_section_header(
        "Operations Management",
        "Inventory Management",
        "Product-level Economic Order Quantity (EOQ), Safety Stock (SS), Reorder Point (ROP), and replenishment simulator.",
    )

    with st.expander("Inventory Policy Parameters", expanded=True):
        p1, p2, p3, p4 = st.columns(4)

        with p1:
            ordering_cost = st.number_input(
                "Ordering Cost S ($ / order)",
                min_value=10.0,
                max_value=250.0,
                value=float(ORDERING_COST),
                step=5.0,
            )

        with p2:
            holding_rate_pct = st.slider(
                "Annual Holding Rate h (%)",
                min_value=5,
                max_value=50,
                value=int(HOLDING_RATE * 100),
                step=1,
            )

        with p3:
            lead_time_days = st.slider(
                "Supplier Lead Time L (days)",
                min_value=1,
                max_value=30,
                value=int(LEAD_TIME_DAYS),
                step=1,
            )

        with p4:
            service_level_map = {
                "90% (Z = 1.28)": 1.28,
                "95% (Z = 1.65)": 1.65,
                "98% (Z = 2.05)": 2.05,
                "99% (Z = 2.33)": 2.33,
            }
            service_choice = st.selectbox(
                "Cycle Service Level",
                options=list(service_level_map.keys()),
                index=1,
            )
            z_score = service_level_map[service_choice]

    use_custom = "custom_datasets" in st.session_state
    inv_base = get_inventory_base(use_custom)
    inv_opt = compute_inventory_policy(
        inv_base,
        ordering_cost=ordering_cost,
        holding_rate=holding_rate_pct / 100.0,
        lead_time_days=lead_time_days,
        z_score=z_score,
    )

    st.session_state["inv_opt_df"] = inv_opt

    total_skus = len(inv_opt)
    understocked_skus = int((inv_opt["Stock_Status"] == "Understocked (Reorder Now)").sum())
    optimal_skus = int((inv_opt["Stock_Status"] == "Optimal").sum())
    overstocked_skus = int((inv_opt["Stock_Status"] == "Overstocked").sum())
    total_reorder_units = float(inv_opt["Recommended_Order_Qty"].sum())
    est_holding_cost = float(
        (((inv_opt["EOQ"] / 2) + inv_opt["Safety_Stock"]) * inv_opt["Holding_Cost_Unit"]).sum()
    )

    i1, i2, i3, i4 = st.columns(4)
    with i1:
        render_kpi_card(
            "Active Products",
            f"{total_skus:,}",
            f"{optimal_skus:,} optimal · {overstocked_skus:,} overstocked",
            tone="green",
        )
    with i2:
        render_kpi_card(
            "Reorder Alerts",
            f"{understocked_skus:,}",
            "SKUs below Reorder Point",
            tone="red" if understocked_skus > 0 else "green",
        )
    with i3:
        render_kpi_card(
            "Replenishment Volume",
            f"{total_reorder_units:,.0f}",
            "↗ Recommended EOQ order units",
            tone="teal",
        )
    with i4:
        render_kpi_card(
            "Est. Holding Cost",
            format_compact_currency(est_holding_cost),
            f"Exact: ${est_holding_cost:,.2f} / yr",
            tone="amber" if overstocked_skus > 0 else "muted",
        )

    ic_left, ic_right = st.columns([1, 1.3])

    with ic_left:
        status_counts = inv_opt["Stock_Status"].value_counts().reset_index()
        status_counts.columns = ["Stock_Status", "Products"]
        fig_status = px.pie(
            status_counts,
            names="Stock_Status",
            values="Products",
            hole=0.58,
            title="Inventory Stock Status Distribution",
            color="Stock_Status",
            color_discrete_map={
                "Optimal": THEME["navy"],
                "Understocked (Reorder Now)": THEME["red"],
                "Overstocked": THEME["teal_light"],
            },
        )
        fig_status.update_traces(
            textposition="inside",
            textinfo="value+percent",
            hovertemplate="%{label}: %{value:,} SKUs (%{percent})<extra></extra>",
        )
        st.plotly_chart(
            style_plotly_fig(fig_status, height=380, is_heatmap=True),
            use_container_width=True,
        )

    with ic_right:
        reorder_by_cat = (
            inv_opt.groupby("Product_Category")["Recommended_Order_Qty"]
            .sum()
            .nlargest(10)
            .sort_values(ascending=True)
            .reset_index()
        )
        fig_reorder_cat = px.bar(
            reorder_by_cat,
            x="Recommended_Order_Qty",
            y="Product_Category",
            orientation="h",
            title="Top 10 Categories by Recommended Reorder Units",
            color_discrete_sequence=[THEME["teal"]],
            labels={"Recommended_Order_Qty": "Recommended Order Units", "Product_Category": ""},
        )
        fig_reorder_cat.update_traces(hovertemplate="%{y}: %{x:,.0f} units<extra></extra>")
        st.plotly_chart(
            style_plotly_fig(fig_reorder_cat, height=380, x_tickformat=",.0f"),
            use_container_width=True,
        )

    cat_policy = (
        inv_opt.groupby("Product_Category")[["EOQ", "Safety_Stock"]]
        .sum()
        .nlargest(10, "EOQ")
        .sort_values("EOQ", ascending=True)
        .reset_index()
    )
    fig_eoq_ss = go.Figure()
    fig_eoq_ss.add_trace(
        go.Bar(
            y=cat_policy["Product_Category"],
            x=cat_policy["EOQ"],
            name="Economic Order Quantity (EOQ)",
            orientation="h",
            marker_color=THEME["navy"],
            hovertemplate="%{y}: %{x:,.0f} units<extra>EOQ</extra>",
        )
    )
    fig_eoq_ss.add_trace(
        go.Bar(
            y=cat_policy["Product_Category"],
            x=cat_policy["Safety_Stock"],
            name="Safety Stock",
            orientation="h",
            marker_color=THEME["teal_light"],
            hovertemplate="%{y}: %{x:,.0f} units<extra>Safety Stock</extra>",
        )
    )
    fig_eoq_ss.update_layout(
        barmode="group",
        title="Economic Order Quantity (EOQ) vs. Safety Stock by Top 10 Categories",
        xaxis_title="Units",
        yaxis_title="",
    )
    st.plotly_chart(
        style_plotly_fig(fig_eoq_ss, height=400, x_tickformat=",.0f"),
        use_container_width=True,
    )

    st.markdown("#### SKU-Level Inventory Optimization Schedule")
    tf1, tf2 = st.columns([1.3, 1.7])
    with tf1:
        status_filter = st.multiselect(
            "Filter by Stock Status",
            options=["Understocked (Reorder Now)", "Optimal", "Overstocked"],
            default=["Understocked (Reorder Now)"],
        )
    with tf2:
        sku_search = st.text_input(
            "Search Product No or Category",
            placeholder="e.g., PROD-100043 or Footwear",
        )

    table_df = inv_opt.copy()
    if status_filter:
        table_df = table_df[table_df["Stock_Status"].isin(status_filter)]
    if sku_search.strip():
        q = sku_search.strip().lower()
        table_df = table_df[
            table_df["Product No"].str.lower().str.contains(q, na=False)
            | table_df["Product_Category"].str.lower().str.contains(q, na=False)
        ]

    display_cols = [
        "Product No",
        "Product_Category",
        "Supplier",
        "Current_Stock",
        "Reorder_Point",
        "Safety_Stock",
        "EOQ",
        "Stock_Status",
        "Recommended_Order_Qty",
    ]
    table_df = table_df[display_cols].sort_values(
        ["Recommended_Order_Qty", "Product No"], ascending=[False, True]
    )

    st.dataframe(
        table_df.style.format(
            {
                "Current_Stock": "{:,.0f}",
                "Reorder_Point": "{:,.0f}",
                "Safety_Stock": "{:,.0f}",
                "EOQ": "{:,.0f}",
                "Recommended_Order_Qty": "{:,.0f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        label="Download Filtered Inventory Schedule (CSV)",
        data=table_df.to_csv(index=False).encode("utf-8"),
        file_name="inventory_replenishment_schedule.csv",
        mime="text/csv",
    )

# ---------------------------------------------------------------------------
# MODULE 04: TRANSPORTATION
# ---------------------------------------------------------------------------
elif selected_page == "Transportation":
    render_section_header(
        "Operations Research",
        "Transportation Optimization",
        "Linear Programming (PuLP + HiGHS) minimum-cost supplier-to-store shipment allocation model.",
    )

    sales_net, _, _ = get_active_datasets()
    use_custom = "custom_datasets" in st.session_state

    if "inv_opt_df" in st.session_state:
        inv_opt_active = st.session_state["inv_opt_df"]
    else:
        inv_opt_active = compute_inventory_policy(get_inventory_base(use_custom))
        st.session_state["inv_opt_df"] = inv_opt_active

    with st.expander("Linear Programming Solver Parameters", expanded=True):
        tc1, tc2, tc3, tc4 = st.columns(4)

        with tc1:
            top_n_suppliers = st.slider(
                "Active Suppliers (Top N)",
                min_value=3,
                max_value=10,
                value=int(TOP_N_SUPPLIERS),
                step=1,
            )

        with tc2:
            supply_buffer_pct = st.slider(
                "Supplier Capacity Buffer (%)",
                min_value=5,
                max_value=50,
                value=int(round((SUPPLY_BUFFER - 1.0) * 100)),
                step=5,
            )

        with tc3:
            min_unit_cost = st.number_input(
                "Min Unit Shipping Cost ($)",
                min_value=0.50,
                max_value=20.00,
                value=float(MIN_UNIT_COST),
                step=0.50,
            )

        with tc4:
            max_unit_cost = st.number_input(
                "Max Unit Shipping Cost ($)",
                min_value=1.00,
                max_value=50.00,
                value=float(MAX_UNIT_COST),
                step=0.50,
            )

    if max_unit_cost < min_unit_cost:
        st.error("Max Unit Shipping Cost must be greater than or equal to Min Unit Shipping Cost.")
        st.stop()

    total_reorder_units = int(inv_opt_active["Recommended_Order_Qty"].sum())
    if total_reorder_units <= 0:
        st.warning(
            "Current inventory policy requires 0 replenishment units. Adjust inventory parameters in Inventory Management to generate restock demand."
        )
        st.stop()

    with st.spinner("Solving minimum-cost transportation linear program..."):
        store_demand, supplier_capacity, cost_matrix = build_transport_inputs_from_dfs(
            sales_net=sales_net,
            inv_opt=inv_opt_active,
            top_n_suppliers=top_n_suppliers,
            supply_buffer=1.0 + (supply_buffer_pct / 100.0),
            min_unit_cost=min_unit_cost,
            max_unit_cost=max_unit_cost,
            seed=RANDOM_SEED,
        )
        transport_df, summary = solve_transportation_lp(
            store_demand, supplier_capacity, cost_matrix
        )

    st.session_state["transport_df"] = transport_df
    st.session_state["transport_summary"] = summary

    t1, t2, t3, t4 = st.columns(4)
    with t1:
        render_kpi_card(
            "Optimal Shipping Cost",
            f"${summary['optimal_cost']:,.2f}",
            f"Baseline: ${summary['baseline_cost']:,.2f}",
            tone="teal",
        )
    with t2:
        render_kpi_card(
            "Estimated Savings",
            f"${summary['savings']:,.2f}",
            f"↗ {summary['savings_pct']:.1f}% cost reduction",
            tone="teal",
        )
    with t3:
        render_kpi_card(
            "Units Shipped",
            f"{summary['total_demand_units']:,.0f}",
            f"Supply capacity: {summary['total_supply_capacity']:,.0f}",
            tone="muted",
        )
    with t4:
        render_kpi_card(
            "Active Routes",
            f"{summary['active_routes']}",
            f"Solver status: {summary['solver_status']}",
            tone="green" if summary["solver_status"] == "Optimal" else "amber",
        )

    tr_left, tr_right = st.columns(2)

    with tr_left:
        allocated_by_sup = transport_df.groupby("Supplier")["Units_Shipped"].sum().to_dict()
        sup_comp_df = pd.DataFrame(
            [
                {
                    "Supplier": sup,
                    "Available Capacity": cap,
                    "Allocated Units": allocated_by_sup.get(sup, 0),
                }
                for sup, cap in supplier_capacity.items()
            ]
        ).sort_values("Available Capacity", ascending=True)

        fig_sup = go.Figure()
        fig_sup.add_trace(
            go.Bar(
                y=sup_comp_df["Supplier"],
                x=sup_comp_df["Allocated Units"],
                name="Optimal Units Shipped",
                orientation="h",
                marker_color=THEME["navy"],
                hovertemplate="%{y}: %{x:,.0f} units<extra>Shipped</extra>",
            )
        )
        fig_sup.add_trace(
            go.Bar(
                y=sup_comp_df["Supplier"],
                x=sup_comp_df["Available Capacity"],
                name="Available Capacity",
                orientation="h",
                marker_color=THEME["teal_light"],
                hovertemplate="%{y}: %{x:,.0f} units<extra>Capacity</extra>",
            )
        )
        fig_sup.update_layout(
            barmode="group",
            title="Supplier Capacity vs. Optimal Shipped Units",
            xaxis_title="Units",
            yaxis_title="",
        )
        st.plotly_chart(
            style_plotly_fig(fig_sup, height=380, x_tickformat=",.0f"),
            use_container_width=True,
        )

    with tr_right:
        store_cost_df = (
            transport_df.groupby("Store")["Total_Route_Cost"]
            .sum()
            .nlargest(15)
            .sort_values(ascending=True)
            .reset_index()
        )
        fig_store_cost = px.bar(
            store_cost_df,
            x="Total_Route_Cost",
            y="Store",
            orientation="h",
            title="Top 15 Destination Stores by Optimal Shipping Cost",
            color_discrete_sequence=[THEME["teal"]],
            labels={"Total_Route_Cost": "Total Route Cost ($)", "Store": ""},
        )
        fig_store_cost.update_traces(hovertemplate="%{y}: $%{x:,.2f}<extra></extra>")
        st.plotly_chart(
            style_plotly_fig(fig_store_cost, height=380, x_tickformat="$,.0f"),
            use_container_width=True,
        )

    allocation_matrix = transport_df.pivot_table(
        index="Supplier",
        columns="Store",
        values="Units_Shipped",
        fill_value=0,
    )
    fig_heatmap = px.imshow(
        allocation_matrix,
        labels=dict(x="Destination Store", y="Supplier", color="Units Shipped"),
        title="LP Optimal Route Allocation Matrix (Supplier × Store)",
        color_continuous_scale=["#F4F7F8", "#B8D8D6", "#1D7370", "#142B3B"],
        aspect="auto",
    )
    st.plotly_chart(
        style_plotly_fig(fig_heatmap, height=340, is_heatmap=True),
        use_container_width=True,
    )

    st.markdown("#### Linear Programming Optimal Shipment Plan")
    tf_col1, tf_col2 = st.columns(2)

    with tf_col1:
        sup_options = sorted(transport_df["Supplier"].unique().tolist())
        selected_sups = st.multiselect(
            "Filter by Supplier (all included by default)",
            options=sup_options,
            default=[],
        )

    with tf_col2:
        store_options = sorted(transport_df["Store"].unique().tolist())
        selected_dest_stores = st.multiselect(
            "Filter by Destination Store (all included by default)",
            options=store_options,
            default=[],
        )

    plan_view = transport_df.copy()
    if selected_sups:
        plan_view = plan_view[plan_view["Supplier"].isin(selected_sups)]
    if selected_dest_stores:
        plan_view = plan_view[plan_view["Store"].isin(selected_dest_stores)]

    st.dataframe(
        plan_view.style.format(
            {
                "Units_Shipped": "{:,.0f}",
                "Unit_Shipping_Cost": "${:,.2f}",
                "Total_Route_Cost": "${:,.2f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        label="Download Optimal Transportation Plan (CSV)",
        data=plan_view.to_csv(index=False).encode("utf-8"),
        file_name="optimal_transportation_plan.csv",
        mime="text/csv",
    )

# ---------------------------------------------------------------------------
# MODULE 05: DATA MANAGEMENT
# ---------------------------------------------------------------------------
elif selected_page == "Data Management":
    render_section_header(
        "Data Engineering",
        "Data Management",
        "Dataset health diagnostics, schema validation, data quality auditing, and custom CSV ingestion.",
    )

    sales_net, returns, inv = get_active_datasets()

    banner_col, btn_col = st.columns([3.3, 1])
    with banner_col:
        if "custom_datasets" in st.session_state:
            st.success(
                "Validation active: Running on custom uploaded retail CSV datasets across all six modules."
            )
        else:
            st.info(
                "Validation active: Running on the default processed retail dataset (`data/processed/`)."
            )

    with btn_col:
        if "custom_datasets" in st.session_state:
            if st.button("Reset Default Dataset", use_container_width=True):
                for key in [
                    "custom_datasets",
                    "upload_audit_df",
                    "inv_opt_df",
                    "transport_df",
                    "transport_summary",
                    "forecast_results_df",
                    "forecast_future_df",
                    "forecast_active_model",
                ]:
                    st.session_state.pop(key, None)
                st.rerun()

    min_dt = sales_net["Transaction Date"].min().strftime("%Y-%m-%d")
    max_dt = sales_net["Transaction Date"].max().strftime("%Y-%m-%d")
    active_skus_count = int(inv[inv["Is_Active_Stock"] == 1]["Product No"].nunique())

    d1, d2, d3, d4 = st.columns(4)
    with d1:
        render_kpi_card(
            "Net Sales Rows",
            f"{len(sales_net):,}",
            f"{min_dt} to {max_dt}",
            tone="teal",
        )
    with d2:
        render_kpi_card(
            "Return Rows",
            f"{len(returns):,}",
            "Separated return ledger",
            tone="muted",
        )
    with d3:
        render_kpi_card(
            "Valid Inventory Rows",
            f"{len(inv):,}",
            f"{int((inv['Is_Active_Stock'] == 1).sum()):,} active records",
            tone="green",
        )
    with d4:
        render_kpi_card(
            "Entity Coverage",
            f"{sales_net['Store'].nunique()} Stores",
            f"{active_skus_count:,} active products",
            tone="teal",
        )

    st.markdown("#### Upload Custom Retail Datasets")
    with st.expander("Required CSV Schema Specification", expanded=False):
        st.markdown(
            """
            * **Retail Sales CSV:** `Transaction Date`, `Store`, `Product No`, `Product Category`, `Qty Sold`, `Sales Amount` *(optional: `Gross Profit`, `Cost of Goods Sold`, `Sales Type`, `Reason of Return`)*.
            * **Retail Inventory CSV:** `Product No`, `Product Category`, `Supplier`, `Qty on hand`, `Stock Unit Cost Price` *(optional: `Start Date`, `End Date`, `Store`)*.
            """
        )

    up_col1, up_col2 = st.columns(2)
    with up_col1:
        uploaded_sales = st.file_uploader(
            "Retail Sales CSV File",
            type=["csv"],
            key="uploader_sales_csv",
        )
    with up_col2:
        uploaded_inv = st.file_uploader(
            "Retail Inventory CSV File",
            type=["csv"],
            key="uploader_inv_csv",
        )

    if uploaded_sales is not None and uploaded_inv is not None:
        if st.button("Validate & Process Uploaded Datasets", type="primary"):
            try:
                with st.spinner("Validating schemas and auditing records..."):
                    raw_sales_df = pd.read_csv(uploaded_sales)
                    raw_inv_df = pd.read_csv(uploaded_inv)
                    s_clean, r_clean, i_clean, audit_df = validate_and_process_uploaded_data(
                        raw_sales_df, raw_inv_df
                    )
                    st.session_state["custom_datasets"] = (s_clean, r_clean, i_clean)
                    st.session_state["upload_audit_df"] = audit_df
                    for stale_key in [
                        "inv_opt_df",
                        "transport_df",
                        "transport_summary",
                        "forecast_results_df",
                        "forecast_future_df",
                        "forecast_active_model",
                    ]:
                        st.session_state.pop(stale_key, None)
                st.success("Validation passed. Custom datasets are now active across all modules.")
                st.rerun()
            except Exception as exc:
                st.error(f"Dataset Validation Error: {exc}")

    if "upload_audit_df" in st.session_state:
        st.markdown("#### Data Quality Audit Report")
        st.dataframe(
            st.session_state["upload_audit_df"].style.format({"Count": "{:,}"}),
            use_container_width=True,
            hide_index=True,
        )

    st.markdown("#### Dataset Previews & Schema Diagnostics")
    tab_sales, tab_returns, tab_inv, tab_schema = st.tabs(
        ["Net Sales", "Returns", "Inventory", "Column Diagnostics"]
    )

    with tab_sales:
        st.dataframe(sales_net.head(25), use_container_width=True, hide_index=True)
        st.download_button(
            "Download Cleaned Net Sales (CSV)",
            data=sales_net.to_csv(index=False).encode("utf-8"),
            file_name="sales_net_clean.csv",
            mime="text/csv",
        )

    with tab_returns:
        st.dataframe(returns.head(25), use_container_width=True, hide_index=True)
        st.download_button(
            "Download Cleaned Returns (CSV)",
            data=returns.to_csv(index=False).encode("utf-8"),
            file_name="returns_clean.csv",
            mime="text/csv",
        )

    with tab_inv:
        st.dataframe(inv.head(25), use_container_width=True, hide_index=True)
        st.download_button(
            "Download Cleaned Inventory (CSV)",
            data=inv.to_csv(index=False).encode("utf-8"),
            file_name="inventory_clean.csv",
            mime="text/csv",
        )

    with tab_schema:
        diag_rows = []
        for label, df_obj in [("Net Sales", sales_net), ("Returns", returns), ("Inventory", inv)]:
            for col in df_obj.columns:
                diag_rows.append(
                    {
                        "Table": label,
                        "Column": col,
                        "Data Type": str(df_obj[col].dtype),
                        "Missing Values": int(df_obj[col].isna().sum()),
                        "Unique Values": int(df_obj[col].nunique(dropna=True)),
                    }
                )
        st.dataframe(
            pd.DataFrame(diag_rows).style.format(
                {"Missing Values": "{:,}", "Unique Values": "{:,}"}
            ),
            use_container_width=True,
            hide_index=True,
        )

# ---------------------------------------------------------------------------
# MODULE 06: REPORTS & INSIGHTS
# ---------------------------------------------------------------------------
elif selected_page == "Reports & Insights":
    render_section_header(
        "Decision Support",
        "Reports & Insights",
        "Cross-module executive synthesis, structured operational recommendations, and downloadable report packages.",
    )

    sales_net, returns, inv = get_active_datasets()
    use_custom = "custom_datasets" in st.session_state

    kpis = compute_executive_kpis(sales_net, returns, inv)

    if (
        "forecast_results_df" in st.session_state
        and "forecast_future_df" in st.session_state
        and "forecast_active_model" in st.session_state
    ):
        results_df = st.session_state["forecast_results_df"]
        future_df = st.session_state["forecast_future_df"]
        active_model = st.session_state["forecast_active_model"]
    else:
        _, results_df, _, future_df, _, active_model = run_cached_forecasting(
            30, 30, None, use_custom
        )
        st.session_state["forecast_results_df"] = results_df
        st.session_state["forecast_future_df"] = future_df
        st.session_state["forecast_active_model"] = active_model

    if "inv_opt_df" in st.session_state:
        inv_opt_active = st.session_state["inv_opt_df"]
    else:
        inv_opt_active = compute_inventory_policy(get_inventory_base(use_custom))
        st.session_state["inv_opt_df"] = inv_opt_active

    if "transport_df" in st.session_state and "transport_summary" in st.session_state:
        transport_df = st.session_state["transport_df"]
        transport_summary = st.session_state["transport_summary"]
    else:
        store_demand, supplier_capacity, cost_matrix = build_transport_inputs_from_dfs(
            sales_net=sales_net,
            inv_opt=inv_opt_active,
            top_n_suppliers=TOP_N_SUPPLIERS,
            supply_buffer=SUPPLY_BUFFER,
            min_unit_cost=MIN_UNIT_COST,
            max_unit_cost=MAX_UNIT_COST,
            seed=RANDOM_SEED,
        )
        transport_df, transport_summary = solve_transportation_lp(
            store_demand, supplier_capacity, cost_matrix
        )
        st.session_state["transport_df"] = transport_df
        st.session_state["transport_summary"] = transport_summary

    active_model_row = results_df[results_df["Model"] == active_model].iloc[0]
    forecast_horizon = len(future_df)
    total_forecast_units = float(future_df["Forecasted_Qty"].sum())
    peak_forecast_row = future_df.loc[future_df["Forecasted_Qty"].idxmax()]
    peak_forecast_date = pd.to_datetime(peak_forecast_row["Transaction Date"]).strftime("%Y-%m-%d")

    total_skus = len(inv_opt_active)
    understocked_skus = int((inv_opt_active["Stock_Status"] == "Understocked (Reorder Now)").sum())
    overstocked_skus = int((inv_opt_active["Stock_Status"] == "Overstocked").sum())
    total_reorder_units = float(inv_opt_active["Recommended_Order_Qty"].sum())
    est_holding_cost = float(
        (
            ((inv_opt_active["EOQ"] / 2) + inv_opt_active["Safety_Stock"])
            * inv_opt_active["Holding_Cost_Unit"]
        ).sum()
    )

    top_store = sales_net.groupby("Store")["Sales Amount"].sum().idxmax()
    top_category = sales_net.groupby("Product Category")["Sales Amount"].sum().idxmax()
    top_reorder_cat = inv_opt_active.groupby("Product_Category")["Recommended_Order_Qty"].sum().idxmax()
    top_supplier = transport_df.groupby("Supplier")["Units_Shipped"].sum().idxmax()
    top_cost_store = transport_df.groupby("Store")["Total_Route_Cost"].sum().idxmax()

    r1, r2, r3, r4 = st.columns(4)
    with r1:
        render_kpi_card(
            "Net Revenue",
            format_compact_currency(kpis["total_net_revenue"]),
            f"↗ {kpis['profit_margin_pct']:.2f}% gross margin",
            tone="teal",
        )
    with r2:
        render_kpi_card(
            f"{forecast_horizon}-Day Forecast",
            f"{total_forecast_units:,.0f}",
            f"{active_model} ({active_model_row['MAPE (%)']:.2f}% MAPE)",
            tone="teal",
        )
    with r3:
        render_kpi_card(
            "Reorder Required",
            f"{total_reorder_units:,.0f}",
            f"{understocked_skus:,} of {total_skus:,} SKUs below ROP",
            tone="red" if understocked_skus > 0 else "green",
        )
    with r4:
        render_kpi_card(
            "Optimal Freight Cost",
            f"${transport_summary['optimal_cost']:,.2f}",
            f"↗ {transport_summary['savings_pct']:.1f}% savings vs. baseline",
            tone="teal",
        )

    st.markdown("#### Structured Operational Recommendations")
    in_col1, in_col2 = st.columns(2)

    with in_col1:
        st.markdown(
            f'<div class="insight-card insight-card-positive">'
            '<p class="insight-title">01. Commercial &amp; Margin Performance</p>'
            f'<p class="insight-body">Net revenue reached <strong>${kpis["total_net_revenue"]:,.2f}</strong> with '
            f'<strong>${kpis["total_gross_profit"]:,.2f}</strong> gross profit '
            f'(<strong>{kpis["profit_margin_pct"]:.2f}%</strong> margin) across '
            f'<strong>{kpis["total_units_sold"]:,.0f}</strong> units sold. '
            f'<strong>{top_store}</strong> leads store revenue and <strong>{top_category}</strong> '
            f'leads category sales, with a <strong>{kpis["return_rate_pct"]:.2f}%</strong> return transaction rate.</p>'
            "</div>"
            '<div class="insight-card insight-card-warning">'
            '<p class="insight-title">03. Inventory Replenishment &amp; Working Capital</p>'
            f'<p class="insight-body"><strong>{understocked_skus:,} SKUs</strong> are currently below their Reorder Point and require '
            f'<strong>{total_reorder_units:,.0f} replenishment units</strong> (led by '
            f'<strong>{top_reorder_cat}</strong>). Reviewing the <strong>{overstocked_skus:,} overstocked SKUs</strong> '
            f'can further reduce the <strong>${est_holding_cost:,.2f}</strong> estimated annual holding cost.</p>'
            "</div>",
            unsafe_allow_html=True,
        )

    with in_col2:
        st.markdown(
            f'<div class="insight-card">'
            '<p class="insight-title">02. Demand Forecasting Outlook</p>'
            f'<p class="insight-body"><strong>{active_model}</strong> achieved <strong>{active_model_row["RMSE"]:.2f} RMSE</strong> and '
            f'<strong>{active_model_row["MAPE (%)"]:.2f}% MAPE</strong> on the chronological holdout. '
            f'Over the next <strong>{forecast_horizon} days</strong>, demand is projected at '
            f'<strong>{total_forecast_units:,.0f} units</strong>, peaking on '
            f'<strong>{peak_forecast_date}</strong> (<strong>{peak_forecast_row["Forecasted_Qty"]:,.1f} units</strong>).</p>'
            "</div>"
            '<div class="insight-card insight-card-positive">'
            '<p class="insight-title">04. Supply Chain &amp; LP Transportation Plan</p>'
            f'<p class="insight-body">The HiGHS solver allocated all <strong>{transport_summary["total_demand_units"]:,.0f} replenishment units</strong> '
            f'across <strong>{transport_summary["active_routes"]} optimal routes</strong> for '
            f'<strong>${transport_summary["optimal_cost"]:,.2f}</strong>—saving '
            f'<strong>${transport_summary["savings"]:,.2f} ({transport_summary["savings_pct"]:.1f}%)</strong> vs. baseline. '
            f'<strong>{top_supplier}</strong> handles the largest volume, while <strong>{top_cost_store}</strong> '
            "has the highest inbound route cost.</p>"
            "</div>",
            unsafe_allow_html=True,
        )

    st.markdown("#### Consolidated Executive Scorecard")
    exec_summary_df = pd.DataFrame(
        [
            {"Module": "Sales Analysis", "Key Metric": "Total Net Revenue", "Result": f"${kpis['total_net_revenue']:,.2f}"},
            {"Module": "Sales Analysis", "Key Metric": "Gross Profit (Profit Margin)", "Result": f"${kpis['total_gross_profit']:,.2f} ({kpis['profit_margin_pct']:.2f}%)"},
            {"Module": "Sales Analysis", "Key Metric": "Total Units Sold", "Result": f"{kpis['total_units_sold']:,.0f} units"},
            {"Module": "Sales Analysis", "Key Metric": "Return Transaction Rate", "Result": f"{kpis['return_rate_pct']:.2f}%"},
            {"Module": "Sales Analysis", "Key Metric": "Active Stock Value", "Result": f"${kpis['active_stock_value']:,.2f}"},
            {"Module": "Demand Forecasting", "Key Metric": f"Selected Model ({active_model})", "Result": f"{active_model_row['RMSE']:.2f} RMSE / {active_model_row['MAPE (%)']:.2f}% MAPE"},
            {"Module": "Demand Forecasting", "Key Metric": f"{forecast_horizon}-Day Projected Demand", "Result": f"{total_forecast_units:,.0f} units"},
            {"Module": "Inventory Management", "Key Metric": "Active Products Analyzed", "Result": f"{total_skus:,} SKUs ({understocked_skus:,} Understocked)"},
            {"Module": "Inventory Management", "Key Metric": "Recommended Replenishment", "Result": f"{total_reorder_units:,.0f} units (${est_holding_cost:,.2f} est. holding cost)"},
            {"Module": "Transportation Optimization", "Key Metric": "Optimal Shipping Cost", "Result": f"${transport_summary['optimal_cost']:,.2f} (vs. ${transport_summary['baseline_cost']:,.2f} baseline)"},
            {"Module": "Transportation Optimization", "Key Metric": "Estimated Cost Savings", "Result": f"${transport_summary['savings']:,.2f} ({transport_summary['savings_pct']:.1f}%) across {transport_summary['active_routes']} routes"},
        ]
    )
    st.dataframe(exec_summary_df, use_container_width=True, hide_index=True)

    report_md = f"""# Smart Business Operations Analytics — Executive Report

## Executive Summary Scorecard
| Module | Key Metric | Result |
| :--- | :--- | :--- |
""" + "\n".join(
        f"| {row['Module']} | {row['Key Metric']} | {row['Result']} |"
        for _, row in exec_summary_df.iterrows()
    ) + f"""

## Key Operational Recommendations
1. **Commercial Focus:** Prioritize stock availability in top-performing store **{top_store}** and category **{top_category}**, which drive the highest net revenue within the **{kpis['profit_margin_pct']:.2f}%** overall gross margin.
2. **Demand Readiness:** Align short-term staffing and store receiving schedules around the projected **{total_forecast_units:,.0f}-unit** demand over the next **{forecast_horizon} days** (peak expected on **{peak_forecast_date}**).
3. **Inventory Replenishment:** Execute immediate purchase orders for the **{understocked_skus:,} understocked SKUs** (**{total_reorder_units:,.0f} units**, led by **{top_reorder_cat}**) and review the **{overstocked_skus:,} overstocked SKUs** to trim annual holding costs.
4. **Logistics Execution:** Dispatch replenishment orders using the **{transport_summary['active_routes']}-route** HiGHS optimal shipment plan (**${transport_summary['optimal_cost']:,.2f}**, saving **{transport_summary['savings_pct']:.1f}%** against baseline), led by supplier **{top_supplier}**.
"""

    with st.expander("Preview Executive Markdown Report", expanded=False):
        st.markdown(report_md)

    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("Executive_Operations_Report.md", report_md)
        zf.writestr("executive_summary_scorecard.csv", exec_summary_df.to_csv(index=False))
        zf.writestr("demand_forecast_schedule.csv", future_df.to_csv(index=False))
        zf.writestr("inventory_optimization_results.csv", inv_opt_active.to_csv(index=False))
        zf.writestr("optimal_transportation_plan.csv", transport_df.to_csv(index=False))

    st.markdown("#### Export Decision-Support Deliverables")
    ex1, ex2, ex3, ex4, ex5 = st.columns(5)

    with ex1:
        st.download_button(
            "Executive Report (.md)",
            data=report_md.encode("utf-8"),
            file_name="Executive_Operations_Report.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with ex2:
        st.download_button(
            "Scorecard (.csv)",
            data=exec_summary_df.to_csv(index=False).encode("utf-8"),
            file_name="executive_summary_scorecard.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with ex3:
        st.download_button(
            "Forecast Plan (.csv)",
            data=future_df.to_csv(index=False).encode("utf-8"),
            file_name="demand_forecast_schedule.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with ex4:
        st.download_button(
            "Inventory Policy (.csv)",
            data=inv_opt_active.to_csv(index=False).encode("utf-8"),
            file_name="inventory_optimization_results.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with ex5:
        st.download_button(
            "All Exports (.zip)",
            data=zip_buffer.getvalue(),
            file_name="Smart_Operations_Analytics_Exports.zip",
            mime="application/zip",
            type="primary",
            use_container_width=True,
        )