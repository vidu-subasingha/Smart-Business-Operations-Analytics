import io
import math
import zipfile
from datetime import timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from scipy.optimize import linprog
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error

# ==============================================================================
# 1. PAGE CONFIG & CONSTANTS
# ==============================================================================
st.set_page_config(
    page_title="Smart Business Operations | Enterprise Analytics Suite",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAVY = "#142B3B"
TEAL_DARK = "#1D7370"
TEAL_MID = "#549692"
TEAL_LIGHT = "#B8D4D2"
SLATE_PALE = "#E1E7EC"
SLATE_TEXT = "#5A6B7C"
BORDER_COLOR = "#DCE3EA"
BG_COLOR = "#F4F7F9"
CARD_BG = "#FFFFFF"

PLOTLY_CONFIG = {
    "displayModeBar": True,
    "displaylogo": False,
    "scrollZoom": False,
    "modeBarButtonsToRemove": [
        "pan2d",
        "select2d",
        "lasso2d",
        "zoom2d",
        "autoScale2d",
    ],
}

MODULES = [
    ("Executive Dashboard", "▣"),
    ("Demand Forecasting", "📈"),
    ("Inventory Management", "📦"),
    ("Transportation", "⇄"),
    ("Data Management", "🗄️"),
    ("Reports & Insights", "📑"),
]


def render_html(raw_html: str) -> None:
    """Strip leading whitespace per line so Streamlit Markdown never renders raw <div> code blocks."""
    cleaned = "\n".join(line.strip() for line in raw_html.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def get_brand_svg(size: int = 38) -> str:
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 40 40" fill="none" '
        f'xmlns="http://www.w3.org/2000/svg" style="flex-shrink:0;display:block;">'
        f'<rect width="40" height="40" rx="10" fill="#142B3B"/>'
        f'<rect x="9" y="21" width="5.5" height="10" rx="2.5" fill="#7BB3B0"/>'
        f'<rect x="17.25" y="15" width="5.5" height="16" rx="2.5" fill="#549692"/>'
        f'<rect x="25.5" y="9" width="5.5" height="22" rx="2.5" fill="#FFFFFF"/>'
        f"</svg>"
    )


# ==============================================================================
# 2. SESSION STATE & GLOBAL STYLING
# ==============================================================================
if "active_module" not in st.session_state:
    st.session_state.active_module = "Executive Dashboard"
if "sidebar_collapsed" not in st.session_state:
    st.session_state.sidebar_collapsed = False


def inject_global_css(collapsed: bool) -> None:
    sidebar_css = (
        """
        section[data-testid="stSidebar"] {
            width: 76px !important;
            min-width: 76px !important;
            max-width: 76px !important;
            background-color: #FFFFFF !important;
            border-right: 1px solid #DCE3EA !important;
            transition: width 0.2s ease !important;
        }
        section[data-testid="stSidebar"] > div:first-child {
            padding: 0.9rem 0.45rem !important;
            align-items: center !important;
        }
        section[data-testid="stSidebar"] .stButton > button {
            width: 48px !important;
            height: 44px !important;
            padding: 0 !important;
            margin: 0 auto !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            font-size: 1.15rem !important;
            border-radius: 10px !important;
        }
        """
        if collapsed
        else """
        section[data-testid="stSidebar"] {
            width: 268px !important;
            min-width: 268px !important;
            max-width: 268px !important;
            background-color: #FFFFFF !important;
            border-right: 1px solid #DCE3EA !important;
            transition: width 0.2s ease !important;
        }
        section[data-testid="stSidebar"] > div:first-child {
            padding: 1.1rem 0.95rem !important;
        }
        section[data-testid="stSidebar"] .stButton > button {
            width: 100% !important;
            justify-content: flex-start !important;
            text-align: left !important;
            padding: 0.56rem 0.85rem !important;
            border-radius: 9px !important;
            font-size: 0.89rem !important;
        }
        """
    )

    css = f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
        color: #142B3B;
    }}

    .stApp {{
        background-color: {BG_COLOR};
    }}

    /* Hide native Streamlit sidebar collapse arrow so custom rail toggle controls width cleanly */
    [data-testid="collapsedControl"],
    [data-testid="stSidebarCollapseButton"] {{
        display: none !important;
    }}

    {sidebar_css}

    /* Sidebar Navigation Button States */
    section[data-testid="stSidebar"] .stButton > button[kind="primary"] {{
        background-color: {TEAL_DARK} !important;
        border: 1px solid {TEAL_DARK} !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
        box-shadow: 0 2px 6px rgba(29, 115, 112, 0.22) !important;
    }}
    section[data-testid="stSidebar"] .stButton > button[kind="secondary"] {{
        background-color: #FFFFFF !important;
        border: 1px solid #E5EBF1 !important;
        color: #1E3547 !important;
        font-weight: 500 !important;
    }}
    section[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {{
        background-color: #F2F6F9 !important;
        border-color: #CBD6E2 !important;
        color: #142B3B !important;
    }}

    /* Main Content Container */
    .block-container {{
        padding-top: 1.35rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1460px !important;
    }}

    /* Hero Banner */
    .hero-card {{
        background: #FFFFFF;
        border: 1px solid {BORDER_COLOR};
        border-radius: 14px;
        padding: 1.15rem 1.45rem;
        margin-bottom: 1.15rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        box-shadow: 0 1px 3px rgba(20, 43, 59, 0.04);
    }}
    .hero-left {{
        display: flex;
        align-items: center;
        gap: 0.95rem;
    }}
    .hero-title {{
        font-size: 1.42rem;
        font-weight: 700;
        color: #142B3B;
        line-height: 1.2;
        margin: 0;
    }}
    .hero-subtitle {{
        font-size: 0.85rem;
        color: #5A6B7C;
        margin-top: 0.22rem;
    }}
    .hero-badges {{
        display: flex;
        align-items: center;
        gap: 0.55rem;
        flex-wrap: wrap;
    }}
    .badge-dataset {{
        background: #EFF4F8;
        color: #1E3547;
        border: 1px solid #D6E0EA;
        border-radius: 999px;
        padding: 0.3rem 0.78rem;
        font-size: 0.78rem;
        font-weight: 600;
    }}
    .badge-online {{
        background: #E8F5F3;
        color: #1D7370;
        border: 1px solid #BCE0DC;
        border-radius: 999px;
        padding: 0.3rem 0.78rem;
        font-size: 0.78rem;
        font-weight: 600;
    }}

    /* Section Header */
    .section-hdr {{
        margin: 0.25rem 0 0.85rem 0;
    }}
    .section-hdr h2 {{
        font-size: 1.18rem;
        font-weight: 700;
        color: #142B3B;
        margin: 0;
    }}
    .section-hdr p {{
        font-size: 0.83rem;
        color: #5A6B7C;
        margin: 0.18rem 0 0 0;
    }}

    /* KPI Cards */
    .kpi-card {{
        background: #FFFFFF;
        border: 1px solid {BORDER_COLOR};
        border-radius: 12px;
        padding: 0.95rem 1.1rem;
        box-shadow: 0 1px 2px rgba(20, 43, 59, 0.03);
        height: 100%;
    }}
    .kpi-label {{
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        color: #627485;
        margin-bottom: 0.32rem;
    }}
    .kpi-value {{
        font-size: 1.52rem;
        font-weight: 700;
        color: #142B3B;
        line-height: 1.18;
    }}
    .kpi-delta-pos {{
        font-size: 0.78rem;
        font-weight: 600;
        color: #1D7370;
        margin-top: 0.32rem;
    }}
    .kpi-delta-warn {{
        font-size: 0.78rem;
        font-weight: 600;
        color: #C0392B;
        margin-top: 0.32rem;
    }}
    .kpi-delta-neutral {{
        font-size: 0.78rem;
        font-weight: 500;
        color: #5A6B7C;
        margin-top: 0.32rem;
    }}

    /* Chart Card Wrapper */
    div[data-testid="stVerticalBlockBorderWrapper"] {{
        background: #FFFFFF !important;
        border: 1px solid {BORDER_COLOR} !important;
        border-radius: 12px !important;
        padding: 0.55rem 0.75rem !important;
        box-shadow: 0 1px 3px rgba(20, 43, 59, 0.03) !important;
    }}

    /* Primary & Secondary Action Buttons */
    .stButton > button[kind="primary"],
    .stDownloadButton > button[kind="primary"] {{
        background-color: {NAVY} !important;
        border: 1px solid {NAVY} !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
        border-radius: 9px !important;
    }}
    .stButton > button[kind="primary"] *,
    .stDownloadButton > button[kind="primary"] * {{
        color: #FFFFFF !important;
    }}
    .stButton > button[kind="secondary"],
    .stDownloadButton > button[kind="secondary"] {{
        background-color: #FFFFFF !important;
        border: 1px solid #CBD6E2 !important;
        color: #142B3B !important;
        font-weight: 600 !important;
        border-radius: 9px !important;
    }}
    .stButton > button[kind="secondary"]:hover,
    .stDownloadButton > button[kind="secondary"]:hover {{
        background-color: #F2F6F9 !important;
        border-color: #9FB1C4 !important;
    }}

    /* Reports & Insights: Strict 01 -> 02 -> 03 -> 04 Grid with Uniform Borders */
    .rec-grid {{
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 14px;
        margin: 0.5rem 0 1.2rem 0;
    }}
    @media (max-width: 820px) {{
        .rec-grid {{
            grid-template-columns: 1fr;
        }}
    }}
    .rec-card {{
        background: #FFFFFF;
        border: 1px solid {BORDER_COLOR};
        border-radius: 12px;
        padding: 1rem 1.15rem;
        box-shadow: 0 1px 2px rgba(20, 43, 59, 0.03);
    }}
    .rec-card-title {{
        font-size: 0.94rem;
        font-weight: 700;
        color: #142B3B;
        margin-bottom: 0.35rem;
    }}
    .rec-card-body {{
        font-size: 0.84rem;
        line-height: 1.5;
        color: #4A5B6C;
    }}

    /* Sidebar Metadata Box */
    .sb-meta {{
        background: #F7FAFC;
        border: 1px solid #E2E9F0;
        border-radius: 10px;
        padding: 0.75rem 0.85rem;
        margin-top: 1.1rem;
        font-size: 0.76rem;
        color: #5A6B7C;
        line-height: 1.55;
    }}
    .sb-meta b {{
        color: #142B3B;
    }}
    .sb-section-lbl {{
        font-size: 0.68rem;
        font-weight: 700;
        letter-spacing: 0.07em;
        color: #6E8091;
        text-transform: uppercase;
        margin: 0.7rem 0 0.45rem 0.15rem;
    }}

    @media print {{
        section[data-testid="stSidebar"],
        header[data-testid="stHeader"],
        .stButton,
        .stDownloadButton {{
            display: none !important;
        }}
        .block-container {{
            max-width: 100% !important;
            padding: 0 !important;
        }}
    }}
    </style>
    """
    render_html(css)


def inject_live_search_js() -> None:
    """Enable live debounced auto-filtering while typing in text inputs without losing cursor focus."""
    components.html(
        """
        <script>
        (function() {
            const doc = window.parent.document;
            const win = window.parent;
            if (!win.__liveFilterInitialized) {
                win.__liveFilterInitialized = true;
                let timer = null;
                doc.addEventListener('input', function(e) {
                    const el = e.target;
                    if (!el || el.tagName !== 'INPUT' || el.type !== 'text') return;
                    const aria = el.getAttribute('aria-label') || '';
                    if (!aria) return;
                    win.__activeSearchLabel = aria;
                    win.__activeSearchPos = el.selectionStart || el.value.length;
                    clearTimeout(timer);
                    timer = setTimeout(function() {
                        el.dispatchEvent(new KeyboardEvent('keydown', {
                            key: 'Enter', code: 'Enter', keyCode: 13, which: 13, bubbles: true
                        }));
                    }, 380);
                }, true);
            }
            if (win.__activeSearchLabel) {
                setTimeout(function() {
                    const target = doc.querySelector('input[type="text"][aria-label="' + win.__activeSearchLabel + '"]');
                    if (target && doc.activeElement !== target) {
                        target.focus();
                        const pos = Math.min(win.__activeSearchPos || target.value.length, target.value.length);
                        target.setSelectionRange(pos, pos);
                    }
                }, 60);
            }
        })();
        </script>
        """,
        height=0,
        width=0,
    )


# ==============================================================================
# 3. SYNTHETIC BENCHMARK DATA & CSV INGESTION
# ==============================================================================
@st.cache_data(show_spinner=False)
def generate_benchmark_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(42)

    stores = [
        "STR-1006", "STR-1229", "STR-1080", "STR-1194", "STR-1010",
        "STR-1094", "STR-1235", "STR-1148", "STR-1198", "STR-1222",
        "STR-1044", "STR-1105", "STR-1114", "STR-1145", "STR-1203",
        "STR-1021", "STR-1033", "STR-1058", "STR-1072", "STR-1089",
        "STR-1127", "STR-1161", "STR-1179", "STR-1211", "STR-1240",
    ]
    store_weights = np.array([
        1.52, 1.31, 1.24, 1.18, 1.16,
        1.12, 1.10, 1.09, 1.07, 1.06,
        1.03, 1.00, 0.98, 0.96, 0.94,
        0.91, 0.89, 0.87, 0.85, 0.83,
        0.81, 0.79, 0.77, 0.75, 0.73,
    ])
    store_weights = store_weights / store_weights.sum()

    categories = [
        ("Scholar Footwear Trailblazer", 142.0, 0.475),
        ("Scholar Footwear Retro Legend", 138.0, 0.468),
        ("Femme Footwear Trailblazer", 129.0, 0.462),
        ("Scholar Footwear Modern Legend", 124.0, 0.455),
        ("Scholar Footwear Flight Classic", 118.0, 0.450),
        ("Scholar Footwear Court Casual", 112.0, 0.446),
        ("Scholar Footwear Boot Collection", 136.0, 0.460),
        ("Femme Footwear Court Casual", 108.0, 0.442),
        ("Femme Footwear Boot Collection", 132.0, 0.458),
        ("Femme Footwear Flight Classic", 114.0, 0.448),
        ("Executive Leather Classic", 168.0, 0.490),
        ("Urban Athletics Runner", 119.0, 0.445),
        ("Junior Apparel Crew Tees", 42.0, 0.430),
        ("Junior Apparel Printed Fleece", 58.0, 0.438),
    ]
    cat_weights = np.array([
        0.165, 0.162, 0.112, 0.095, 0.072,
        0.066, 0.062, 0.061, 0.036, 0.034,
        0.042, 0.038, 0.030, 0.025,
    ])
    cat_weights = cat_weights / cat_weights.sum()

    dates = pd.date_range("2025-06-01", "2026-04-24", freq="D")
    records = []
    tx_counter = 100000

    sales_types = ["Full Price", "Promo", "Markdown Tier 1", "Markdown Tier 2", "Clearance"]
    sales_type_probs = [0.850, 0.125, 0.017, 0.005, 0.003]
    sales_type_disc = {
        "Full Price": 0.00,
        "Promo": 0.15,
        "Markdown Tier 1": 0.25,
        "Markdown Tier 2": 0.35,
        "Clearance": 0.50,
    }

    dow_mult = {0: 0.82, 1: 0.85, 2: 1.02, 3: 0.92, 4: 1.38, 5: 1.92, 6: 1.04}
    month_mult = {
        6: 0.78, 7: 0.92, 8: 1.56, 9: 0.90, 10: 0.88, 11: 0.94,
        12: 1.88, 1: 0.66, 2: 1.12, 3: 1.02, 4: 0.76,
    }

    for dt in dates:
        m_factor = month_mult.get(dt.month, 1.0)
        d_factor = dow_mult[dt.dayofweek]
        base_tx = int(round(145 * m_factor * d_factor * rng.uniform(0.92, 1.08)))

        chosen_stores = rng.choice(stores, size=base_tx, p=store_weights)
        chosen_cat_idx = rng.choice(len(categories), size=base_tx, p=cat_weights)
        chosen_stypes = rng.choice(sales_types, size=base_tx, p=sales_type_probs)
        qtys = rng.choice([1, 2, 3, 4], size=base_tx, p=[0.46, 0.32, 0.15, 0.07])

        for i in range(base_tx):
            tx_counter += 1
            cat_name, base_price, base_margin = categories[chosen_cat_idx[i]]
            stype = chosen_stypes[i]
            disc = sales_type_disc[stype]
            qty = int(qtys[i])
            unit_price = round(base_price * (1.0 - disc), 2)
            net_rev = round(unit_price * qty, 2)
            eff_margin = max(0.18, base_margin - disc * 0.45 + rng.normal(0, 0.015))
            gross_profit = round(net_rev * eff_margin, 2)
            sku_num = (chosen_cat_idx[i] * 135) + int(rng.integers(1, 132))
            sku_id = f"SKU-{1000 + sku_num}"

            records.append(
                (
                    f"TX-{tx_counter}",
                    dt,
                    chosen_stores[i],
                    sku_id,
                    cat_name,
                    stype,
                    qty,
                    unit_price,
                    net_rev,
                    gross_profit,
                )
            )

    sales_df = pd.DataFrame(
        records,
        columns=[
            "Transaction_ID",
            "Transaction_Date",
            "Store_ID",
            "SKU_ID",
            "Category",
            "Sales_Type",
            "Units_Sold",
            "Unit_Price",
            "Net_Revenue",
            "Gross_Profit",
        ],
    )

    # Create paired Returns dataset (~5.4% return rate)
    n_returns = int(len(sales_df) * 0.054)
    ret_sample = sales_df.sample(n=n_returns, random_state=42).copy()
    reasons = ["Size / Fit Issue", "Customer Changed Mind", "Defective Seam", "Late Delivery", "Wrong Variant"]
    returns_df = pd.DataFrame(
        {
            "Return_ID": [f"RET-{20000 + i}" for i in range(len(ret_sample))],
            "Transaction_ID": ret_sample["Transaction_ID"].values,
            "Return_Date": (
                pd.to_datetime(ret_sample["Transaction_Date"])
                + pd.to_timedelta(rng.integers(2, 14, size=len(ret_sample)), unit="D")
            ),
            "Store_ID": ret_sample["Store_ID"].values,
            "SKU_ID": ret_sample["SKU_ID"].values,
            "Category": ret_sample["Category"].values,
            "Returned_Units": np.maximum(1, ret_sample["Units_Sold"].values // 2),
            "Refund_Amount": np.round(ret_sample["Net_Revenue"].values * 0.55, 2),
            "Return_Reason": rng.choice(reasons, size=len(ret_sample), p=[0.42, 0.28, 0.14, 0.09, 0.07]),
        }
    )

    return sales_df, returns_df


def process_uploaded_pair(
    sales_file, returns_file
) -> tuple[pd.DataFrame | None, pd.DataFrame | None, str | None]:
    try:
        s_df = pd.read_csv(sales_file)
        r_df = pd.read_csv(returns_file)

        col_map = {}
        for c in s_df.columns:
            cl = c.strip().lower().replace(" ", "_")
            if cl in ("date", "transaction_date", "order_date", "sales_date"):
                col_map[c] = "Transaction_Date"
            elif cl in ("store", "store_id", "location"):
                col_map[c] = "Store_ID"
            elif cl in ("sku", "sku_id", "product_id", "item_id"):
                col_map[c] = "SKU_ID"
            elif cl in ("category", "product_category", "department"):
                col_map[c] = "Category"
            elif cl in ("sales_type", "channel", "price_tier", "promo_type"):
                col_map[c] = "Sales_Type"
            elif cl in ("units", "units_sold", "qty", "quantity"):
                col_map[c] = "Units_Sold"
            elif cl in ("unit_price", "price"):
                col_map[c] = "Unit_Price"
            elif cl in ("net_revenue", "revenue", "sales", "net_sales", "amount"):
                col_map[c] = "Net_Revenue"
            elif cl in ("gross_profit", "profit", "margin_amount"):
                col_map[c] = "Gross_Profit"
            elif cl in ("transaction_id", "tx_id", "order_id"):
                col_map[c] = "Transaction_ID"

        s_df = s_df.rename(columns=col_map)
        required = ["Transaction_Date", "Store_ID", "Category", "Units_Sold", "Net_Revenue"]
        missing = [col for col in required if col not in s_df.columns]
        if missing:
            return None, None, f"Missing required columns in Sales CSV: {', '.join(missing)}"

        s_df["Transaction_Date"] = pd.to_datetime(s_df["Transaction_Date"], errors="coerce")
        s_df = s_df.dropna(subset=["Transaction_Date"]).copy()
        s_df["Units_Sold"] = pd.to_numeric(s_df["Units_Sold"], errors="coerce").fillna(1).clip(lower=0)
        s_df["Net_Revenue"] = pd.to_numeric(s_df["Net_Revenue"], errors="coerce").fillna(0.0)

        if "Gross_Profit" not in s_df.columns:
            s_df["Gross_Profit"] = (s_df["Net_Revenue"] * 0.44).round(2)
        else:
            s_df["Gross_Profit"] = pd.to_numeric(s_df["Gross_Profit"], errors="coerce").fillna(
                s_df["Net_Revenue"] * 0.44
            )
        if "Unit_Price" not in s_df.columns:
            s_df["Unit_Price"] = np.where(
                s_df["Units_Sold"] > 0, s_df["Net_Revenue"] / s_df["Units_Sold"], 50.0
            ).round(2)
        if "SKU_ID" not in s_df.columns:
            s_df["SKU_ID"] = [f"SKU-{1000 + (i % 900)}" for i in range(len(s_df))]
        if "Sales_Type" not in s_df.columns:
            s_df["Sales_Type"] = "Full Price"
        if "Transaction_ID" not in s_df.columns:
            s_df["Transaction_ID"] = [f"TX-{100000 + i}" for i in range(len(s_df))]

        r_col_map = {}
        for c in r_df.columns:
            cl = c.strip().lower().replace(" ", "_")
            if cl in ("return_id", "id"):
                r_col_map[c] = "Return_ID"
            elif cl in ("transaction_id", "tx_id", "order_id"):
                r_col_map[c] = "Transaction_ID"
            elif cl in ("return_date", "date"):
                r_col_map[c] = "Return_Date"
            elif cl in ("store", "store_id"):
                r_col_map[c] = "Store_ID"
            elif cl in ("sku", "sku_id", "product_id"):
                r_col_map[c] = "SKU_ID"
            elif cl in ("category", "product_category"):
                r_col_map[c] = "Category"
            elif cl in ("returned_units", "units", "qty", "quantity"):
                r_col_map[c] = "Returned_Units"
            elif cl in ("refund_amount", "refund", "amount"):
                r_col_map[c] = "Refund_Amount"
            elif cl in ("return_reason", "reason"):
                r_col_map[c] = "Return_Reason"

        r_df = r_df.rename(columns=r_col_map)
        if "Return_ID" not in r_df.columns:
            r_df["Return_ID"] = [f"RET-{20000 + i}" for i in range(len(r_df))]
        if "Transaction_ID" not in r_df.columns:
            r_df["Transaction_ID"] = s_df["Transaction_ID"].iloc[: len(r_df)].values
        if "Returned_Units" not in r_df.columns:
            r_df["Returned_Units"] = 1
        if "Refund_Amount" not in r_df.columns:
            r_df["Refund_Amount"] = 45.0
        if "Return_Reason" not in r_df.columns:
            r_df["Return_Reason"] = "Customer Return"

        return s_df, r_df, None
    except Exception as exc:
        return None, None, f"Failed to parse CSV files: {exc}"


# ==============================================================================
# 4. ML DEMAND FORECASTING ENGINE
# ==============================================================================
def build_ts_features(df_daily: pd.DataFrame) -> pd.DataFrame:
    d = df_daily.copy().sort_values("Transaction_Date").reset_index(drop=True)
    d["dow"] = d["Transaction_Date"].dt.dayofweek
    d["is_weekend"] = (d["dow"] >= 4).astype(int)
    d["is_sat"] = (d["dow"] == 5).astype(int)
    d["day_of_month"] = d["Transaction_Date"].dt.day
    d["month"] = d["Transaction_Date"].dt.month
    d["sin_dow"] = np.sin(2 * np.pi * d["dow"] / 7.0)
    d["cos_dow"] = np.cos(2 * np.pi * d["dow"] / 7.0)
    d["lag_1"] = d["Units_Sold"].shift(1)
    d["lag_7"] = d["Units_Sold"].shift(7)
    d["lag_14"] = d["Units_Sold"].shift(14)
    d["roll_mean_7"] = d["Units_Sold"].shift(1).rolling(7, min_periods=1).mean()
    d["roll_mean_14"] = d["Units_Sold"].shift(1).rolling(14, min_periods=1).mean()
    return d


@st.cache_data(show_spinner=False)
def run_demand_forecast_pipeline(sales_df: pd.DataFrame, horizon_days: int = 30) -> dict:
    daily = (
        sales_df.groupby(sales_df["Transaction_Date"].dt.floor("D"))["Units_Sold"]
        .sum()
        .reset_index()
        .sort_values("Transaction_Date")
        .reset_index(drop=True)
    )
    full_idx = pd.date_range(daily["Transaction_Date"].min(), daily["Transaction_Date"].max(), freq="D")
    daily = (
        daily.set_index("Transaction_Date")
        .reindex(full_idx, fill_value=0)
        .rename_axis("Transaction_Date")
        .reset_index()
    )

    feat_df = build_ts_features(daily).dropna().reset_index(drop=True)
    feature_cols = [
        "dow",
        "is_weekend",
        "is_sat",
        "day_of_month",
        "month",
        "sin_dow",
        "cos_dow",
        "lag_1",
        "lag_7",
        "lag_14",
        "roll_mean_7",
        "roll_mean_14",
    ]

    val_size = min(30, max(10, len(feat_df) // 5))
    train_df = feat_df.iloc[:-val_size].copy()
    val_df = feat_df.iloc[-val_size:].copy()

    X_train, y_train = train_df[feature_cols], train_df["Units_Sold"].values
    X_val, y_val = val_df[feature_cols], val_df["Units_Sold"].values

    models = {
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=180, learning_rate=0.06, max_depth=4, random_state=42
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=160, max_depth=8, random_state=42
        ),
        "Ridge Regression": Ridge(alpha=12.0),
    }

    benchmark_rows = []
    val_predictions = {}
    fitted_models = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = np.maximum(0, model.predict(X_val))
        rmse = float(np.sqrt(mean_squared_error(y_val, preds)))
        safe_y = np.where(y_val == 0, 1.0, y_val)
        mape = float(mean_absolute_percentage_error(safe_y, preds) * 100.0)
        benchmark_rows.append(
            {
                "Model": name,
                "Holdout RMSE (Units)": round(rmse, 2),
                "Holdout MAPE (%)": round(mape, 2),
                "Training Window": f"{len(train_df)} days",
                "Holdout Window": f"{val_size} days",
            }
        )
        val_predictions[name] = preds
        # Retrain on full series for future recursive forecast
        model.fit(feat_df[feature_cols], feat_df["Units_Sold"].values)
        fitted_models[name] = model

    bench_df = pd.DataFrame(benchmark_rows).sort_values("Holdout RMSE (Units)").reset_index(drop=True)
    best_model_name = bench_df.iloc[0]["Model"]

    # Recursive multi-step forecast for every model
    future_forecasts = {}
    last_date = daily["Transaction_Date"].max()
    future_dates = [last_date + timedelta(days=i + 1) for i in range(horizon_days)]

    for name, model in fitted_models.items():
        hist_vals = list(daily["Units_Sold"].values.astype(float))
        f_preds = []
        for f_dt in future_dates:
            dow = f_dt.dayofweek
            row = pd.DataFrame(
                [
                    {
                        "dow": dow,
                        "is_weekend": int(dow >= 4),
                        "is_sat": int(dow == 5),
                        "day_of_month": f_dt.day,
                        "month": f_dt.month,
                        "sin_dow": np.sin(2 * np.pi * dow / 7.0),
                        "cos_dow": np.cos(2 * np.pi * dow / 7.0),
                        "lag_1": hist_vals[-1],
                        "lag_7": hist_vals[-7] if len(hist_vals) >= 7 else hist_vals[-1],
                        "lag_14": hist_vals[-14] if len(hist_vals) >= 14 else hist_vals[-1],
                        "roll_mean_7": float(np.mean(hist_vals[-7:])),
                        "roll_mean_14": float(np.mean(hist_vals[-14:])),
                    }
                ]
            )
            pred_val = float(max(0.0, model.predict(row)[0]))
            f_preds.append(round(pred_val, 1))
            hist_vals.append(pred_val)

        future_forecasts[name] = pd.DataFrame(
            {
                "Transaction Date": [d.strftime("%Y-%m-%d") for d in future_dates],
                "Day of Week": [d.strftime("%A") for d in future_dates],
                "Forecasted_Qty": f_preds,
                "_dt": future_dates,
            }
        )

    return {
        "daily_history": daily,
        "val_dates": val_df["Transaction_Date"].values,
        "val_actual": y_val,
        "val_predictions": val_predictions,
        "benchmark_df": bench_df,
        "best_model": best_model_name,
        "future_forecasts": future_forecasts,
    }


# ==============================================================================
# 5. INVENTORY EOQ & SAFETY STOCK ENGINE
# ==============================================================================
@st.cache_data(show_spinner=False)
def compute_inventory_policy(
    sales_df: pd.DataFrame,
    ordering_cost: float,
    holding_rate: float,
    lead_time_days: int,
    service_level: float,
) -> pd.DataFrame:
    z_map = {0.90: 1.28, 0.95: 1.65, 0.98: 2.05, 0.99: 2.33}
    z_val = z_map.get(round(service_level, 2), 1.65)

    total_days = max(1, (sales_df["Transaction_Date"].max() - sales_df["Transaction_Date"].min()).days + 1)

    sku_grp = (
        sales_df.groupby(["SKU_ID", "Category"], as_index=False)
        .agg(
            Total_Units=("Units_Sold", "sum"),
            Avg_Unit_Price=("Unit_Price", "mean"),
            Total_Revenue=("Net_Revenue", "sum"),
        )
        .sort_values("Total_Revenue", ascending=False)
        .reset_index(drop=True)
    )

    rng = np.random.default_rng(108)
    daily_demand = sku_grp["Total_Units"] / total_days
    annual_demand = daily_demand * 365.0
    daily_std = daily_demand * rng.uniform(0.24, 0.48, size=len(sku_grp))
    unit_cost = sku_grp["Avg_Unit_Price"] * 0.54
    holding_cost_unit = np.maximum(1.5, unit_cost * holding_rate)

    eoq = np.ceil(np.sqrt((2.0 * annual_demand * ordering_cost) / holding_cost_unit)).astype(int)
    safety_stock = np.ceil(z_val * daily_std * math.sqrt(lead_time_days)).astype(int)
    rop = np.ceil(daily_demand * lead_time_days + safety_stock).astype(int)

    # Deterministic realistic on-hand inventory mix (Understocked / Optimal / Overstocked)
    ratios = rng.choice(
        [0.45, 0.65, 0.85, 1.15, 1.35, 1.75, 2.25],
        size=len(sku_grp),
        p=[0.08, 0.09, 0.08, 0.16, 0.18, 0.22, 0.19],
    )
    on_hand = np.maximum(0, np.round(rop * ratios)).astype(int)

    status = np.where(
        on_hand < rop,
        "Understocked (Reorder)",
        np.where(on_hand > (rop + eoq * 0.85), "Overstocked", "Optimal"),
    )
    reorder_qty = np.where(on_hand < rop, np.maximum(eoq, (rop + eoq) - on_hand), 0).astype(int)
    holding_cost_est = np.round(on_hand * holding_cost_unit, 2)
    stock_value = np.round(on_hand * unit_cost, 2)

    inv_df = pd.DataFrame(
        {
            "SKU_ID": sku_grp["SKU_ID"],
            "Category": sku_grp["Category"],
            "On_Hand_Units": on_hand,
            "Reorder_Point": rop,
            "Safety_Stock": safety_stock,
            "EOQ_Units": eoq,
            "Recommended_Order_Qty": reorder_qty,
            "Status": status,
            "Est_Holding_Cost": holding_cost_est,
            "Stock_Value": stock_value,
        }
    )
    return inv_df


# ==============================================================================
# 6. TRANSPORTATION LP OPTIMIZATION ENGINE (SCIPY HIGHS)
# ==============================================================================
@st.cache_data(show_spinner=False)
def solve_transportation_lp(
    inv_df: pd.DataFrame,
    sales_df: pd.DataFrame,
    num_vendors: int = 4,
    num_stores: int = 8,
    base_rate_per_unit: float = 4.20,
    capacity_buffer: float = 1.25,
) -> dict:
    vendors = [f"Vendor 0{168 + i}" for i in range(num_vendors)]
    top_stores = (
        sales_df.groupby("Store_ID")["Net_Revenue"]
        .sum()
        .sort_values(ascending=False)
        .head(num_stores)
        .index.tolist()
    )
    if not top_stores:
        top_stores = [f"STR-100{i}" for i in range(1, num_stores + 1)]

    total_reorder = int(inv_df["Recommended_Order_Qty"].sum())
    if total_reorder <= 0:
        total_reorder = 4800

    rng = np.random.default_rng(77)
    store_weights = rng.uniform(0.75, 1.35, size=len(top_stores))
    store_weights = store_weights / store_weights.sum()
    store_demands = np.maximum(50, np.round(total_reorder * store_weights)).astype(int)
    # Adjust exact sum
    store_demands[0] += total_reorder - int(store_demands.sum())

    total_demand = int(store_demands.sum())
    total_cap = int(math.ceil(total_demand * capacity_buffer))
    v_weights = rng.uniform(0.85, 1.20, size=len(vendors))
    v_weights = v_weights / v_weights.sum()
    vendor_caps = np.maximum(100, np.round(total_cap * v_weights)).astype(int)
    vendor_caps[0] += max(0, total_demand - int(vendor_caps.sum()) + 250)

    n_v = len(vendors)
    n_s = len(top_stores)

    cost_matrix = np.round(
        base_rate_per_unit * rng.uniform(0.72, 1.48, size=(n_v, n_s)), 2
    )
    c = cost_matrix.flatten()

    # Inequality constraints: sum_j x_{ij} <= cap_i
    A_ub = np.zeros((n_v, n_v * n_s))
    for i in range(n_v):
        A_ub[i, i * n_s : (i + 1) * n_s] = 1.0
    b_ub = vendor_caps.astype(float)

    # Equality constraints: sum_i x_{ij} == demand_j
    A_eq = np.zeros((n_s, n_v * n_s))
    for j in range(n_s):
        for i in range(n_v):
            A_eq[j, i * n_s + j] = 1.0
    b_eq = store_demands.astype(float)

    bounds = [(0, None) for _ in range(n_v * n_s)]
    res = linprog(c=c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")

    if res.success:
        x_mat = np.round(res.x.reshape((n_v, n_s)), 0)
    else:
        x_mat = np.zeros((n_v, n_s))
        for j in range(n_s):
            x_mat[j % n_v, j] = store_demands[j]

    routes = []
    for i, v_name in enumerate(vendors):
        for j, s_name in enumerate(top_stores):
            units = int(x_mat[i, j])
            if units > 0:
                u_cost = float(cost_matrix[i, j])
                routes.append(
                    {
                        "Vendor": v_name,
                        "Destination_Store": s_name,
                        "Shipped_Units": units,
                        "Unit_Freight_Cost": u_cost,
                        "Total_Route_Cost": round(units * u_cost, 2),
                    }
                )

    routes_df = pd.DataFrame(routes).sort_values("Total_Route_Cost", ascending=False).reset_index(drop=True)
    optimal_cost = float(routes_df["Total_Route_Cost"].sum())
    baseline_cost = round(float(np.sum(store_demands) * np.max(cost_matrix) * 0.92), 2)
    if baseline_cost <= optimal_cost:
        baseline_cost = round(optimal_cost * 1.32, 2)
    savings = round(baseline_cost - optimal_cost, 2)
    savings_pct = round((savings / baseline_cost) * 100.0, 1) if baseline_cost > 0 else 0.0

    vendor_summary = pd.DataFrame(
        {
            "Vendor": vendors,
            "Max_Capacity": vendor_caps,
            "Allocated_Units": [int(x_mat[i, :].sum()) for i in range(n_v)],
        }
    )

    matrix_df = pd.DataFrame(x_mat.astype(int), index=vendors, columns=top_stores)

    return {
        "routes_df": routes_df,
        "vendor_summary": vendor_summary,
        "matrix_df": matrix_df,
        "optimal_cost": optimal_cost,
        "baseline_cost": baseline_cost,
        "savings": savings,
        "savings_pct": savings_pct,
        "total_shipped": int(routes_df["Shipped_Units"].sum()),
        "active_routes": len(routes_df),
    }


# ==============================================================================
# 7. STANDALONE PDF GENERATOR (NO EXTRA EXTERNAL PDF LIBRARIES REQUIRED)
# ==============================================================================
def build_executive_pdf(scorecard_df: pd.DataFrame, recs: list[tuple[str, str]]) -> bytes:
    """Build a clean, valid single-page PDF executive summary using standard PDF 1.4 operators."""
    lines = [
        "SMART BUSINESS OPERATIONS - EXECUTIVE ANALYTICS REPORT",
        "Generated by Enterprise Analytics Suite | Retail Benchmark & Optimization Engine",
        "--------------------------------------------------------------------------------",
        "CONSOLIDATED EXECUTIVE SCORECARD:",
    ]
    for _, r in scorecard_df.iterrows():
        lines.append(f"  * {r['Module']} | {r['Metric']}: {r['Value']}")

    lines.append("--------------------------------------------------------------------------------")
    lines.append("STRUCTURED OPERATIONAL RECOMMENDATIONS:")
    for title, body in recs:
        lines.append(f"  {title}: {body}")

    def pdf_escape(s: str) -> str:
        clean = s.encode("ascii", "replace").decode("ascii")
        return clean.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    content_ops = ["BT", "/F1 11 Tf", "42 750 Td", "15 TL"]
    for idx, line in enumerate(lines):
        if idx == 0:
            content_ops.append("/F2 14 Tf")
            content_ops.append(f"({pdf_escape(line)}) Tj")
            content_ops.append("/F1 10 Tf")
        elif line.endswith(":"):
            content_ops.append("T*")
            content_ops.append("/F2 11 Tf")
            content_ops.append(f"({pdf_escape(line)}) Tj")
            content_ops.append("/F1 10 Tf")
        else:
            content_ops.append("T*")
            content_ops.append(f"({pdf_escape(line[:105])}) Tj")
    content_ops.append("ET")
    stream_data = "\n".join(content_ops).encode("ascii")

    objs = []
    objs.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    objs.append(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n")
    objs.append(
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 6 0 R >>\nendobj\n"
    )
    objs.append(b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n")
    objs.append(b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>\nendobj\n")
    objs.append(
        f"6 0 obj\n<< /Length {len(stream_data)} >>\nstream\n".encode("ascii")
        + stream_data
        + b"\nendstream\nendobj\n"
    )

    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(buf.tell())
        buf.write(obj)

    xref_pos = buf.tell()
    buf.write(f"xref\n0 {len(objs) + 1}\n".encode("ascii"))
    buf.write(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.write(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.write(
        f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF".encode("ascii")
    )
    return buf.getvalue()


# ==============================================================================
# 8. PLOTLY CHART HELPERS (STEADY / NON-DRAGGABLE / NON-OVERLAPPING)
# ==============================================================================
def apply_steady_layout(fig: go.Figure, height: int = 360, margin: dict | None = None) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        dragmode=False,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, sans-serif", color="#5A6B7C", size=12),
        margin=margin or dict(l=18, r=18, t=44, b=42),
        hoverlabel=dict(bgcolor="#142B3B", font_color="#FFFFFF", font_size=12),
    )
    return fig


def chart_monthly_revenue_trend(df: pd.DataFrame) -> go.Figure:
    m_df = (
        df.assign(Month=df["Transaction_Date"].dt.to_period("M").dt.to_timestamp())
        .groupby("Month", as_index=False)
        .agg(Net_Revenue=("Net_Revenue", "sum"), Gross_Profit=("Gross_Profit", "sum"))
        .sort_values("Month")
    )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=m_df["Month"],
            y=m_df["Net_Revenue"],
            name="Net Revenue (Actual Sales)",
            mode="lines+markers",
            line=dict(color=NAVY, width=2.8, shape="spline", smoothing=1.15),
            marker=dict(size=6, color=NAVY),
            fill="tozeroy",
            fillcolor="rgba(20, 43, 59, 0.08)",
            hovertemplate="<b>%{x|%b %Y}</b><br>Net Revenue: $%{y:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=m_df["Month"],
            y=m_df["Gross_Profit"],
            name="Gross Profit",
            mode="lines+markers",
            line=dict(color=TEAL_MID, width=2.6, shape="spline", smoothing=1.15),
            marker=dict(size=6, color=TEAL_MID),
            fill="tozeroy",
            fillcolor="rgba(84, 150, 146, 0.14)",
            hovertemplate="<b>%{x|%b %Y}</b><br>Gross Profit: $%{y:,.2f}<extra></extra>",
        )
    )

    apply_steady_layout(fig, height=340, margin=dict(l=22, r=20, t=54, b=46))
    fig.update_layout(
        title=dict(
            text="<b>Revenue Performance — Monthly Trend</b>",
            x=0.0,
            y=0.97,
            font=dict(size=15, color=NAVY),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.03,
            xanchor="right",
            x=1.0,
            font=dict(size=12, color=SLATE_TEXT),
        ),
        xaxis=dict(
            title="Month",
            tickformat="%b %Y",
            dtick="M1",
            showgrid=False,
            linecolor=BORDER_COLOR,
        ),
        yaxis=dict(
            title="Amount ($)",
            tickprefix="$",
            tickformat=",.0f",
            rangemode="tozero",
            gridcolor="#EEF2F6",
            linecolor=BORDER_COLOR,
        ),
    )
    return fig


def chart_top_categories(df: pd.DataFrame) -> go.Figure:
    cat_df = (
        df.groupby("Category", as_index=False)["Net_Revenue"]
        .sum()
        .sort_values("Net_Revenue", ascending=True)
        .tail(10)
    )
    fig = go.Figure(
        go.Bar(
            x=cat_df["Net_Revenue"],
            y=cat_df["Category"],
            orientation="h",
            marker=dict(color=NAVY),
            hovertemplate="<b>%{y}</b><br>Net Revenue: $%{x:,.2f}<extra></extra>",
        )
    )
    apply_steady_layout(fig, height=365, margin=dict(l=215, r=24, t=48, b=48))
    fig.update_layout(
        title=dict(
            text="<b>Top 10 Product Categories by Net Revenue</b>",
            x=0.0,
            y=0.96,
            font=dict(size=15, color=NAVY),
        ),
        xaxis=dict(
            title="Net Revenue ($)",
            tickprefix="$",
            tickformat=",.0f",
            gridcolor="#EEF2F6",
            linecolor=BORDER_COLOR,
        ),
        yaxis=dict(
            title="",
            showgrid=False,
            linecolor=BORDER_COLOR,
            tickfont=dict(size=11.5, color=SLATE_TEXT),
        ),
        bargap=0.22,
    )
    return fig


def chart_sales_type_donut(df: pd.DataFrame) -> go.Figure:
    order = ["Full Price", "Promo", "Markdown Tier 1", "Markdown Tier 2", "Clearance"]
    palette = [NAVY, TEAL_DARK, TEAL_MID, TEAL_LIGHT, SLATE_PALE]
    st_grp = df.groupby("Sales_Type", as_index=False)["Net_Revenue"].sum()
    st_grp["Order"] = st_grp["Sales_Type"].apply(lambda x: order.index(x) if x in order else 99)
    st_grp = st_grp.sort_values("Order").reset_index(drop=True)

    colors = [palette[order.index(s)] if s in order else TEAL_MID for s in st_grp["Sales_Type"]]

    fig = go.Figure(
        go.Pie(
            labels=st_grp["Sales_Type"],
            values=st_grp["Net_Revenue"],
            hole=0.56,
            sort=False,
            direction="clockwise",
            marker=dict(colors=colors, line=dict(color="#FFFFFF", width=1.5)),
            textinfo="label+percent",
            textposition="inside",
            insidetextorientation="auto",
            hovertemplate="<b>%{label}</b><br>Net Revenue: $%{value:,.2f} (%{percent})<extra></extra>",
        )
    )
    apply_steady_layout(fig, height=365, margin=dict(l=16, r=16, t=50, b=66))
    fig.update_layout(
        title=dict(
            text="<b>Revenue Share by Sales Type</b>",
            x=0.0,
            y=0.96,
            font=dict(size=15, color=NAVY),
        ),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.06,
            xanchor="center",
            x=0.5,
            font=dict(size=11.5, color=SLATE_TEXT),
        ),
    )
    return fig


def chart_top_stores_horizontal(df: pd.DataFrame) -> go.Figure:
    st_df = (
        df.groupby("Store_ID", as_index=False)["Net_Revenue"]
        .sum()
        .sort_values("Net_Revenue", ascending=True)
        .tail(10)
    )
    fig = go.Figure(
        go.Bar(
            x=st_df["Net_Revenue"],
            y=st_df["Store_ID"],
            orientation="h",
            marker=dict(color=TEAL_MID),
            hovertemplate="<b>%{y}</b><br>Net Revenue: $%{x:,.2f}<extra></extra>",
        )
    )
    apply_steady_layout(fig, height=365, margin=dict(l=88, r=24, t=48, b=48))
    fig.update_layout(
        title=dict(
            text="<b>Top 10 Performing Stores by Net Revenue</b>",
            x=0.0,
            y=0.96,
            font=dict(size=15, color=NAVY),
        ),
        xaxis=dict(
            title="Net Revenue ($)",
            tickprefix="$",
            tickformat=",.0f",
            gridcolor="#EEF2F6",
            linecolor=BORDER_COLOR,
        ),
        yaxis=dict(
            title="",
            showgrid=False,
            linecolor=BORDER_COLOR,
            tickfont=dict(size=11.5, color=SLATE_TEXT),
        ),
        bargap=0.22,
    )
    return fig


def chart_units_by_dow(df: pd.DataFrame) -> go.Figure:
    dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    d_df = (
        df.assign(Day=df["Transaction_Date"].dt.day_name())
        .groupby("Day", as_index=False)["Units_Sold"]
        .sum()
    )
    d_df["Day"] = pd.Categorical(d_df["Day"], categories=dow_order, ordered=True)
    d_df = d_df.sort_values("Day")

    fig = go.Figure(
        go.Bar(
            x=d_df["Day"],
            y=d_df["Units_Sold"],
            marker=dict(color=NAVY),
            hovertemplate="<b>%{x}</b><br>Units Sold: %{y:,.0f}<extra></extra>",
        )
    )
    apply_steady_layout(fig, height=365, margin=dict(l=24, r=18, t=48, b=52))
    fig.update_layout(
        title=dict(
            text="<b>Units Sold by Day of the Week</b>",
            x=0.0,
            y=0.96,
            font=dict(size=15, color=NAVY),
        ),
        xaxis=dict(
            title="Day of Week",
            tickangle=0,
            showgrid=False,
            linecolor=BORDER_COLOR,
            tickfont=dict(size=11, color=SLATE_TEXT),
        ),
        yaxis=dict(
            title="Units Sold",
            tickformat=",.0f",
            rangemode="tozero",
            gridcolor="#EEF2F6",
            linecolor=BORDER_COLOR,
        ),
        bargap=0.26,
    )
    return fig


def chart_holdout_validation(fc_res: dict, model_name: str) -> go.Figure:
    dates = fc_res["val_dates"]
    actual = fc_res["val_actual"]
    preds = fc_res["val_predictions"][model_name]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=actual,
            name="Actual Daily Sales",
            mode="lines+markers",
            line=dict(color=NAVY, width=2.4),
            marker=dict(size=5.5, color=NAVY),
            hovertemplate="<b>%{x|%b %d, %Y}</b><br>Actual: %{y:,.0f} units<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=preds,
            name=f"Forecast ({model_name})",
            mode="lines+markers",
            line=dict(color=TEAL_DARK, width=2.4, dash="dash"),
            marker=dict(size=5.5, color=TEAL_DARK),
            hovertemplate="<b>%{x|%b %d, %Y}</b><br>Forecast: %{y:,.1f} units<extra></extra>",
        )
    )

    apply_steady_layout(fig, height=345, margin=dict(l=22, r=20, t=58, b=48))
    fig.update_layout(
        title=dict(
            text="<b>30-Day Holdout Validation — Actual Sales vs. Forecast</b>",
            x=0.0,
            y=0.96,
            font=dict(size=15, color=NAVY),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.03,
            xanchor="right",
            x=1.0,
            font=dict(size=12, color=SLATE_TEXT),
        ),
        xaxis=dict(title="Date", showgrid=False, linecolor=BORDER_COLOR),
        yaxis=dict(
            title="Units Sold",
            tickformat=",.0f",
            gridcolor="#EEF2F6",
            linecolor=BORDER_COLOR,
        ),
    )
    return fig


def chart_future_demand_forecast(fc_res: dict, model_name: str, horizon_days: int) -> go.Figure:
    hist_60 = fc_res["daily_history"].tail(60).copy()
    fut_df = fc_res["future_forecasts"][model_name].copy()

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hist_60["Transaction_Date"],
            y=hist_60["Units_Sold"],
            name="Actual Sales (Last 60 Recorded Days)",
            mode="lines",
            line=dict(color=NAVY, width=2.3),
            hovertemplate="<b>%{x|%b %d, %Y}</b><br>Actual Sales: %{y:,.0f} units<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fut_df["_dt"],
            y=fut_df["Forecasted_Qty"],
            name=f"{horizon_days}-Day Forecast ({model_name})",
            mode="lines+markers",
            line=dict(color=TEAL_DARK, width=2.6),
            marker=dict(size=5.5, color=TEAL_DARK),
            fill="tozeroy",
            fillcolor="rgba(29, 115, 112, 0.12)",
            hovertemplate="<b>%{x|%b %d, %Y}</b><br>Forecast: %{y:,.1f} units<extra></extra>",
        )
    )

    apply_steady_layout(fig, height=355, margin=dict(l=22, r=20, t=58, b=48))
    fig.update_layout(
        title=dict(
            text=f"<b>{horizon_days}-Day Future Daily Demand Forecast</b>",
            x=0.0,
            y=0.96,
            font=dict(size=15, color=NAVY),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.03,
            xanchor="right",
            x=1.0,
            font=dict(size=12, color=SLATE_TEXT),
        ),
        xaxis=dict(title="Date", showgrid=False, linecolor=BORDER_COLOR),
        yaxis=dict(
            title="Units",
            tickformat=",.0f",
            rangemode="tozero",
            gridcolor="#EEF2F6",
            linecolor=BORDER_COLOR,
        ),
    )
    return fig


# ==============================================================================
# 9. SIDEBAR & HERO BANNER RENDERING
# ==============================================================================
def render_sidebar(dataset_label: str, best_model: str) -> None:
    collapsed = st.session_state.sidebar_collapsed

    with st.sidebar:
        if collapsed:
            render_html(
                f'<div style="display:flex;justify-content:center;margin-bottom:0.55rem;">'
                f"{get_brand_svg(38)}"
                f"</div>"
            )
            if st.button("»", key="sb_expand_btn", help="Expand sidebar"):
                st.session_state.sidebar_collapsed = False
                st.rerun()
            render_html('<div style="height:0.5rem;"></div>')

            for mod_name, icon in MODULES:
                is_active = st.session_state.active_module == mod_name
                if st.button(
                    icon,
                    key=f"nav_col_{mod_name}",
                    type="primary" if is_active else "secondary",
                    help=mod_name,
                ):
                    st.session_state.active_module = mod_name
                    st.rerun()
        else:
            hdr_col, btn_col = st.columns([0.80, 0.20], gap="small")
            with hdr_col:
                render_html(
                    f'<div style="display:flex;align-items:center;gap:0.65rem;padding-top:2px;">'
                    f"{get_brand_svg(38)}"
                    f'<div style="line-height:1.18;">'
                    f'<div style="font-size:0.96rem;font-weight:700;color:#142B3B;">Smart Operations</div>'
                    f'<div style="font-size:0.74rem;color:#5A6B7C;">Enterprise Analytics Suite</div>'
                    f"</div>"
                    f"</div>"
                )
            with btn_col:
                if st.button("«", key="sb_collapse_btn"):
                    st.session_state.sidebar_collapsed = True
                    st.rerun()

            render_html('<hr style="border:none;border-top:1px solid #E5EBF1;margin:0.75rem 0 0.5rem 0;">')
            render_html('<div class="sb-section-lbl">Analytics Modules</div>')

            for mod_name, icon in MODULES:
                is_active = st.session_state.active_module == mod_name
                if st.button(
                    f"{icon}  {mod_name}",
                    key=f"nav_exp_{mod_name}",
                    type="primary" if is_active else "secondary",
                    use_container_width=True,
                ):
                    st.session_state.active_module = mod_name
                    st.rerun()

            render_html(
                f'<div class="sb-meta">'
                f"<div><b>Data Source:</b> {dataset_label}</div>"
                f"<div><b>ML Engine:</b> Scikit-learn ({best_model})</div>"
                f"<div><b>OR Solver:</b> SciPy HiGHS LP</div>"
                f"</div>"
            )


def render_hero_banner(dataset_label: str) -> None:
    render_html(
        f'<div class="hero-card">'
        f'<div class="hero-left">'
        f"{get_brand_svg(44)}"
        f"<div>"
        f'<div class="hero-title">Smart Business Operations</div>'
        f'<div class="hero-subtitle">Retail Commercial Intelligence, Machine Learning Forecasting &amp; Supply Chain Optimization</div>'
        f"</div>"
        f"</div>"
        f'<div class="hero-badges">'
        f'<span class="badge-dataset">{dataset_label}</span>'
        f'<span class="badge-online">● System online</span>'
        f"</div>"
        f"</div>"
    )


# ==============================================================================
# 10. MODULE 1: EXECUTIVE DASHBOARD
# ==============================================================================
def render_executive_dashboard(sales_df: pd.DataFrame, returns_df: pd.DataFrame) -> None:
    render_html(
        '<div class="section-hdr">'
        "<h2>Executive Commercial Overview</h2>"
        "<p>Enterprise revenue trajectory, category performance, channel mix, and store-level profitability.</p>"
        "</div>"
    )

    f1, f2 = st.columns(2)
    with f1:
        stores = ["All Stores"] + sorted(sales_df["Store_ID"].unique().tolist())
        sel_store = st.selectbox("Filter by Store", stores, key="exec_store_filter")
    with f2:
        cats = ["All Categories"] + sorted(sales_df["Category"].unique().tolist())
        sel_cat = st.selectbox("Filter by Product Category", cats, key="exec_cat_filter")

    filt_sales = sales_df.copy()
    filt_returns = returns_df.copy()
    if sel_store != "All Stores":
        filt_sales = filt_sales[filt_sales["Store_ID"] == sel_store]
        if "Store_ID" in filt_returns.columns:
            filt_returns = filt_returns[filt_returns["Store_ID"] == sel_store]
    if sel_cat != "All Categories":
        filt_sales = filt_sales[filt_sales["Category"] == sel_cat]
        if "Category" in filt_returns.columns:
            filt_returns = filt_returns[filt_returns["Category"] == sel_cat]

    net_rev = float(filt_sales["Net_Revenue"].sum())
    gross_prof = float(filt_sales["Gross_Profit"].sum())
    margin_pct = (gross_prof / net_rev * 100.0) if net_rev > 0 else 0.0
    units_sold = int(filt_sales["Units_Sold"].sum())
    tx_count = max(1, len(filt_sales))
    ret_rate = (len(filt_returns) / tx_count * 100.0) if len(filt_sales) > 0 else 0.0

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_html(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">Net Revenue</div>'
            f'<div class="kpi-value">${net_rev / 1e6:,.2f}M</div>'
            f'<div class="kpi-delta-pos">↑ ${net_rev:,.0f} total net sales</div>'
            f"</div>"
        )
    with k2:
        render_html(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">Gross Profit</div>'
            f'<div class="kpi-value">${gross_prof / 1e6:,.2f}M</div>'
            f'<div class="kpi-delta-pos">↑ ${gross_prof:,.0f} net margin</div>'
            f"</div>"
        )
    with k3:
        render_html(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">Profit Margin</div>'
            f'<div class="kpi-value">{margin_pct:.2f}%</div>'
            f'<div class="kpi-delta-neutral">Target benchmark: 44.0%</div>'
            f"</div>"
        )
    with k4:
        render_html(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">Units Sold</div>'
            f'<div class="kpi-value">{units_sold:,}</div>'
            f'<div class="kpi-delta-neutral">Across {len(filt_sales):,} transactions</div>'
            f"</div>"
        )
    with k5:
        render_html(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">Return Rate</div>'
            f'<div class="kpi-value">{ret_rate:.2f}%</div>'
            f'<div class="kpi-delta-neutral">{len(filt_returns):,} return records</div>'
            f"</div>"
        )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    # Row 1: Full-Width Monthly Revenue & Gross Profit Spline Trend
    with st.container(border=True):
        st.plotly_chart(
            chart_monthly_revenue_trend(filt_sales),
            use_container_width=True,
            config=PLOTLY_CONFIG,
        )

    # Row 2: Top 10 Categories (Left) + Revenue Share by Sales Type Donut (Right)
    r2_c1, r2_c2 = st.columns([1.15, 0.85])
    with r2_c1:
        with st.container(border=True):
            st.plotly_chart(
                chart_top_categories(filt_sales),
                use_container_width=True,
                config=PLOTLY_CONFIG,
            )
    with r2_c2:
        with st.container(border=True):
            st.plotly_chart(
                chart_sales_type_donut(filt_sales),
                use_container_width=True,
                config=PLOTLY_CONFIG,
            )

    # Row 3: Top 10 Performing Stores Horizontal Bar (Left) + Units Sold by Day of Week (Right)
    r3_c1, r3_c2 = st.columns([1.0, 1.0])
    with r3_c1:
        with st.container(border=True):
            st.plotly_chart(
                chart_top_stores_horizontal(filt_sales),
                use_container_width=True,
                config=PLOTLY_CONFIG,
            )
    with r3_c2:
        with st.container(border=True):
            st.plotly_chart(
                chart_units_by_dow(filt_sales),
                use_container_width=True,
                config=PLOTLY_CONFIG,
            )

    # Row 4: Store Performance Breakdown Table (Exact Legacy Columns)
    store_tbl = (
        filt_sales.groupby("Store_ID", as_index=False)
        .agg(
            Net_Revenue=("Net_Revenue", "sum"),
            Gross_Profit=("Gross_Profit", "sum"),
            Units_Sold=("Units_Sold", "sum"),
            Transactions=("Transaction_ID", "count"),
        )
        .sort_values("Net_Revenue", ascending=False)
        .reset_index(drop=True)
    )
    store_tbl["Profit_Margin_%"] = np.where(
        store_tbl["Net_Revenue"] > 0,
        (store_tbl["Gross_Profit"] / store_tbl["Net_Revenue"]) * 100.0,
        0.0,
    )
    display_store_tbl = pd.DataFrame(
        {
            "Store": store_tbl["Store_ID"],
            "Net_Revenue": store_tbl["Net_Revenue"].map(lambda x: f"${x:,.2f}"),
            "Gross_Profit": store_tbl["Gross_Profit"].map(lambda x: f"${x:,.2f}"),
            "Units_Sold": store_tbl["Units_Sold"].map(lambda x: f"{int(x):,}"),
            "Transactions": store_tbl["Transactions"].map(lambda x: f"{int(x):,}"),
            "Profit_Margin_%": store_tbl["Profit_Margin_%"].map(lambda x: f"{x:.2f}%"),
        }
    )

    with st.expander("Store Performance Breakdown Table", expanded=True):
        st.dataframe(display_store_tbl, use_container_width=True, hide_index=True, height=340)


# ==============================================================================
# 11. MODULE 2: DEMAND FORECASTING
# ==============================================================================
def render_demand_forecasting(sales_df: pd.DataFrame) -> None:
    render_html(
        '<div class="section-hdr">'
        "<h2>Machine Learning Demand Forecasting</h2>"
        "<p>Chronological holdout validation and recursive multi-step daily demand projections.</p>"
        "</div>"
    )

    c1, c2 = st.columns(2)
    with c1:
        horizon_days = st.selectbox("Forecast Horizon (Days)", [14, 30, 60], index=1, key="fc_horizon")
    with c2:
        model_choice = st.selectbox(
            "Forecasting Model",
            ["Auto (Best Holdout RMSE)", "Gradient Boosting", "Random Forest", "Ridge Regression"],
            key="fc_model_choice",
        )

    fc_res = run_demand_forecast_pipeline(sales_df, horizon_days=horizon_days)
    active_model = fc_res["best_model"] if model_choice == "Auto (Best Holdout RMSE)" else model_choice

    bench_df = fc_res["benchmark_df"]
    m_row = bench_df[bench_df["Model"] == active_model].iloc[0]
    fut_df = fc_res["future_forecasts"][active_model].copy()
    total_proj = float(fut_df["Forecasted_Qty"].sum())
    peak_row = fut_df.loc[fut_df["Forecasted_Qty"].idxmax()]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_html(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">Active ML Model</div>'
            f'<div class="kpi-value" style="font-size:1.25rem;">{active_model}</div>'
            f'<div class="kpi-delta-pos">Selected forecasting engine</div>'
            f"</div>"
        )
    with k2:
        render_html(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">Holdout RMSE</div>'
            f'<div class="kpi-value">{m_row["Holdout RMSE (Units)"]:.2f}</div>'
            f'<div class="kpi-delta-neutral">Units root mean squared error</div>'
            f"</div>"
        )
    with k3:
        render_html(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">Holdout MAPE</div>'
            f'<div class="kpi-value">{m_row["Holdout MAPE (%)"]:.2f}%</div>'
            f'<div class="kpi-delta-pos">30-day out-of-sample accuracy</div>'
            f"</div>"
        )
    with k4:
        render_html(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">{horizon_days}-Day Projected Demand</div>'
            f'<div class="kpi-value">{total_proj:,.0f}</div>'
            f'<div class="kpi-delta-neutral">Peak: {peak_row["Transaction Date"]} ({peak_row["Forecasted_Qty"]:.1f})</div>'
            f"</div>"
        )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    # Full-Width Model Benchmark Comparison Table right below KPIs
    with st.container(border=True):
        st.markdown("**Model Benchmark Comparison**")
        st.dataframe(bench_df, use_container_width=True, hide_index=True)

    # Chart 1: 30-Day Holdout Validation
    with st.container(border=True):
        st.plotly_chart(
            chart_holdout_validation(fc_res, active_model),
            use_container_width=True,
            config=PLOTLY_CONFIG,
        )

    # Chart 2: Future Daily Demand Forecast (Connected to Last 60 Recorded Days)
    with st.container(border=True):
        st.plotly_chart(
            chart_future_demand_forecast(fc_res, active_model, horizon_days),
            use_container_width=True,
            config=PLOTLY_CONFIG,
        )

    # Exact 3-Column Forecast Schedule Table + CSV Export
    sched_df = fut_df[["Transaction Date", "Day of Week", "Forecasted_Qty"]].copy()
    with st.expander(f"View {horizon_days}-Day Forecast Schedule Table", expanded=True):
        st.dataframe(sched_df, use_container_width=True, hide_index=True, height=340)
        st.download_button(
            label=f"Download {horizon_days}-Day Forecast Schedule (CSV)",
            data=sched_df.to_csv(index=False).encode("utf-8"),
            file_name=f"demand_forecast_{horizon_days}d.csv",
            mime="text/csv",
            key="dl_fc_csv",
        )


# ==============================================================================
# 12. MODULE 3: INVENTORY MANAGEMENT
# ==============================================================================
def render_inventory_management(sales_df: pd.DataFrame) -> None:
    render_html(
        '<div class="section-hdr">'
        "<h2>Inventory Optimization &amp; Replenishment Policy</h2>"
        "<p>Economic Order Quantity (EOQ), dynamic safety stock buffers, and reorder point diagnostics.</p>"
        "</div>"
    )

    p1, p2, p3, p4 = st.columns(4)
    with p1:
        ordering_cost = st.number_input("Ordering Cost S ($/order)", min_value=10.0, max_value=500.0, value=65.0, step=5.0)
    with p2:
        holding_rate = st.slider("Annual Holding Rate h (%)", min_value=10, max_value=45, value=22) / 100.0
    with p3:
        lead_time = st.slider("Supplier Lead Time L (Days)", min_value=2, max_value=21, value=7)
    with p4:
        service_lvl = st.selectbox("Cycle Service Level", [0.90, 0.95, 0.98, 0.99], index=1, format_func=lambda x: f"{int(x*100)}%")

    inv_df = compute_inventory_policy(sales_df, ordering_cost, holding_rate, lead_time, service_lvl)

    total_skus = len(inv_df)
    under_skus = int((inv_df["Status"] == "Understocked (Reorder)").sum())
    over_skus = int((inv_df["Status"] == "Overstocked").sum())
    reorder_units = int(inv_df["Recommended_Order_Qty"].sum())
    holding_total = float(inv_df["Est_Holding_Cost"].sum())

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_html(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">Active SKUs Monitored</div>'
            f'<div class="kpi-value">{total_skus:,}</div>'
            f'<div class="kpi-delta-neutral">Across {inv_df["Category"].nunique()} categories</div>'
            f"</div>"
        )
    with k2:
        render_html(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">Understocked SKUs</div>'
            f'<div class="kpi-value">{under_skus:,}</div>'
            f'<div class="kpi-delta-warn">Below Reorder Point ({under_skus/max(1,total_skus)*100:.1f}%)</div>'
            f"</div>"
        )
    with k3:
        render_html(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">Recommended Reorder</div>'
            f'<div class="kpi-value">{reorder_units:,}</div>'
            f'<div class="kpi-delta-pos">EOQ replenishment units</div>'
            f"</div>"
        )
    with k4:
        render_html(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">Est. Annual Holding Cost</div>'
            f'<div class="kpi-value">${holding_total:,.0f}</div>'
            f'<div class="kpi-delta-neutral">{over_skus:,} overstocked SKUs</div>'
            f"</div>"
        )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    # 3 Inventory Charts
    c1, c2, c3 = st.columns(3)
    with c1:
        with st.container(border=True):
            st_counts = inv_df["Status"].value_counts().reset_index()
            st_counts.columns = ["Status", "Count"]
            color_map = {
                "Understocked (Reorder)": "#C0392B",
                "Optimal": TEAL_DARK,
                "Overstocked": NAVY,
            }
            fig_pie = go.Figure(
                go.Pie(
                    labels=st_counts["Status"],
                    values=st_counts["Count"],
                    hole=0.54,
                    marker=dict(colors=[color_map.get(s, TEAL_MID) for s in st_counts["Status"]]),
                    textinfo="percent",
                    hovertemplate="<b>%{label}</b><br>SKUs: %{value:,} (%{percent})<extra></extra>",
                )
            )
            apply_steady_layout(fig_pie, height=320, margin=dict(l=12, r=12, t=46, b=58))
            fig_pie.update_layout(
                title=dict(text="<b>Stock Status Distribution</b>", x=0.0, font=dict(size=14, color=NAVY)),
                legend=dict(orientation="h", y=-0.08, x=0.5, xanchor="center", font=dict(size=10.5)),
            )
            st.plotly_chart(fig_pie, use_container_width=True, config=PLOTLY_CONFIG)

    with c2:
        with st.container(border=True):
            cat_re = (
                inv_df.groupby("Category", as_index=False)["Recommended_Order_Qty"]
                .sum()
                .sort_values("Recommended_Order_Qty", ascending=True)
                .tail(10)
            )
            fig_re = go.Figure(
                go.Bar(
                    x=cat_re["Recommended_Order_Qty"],
                    y=cat_re["Category"],
                    orientation="h",
                    marker=dict(color=TEAL_DARK),
                    hovertemplate="<b>%{y}</b><br>Reorder Units: %{x:,}<extra></extra>",
                )
            )
            apply_steady_layout(fig_re, height=320, margin=dict(l=155, r=14, t=46, b=38))
            fig_re.update_layout(
                title=dict(text="<b>Top Categories by Reorder Units</b>", x=0.0, font=dict(size=14, color=NAVY)),
                xaxis=dict(title="Units", gridcolor="#EEF2F6"),
                yaxis=dict(title="", tickfont=dict(size=10.5)),
            )
            st.plotly_chart(fig_re, use_container_width=True, config=PLOTLY_CONFIG)

    with c3:
        with st.container(border=True):
            cat_eoq = (
                inv_df.groupby("Category", as_index=False)
                .agg(Avg_EOQ=("EOQ_Units", "mean"), Avg_SS=("Safety_Stock", "mean"))
                .sort_values("Avg_EOQ", ascending=False)
                .head(8)
            )
            fig_eoq = go.Figure()
            fig_eoq.add_trace(
                go.Bar(x=cat_eoq["Category"], y=cat_eoq["Avg_EOQ"], name="Avg EOQ", marker_color=NAVY)
            )
            fig_eoq.add_trace(
                go.Bar(x=cat_eoq["Category"], y=cat_eoq["Avg_SS"], name="Safety Stock", marker_color=TEAL_MID)
            )
            apply_steady_layout(fig_eoq, height=320, margin=dict(l=18, r=12, t=54, b=62))
            fig_eoq.update_layout(
                barmode="group",
                title=dict(text="<b>EOQ vs. Safety Stock by Category</b>", x=0.0, font=dict(size=14, color=NAVY)),
                legend=dict(orientation="h", y=1.03, x=1.0, xanchor="right", font=dict(size=10.5)),
                xaxis=dict(tickangle=-25, tickfont=dict(size=9.5)),
                yaxis=dict(title="Units", gridcolor="#EEF2F6"),
            )
            st.plotly_chart(fig_eoq, use_container_width=True, config=PLOTLY_CONFIG)

    # Live Search + Status Filter + Schedule Table
    with st.container(border=True):
        st.markdown("**SKU-Level Inventory Optimization Schedule**")
        s1, s2 = st.columns([0.65, 0.35])
        with s1:
            q_sku = st.text_input(
                "Search SKU or Category",
                placeholder="Type SKU ID or product category to filter live...",
                key="inv_live_search",
            )
        with s2:
            stat_filter = st.selectbox(
                "Filter by Stock Status",
                ["All Statuses", "Understocked (Reorder)", "Optimal", "Overstocked"],
                key="inv_status_filter",
            )

        filt_inv = inv_df.copy()
        if q_sku.strip():
            ql = q_sku.strip().lower()
            filt_inv = filt_inv[
                filt_inv["SKU_ID"].str.lower().str.contains(ql)
                | filt_inv["Category"].str.lower().str.contains(ql)
            ]
        if stat_filter != "All Statuses":
            filt_inv = filt_inv[filt_inv["Status"] == stat_filter]

        st.dataframe(filt_inv, use_container_width=True, hide_index=True, height=340)
        st.download_button(
            label="Download Filtered Inventory Schedule (CSV)",
            data=filt_inv.to_csv(index=False).encode("utf-8"),
            file_name="inventory_optimization_schedule.csv",
            mime="text/csv",
            key="dl_inv_csv",
        )


# ==============================================================================
# 13. MODULE 4: TRANSPORTATION OPTIMIZATION
# ==============================================================================
def render_transportation(sales_df: pd.DataFrame, inv_df: pd.DataFrame) -> None:
    render_html(
        '<div class="section-hdr">'
        "<h2>Supply Chain &amp; Transportation LP Optimization</h2>"
        "<p>Linear Programming (SciPy HiGHS) minimum-cost inbound allocation across vendors and stores.</p>"
        "</div>"
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        n_vendors = st.slider("Active Vendors", min_value=3, max_value=6, value=4)
    with c2:
        n_stores = st.slider("Destination Stores", min_value=5, max_value=12, value=8)
    with c3:
        base_rate = st.number_input("Base Freight Rate ($/unit)", min_value=1.5, max_value=15.0, value=4.2, step=0.3)
    with c4:
        cap_buf = st.slider("Vendor Capacity Buffer", min_value=1.10, max_value=1.60, value=1.25, step=0.05)

    lp_res = solve_transportation_lp(inv_df, sales_df, n_vendors, n_stores, base_rate, cap_buf)
    routes_df = lp_res["routes_df"]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_html(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">Optimal Shipping Cost</div>'
            f'<div class="kpi-value">${lp_res["optimal_cost"]:,.2f}</div>'
            f'<div class="kpi-delta-pos">HiGHS LP global optimum</div>'
            f"</div>"
        )
    with k2:
        render_html(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">Baseline Unoptimized Cost</div>'
            f'<div class="kpi-value">${lp_res["baseline_cost"]:,.2f}</div>'
            f'<div class="kpi-delta-neutral">Standard single-source routing</div>'
            f"</div>"
        )
    with k3:
        render_html(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">Net Freight Savings</div>'
            f'<div class="kpi-value">${lp_res["savings"]:,.2f}</div>'
            f'<div class="kpi-delta-pos">↓ {lp_res["savings_pct"]:.1f}% cost reduction</div>'
            f"</div>"
        )
    with k4:
        render_html(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">Allocated Replenishment</div>'
            f'<div class="kpi-value">{lp_res["total_shipped"]:,}</div>'
            f'<div class="kpi-delta-neutral">Across {lp_res["active_routes"]} optimal routes</div>'
            f"</div>"
        )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    ch1, ch2, ch3 = st.columns(3)
    with ch1:
        with st.container(border=True):
            v_sum = lp_res["vendor_summary"]
            fig_v = go.Figure()
            fig_v.add_trace(
                go.Bar(x=v_sum["Vendor"], y=v_sum["Max_Capacity"], name="Max Capacity", marker_color=SLATE_PALE)
            )
            fig_v.add_trace(
                go.Bar(x=v_sum["Vendor"], y=v_sum["Allocated_Units"], name="Optimal Shipped", marker_color=NAVY)
            )
            apply_steady_layout(fig_v, height=320, margin=dict(l=18, r=12, t=54, b=42))
            fig_v.update_layout(
                barmode="group",
                title=dict(text="<b>Vendor Capacity vs. Allocated Units</b>", x=0.0, font=dict(size=14, color=NAVY)),
                legend=dict(orientation="h", y=1.03, x=1.0, xanchor="right", font=dict(size=10.5)),
                yaxis=dict(title="Units", gridcolor="#EEF2F6"),
            )
            st.plotly_chart(fig_v, use_container_width=True, config=PLOTLY_CONFIG)

    with ch2:
        with st.container(border=True):
            st_in = (
                routes_df.groupby("Destination_Store", as_index=False)["Shipped_Units"]
                .sum()
                .sort_values("Shipped_Units", ascending=True)
            )
            fig_st = go.Figure(
                go.Bar(
                    x=st_in["Shipped_Units"],
                    y=st_in["Destination_Store"],
                    orientation="h",
                    marker_color=TEAL_DARK,
                    hovertemplate="<b>%{y}</b><br>Inbound Units: %{x:,}<extra></extra>",
                )
            )
            apply_steady_layout(fig_st, height=320, margin=dict(l=78, r=14, t=46, b=38))
            fig_st.update_layout(
                title=dict(text="<b>Destination Stores by Inbound Units</b>", x=0.0, font=dict(size=14, color=NAVY)),
                xaxis=dict(title="Units", gridcolor="#EEF2F6"),
                yaxis=dict(title="", tickfont=dict(size=10.5)),
            )
            st.plotly_chart(fig_st, use_container_width=True, config=PLOTLY_CONFIG)

    with ch3:
        with st.container(border=True):
            mat = lp_res["matrix_df"]
            fig_hm = go.Figure(
                go.Heatmap(
                    z=mat.values,
                    x=mat.columns.tolist(),
                    y=mat.index.tolist(),
                    colorscale=[[0.0, "#F4F7F9"], [0.5, TEAL_MID], [1.0, NAVY]],
                    showscale=False,
                    hovertemplate="Vendor: %{y}<br>Store: %{x}<br>Units: %{z:,}<extra></extra>",
                )
            )
            apply_steady_layout(fig_hm, height=320, margin=dict(l=78, r=12, t=46, b=52))
            fig_hm.update_layout(
                title=dict(text="<b>LP Optimal Route Allocation Matrix</b>", x=0.0, font=dict(size=14, color=NAVY)),
                xaxis=dict(tickangle=-30, tickfont=dict(size=10)),
                yaxis=dict(tickfont=dict(size=10.5)),
            )
            st.plotly_chart(fig_hm, use_container_width=True, config=PLOTLY_CONFIG)

    with st.container(border=True):
        st.markdown("**Optimal Shipment Allocation Schedule**")
        f_col1, f_col2 = st.columns([0.65, 0.35])
        with f_col1:
            q_route = st.text_input(
                "Filter Routes by Vendor or Store",
                placeholder="Type Vendor or Store ID to filter routes live...",
                key="tr_live_search",
            )
        with f_col2:
            v_filter = st.selectbox(
                "Filter by Vendor",
                ["All Vendors"] + sorted(routes_df["Vendor"].unique().tolist()),
                key="tr_vendor_filter",
            )

        filt_routes = routes_df.copy()
        if q_route.strip():
            ql = q_route.strip().lower()
            filt_routes = filt_routes[
                filt_routes["Vendor"].str.lower().str.contains(ql)
                | filt_routes["Destination_Store"].str.lower().str.contains(ql)
            ]
        if v_filter != "All Vendors":
            filt_routes = filt_routes[filt_routes["Vendor"] == v_filter]

        st.dataframe(filt_routes, use_container_width=True, hide_index=True, height=310)
        st.download_button(
            label="Download Optimal Transportation Plan (CSV)",
            data=filt_routes.to_csv(index=False).encode("utf-8"),
            file_name="optimal_transportation_plan.csv",
            mime="text/csv",
            key="dl_tr_csv",
        )


# ==============================================================================
# 14. MODULE 5: DATA MANAGEMENT
# ==============================================================================
def render_data_management(
    sales_df: pd.DataFrame, returns_df: pd.DataFrame, inv_df: pd.DataFrame
) -> None:
    render_html(
        '<div class="section-hdr">'
        "<h2>Enterprise Data Management &amp; Quality Governance</h2>"
        "<p>Paired transaction/returns ingestion, schema validation, and cleaned dataset exports.</p>"
        "</div>"
    )

    with st.container(border=True):
        st.markdown("**Upload Custom Retail Dataset (Paired Sales & Returns CSVs Required)**")
        u1, u2 = st.columns(2)
        with u1:
            up_sales = st.file_uploader("1. Net Sales Transactions CSV", type=["csv"], key="up_sales_csv")
        with u2:
            up_returns = st.file_uploader("2. Product Returns CSV", type=["csv"], key="up_returns_csv")

        if (up_sales is not None) ^ (up_returns is not None):
            st.error(
                "**\* REQUIRED:** Both **Net Sales CSV** and **Product Returns CSV** must be uploaded together. "
                "Continuing with the Retail Benchmark Dataset until both files are provided."
            )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_html(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">Net Sales Records</div>'
            f'<div class="kpi-value">{len(sales_df):,}</div>'
            f'<div class="kpi-delta-pos">100% schema validated</div>'
            f"</div>"
        )
    with k2:
        render_html(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">Returns Records</div>'
            f'<div class="kpi-value">{len(returns_df):,}</div>'
            f'<div class="kpi-delta-neutral">Linked via Transaction_ID</div>'
            f"</div>"
        )
    with k3:
        render_html(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">Active Stores &amp; SKUs</div>'
            f'<div class="kpi-value">{sales_df["Store_ID"].nunique()} / {sales_df["SKU_ID"].nunique()}</div>'
            f'<div class="kpi-delta-neutral">Stores / Distinct SKUs</div>'
            f"</div>"
        )
    with k4:
        null_cells = int(sales_df.isna().sum().sum() + returns_df.isna().sum().sum())
        render_html(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">Missing Values</div>'
            f'<div class="kpi-value">{null_cells}</div>'
            f'<div class="kpi-delta-pos">Zero null anomalies</div>'
            f"</div>"
        )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    t1, t2, t3, t4 = st.tabs(["Net Sales", "Returns", "Inventory", "Column Diagnostics"])
    with t1:
        st.dataframe(sales_df.head(500), use_container_width=True, hide_index=True, height=340)
    with t2:
        st.dataframe(returns_df.head(500), use_container_width=True, hide_index=True, height=340)
    with t3:
        st.dataframe(inv_df.head(500), use_container_width=True, hide_index=True, height=340)
    with t4:
        diag_df = pd.DataFrame(
            {
                "Column_Name": sales_df.columns,
                "Data_Type": [str(dt) for dt in sales_df.dtypes],
                "Non_Null_Count": [int(sales_df[c].notna().sum()) for c in sales_df.columns],
                "Unique_Values": [int(sales_df[c].nunique()) for c in sales_df.columns],
            }
        )
        st.dataframe(diag_df, use_container_width=True, hide_index=True)

    st.download_button(
        label="Download Cleaned Net Sales (CSV)",
        data=sales_df.to_csv(index=False).encode("utf-8"),
        file_name="cleaned_net_sales.csv",
        mime="text/csv",
        key="dl_cleaned_sales_csv",
    )


# ==============================================================================
# 15. MODULE 6: REPORTS & INSIGHTS
# ==============================================================================
def render_reports_and_insights(
    sales_df: pd.DataFrame,
    returns_df: pd.DataFrame,
    fc_res: dict,
    inv_df: pd.DataFrame,
    lp_res: dict,
) -> None:
    render_html(
        '<div class="section-hdr">'
        "<h2>Executive Reports &amp; Decision-Support Insights</h2>"
        "<p>Cross-module executive synthesis, structured operational recommendations, and exportable deliverables.</p>"
        "</div>"
    )

    net_rev = float(sales_df["Net_Revenue"].sum())
    gross_prof = float(sales_df["Gross_Profit"].sum())
    margin_pct = (gross_prof / net_rev * 100.0) if net_rev > 0 else 0.0
    units_sold = int(sales_df["Units_Sold"].sum())
    ret_rate = (len(returns_df) / max(1, len(sales_df))) * 100.0

    best_model = fc_res["best_model"]
    m_row = fc_res["benchmark_df"][fc_res["benchmark_df"]["Model"] == best_model].iloc[0]
    fut_30 = fc_res["future_forecasts"][best_model]
    proj_30_units = float(fut_30["Forecasted_Qty"].sum())
    peak_day = fut_30.loc[fut_30["Forecasted_Qty"].idxmax()]

    under_skus = int((inv_df["Status"] == "Understocked (Reorder)").sum())
    over_skus = int((inv_df["Status"] == "Overstocked").sum())
    reorder_units = int(inv_df["Recommended_Order_Qty"].sum())
    holding_cost = float(inv_df["Est_Holding_Cost"].sum())
    stock_val = float(inv_df["Stock_Value"].sum())

    top_store = sales_df.groupby("Store_ID")["Net_Revenue"].sum().idxmax()
    top_cat = sales_df.groupby("Category")["Net_Revenue"].sum().idxmax()
    top_vendor = lp_res["vendor_summary"].sort_values("Allocated_Units", ascending=False).iloc[0]["Vendor"]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_html(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">Net Revenue</div>'
            f'<div class="kpi-value">${net_rev / 1e6:,.2f}M</div>'
            f'<div class="kpi-delta-pos">↑ {margin_pct:.2f}% gross margin</div>'
            f"</div>"
        )
    with k2:
        render_html(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">30-Day Forecast</div>'
            f'<div class="kpi-value">{proj_30_units:,.0f}</div>'
            f'<div class="kpi-delta-neutral">{best_model} ({m_row["Holdout MAPE (%)"]:.2f}% MAPE)</div>'
            f"</div>"
        )
    with k3:
        render_html(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">Reorder Required</div>'
            f'<div class="kpi-value">{reorder_units:,}</div>'
            f'<div class="kpi-delta-warn">{under_skus:,} of {len(inv_df):,} SKUs below ROP</div>'
            f"</div>"
        )
    with k4:
        render_html(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">Optimal Freight Cost</div>'
            f'<div class="kpi-value">${lp_res["optimal_cost"]:,.2f}</div>'
            f'<div class="kpi-delta-pos">↓ {lp_res["savings_pct"]:.1f}% savings vs. baseline</div>'
            f"</div>"
        )

    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)
    st.markdown("**Structured Operational Recommendations**")

    # Short & simple recommendations in strict 01 -> 02 -> 03 -> 04 order with uniform borders
    recs = [
        (
            "01. Commercial & Margin Performance",
            f"Net revenue reached ${net_rev:,.2f} ({margin_pct:.2f}% margin) across {units_sold:,} units. "
            f"Prioritize stock depth for top performers {top_store} and {top_cat}.",
        ),
        (
            "02. Demand Forecasting Outlook",
            f"{best_model} achieved {m_row['Holdout MAPE (%)']:.2f}% MAPE and projects {proj_30_units:,.0f} units "
            f"over the next 30 days, peaking on {peak_day['Transaction Date']}.",
        ),
        (
            "03. Inventory Replenishment & Working Capital",
            f"Issue EOQ purchase orders for {reorder_units:,} units across {under_skus:,} understocked SKUs, "
            f"and rebalance {over_skus:,} overstocked SKUs to lower holding costs.",
        ),
        (
            "04. Supply Chain & LP Transportation Plan",
            f"Execute the {lp_res['active_routes']}-route HiGHS LP plan at ${lp_res['optimal_cost']:,.2f} "
            f"to save ${lp_res['savings']:,.2f} ({lp_res['savings_pct']:.1f}%), led by {top_vendor}.",
        ),
    ]

    cards_html = "".join(
        f'<div class="rec-card">'
        f'<div class="rec-card-title">{title}</div>'
        f'<div class="rec-card-body">{body}</div>'
        f"</div>"
        for title, body in recs
    )
    render_html(f'<div class="rec-grid">{cards_html}</div>')

    # Consolidated Executive Scorecard Table
    scorecard_df = pd.DataFrame(
        [
            {"Module": "Sales Analysis", "Metric": "Net Revenue", "Value": f"${net_rev:,.2f}"},
            {"Module": "Sales Analysis", "Metric": "Gross Profit (Profit Margin)", "Value": f"${gross_prof:,.2f} ({margin_pct:.2f}%)"},
            {"Module": "Sales Analysis", "Metric": "Total Units Sold", "Value": f"{units_sold:,} units"},
            {"Module": "Sales Analysis", "Metric": "Return Transaction Rate", "Value": f"{ret_rate:.2f}%"},
            {"Module": "Sales Analysis", "Metric": "Active Stock Value", "Value": f"${stock_val:,.2f}"},
            {"Module": "Demand Forecasting", "Metric": f"Selected Model ({best_model})", "Value": f"{m_row['Holdout RMSE (Units)']:.2f} RMSE / {m_row['Holdout MAPE (%)']:.2f}% MAPE"},
            {"Module": "Demand Forecasting", "Metric": "30-Day Projected Demand", "Value": f"{proj_30_units:,.0f} units"},
            {"Module": "Inventory Management", "Metric": "Active Products Analyzed", "Value": f"{len(inv_df):,} SKUs ({under_skus:,} Understocked)"},
            {"Module": "Inventory Management", "Metric": "Recommended Replenishment", "Value": f"{reorder_units:,} units (${holding_cost:,.2f} est. holding cost)"},
            {"Module": "Transportation Optimization", "Metric": "Optimal Shipping Cost", "Value": f"${lp_res['optimal_cost']:,.2f} (vs. ${lp_res['baseline_cost']:,.2f} baseline)"},
            {"Module": "Transportation Optimization", "Metric": "Estimated Cost Savings", "Value": f"${lp_res['savings']:,.2f} ({lp_res['savings_pct']:.1f}%) across {lp_res['active_routes']} routes"},
        ]
    )

    with st.container(border=True):
        st.markdown("**Consolidated Executive Scorecard**")
        st.dataframe(scorecard_df, use_container_width=True, hide_index=True)

    # Export Decision-Support Deliverables (6 Requested Buttons Only — No Markdown)
    pdf_bytes = build_executive_pdf(scorecard_df, recs)
    scorecard_csv = scorecard_df.to_csv(index=False).encode("utf-8")
    forecast_csv = fut_30[["Transaction Date", "Day of Week", "Forecasted_Qty"]].to_csv(index=False).encode("utf-8")
    inventory_csv = inv_df.to_csv(index=False).encode("utf-8")

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("executive_report.pdf", pdf_bytes)
        zf.writestr("executive_scorecard.csv", scorecard_csv)
        zf.writestr("forecast_plan_30d.csv", forecast_csv)
        zf.writestr("inventory_policy.csv", inventory_csv)
        zf.writestr("optimal_transportation_plan.csv", lp_res["routes_df"].to_csv(index=False))
    zip_bytes = zip_buf.getvalue()

    with st.container(border=True):
        st.markdown("**Export Decision-Support Deliverables**")
        b1, b2, b3 = st.columns(3)
        with b1:
            st.download_button(
                label="Download Executive Report (PDF)",
                data=pdf_bytes,
                file_name="executive_report.pdf",
                mime="application/pdf",
                use_container_width=True,
                key="exp_pdf_btn",
            )
        with b2:
            st.download_button(
                label="Download Scorecard (CSV)",
                data=scorecard_csv,
                file_name="executive_scorecard.csv",
                mime="text/csv",
                use_container_width=True,
                key="exp_scorecard_btn",
            )
        with b3:
            st.download_button(
                label="Download Forecast Plan (CSV)",
                data=forecast_csv,
                file_name="forecast_plan_30d.csv",
                mime="text/csv",
                use_container_width=True,
                key="exp_forecast_btn",
            )

        b4, b5, b6 = st.columns(3)
        with b4:
            st.download_button(
                label="Download Inventory Policy (CSV)",
                data=inventory_csv,
                file_name="inventory_policy.csv",
                mime="text/csv",
                use_container_width=True,
                key="exp_inv_btn",
            )
        with b5:
            st.download_button(
                label="Download All Exports (.zip)",
                data=zip_bytes,
                file_name="smart_operations_deliverables.zip",
                mime="application/zip",
                type="primary",
                use_container_width=True,
                key="exp_zip_btn",
            )
        with b6:
            if st.button("🖨️ Print Report", use_container_width=True, key="exp_print_btn"):
                components.html("<script>window.parent.print();</script>", height=0, width=0)


# ==============================================================================
# 16. MAIN APPLICATION ENTRYPOINT
# ==============================================================================
def main() -> None:
    inject_global_css(st.session_state.sidebar_collapsed)
    inject_live_search_js()

    bench_sales, bench_returns = generate_benchmark_data()
    sales_df, returns_df = bench_sales, bench_returns
    dataset_label = "Retail Benchmark Dataset"

    # Check if user uploaded a valid paired dataset in Data Management
    up_s = st.session_state.get("up_sales_csv")
    up_r = st.session_state.get("up_returns_csv")
    if up_s is not None and up_r is not None:
        parsed_s, parsed_r, err_msg = process_uploaded_pair(up_s, up_r)
        if err_msg is None and parsed_s is not None and parsed_r is not None:
            sales_df, returns_df = parsed_s, parsed_r
            dataset_label = "Custom Uploaded Dataset"

    # Pre-compute shared operational models for cross-module consistency
    fc_default = run_demand_forecast_pipeline(sales_df, horizon_days=30)
    inv_default = compute_inventory_policy(
        sales_df, ordering_cost=65.0, holding_rate=0.22, lead_time_days=7, service_level=0.95
    )
    lp_default = solve_transportation_lp(inv_default, sales_df)

    render_sidebar(dataset_label=dataset_label, best_model=fc_default["best_model"])
    render_hero_banner(dataset_label=dataset_label)

    active = st.session_state.active_module
    if active == "Executive Dashboard":
        render_executive_dashboard(sales_df, returns_df)
    elif active == "Demand Forecasting":
        render_demand_forecasting(sales_df)
    elif active == "Inventory Management":
        render_inventory_management(sales_df)
    elif active == "Transportation":
        render_transportation(sales_df, inv_default)
    elif active == "Data Management":
        render_data_management(sales_df, returns_df, inv_default)
    elif active == "Reports & Insights":
        render_reports_and_insights(sales_df, returns_df, fc_default, inv_default, lp_default)


if __name__ == "__main__":
    main()