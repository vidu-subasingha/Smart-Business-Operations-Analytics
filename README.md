# Smart Business Operations Analytics System

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://smart-business-operations-analytics-6ckcb4sbrjxbts5x8gfhcf.streamlit.app/)

**Live Interactive Decision Support App:** [Launch Smart Business Operations Analytics System](https://smart-business-operations-analytics-6ckcb4sbrjxbts5x8gfhcf.streamlit.app/)

An end-to-end retail operations analytics and decision support system integrating **Data Analytics**, **Machine Learning**, **Inventory Optimization**, **Operations Research**, **Business Intelligence**, and an interactive **Streamlit Web Application**. The platform processes retail transaction and stock records to evaluate commercial performance, forecast daily demand, simulate inventory replenishment policies, and optimize supplier-to-store shipment allocations.

## Executive Summary & Key Results

| Module | Key Metric | Result |
| :--- | :--- | :--- |
| **Sales Analysis** | Total Net Revenue | **$11,215,681.26** |
| **Sales Analysis** | Gross Profit (Profit Margin) | **$4,960,154.44 (44.23%)** |
| **Sales Analysis** | Total Units Sold | **124,542 units** |
| **Sales Analysis** | Return Transaction Rate | **5.96%** |
| **Demand Forecasting** | Best Model – Gradient Boosting | **65.71 RMSE / 19.88% MAPE** (MAE: `54.07`) |
| **Inventory Optimization** | Active Products Analyzed | **1,841 SKUs** (`483` Understocked / Reorder Now) |
| **Inventory Optimization** | Recommended Replenishment | **13,654 units** (`$256,048.92` est. annual holding cost) |
| **Transportation Optimization** | Optimal Shipping Cost | **$55,891.23** (vs. `$96,920.19` simulated baseline) |
| **Transportation Optimization** | Estimated Cost Savings | **$41,028.96 (42.3%)** across `43` active routes |

> *Note: The return transaction rate represents return records as a proportion of total sales records. Transportation cost savings are estimated using simulated logistics inputs and a simulated average-unit-cost baseline.*

---

## System Architecture

```mermaid
flowchart LR
    A[("Raw Sales & Inventory CSVs")] --> B["Data Processing & Cleaning"]
    B --> C["Sales Analysis"]
    B --> D["Demand Forecasting"]
    B --> E["Inventory Optimization"]
    E -->|"13,654 Reorder Units"| F["Transportation Optimization"]
    C & D & E & F --> G[("Processed CSV Outputs")]
    G --> H["Power BI Dashboard<br/>4 Interactive Pages"]
    G --> I["Streamlit Decision Support App<br/>6 Interactive Modules"]
```

---

## 1. Project Objectives

* **Automate Data Preparation:** Clean, validate, and standardize raw retail sales and inventory logs while flagging data quality anomalies.
* **Analyze Business Performance:** Quantify net revenue, gross profit, margins, weekly seasonality, and top-performing categories and stores.
* **Forecast Retail Demand:** Benchmark machine learning regression models on time-series features to generate a multi-day aggregate demand forecast.
* **Optimize Inventory Policies:** Calculate Economic Order Quantity (EOQ), Safety Stock (SS), and Reorder Points (ROP) to guide replenishment decisions.
* **Minimize Logistics Costs:** Formulate and solve a Linear Programming (LP) transportation model to allocate replenishment shipments at minimum cost.
* **Deliver Interactive Decision Support:** Provide both a deployed 6-module Streamlit web simulator (`app.py`) and a 4-page Power BI executive dashboard (`.pbix`).

---

## 2. Key Features

* **6-Module Interactive Streamlit Application (`app.py`):** Deployed online for live KPI filtering, ML model comparison, inventory parameter "what-if" simulation, LP route optimization, custom CSV validation/upload, and automated report exports.
* **Modular Python Pipeline (`src/`):** Decoupled scripts for ETL, exploratory sales analysis, demand forecasting, inventory optimization, and LP transportation modeling.
* **Chronological ML Benchmark:** Evaluates Linear Regression, Random Forest, and Gradient Boosting on a 30-day holdout split using leakage-free lag and rolling features.
* **Product-Level Inventory Classification:** Classifies active SKUs into `Optimal`, `Understocked (Reorder Now)`, and `Overstocked` with exact order quantities.
* **Operations Research LP Solver:** Uses PuLP with the HiGHS solver to compute minimum-cost supplier-to-store shipment allocations.
* **4-Page Power BI Dashboard:** Interactive sidebar navigation across Executive Overview, Demand Forecasting, Inventory Optimization, and Transportation Plan.

---

## 3. Dataset Description

* **Dataset Source:** *Retail Transactions and Stocks Data – Mendeley Data*
* **Retail Sales Dataset (`retail_sales_ml_apl.csv`):** `125,751` transaction records (`118,260` net sales records and `7,491` return records) covering `40` retail stores and `2,326` products.
* **Retail Inventory Dataset (`retail_inventory_ml_apl.csv`):** `284,755` stock records (`22,701` open-ended active stock records dated `9999-12-31`). Filtering out `1,380` negative-stock records and `13,894` invalid unit-price records yields `269,485` valid inventory records. *(Note: Flagged anomaly counts may overlap and are not mutually exclusive.)*

---

## 4. Technologies Used

| Category | Technologies |
| :--- | :--- |
| **Programming & Data Processing** | Python 3.13, Pandas, NumPy |
| **Machine Learning** | Scikit-learn (Gradient Boosting, Random Forest, Linear Regression) |
| **Operations Research** | PuLP, HiGHS (`highspy`) |
| **Web App, Visualization & BI** | Streamlit, Plotly, Matplotlib, Seaborn, Microsoft Power BI (DAX, Power Query) |
| **Development & Deployment** | Visual Studio Code, Jupyter Notebook, Git, GitHub, Streamlit Community Cloud |

---

## 5. Methodology & Technical Implementation

### 5.1 Data Processing (`src/data_processing.py`)

Drops empty columns (`Reason of Return`), parses dates, standardizes text fields, calculates `Gross Profit` and `Profit Margin (%)`, replaces open-ended `9999-12-31` dates with the latest transaction date, filters negative stock and invalid unit prices, and exports cleaned CSVs to `data/processed/`.

### 5.2 Sales Analysis (`src/sales_analysis.py`)

Computes executive KPIs (net revenue, gross profit, profit margin, units sold, return transaction rate, and `$1,816,946.06` active stock value) and exports visualizations for monthly trends, top product categories, sales types, top stores, and day-of-week demand.

### 5.3 Demand Forecasting (`src/demand_forecasting.py`)

* **Scope:** Predicts **aggregate daily demand** across the retail dataset using `312` recorded sales dates (rather than individual product or store demand), evaluated on a 30-day chronological holdout and projected over a 30-day recursive horizon.
* **Features:** Calendar features (`day_of_week`, `day_of_month`, `month`, `is_weekend`), lag features (`lag_1`, `lag_7`, `lag_14`), and leakage-free shifted rolling averages (`rolling_7`, `rolling_14`).

| Model | MAE | RMSE | MAPE |
| :--- | :---: | :---: | :---: |
| **Gradient Boosting Regressor** | 54.07 | **65.71** | **19.88%** |
| **Random Forest Regressor** | **53.92** | 71.99 | 20.46% |
| **Linear Regression** | 68.21 | 96.02 | 25.25% |

* **Model Selection:** Gradient Boosting achieved the lowest RMSE and MAPE (while Random Forest achieved a slightly lower MAE). The module retrains **Gradient Boosting** on the full modeling dataset to generate the 30-day recursive forecast.

### 5.4 Inventory Optimization (`src/inventory_optimization.py`)

* **Scope:** Computes inventory policies at the **product level** across aggregated active stock (`1,841` active SKUs), rather than separate policies for all `40` stores.
* **Formulas:**

$$EOQ = \sqrt{\frac{2DS}{H}}, \qquad SS = Z \cdot \sigma_d \cdot \sqrt{L}, \qquad ROP = (\bar{d} \cdot L) + SS$$

| Stock Status | Products |
| :--- | :---: |
| Optimal | 953 |
| Understocked (Reorder Now) | 483 |
| Overstocked | 405 |
| **Total Active SKUs** | **1,841** (`13,654` recommended reorder units) |

### 5.5 Transportation Optimization (`src/transportation_optimization.py`)

Store replenishment demand is allocated proportionally to historical store sales across `40` stores, while supplier capacities are estimated from the historical sales contribution of the top `5` suppliers (`15%` capacity buffer). Unit shipping costs (`$2.50`–`$12.00`, `seed=42`) are generated via a seeded random cost matrix.

* **LP Formulation (Solved via PuLP & HiGHS):**

$$\min Z = \sum_{i \in I}\sum_{j \in J} c_{ij}x_{ij}$$

$$\text{s.t.} \quad \sum_{j \in J}x_{ij} \leq S_i \;\; \forall i \in I, \qquad \sum_{i \in I}x_{ij} = D_j \;\; \forall j \in J, \qquad x_{ij} \geq 0$$

| Metric | Result |
| :--- | :--- |
| Total Store Restock Demand / Supplier Capacity | `13,654` units / `15,702` units |
| Simulated Baseline Shipping Cost | `$96,920.19` |
| Optimal Shipping Cost (`43` active routes) | **`$55,891.23`** |
| Estimated Cost Savings | **`$41,028.96` (`42.3%`)** |

### 5.6 Key Assumptions & Limitations

* **Simulated Parameters:** Inventory parameters (`S = $50`, `h = 20%`, `L = 7 days`, `95%` service level / `Z = 1.65`) and logistics inputs (supplier capacities, store demand splits, and unit shipping costs) are modeled assumptions rather than observed operational rates.
* **Aggregation Granularity:** Demand forecasting operates at the aggregate daily level (`312` recorded sales dates without missing-date reindexing), and inventory policies are calculated at the product level across aggregated store stock.

---

## 6. Interactive Applications & BI Dashboard

### 6.1 Streamlit Decision Support System (`app.py`)

Access the live deployed application at **[smart-business-operations-analytics.streamlit.app](https://smart-business-operations-analytics-6ckcb4sbrjxbts5x8gfhcf.streamlit.app/)**, or run it locally:

```bash
pip install -r requirements.txt
streamlit run app.py
```

The web application organizes the end-to-end analytics pipeline into six interactive modules:

1. **01 — Executive Dashboard:** Dynamic date, store, and category filters with interactive Plotly revenue, gross profit, sales type, and weekly seasonality charts.
2. **02 — Demand Forecasting:** Configurable chronological holdout window and forecast horizon sliders with live model switching (`Gradient Boosting`, `Random Forest`, `Linear Regression`).
3. **03 — Inventory Management:** Real-time "what-if" simulator for ordering cost ($S$), holding rate ($h$), lead time ($L$), and cycle service level ($Z$), plus searchable SKU replenishment schedules.
4. **04 — Transportation Optimization:** Interactive PuLP + HiGHS Linear Programming solver with supplier capacity vs. allocation charts, shipment matrix heatmaps, and route filters.
5. **05 — Data Management:** Dataset health diagnostics, schema validation, anomaly auditing, and custom CSV upload pipeline.
6. **06 — Reports and Insights:** Automated cross-module strategic recommendations and one-click CSV, Markdown, and ZIP export bundles.

### 6.2 Power BI Executive Dashboard (`Smart_Business_Operations_Dashboard.pbix`)

The interactive 4-page Power BI report reads from `data/processed/` and covers:

1. **Executive Overview:** Net revenue, gross profit, profit margin, units sold, return transaction rate, monthly trends, and store/category rankings.
2. **Demand Forecasting:** Holdout model metrics, actual vs. predicted demand, and the 30-day demand forecast.
3. **Inventory Optimization:** Stock status distribution, EOQ/ROP metrics, and product-level replenishment actions.
4. **Transportation Plan:** Optimal shipping cost, supplier allocation, store-level shipping costs, and active LP routes.

> *Note: When opening the `.pbix` file on another machine, update the local CSV paths via **Power Query → Transform data → Data source settings** to point to your local `data/processed/` folder.*

---

## 7. Project Structure

```text
Smart-Business-Operations-Analytics/
├── data/
│   ├── raw/
│   ├── processed/
│   └── supplementary/
├── notebooks/
│   ├── 02_data_cleaning.ipynb
│   ├── 03_eda.ipynb
│   ├── 04_demand_forecasting.ipynb
│   ├── 05_inventory_optimization.ipynb
│   └── 06_transportation_optimization.ipynb
├── outputs/
│   └── figures/
├── src/
│   ├── __init__.py
│   ├── data_processing.py
│   ├── sales_analysis.py
│   ├── demand_forecasting.py
│   ├── inventory_optimization.py
│   └── transportation_optimization.py
├── app.py
├── Smart_Business_Operations_Dashboard.pbix
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 8. Author

**Vidushi Subasinghe**  
Undergraduate Student in Applied Data Science and Communication  
General Sir John Kotelawala Defence University  
GitHub: [@vidu-subasingha](https://github.com/vidu-subasingha)