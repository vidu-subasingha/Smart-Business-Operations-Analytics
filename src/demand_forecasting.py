"""
Demand Forecasting Module
Engineers time-series features, compares ML models, and generates a 30-day recursive demand forecast.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.base import RegressorMixin
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    root_mean_squared_error,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"

FEATURES = [
    "day_of_week",
    "day_of_month",
    "month",
    "is_weekend",
    "lag_1",
    "lag_7",
    "lag_14",
    "rolling_7",
    "rolling_14",
]
TARGET = "Qty Sold"


def build_models() -> dict[str, RegressorMixin]:
    """Return candidate regression models for demand forecasting."""
    return {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.05, random_state=42
        ),
    }


def prepare_daily_features(
    sales_net_path: Path = PROCESSED_DATA_DIR / "sales_net_clean.csv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate daily net demand and engineer calendar, lag, and rolling features."""
    sales_net = pd.read_csv(sales_net_path, parse_dates=["Transaction Date"])

    daily = sales_net.groupby("Transaction Date")[TARGET].sum().reset_index()
    daily = daily.sort_values("Transaction Date").reset_index(drop=True)

    # Calendar features
    daily["day_of_week"] = daily["Transaction Date"].dt.day_of_week
    daily["day_of_month"] = daily["Transaction Date"].dt.day
    daily["month"] = daily["Transaction Date"].dt.month
    daily["is_weekend"] = daily["day_of_week"].isin([5, 6]).astype(int)

    # Lag & rolling features (shifted to avoid data leakage)
    daily["lag_1"] = daily[TARGET].shift(1)
    daily["lag_7"] = daily[TARGET].shift(7)
    daily["lag_14"] = daily[TARGET].shift(14)
    daily["rolling_7"] = daily[TARGET].shift(1).rolling(window=7).mean()
    daily["rolling_14"] = daily[TARGET].shift(1).rolling(window=14).mean()

    daily_model = daily.dropna().reset_index(drop=True)
    return daily, daily_model


def evaluate_models(
    daily_model: pd.DataFrame,
    test_days: int = 30,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Train and compare candidate models on a chronological holdout split."""
    train = daily_model.iloc[:-test_days]
    test = daily_model.iloc[-test_days:].copy()

    X_train, y_train = train[FEATURES], train[TARGET]
    X_test, y_test = test[FEATURES], test[TARGET]

    results = []
    predictions = {}

    for name, model in build_models().items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        predictions[name] = preds

        results.append(
            {
                "Model": name,
                "MAE": round(mean_absolute_error(y_test, preds), 2),
                "RMSE": round(root_mean_squared_error(y_test, preds), 2),
                "MAPE (%)": round(mean_absolute_percentage_error(y_test, preds) * 100, 2),
            }
        )

    results_df = pd.DataFrame(results).sort_values("RMSE").reset_index(drop=True)
    best_model_name = str(results_df.loc[0, "Model"])
    test["Predicted_Qty"] = predictions[best_model_name]

    return results_df, test, best_model_name


def generate_future_forecast(
    daily: pd.DataFrame,
    daily_model: pd.DataFrame,
    best_model_name: str,
    horizon_days: int = 30,
) -> pd.DataFrame:
    """Retrain the winning model on full history and generate a recursive multi-day forecast."""
    best_model = build_models()[best_model_name]
    best_model.fit(daily_model[FEATURES], daily_model[TARGET])

    history = daily[["Transaction Date", TARGET]].copy()
    future_rows = []
    last_date = history["Transaction Date"].max()

    for i in range(1, horizon_days + 1):
        next_date = last_date + pd.Timedelta(days=i)
        past_qty = history[TARGET].values

        row = {
            "day_of_week": next_date.day_of_week,
            "day_of_month": next_date.day,
            "month": next_date.month,
            "is_weekend": int(next_date.day_of_week in [5, 6]),
            "lag_1": past_qty[-1],
            "lag_7": past_qty[-7],
            "lag_14": past_qty[-14],
            "rolling_7": past_qty[-7:].mean(),
            "rolling_14": past_qty[-14:].mean(),
        }

        pred_qty = max(0.0, float(best_model.predict(pd.DataFrame([row]))[0]))
        future_rows.append(
            {"Transaction Date": next_date, "Forecasted_Qty": round(pred_qty, 1)}
        )
        history = pd.concat(
            [history, pd.DataFrame([{"Transaction Date": next_date, TARGET: pred_qty}])],
            ignore_index=True,
        )

    return pd.DataFrame(future_rows)


def save_validation_plot(
    test: pd.DataFrame,
    best_model_name: str,
    output_dir: Path = FIGURES_DIR,
    show: bool = False,
) -> None:
    """Save Actual vs. Predicted validation chart."""
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(12, 5))
    plt.plot(test["Transaction Date"], test[TARGET], marker="o", label="Actual Demand", linewidth=2)
    plt.plot(
        test["Transaction Date"],
        test["Predicted_Qty"],
        marker="x",
        linestyle="--",
        label=f"Predicted ({best_model_name})",
        linewidth=2,
    )
    plt.title(
        f"30-Day Test Set: Actual vs. Predicted Daily Demand ({best_model_name})",
        fontsize=14,
        fontweight="bold",
    )
    plt.xlabel("Date")
    plt.ylabel("Units Sold")
    plt.xticks(rotation=45)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "demand_forecast_validation.png", dpi=150)
    if show:
        plt.show()
    plt.close()


def run_demand_forecasting(
    processed_dir: Path = PROCESSED_DATA_DIR,
    save_plot: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the full demand forecasting pipeline and export CSVs for Power BI."""
    daily, daily_model = prepare_daily_features(processed_dir / "sales_net_clean.csv")
    results_df, test, best_model_name = evaluate_models(daily_model)
    future_df = generate_future_forecast(daily, daily_model, best_model_name, horizon_days=30)

    test[["Transaction Date", TARGET, "Predicted_Qty"]].to_csv(
        processed_dir / "demand_forecast_test.csv", index=False
    )
    future_df.to_csv(processed_dir / "demand_forecast_future_30d.csv", index=False)

    print(f"Total modeling days: {len(daily_model)}")
    print(f"Selected winning model: {best_model_name}")
    print("\n=== MODEL COMPARISON ===")
    print(results_df.to_string(index=False))
    print(f"\nForecast files saved to {processed_dir}")

    if save_plot:
        save_validation_plot(test, best_model_name)
        print(f"Validation chart saved to {FIGURES_DIR}")

    return results_df, future_df


if __name__ == "__main__":
    run_demand_forecasting()