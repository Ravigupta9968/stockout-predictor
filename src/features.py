import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "closing_stock",
    "in_transit_qty",
    "supplier_delay_hours",
    "promo_active",
    "is_weekend",
    "is_payday_week",
    "unit_margin_inr",
    "sales_lag_1d",
    "sales_lag_2d",
    "rolling_sales_mean_3d",
    "rolling_sales_mean_7d",
    "rolling_sales_std_7d",
    "sales_velocity_ratio_3d_vs_7d",
    "days_of_inventory_left",
    "effective_stock_cover_days",
    "category_encoded",
]

CATEGORY_MAP = {
    "Dairy & Bread": 0,
    "Snacks & Beverages": 1,
    "Staples": 2,
    "Personal Care": 3,
}


def build_features(df: pd.DataFrame, is_training: bool = True) -> pd.DataFrame:
    """Builds leakage-free time-series & inventory ratio features.

    Args:
        df: Raw inventory DataFrame sorted or unsorted.
        is_training: If True, drops initial warm-up rows where lag features are
          NaN and retains the target column `stockout_next_24h`.
    """
    data = df.copy()
    data["date"] = pd.to_datetime(data["date"])
    data = data.sort_values(["store_id", "sku_id", "date"]).reset_index(drop=True)

    grouped_sales = data.groupby(["store_id", "sku_id"])["units_sold"]

    # 1. Strict Lag Features (Past days only — zero leakage)
    data["sales_lag_1d"] = grouped_sales.shift(1)
    data["sales_lag_2d"] = grouped_sales.shift(2)

    # 2. Rolling Velocity Windows (up to current EOD snapshot)
    data["rolling_sales_mean_3d"] = grouped_sales.transform(
        lambda s: s.rolling(window=3, min_periods=1).mean()
    )
    data["rolling_sales_mean_7d"] = grouped_sales.transform(
        lambda s: s.rolling(window=7, min_periods=1).mean()
    )
    data["rolling_sales_std_7d"] = (
        grouped_sales.transform(
            lambda s: s.rolling(window=7, min_periods=2).std()
        )
        .fillna(0.0)
    )

    # 3. Demand Acceleration Ratio (detects sudden demand spikes)
    eps = 1e-3
    data["sales_velocity_ratio_3d_vs_7d"] = (
        data["rolling_sales_mean_3d"] / (data["rolling_sales_mean_7d"] + eps)
    )

    # 4. Domain Inventory Cover Ratios
    data["days_of_inventory_left"] = (
        data["closing_stock"] / (data["rolling_sales_mean_7d"] + eps)
    )
    data["effective_stock_cover_days"] = (
        (data["closing_stock"] + data["in_transit_qty"])
        / (data["rolling_sales_mean_7d"] + eps)
    )

    # 5. Deterministic Category Encoding (safe for single-row API inference)
    data["category_encoded"] = data["category"].map(CATEGORY_MAP).fillna(-1).astype(int)

    if is_training:
        # Drop first 2 days per SKU where lag_1d/lag_2d are NaN
        data = data.dropna(subset=["sales_lag_1d", "sales_lag_2d"]).reset_index(drop=True)

    return data


def time_based_split(
    df: pd.DataFrame, val_days: int = 20, test_days: int = 20
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Splits dataset chronologically to prevent future data leakage."""
    max_date = df["date"].max()
    test_start = max_date - pd.Timedelta(days=test_days - 1)
    val_start = test_start - pd.Timedelta(days=val_days)

    train_df = df[df["date"] < val_start].copy()
    val_df = df[(df["date"] >= val_start) & (df["date"] < test_start)].copy()
    test_df = df[df["date"] >= test_start].copy()

    return train_df, val_df, test_df


if __name__ == "__main__":
    raw_df = pd.read_parquet("data/quick_commerce_inventory.parquet")
    featured_df = build_features(raw_df, is_training=True)
    train_df, val_df, test_df = time_based_split(featured_df)

    print(f"Train rows: {len(train_df):,} | Date range: {train_df['date'].min().date()} -> {train_df['date'].max().date()}")
    print(f"Val rows:   {len(val_df):,} | Date range: {val_df['date'].min().date()} -> {val_df['date'].max().date()}")
    print(f"Test rows:  {len(test_df):,} | Date range: {test_df['date'].min().date()} -> {test_df['date'].max().date()}")