import numpy as np
import pandas as pd
import shap


FEATURE_LABELS = {
    "closing_stock": "Current Closing Stock",
    "in_transit_qty": "Replenishment In-Transit Qty",
    "supplier_delay_hours": "Supplier Delay (Hours)",
    "promo_active": "Active Flash Promo",
    "is_weekend": "Weekend Demand Surge",
    "is_payday_week": "Payday Week Demand",
    "unit_margin_inr": "SKU Unit Margin (INR)",
    "sales_lag_1d": "Yesterday Sales (Lag 1d)",
    "sales_lag_2d": "Sales 2 Days Ago (Lag 2d)",
    "rolling_sales_mean_3d": "3-Day Avg Sales Velocity",
    "rolling_sales_mean_7d": "7-Day Avg Sales Velocity",
    "rolling_sales_std_7d": "7-Day Demand Volatility",
    "sales_velocity_ratio_3d_vs_7d": "Demand Acceleration (3d/7d)",
    "days_of_inventory_left": "Days of On-Hand Inventory",
    "effective_stock_cover_days": "Effective Cover (On-Hand + Transit)",
    "category_encoded": "Product Category",
}


class StockoutExplainer:
    """Fast SHAP TreeExplainer wrapper for single-row or batch inference."""

    def __init__(self, model, feature_columns: list[str]):
        self.model = model
        self.feature_columns = feature_columns
        self.explainer = shap.TreeExplainer(model)

    def explain_row(self, feature_row: pd.DataFrame, top_k: int = 3) -> list[dict]:
        """Returns top_k features driving stockout risk for a single SKU snapshot."""
        X = feature_row[self.feature_columns]
        shap_vals = self.explainer.shap_values(X)

        # LightGBM binary TreeExplainer may return list [neg_class, pos_class] or 2D array
        if isinstance(shap_vals, list):
            row_shap = np.asarray(shap_vals[1])[0]
        else:
            row_shap = np.asarray(shap_vals)[0]

        row_values = X.iloc[0].to_dict()
        ranked_indices = np.argsort(np.abs(row_shap))[::-1][:top_k]

        drivers = []
        for idx in ranked_indices:
            feat_name = self.feature_columns[idx]
            impact = float(row_shap[idx])
            drivers.append(
                {
                    "feature": feat_name,
                    "label": FEATURE_LABELS.get(feat_name, feat_name),
                    "value": round(float(row_values[feat_name]), 3),
                    "shap_impact": round(impact, 4),
                    "direction": "INCREASES_RISK" if impact > 0 else "REDUCES_RISK",
                }
            )
        return drivers