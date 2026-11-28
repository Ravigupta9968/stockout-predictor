import json
import os
import numpy as np
import pandas as pd

from src.features import FEATURE_COLUMNS


DRIFT_MONITORED_FEATURES = [
    "closing_stock",
    "in_transit_qty",
    "supplier_delay_hours",
    "sales_lag_1d",
    "rolling_sales_mean_3d",
    "rolling_sales_mean_7d",
    "sales_velocity_ratio_3d_vs_7d",
    "days_of_inventory_left",
    "effective_stock_cover_days",
]


def compute_reference_profile(
    train_df: pd.DataFrame,
    features: list[str] = DRIFT_MONITORED_FEATURES,
    n_bins: int = 10,
) -> dict:
    """Builds quantile bin edges and expected proportions from the training baseline."""
    profile: dict = {"n_bins": n_bins, "features": {}}
    quantiles = np.linspace(0, 1, n_bins + 1)

    for col in features:
        values = train_df[col].dropna().to_numpy(dtype=float)
        raw_edges = np.quantile(values, quantiles)
        # Keep strictly interior cut points so outer bins span (-inf, first_cut] and (last_cut, inf)
        interior_edges = np.unique(raw_edges[1:-1])
        if len(interior_edges) == 0:
            interior_edges = np.array([float(np.median(values))])

        edges = np.concatenate(([-np.inf], interior_edges, [np.inf]))
        counts, _ = np.histogram(values, bins=edges)
        expected_props = (counts / max(len(values), 1)).tolist()

        profile["features"][col] = {
            "bin_edges": [float(e) if np.isfinite(e) else ("-inf" if e < 0 else "inf") for e in edges],
            "expected_proportions": expected_props,
            "train_mean": round(float(np.mean(values)), 4),
            "train_std": round(float(np.std(values)), 4),
        }

    return profile


def calculate_feature_psi(
    expected_props: np.ndarray,
    actual_values: np.ndarray,
    bin_edges: np.ndarray,
    eps: float = 1e-2,
) -> float:
    """Computes PSI = sum((actual% - expected%) * ln(actual% / expected%))."""
    counts, _ = np.histogram(actual_values, bins=bin_edges)
    actual_props = counts / max(len(actual_values), 1)

    exp_safe = np.clip(expected_props, eps, None)
    act_safe = np.clip(actual_props, eps, None)

    psi = float(np.sum((act_safe - exp_safe) * np.log(act_safe / exp_safe)))
    return round(max(psi, 0.0), 4)


def save_reference_profile(
    train_df: pd.DataFrame,
    output_path: str = "artifacts/drift_reference.json",
) -> dict:
    """Computes and persists the training drift reference profile."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    profile = compute_reference_profile(train_df)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2)
    return profile


def _parse_edges(raw_edges: list) -> np.ndarray:
    parsed = []
    for e in raw_edges:
        if e == "-inf":
            parsed.append(-np.inf)
        elif e == "inf":
            parsed.append(np.inf)
        else:
            parsed.append(float(e))
    return np.array(parsed, dtype=float)



def evaluate_batch_drift(
    live_df: pd.DataFrame,
    reference_profile: dict,
) -> dict:
    """Evaluates PSI across all monitored features for a live production batch."""
    feature_reports = []
    drifted_features = []
    max_psi = 0.0

    for col, spec in reference_profile["features"].items():
        if col not in live_df.columns:
            continue

        edges = _parse_edges(spec["bin_edges"])
        exp_props = np.array(spec["expected_proportions"], dtype=float)
        actual_vals = live_df[col].dropna().to_numpy(dtype=float)

        psi_val = calculate_feature_psi(exp_props, actual_vals, edges)
        max_psi = max(max_psi, psi_val)

        if psi_val >= 0.25:
            status = "SEVERE_DRIFT"
            drifted_features.append(col)
        elif psi_val >= 0.10:
            status = "MODERATE_DRIFT"
            drifted_features.append(col)
        else:
            status = "NO_DRIFT"

        feature_reports.append(
            {
                "feature": col,
                "psi": psi_val,
                "status": status,
                "train_mean": spec["train_mean"],
                "live_mean": round(float(np.mean(actual_vals)), 4),
            }
        )

    feature_reports.sort(key=lambda x: x["psi"], reverse=True)

    if max_psi >= 0.25:
        overall_status = "SEVERE_DRIFT"
        recommendation = "Retrain LightGBM model or recalibrate cost threshold immediately."
    elif max_psi >= 0.10:
        overall_status = "MODERATE_DRIFT"
        recommendation = "Monitor closely; demand velocity or supplier delays are shifting."
    else:
        overall_status = "NO_DRIFT"
        recommendation = "Feature distributions are stable; model is safe for production."

    return {
        "sample_size": len(live_df),
        "overall_status": overall_status,
        "max_psi": round(max_psi, 4),
        "drifted_feature_count": len(drifted_features),
        "recommendation": recommendation,
        "feature_breakdown": feature_reports,
    }