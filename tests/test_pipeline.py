import time
from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

from app.main import _prepare_single_row, app, ml_state
from app.schemas import InventorySnapshotRequest
from src.features import FEATURE_COLUMNS, build_features, time_based_split
from src.generate_data import generate_quick_commerce_data
from src.train import (
    calculate_business_loss_inr,
    find_optimal_cost_threshold,
    train_and_evaluate,
)


@pytest.fixture(scope="session")
def synthetic_raw_df() -> pd.DataFrame:
    """Generates a compact dataset once for fast test execution."""
    return generate_quick_commerce_data(num_days=90, num_stores=3, num_skus=8, seed=123)


@pytest.fixture(scope="session")
def trained_artifacts(tmp_path_factory, synthetic_raw_df) -> dict[str, str]:
    """Trains LightGBM bundle and saves drift reference profile in a temp dir."""
    tmp_dir = tmp_path_factory.mktemp("stockout_artifacts")
    parquet_path = tmp_dir / "test_inventory.parquet"
    synthetic_raw_df.to_parquet(parquet_path, index=False)

    train_and_evaluate(data_path=str(parquet_path), artifact_dir=str(tmp_dir))
    return {
        "bundle_path": str(tmp_dir / "stockout_lgbm_bundle.joblib"),
        "drift_ref_path": str(tmp_dir / "drift_reference.json"),
    }


def _row_to_request_payload(row: pd.Series) -> dict:
    """Converts a featured DataFrame row into a pure-Python dict for Pydantic."""
    return {
        "store_id": str(row["store_id"]),
        "sku_id": str(row["sku_id"]),
        "category": str(row["category"]),
        "unit_margin_inr": float(row["unit_margin_inr"]),
        "closing_stock": int(row["closing_stock"]),
        "in_transit_qty": int(row["in_transit_qty"]),
        "supplier_delay_hours": int(row["supplier_delay_hours"]),
        "promo_active": int(row["promo_active"]),
        "is_weekend": int(row["is_weekend"]),
        "is_payday_week": int(row["is_payday_week"]),
        "sales_lag_1d": float(row["sales_lag_1d"]),
        "sales_lag_2d": float(row["sales_lag_2d"]),
        "rolling_sales_mean_3d": float(row["rolling_sales_mean_3d"]),
        "rolling_sales_mean_7d": float(row["rolling_sales_mean_7d"]),
        "rolling_sales_std_7d": float(row["rolling_sales_std_7d"]),
    }


def test_chronological_split_has_zero_overlap(synthetic_raw_df):
    """Ensures Train, Val, and Test date ranges are strictly ordered and disjoint."""
    featured = build_features(synthetic_raw_df, is_training=True)
    train_df, val_df, test_df = time_based_split(featured, val_days=15, test_days=15)

    assert len(train_df) > 0 and len(val_df) > 0 and len(test_df) > 0
    assert train_df["date"].max() < val_df["date"].min(), "Train leaked into Validation!"
    assert val_df["date"].max() < test_df["date"].min(), "Validation leaked into Test!"


def test_zero_future_feature_leakage(synthetic_raw_df):
    """Mutating future sales must NOT alter past engineered features for any SKU."""
    subset = synthetic_raw_df[
        (synthetic_raw_df["store_id"] == "BLR_DARK_01")
        & (synthetic_raw_df["sku_id"] == "SKU_001")
    ].copy()
    subset = subset.sort_values("date").reset_index(drop=True)

    baseline_features = build_features(subset, is_training=False)

    mutated = subset.copy()
    mutated.loc[20:, "units_sold"] = 99999
    mutated.loc[20:, "closing_stock"] = 0
    mutated_features = build_features(mutated, is_training=False)

    pd.testing.assert_frame_equal(
        baseline_features.loc[:19, FEATURE_COLUMNS],
        mutated_features.loc[:19, FEATURE_COLUMNS],
        check_exact=False,
        rtol=1e-6,
    )


def test_training_serving_feature_parity(synthetic_raw_df):
    """Verifies single-row API feature builder matches batch pipeline output."""
    featured = build_features(synthetic_raw_df, is_training=True)
    sample = featured.iloc[10]

    ml_state["feature_columns"] = FEATURE_COLUMNS

    req = InventorySnapshotRequest(**_row_to_request_payload(sample))
    api_row = _prepare_single_row(req)

    for col in FEATURE_COLUMNS:
        assert np.isclose(api_row[col].iloc[0], sample[col], rtol=1e-5), f"Parity mismatch on {col}"


def test_cost_threshold_optimizer_reduces_or_matches_default_loss():
    """Validates that custom Rupee threshold never performs worse than 0.50 default."""
    rng = np.random.default_rng(7)
    y_val = rng.choice([0, 1], size=1000, p=[0.85, 0.15])
    val_probs = np.clip(
        y_val * rng.uniform(0.35, 0.90, size=1000) + rng.uniform(0.05, 0.35, size=1000),
        0,
        1,
    )
    val_margins = rng.uniform(30.0, 110.0, size=1000)

    best_thresh, opt_loss, default_loss = find_optimal_cost_threshold(
        y_val=y_val,
        val_probs=val_probs,
        val_margins=val_margins,
    )

    assert 0.05 <= best_thresh <= 0.95
    assert opt_loss <= default_loss
    assert calculate_business_loss_inr(
        y_val, (val_probs >= best_thresh).astype(int), val_margins
    ) == pytest.approx(opt_loss)


def test_fastapi_predict_risk_latency_and_contract(trained_artifacts, monkeypatch):
    """Tests /health, /predict-risk response schema, SHAP drivers, and sub-50ms warm latency."""
    monkeypatch.setattr("app.main.ARTIFACT_PATH", trained_artifacts["bundle_path"])
    monkeypatch.setattr("app.main.DRIFT_REF_PATH", trained_artifacts["drift_ref_path"])

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["model_loaded"] is True

        high_risk_payload = {
            "store_id": "BLR_DARK_02",
            "sku_id": "SKU_003",
            "category": "Dairy & Bread",
            "unit_margin_inr": 65.0,
            "closing_stock": 8,
            "in_transit_qty": 0,
            "supplier_delay_hours": 12,
            "promo_active": 1,
            "is_weekend": 1,
            "is_payday_week": 1,
            "sales_lag_1d": 48.0,
            "sales_lag_2d": 42.0,
            "rolling_sales_mean_3d": 45.0,
            "rolling_sales_mean_7d": 35.0,
            "rolling_sales_std_7d": 6.5,
        }

        # Warm-up call
        warm_res = client.post("/predict-risk", json=high_risk_payload)
        assert warm_res.status_code == 200

        # Measured inference latency check (< 50ms)
        t0 = time.perf_counter()
        res = client.post("/predict-risk", json=high_risk_payload)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        assert res.status_code == 200
        body = res.json()
        assert 0.0 <= body["stockout_probability"] <= 1.0
        assert body["risk_tier"] in {"CRITICAL", "HIGH", "LOW"}
        assert len(body["top_risk_drivers"]) == 3
        assert elapsed_ms < 50.0, f"Inference too slow: {elapsed_ms:.2f}ms"

        # Invalid payload check
        bad_payload = {**high_risk_payload, "closing_stock": -5}
        bad_res = client.post("/predict-risk", json=bad_payload)
        assert bad_res.status_code == 422


def test_fastapi_drift_check_endpoint(synthetic_raw_df, trained_artifacts, monkeypatch):
    """Verifies /drift-check returns NO_DRIFT on baseline data and SEVERE_DRIFT on extreme spikes."""
    monkeypatch.setattr("app.main.ARTIFACT_PATH", trained_artifacts["bundle_path"])
    monkeypatch.setattr("app.main.DRIFT_REF_PATH", trained_artifacts["drift_ref_path"])

    featured = build_features(synthetic_raw_df, is_training=True)
    train_df, _, _ = time_based_split(featured, val_days=15, test_days=15)

    # Sample 250 representative rows for statistically stable PSI estimation
    normal_sample = train_df.sample(n=250, random_state=42)
    normal_records = [_row_to_request_payload(row) for _, row in normal_sample.iterrows()]

    with TestClient(app) as client:
        # 1. Normal traffic -> NO_DRIFT
        normal_res = client.post("/drift-check", json={"records": normal_records})
        assert normal_res.status_code == 200
        normal_body = normal_res.json()
        assert normal_body["overall_status"] == "NO_DRIFT"
        assert normal_body["max_psi"] < 0.10
        assert normal_body["drifted_feature_count"] == 0

        # 2. Inject severe operational covariate shift (48h supplier delays + 4.5x demand surge)
        drifted_records = [
            {
                **rec,
                "closing_stock": 0,
                "supplier_delay_hours": 48,
                "sales_lag_1d": rec["sales_lag_1d"] * 4.5,
                "rolling_sales_mean_3d": rec["rolling_sales_mean_3d"] * 4.5,
            }
            for rec in normal_records
        ]

        drift_res = client.post("/drift-check", json={"records": drifted_records})
        assert drift_res.status_code == 200
        drift_body = drift_res.json()
        assert drift_body["overall_status"] == "SEVERE_DRIFT"
        assert drift_body["max_psi"] >= 0.25
        assert drift_body["drifted_feature_count"] >= 2