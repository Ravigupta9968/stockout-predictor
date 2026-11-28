from contextlib import asynccontextmanager
import json
import os
import time
from fastapi import FastAPI, HTTPException
import joblib
import pandas as pd

from app.schemas import (
    DriftCheckRequest,
    DriftCheckResponse,
    HealthResponse,
    InventorySnapshotRequest,
    ShapDriver,
    StockoutPredictionResponse,
)
from src.drift import evaluate_batch_drift
from src.explain import StockoutExplainer
from src.features import CATEGORY_MAP


ARTIFACT_PATH = os.getenv("MODEL_BUNDLE_PATH", "artifacts/stockout_lgbm_bundle.joblib")
DRIFT_REF_PATH = os.getenv("DRIFT_REF_PATH", "artifacts/drift_reference.json")

ml_state: dict = {
    "model": None,
    "feature_columns": [],
    "optimal_threshold": 0.50,
    "explainer": None,
    "drift_reference": None,
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Loads LightGBM bundle, SHAP TreeExplainer, and drift reference at startup."""
    if not os.path.exists(ARTIFACT_PATH):
        raise RuntimeError(
            f"Model artifact not found at '{ARTIFACT_PATH}'. Run `python -m src.train` first."
        )

    bundle = joblib.load(ARTIFACT_PATH)
    ml_state["model"] = bundle["model"]
    ml_state["feature_columns"] = bundle["feature_columns"]
    ml_state["optimal_threshold"] = float(bundle["optimal_threshold"])
    ml_state["explainer"] = StockoutExplainer(
        model=ml_state["model"],
        feature_columns=ml_state["feature_columns"],
    )

    if os.path.exists(DRIFT_REF_PATH):
        with open(DRIFT_REF_PATH, "r", encoding="utf-8") as f:
            ml_state["drift_reference"] = json.load(f)
    else:
        ml_state["drift_reference"] = None

    yield
    ml_state.clear()


app = FastAPI(
    title="Quick-Commerce Stockout Risk Predictor",
    description="Cost-calibrated LightGBM inference API with SHAP attribution and PSI drift monitoring.",
    version="1.0.0",
    lifespan=lifespan,
)


def _prepare_single_row(payload: InventorySnapshotRequest) -> pd.DataFrame:
    """Computes derived domain ratios identically to src/features.py."""
    eps = 1e-3
    velocity_ratio = payload.rolling_sales_mean_3d / (payload.rolling_sales_mean_7d + eps)
    days_inv_left = payload.closing_stock / (payload.rolling_sales_mean_7d + eps)
    effective_cover = (payload.closing_stock + payload.in_transit_qty) / (
        payload.rolling_sales_mean_7d + eps
    )

    row = {
        "closing_stock": payload.closing_stock,
        "in_transit_qty": payload.in_transit_qty,
        "supplier_delay_hours": payload.supplier_delay_hours,
        "promo_active": payload.promo_active,
        "is_weekend": payload.is_weekend,
        "is_payday_week": payload.is_payday_week,
        "unit_margin_inr": payload.unit_margin_inr,
        "sales_lag_1d": payload.sales_lag_1d,
        "sales_lag_2d": payload.sales_lag_2d,
        "rolling_sales_mean_3d": payload.rolling_sales_mean_3d,
        "rolling_sales_mean_7d": payload.rolling_sales_mean_7d,
        "rolling_sales_std_7d": payload.rolling_sales_std_7d,
        "sales_velocity_ratio_3d_vs_7d": velocity_ratio,
        "days_of_inventory_left": days_inv_left,
        "effective_stock_cover_days": effective_cover,
        "category_encoded": CATEGORY_MAP[payload.category],
    }
    return pd.DataFrame([row])[ml_state["feature_columns"]]


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    """Liveness & model readiness probe."""
    model_ready = ml_state["model"] is not None
    return HealthResponse(
        status="healthy" if model_ready else "degraded",
        model_loaded=model_ready,
        optimal_threshold=ml_state["optimal_threshold"],
        feature_count=len(ml_state["feature_columns"]),
    )


@app.post("/predict-risk", response_model=StockoutPredictionResponse, tags=["Prediction"])
def predict_stockout_risk(payload: InventorySnapshotRequest) -> StockoutPredictionResponse:
    """Predicts 24-hour SKU stockout risk using the cost-calibrated threshold and SHAP drivers."""
    if ml_state["model"] is None or ml_state["explainer"] is None:
        raise HTTPException(status_code=503, detail="Model service is not initialized.")

    t0 = time.perf_counter()

    feature_df = _prepare_single_row(payload)
    prob = float(ml_state["model"].predict_proba(feature_df)[:, 1][0])
    threshold = ml_state["optimal_threshold"]
    trigger_alert = prob >= threshold

    if prob >= max(0.75, threshold + 0.25):
        risk_tier = "CRITICAL"
        action = "Dispatch emergency inter-store stock transfer immediately."
    elif trigger_alert:
        risk_tier = "HIGH"
        action = "Trigger priority replenishment order and audit shelf count."
    else:
        risk_tier = "LOW"
        action = "No intervention needed; standard replenishment cycle active."

    raw_drivers = ml_state["explainer"].explain_row(feature_df, top_k=3)
    drivers = [ShapDriver(**d) for d in raw_drivers]

    latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    return StockoutPredictionResponse(
        store_id=payload.store_id,
        sku_id=payload.sku_id,
        stockout_probability=round(prob, 4),
        calibrated_threshold=threshold,
        risk_tier=risk_tier,
        trigger_restock_alert=trigger_alert,
        recommended_action=action,
        top_risk_drivers=drivers,
        inference_latency_ms=latency_ms,
    )


@app.post("/drift-check", response_model=DriftCheckResponse, tags=["Observability"])
def check_feature_drift(payload: DriftCheckRequest) -> DriftCheckResponse:
    """Detects covariate shift on a batch of live inventory requests using PSI."""
    if ml_state.get("drift_reference") is None:
        raise HTTPException(
            status_code=503,
            detail="Drift reference profile not loaded. Re-run `python -m src.train`.",
        )

    batch_df = pd.concat([_prepare_single_row(item) for item in payload.records], ignore_index=True)
    report = evaluate_batch_drift(
        live_df=batch_df,
        reference_profile=ml_state["drift_reference"],
    )
    return DriftCheckResponse(**report)