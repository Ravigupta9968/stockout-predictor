from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

CategoryType = Literal[
    "Dairy & Bread",
    "Snacks & Beverages",
    "Staples",
    "Personal Care",
]


class InventorySnapshotRequest(BaseModel):
    store_id: str = Field(..., examples=["BLR_DARK_04"], description="Dark store identifier")
    sku_id: str = Field(..., examples=["SKU_012"], description="Product SKU identifier")
    category: CategoryType = Field(..., examples=["Dairy & Bread"])
    unit_margin_inr: float = Field(..., gt=0, examples=[45.0], description="Margin per unit in INR")

    closing_stock: int = Field(..., ge=0, examples=[18], description="Current end-of-day stock")
    in_transit_qty: int = Field(..., ge=0, examples=[0], description="Units currently in transit")
    supplier_delay_hours: int = Field(0, ge=0, examples=[6], description="Reported supplier delay in hours")

    promo_active: int = Field(0, ge=0, le=1, examples=[1])
    is_weekend: int = Field(0, ge=0, le=1, examples=[1])
    is_payday_week: int = Field(0, ge=0, le=1, examples=[0])

    # Historical rolling signals computed by upstream store telemetry
    sales_lag_1d: float = Field(..., ge=0, examples=[34.0])
    sales_lag_2d: float = Field(..., ge=0, examples=[29.0])
    rolling_sales_mean_3d: float = Field(..., ge=0, examples=[32.5])
    rolling_sales_mean_7d: float = Field(..., ge=0, examples=[26.0])
    rolling_sales_std_7d: float = Field(..., ge=0, examples=[4.2])


class ShapDriver(BaseModel):
    feature: str
    label: str
    value: float
    shap_impact: float
    direction: Literal["INCREASES_RISK", "REDUCES_RISK"]


class StockoutPredictionResponse(BaseModel):
    store_id: str
    sku_id: str
    stockout_probability: float = Field(..., description="Calibrated probability [0.0, 1.0]")
    calibrated_threshold: float = Field(..., description="Rupee-cost optimal decision threshold")
    risk_tier: Literal["CRITICAL", "HIGH", "LOW"]
    trigger_restock_alert: bool
    recommended_action: str
    top_risk_drivers: list[ShapDriver]
    inference_latency_ms: float


class HealthResponse(BaseModel):

    model_config = ConfigDict(protected_namespaces=())
    status: str
    model_loaded: bool
    optimal_threshold: float
    feature_count: int

class DriftCheckRequest(BaseModel):
    records: list[InventorySnapshotRequest] = Field(
        ...,
        min_length=5,
        description="Batch of recent live store-SKU snapshots (minimum 5 records).",
    )


class FeatureDriftMetric(BaseModel):
    feature: str
    psi: float
    status: Literal["NO_DRIFT", "MODERATE_DRIFT", "SEVERE_DRIFT"]
    train_mean: float
    live_mean: float


class DriftCheckResponse(BaseModel):
    sample_size: int
    overall_status: Literal["NO_DRIFT", "MODERATE_DRIFT", "SEVERE_DRIFT"]
    max_psi: float
    drifted_feature_count: int
    recommendation: str
    feature_breakdown: list[FeatureDriftMetric]   