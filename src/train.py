import json
import os
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.features import FEATURE_COLUMNS, build_features, time_based_split
from src.drift import save_reference_profile


def calculate_business_loss_inr(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    unit_margins: np.ndarray,
    churn_multiplier: float = 3.5,
    false_alert_cost_inr: float = 45.0,
) -> float:
    """Computes total financial loss in INR for a set of binary predictions.

    - False Negative (y_true=1, y_pred=0): Missed stockout -> loses margin *
      churn_multiplier.
    - False Positive (y_true=0, y_pred=1): False alarm -> incurs operational
      audit/transfer cost.
    """
    fn_mask = (y_true == 1) & (y_pred == 0)
    fp_mask = (y_true == 0) & (y_pred == 1)

    fn_loss = float(np.sum(unit_margins[fn_mask] * churn_multiplier))
    fp_loss = float(np.sum(fp_mask) * false_alert_cost_inr)
    return fn_loss + fp_loss


def find_optimal_cost_threshold(
    y_val: np.ndarray,
    val_probs: np.ndarray,
    val_margins: np.ndarray,
) -> tuple[float, float, float]:
    """Sweeps thresholds on validation set to minimize total Rupee loss.

    Returns:
        (best_threshold, min_loss_inr, default_threshold_loss_inr)
    """
    thresholds = np.arange(0.05, 0.95, 0.01)
    best_thresh = 0.50
    min_loss = float("inf")

    for thresh in thresholds:
        preds = (val_probs >= thresh).astype(int)
        loss = calculate_business_loss_inr(y_val, preds, val_margins)
        if loss < min_loss:
            min_loss = loss
            best_thresh = float(round(thresh, 2))

    default_preds = (val_probs >= 0.50).astype(int)
    default_loss = calculate_business_loss_inr(y_val, default_preds, val_margins)
    return best_thresh, min_loss, default_loss


def train_and_evaluate(
    data_path: str = "data/quick_commerce_inventory.parquet",
    artifact_dir: str = "artifacts",
) -> dict:
    """Runs end-to-end training, cost calibration, and unseen test evaluation."""
    os.makedirs(artifact_dir, exist_ok=True)

    raw_df = pd.read_parquet(data_path)
    featured_df = build_features(raw_df, is_training=True)
    train_df, val_df, test_df = time_based_split(featured_df)

    X_train, y_train = train_df[FEATURE_COLUMNS], train_df["stockout_next_24h"].values
    X_val, y_val = val_df[FEATURE_COLUMNS], val_df["stockout_next_24h"].values
    X_test, y_test = test_df[FEATURE_COLUMNS], test_df["stockout_next_24h"].values

    # Handle class imbalance cleanly
    neg_count = int(np.sum(y_train == 0))
    pos_count = int(np.sum(y_train == 1))
    scale_pos_weight = neg_count / max(pos_count, 1)

    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=600,
        learning_rate=0.04,
        num_leaves=31,
        subsample_for_bin=50000,
        colsample_bytree=0.85,
        subsample=0.85,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
    )

    # 1. Calibrate decision threshold on Validation set ONLY
    val_probs = model.predict_proba(X_val)[:, 1]
    best_threshold, val_opt_loss, val_def_loss = find_optimal_cost_threshold(
        y_val=y_val,
        val_probs=val_probs,
        val_margins=val_df["unit_margin_inr"].values,
    )

    # 2. Evaluate on Unseen Chronological Test Set
    test_probs = model.predict_proba(X_test)[:, 1]
    test_preds_opt = (test_probs >= best_threshold).astype(int)
    test_preds_def = (test_probs >= 0.50).astype(int)

    test_margins = test_df["unit_margin_inr"].values
    test_loss_opt = calculate_business_loss_inr(y_test, test_preds_opt, test_margins)
    test_loss_def = calculate_business_loss_inr(y_test, test_preds_def, test_margins)
    savings_inr = test_loss_def - test_loss_opt

    tn, fp, fn, tp = confusion_matrix(y_test, test_preds_opt).ravel()

    metrics = {
        "best_iteration": int(model.best_iteration_),
        "optimal_threshold": best_threshold,
        "test_roc_auc": round(float(roc_auc_score(y_test, test_probs)), 4),
        "test_pr_auc": round(float(average_precision_score(y_test, test_probs)), 4),
        "test_precision_at_opt": round(float(precision_score(y_test, test_preds_opt)), 4),
        "test_recall_at_opt": round(float(recall_score(y_test, test_preds_opt)), 4),
        "test_f1_at_opt": round(float(f1_score(y_test, test_preds_opt)), 4),
        "test_loss_default_050_inr": round(test_loss_def, 2),
        "test_loss_optimized_inr": round(test_loss_opt, 2),
        "net_rupee_savings_on_test": round(savings_inr, 2),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }

    # Save model bundle & metadata
    model_bundle = {
        "model": model,
        "feature_columns": FEATURE_COLUMNS,
        "optimal_threshold": best_threshold,
    }
    joblib.dump(model_bundle, os.path.join(artifact_dir, "stockout_lgbm_bundle.joblib"))

    with open(os.path.join(artifact_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Inside train_and_evaluate(), right after saving metrics.json:
    save_reference_profile(
        train_df=train_df,
        output_path=os.path.join(artifact_dir, "drift_reference.json"),
    )    

    print("=== Training & Cost Calibration Complete ===")
    print(f"Optimal Cost Threshold: {best_threshold:.2f} (vs default 0.50)")
    print(f"Test PR-AUC:            {metrics['test_pr_auc']:.4f}")
    print(f"Test Recall / Prec:     {metrics['test_recall_at_opt']:.2%} / {metrics['test_precision_at_opt']:.2%}")
    print(f"Test Loss (Default):    ₹{metrics['test_loss_default_050_inr']:,.2f}")
    print(f"Test Loss (Optimized):  ₹{metrics['test_loss_optimized_inr']:,.2f}")
    print(f"Net Savings on Test:    ₹{metrics['net_rupee_savings_on_test']:,.2f}")

    return metrics




if __name__ == "__main__":
    train_and_evaluate()