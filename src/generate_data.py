import os
import numpy as np
import pandas as pd


def generate_quick_commerce_data(
    num_days: int = 180,
    num_stores: int = 15,
    num_skus: int = 40,
    seed: int = 42,
) -> pd.DataFrame:
    """Generates realistic dark-store inventory & demand telemetry for quick-commerce.

    Target: `stockout_next_24h` (1 if SKU runs out of stock in the next 24h, else
    0).
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end="2026-11-25", periods=num_days, freq="D")

    categories = ["Dairy & Bread", "Snacks & Beverages", "Staples", "Personal Care"]
    sku_meta = []
    for sku_idx in range(1, num_skus + 1):
        cat = rng.choice(categories, p=[0.35, 0.30, 0.20, 0.15])
        base_demand = {
            "Dairy & Bread": rng.integers(25, 65),
            "Snacks & Beverages": rng.integers(15, 50),
            "Staples": rng.integers(10, 35),
            "Personal Care": rng.integers(5, 20),
        }[cat]
        unit_margin_inr = float(rng.integers(15, 120))
        sku_meta.append((f"SKU_{sku_idx:03d}", cat, base_demand, unit_margin_inr))

    records = []
    for store_idx in range(1, num_stores + 1):
        store_id = f"BLR_DARK_{store_idx:02d}"
        store_multiplier = rng.uniform(0.75, 1.35)

        for sku_id, category, base_demand, margin_inr in sku_meta:
            current_stock = int(base_demand * rng.uniform(1.8, 3.0))
            in_transit_qty = 0
            eta_days = 0

            for dt in dates:
                day_of_week = dt.dayofweek
                is_weekend = 1 if day_of_week >= 5 else 0
                is_payday_week = 1 if dt.day in [1, 2, 3, 4, 5, 30, 31] else 0

                # Receive incoming replenishment if ETA reached
                if eta_days > 0:
                    eta_days -= 1
                    if eta_days == 0:
                        current_stock += in_transit_qty
                        in_transit_qty = 0

                # Simulate realistic daily demand with noise & spikes
                demand_factor = store_multiplier
                if is_weekend:
                    demand_factor *= rng.uniform(1.20, 1.45)
                if is_payday_week:
                    demand_factor *= rng.uniform(1.10, 1.25)

                # Random flash promo / weather spike (5% chance)
                promo_active = int(rng.random() < 0.08)
                if promo_active:
                    demand_factor *= rng.uniform(1.35, 1.70)

                actual_demand = max(
                    0, int(rng.poisson(base_demand * demand_factor))
                )
                units_sold = min(current_stock, actual_demand)
                closing_stock = current_stock - units_sold

                # Supplier delay signal (real operational feature)
                supplier_delay_hours = int(
                    rng.choice([0, 2, 6, 12, 24], p=[0.65, 0.15, 0.10, 0.06, 0.04])
                )

                # Trigger reorder if closing stock falls below 1.5x base demand
                if closing_stock < (1.5 * base_demand) and in_transit_qty == 0:
                    in_transit_qty = int(base_demand * rng.uniform(2.5, 4.0))
                    eta_days = 1 if supplier_delay_hours <= 6 else 2

                # Estimate tomorrow's expected demand to label ground-truth stockout risk
                next_day_expected = base_demand * store_multiplier * (
                    1.25 if (dt + pd.Timedelta(days=1)).dayofweek >= 5 else 1.0
                )
                arriving_tomorrow = in_transit_qty if eta_days == 1 else 0
                available_tomorrow = closing_stock + arriving_tomorrow

                # Ground truth: will it stock out in the next 24h?
                stockout_next_24h = int(
                    (available_tomorrow < next_day_expected * rng.uniform(0.95, 1.15))
                    or (closing_stock == 0 and arriving_tomorrow == 0)
                )

                records.append(
                    {
                        "date": dt,
                        "store_id": store_id,
                        "sku_id": sku_id,
                        "category": category,
                        "unit_margin_inr": margin_inr,
                        "opening_stock": current_stock,
                        "units_sold": units_sold,
                        "closing_stock": closing_stock,
                        "in_transit_qty": in_transit_qty,
                        "supplier_delay_hours": supplier_delay_hours,
                        "promo_active": promo_active,
                        "is_weekend": is_weekend,
                        "is_payday_week": is_payday_week,
                        "stockout_next_24h": stockout_next_24h,
                    }
                )

                current_stock = closing_stock

    df = pd.DataFrame(records)
    return df


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    dataset = generate_quick_commerce_data()
    output_path = "data/quick_commerce_inventory.parquet"
    dataset.to_parquet(output_path, index=False)

    pos_rate = dataset["stockout_next_24h"].mean() * 100
    print(f"Saved {len(dataset):,} rows to {output_path}")
    print(f"Positive Class Rate (Stockout Next 24h): {pos_rate:.2f}%")