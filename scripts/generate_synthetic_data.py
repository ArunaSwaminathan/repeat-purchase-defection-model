"""Generate synthetic repeat-purchase order data.

Customers reorder a product on a refill cycle. Some stop. Defection is more
likely after a price increase, a slow delivery or a refund, and less likely on
a subscription, so the model has real signal to find. No real data is used.

Usage: python scripts/generate_synthetic_data.py [--customers 6000] [--seed 7]
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data" / "orders.parquet"

CATEGORIES = ["Chronic care", "Supplements", "Dermatology", "Pain management", "Allergy"]
CHANNELS = ["Web", "Mobile app", "Phone", "Partner referral"]
SEGMENTS = ["Individual", "Small business", "Enterprise"]
FULFILLMENT = ["New", "Refill", "Transfer"]
DAYS_SUPPLY = [30, 60, 90]


def generate(n_customers: int, seed: int, start: date, end: date) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    families = [f"FAM-{i:03d}" for i in range(60)]
    manufacturers = [f"MFR-{i:02d}" for i in range(25)]
    regions = [f"R{i:03d}" for i in range(120)]
    sku_family = {f"SKU-{i:04d}": rng.choice(families) for i in range(400)}
    skus = list(sku_family)
    family_risk = {f: rng.normal(0, 0.4) for f in families}

    rows = []
    horizon = (end - start).days
    for c in range(n_customers):
        cust = f"C{c:06d}"
        segment = rng.choice(SEGMENTS, p=[0.8, 0.15, 0.05])
        region = rng.choice(regions)
        channel = rng.choice(CHANNELS, p=[0.5, 0.3, 0.15, 0.05])
        for _ in range(rng.integers(1, 3)):
            sku = rng.choice(skus)
            family = sku_family[sku]
            supply = int(rng.choice(DAYS_SUPPLY, p=[0.5, 0.2, 0.3]))
            subscription = bool(rng.random() < 0.35)
            base_cost = float(rng.uniform(8, 120))
            category = rng.choice(CATEGORIES)
            manufacturer = rng.choice(manufacturers)
            order_day = start + timedelta(days=int(rng.integers(0, max(1, horizon - 200))))
            fill = 1
            cost = base_cost
            while order_day <= end:
                transit = max(1, int(rng.normal(3, 1.5)))
                refund = float(rng.random() < 0.04) * cost
                discount = float(rng.random() < 0.15) * round(cost * 0.1, 2)
                rows.append(
                    {
                        "customer_id": cust,
                        "product_sku": sku,
                        "product_family": family,
                        "product_category": category,
                        "manufacturer": manufacturer,
                        "order_channel": channel,
                        "customer_segment": segment,
                        "fulfillment_type": "New" if fill == 1 else rng.choice(FULFILLMENT[1:]),
                        "ship_to_region": region,
                        "order_date": order_day,
                        "order_status": "Ordered" if rng.random() > 0.02 else "Cancelled",
                        "fill_number": fill,
                        "pack_size_qty": int(rng.choice([1, 2, 3, 6])),
                        "unit_cost": round(cost, 2),
                        "item_revenue": round(cost * 1.6, 2),
                        "discount_amount": discount,
                        "item_refund": round(refund, 2),
                        "days_in_transit": transit,
                        "days_supply": supply,
                        "is_subscription": subscription,
                        "next_refill_date": None,
                        "refills_remaining": int(rng.integers(1, 12)),
                        "refill_expire_date": end + timedelta(days=int(rng.integers(30, 365))),
                        "is_customer_inactive": bool(rng.random() < 0.01),
                        "is_internal_use": bool(rng.random() < 0.01),
                    }
                )
                # Probability this was the last order.
                logit = (
                    -2.6
                    + family_risk[family]
                    + 0.9 * (cost > base_cost * 1.05)
                    + 0.25 * max(0, transit - 4)
                    + 1.2 * (refund > 0)
                    - 1.1 * subscription
                    - 0.12 * min(fill, 10)
                    + (0.4 if channel == "Phone" else 0)
                )
                if rng.random() < 1 / (1 + np.exp(-logit)):
                    break
                cost *= float(rng.choice([1.0, 1.0, 1.0, 1.08]))
                fill += 1
                order_day += timedelta(days=int(supply + rng.normal(0, 6)))
    df = pd.DataFrame(rows)
    df["order_date"] = pd.to_datetime(df["order_date"])
    df["refill_expire_date"] = pd.to_datetime(df["refill_expire_date"])
    df["next_refill_date"] = pd.to_datetime(df["next_refill_date"])
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--customers", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2026-09-29")
    args = parser.parse_args()
    df = generate(args.customers, args.seed, date.fromisoformat(args.start), date.fromisoformat(args.end))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    print(f"Wrote {len(df):,} orders for {df.customer_id.nunique():,} customers to {OUT}")


if __name__ == "__main__":
    main()
