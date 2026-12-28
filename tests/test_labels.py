"""Checks on the label definition and as-of filtering."""

from datetime import date

import duckdb
import pandas as pd

from defection import config, features


def _orders(rows):
    defaults = {
        "product_family": "F",
        "product_category": "C",
        "manufacturer": "M",
        "order_channel": "Web",
        "customer_segment": "Individual",
        "fulfillment_type": "Refill",
        "ship_to_region": "R1",
        "order_status": "Ordered",
        "pack_size_qty": 1,
        "unit_cost": 10.0,
        "item_revenue": 16.0,
        "discount_amount": 0.0,
        "item_refund": 0.0,
        "days_in_transit": 3,
        "days_supply": 30,
        "is_subscription": False,
        "next_refill_date": None,
        "refills_remaining": 3,
        "refill_expire_date": date(2027, 12, 31),
        "is_customer_inactive": False,
        "is_internal_use": False,
    }
    df = pd.DataFrame([{**defaults, **r} for r in rows])
    df["order_date"] = pd.to_datetime(df["order_date"])
    df["next_refill_date"] = pd.to_datetime(df["next_refill_date"])
    df["refill_expire_date"] = pd.to_datetime(df["refill_expire_date"])
    return df


def _features(df, as_of):
    con = duckdb.connect()
    con.register("orders", df)
    return features.build_features(con, config.TRAINING_FEATURES_SQL, as_of).set_index("customer_id")


def test_defector_after_supply_plus_grace():
    # Last order Jan 1, 30 days supply, 30 days grace -> defection date Mar 2.
    df = _orders([
        {"customer_id": "late", "product_sku": "S1", "order_date": "2026-01-01", "fill_number": 1},
        {"customer_id": "ontime", "product_sku": "S1", "order_date": "2026-02-20", "fill_number": 1},
    ])
    out = _features(df, "2026-03-10")
    assert out.loc["late", "defector"] == 1
    assert out.loc["ontime", "defector"] == 0


def test_orders_after_as_of_are_ignored():
    df = _orders([
        {"customer_id": "c", "product_sku": "S1", "order_date": "2026-01-01", "fill_number": 1},
        {"customer_id": "c", "product_sku": "S1", "order_date": "2026-04-01", "fill_number": 2},
    ])
    out = _features(df, "2026-03-10")
    assert out.loc["c", "fill_number"] == 1
    assert out.loc["c", "defector"] == 1


def test_inactive_and_cancelled_excluded():
    df = _orders([
        {"customer_id": "gone", "product_sku": "S1", "order_date": "2026-01-01", "fill_number": 1, "is_customer_inactive": True},
        {"customer_id": "cxl", "product_sku": "S1", "order_date": "2026-01-01", "fill_number": 1, "order_status": "Cancelled"},
        {"customer_id": "ok", "product_sku": "S1", "order_date": "2026-01-01", "fill_number": 1},
    ])
    out = _features(df, "2026-03-10")
    assert list(out.index) == ["ok"]


def test_last_values_follow_order_date():
    df = _orders([
        {"customer_id": "c", "product_sku": "S1", "order_date": "2026-02-01", "fill_number": 2, "unit_cost": 12.0},
        {"customer_id": "c", "product_sku": "S1", "order_date": "2026-01-01", "fill_number": 1, "unit_cost": 10.0},
    ])
    out = _features(df, "2026-02-10")
    assert out.loc["c", "last_unit_cost"] == 12.0
    assert out.loc["c", "unit_cost_increased"] == 1
