"""Score recent orders with the latest model.

Builds features for customer-products ordered in the last N days, scores them,
replaces the predictions table, appends to prediction history and writes a CSV
for the downstream retention campaign.

Usage: python -m defection.predict [--as-of 2026-09-29] [--model-version latest]
"""

from __future__ import annotations

import argparse
from datetime import date

import pandas as pd

from defection import config, features, pipeline


def run(as_of_date: str = config.DEFAULT_AS_OF_DATE, model_version: str = "latest") -> pd.DataFrame:
    model, meta = pipeline.LocalModelStore().load(model_version)
    threshold = meta.get("threshold", config.DECISION_THRESHOLD)

    con = features.connect()
    df = features.build_features(
        con,
        config.PREDICTION_FEATURES_SQL,
        as_of_date,
        order_window_days=config.PREDICTION_WINDOW_DAYS,
    )
    if df.empty:
        print("No orders in the prediction window.")
        return df
    X = pipeline.prepare_frame(df)[config.FEATURE_COLUMNS]
    proba = model.predict_proba(X)[:, 1]

    out = df[config.ID_COLUMNS + ["latest_order_date", "expected_next_order_date", "defection_date"]].copy()
    out["defection_probability"] = proba.round(4)
    out["risk_label"] = ["At Risk" if p >= threshold else "Not At Risk" for p in proba]
    out["model_version"] = meta["model_version"]
    out["run_date"] = pd.Timestamp(as_of_date)

    wh = pipeline.warehouse()
    pipeline.replace_table(wh, config.PREDICTIONS_TABLE, out)
    pipeline.append_table(wh, config.PREDICTIONS_HISTORY_TABLE, out)
    wh.close()

    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv = config.OUTPUT_DIR / f"at_risk_{date.fromisoformat(as_of_date):%Y%m%d}.csv"
    out.loc[out.risk_label == "At Risk", config.ID_COLUMNS + ["defection_probability"]].to_csv(csv, index=False)

    flagged = int((out.risk_label == "At Risk").sum())
    print(f"Scored {len(out):,} customer-products with {meta['model_version']}; {flagged:,} at risk -> {csv.name}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", default=config.DEFAULT_AS_OF_DATE)
    parser.add_argument("--model-version", default="latest")
    args = parser.parse_args()
    run(args.as_of, args.model_version)


if __name__ == "__main__":
    main()
