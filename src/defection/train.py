"""Train the defection model.

Builds training features as of a date, fits the pipeline on the training split
only, records metrics and SHAP importance, and saves a versioned model.

Usage: python -m defection.train [--as-of 2026-09-29]
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import shap
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from defection import config, features, pipeline


def evaluate(y_true, proba, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "threshold": threshold,
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "recall": recall_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred),
        "flagged_share": float(pred.mean()),
        "base_rate": float(np.mean(y_true)),
    }


def shap_importance(model, X: pd.DataFrame) -> pd.DataFrame:
    sample = X.sample(min(config.SHAP_SAMPLE_SIZE, len(X)), random_state=config.RANDOM_STATE)
    transformed = model.named_steps["preprocess"].transform(sample)
    names = model.named_steps["preprocess"].get_feature_names_out()
    values = shap.TreeExplainer(model.named_steps["model"]).shap_values(transformed)
    if isinstance(values, list):  # older shap returns one array per class
        values = values[1]
    return (
        pd.DataFrame(
            {
                "feature": names,
                "mean_abs_shap": np.abs(values).mean(axis=0),
                "mean_shap": values.mean(axis=0),
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )


def run(as_of_date: str = config.DEFAULT_AS_OF_DATE) -> dict:
    con = features.connect()
    df = features.build_features(con, config.TRAINING_FEATURES_SQL, as_of_date)
    df = pipeline.prepare_frame(df)
    X, y = df[config.FEATURE_COLUMNS], df[config.TARGET_COLUMN].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE
    )
    model = pipeline.build_pipeline().fit(X_train, y_train)
    metrics = evaluate(y_test, model.predict_proba(X_test)[:, 1], config.DECISION_THRESHOLD)

    version = pipeline.model_version(as_of_date)
    trained_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    metrics.update(
        {
            "model_version": version,
            "as_of_date": as_of_date,
            "trained_at": trained_at,
            "train_rows": len(X_train),
            "test_rows": len(X_test),
        }
    )
    pipeline.LocalModelStore().save(model, version, metrics)

    wh = pipeline.warehouse()
    pipeline.append_table(wh, config.METRICS_TABLE, pd.DataFrame([metrics]))
    importance = shap_importance(model, X_test)
    importance.insert(0, "model_version", version)
    pipeline.replace_table(wh, config.FEATURE_IMPORTANCE_TABLE, importance)
    wh.close()

    print(f"Trained {version} on {len(X_train):,} rows")
    for key in ("roc_auc", "pr_auc", "recall", "precision", "flagged_share", "base_rate"):
        print(f"  {key:>14}: {metrics[key]:.3f}")
    print("Top drivers:", ", ".join(importance.feature.head(5)))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", default=config.DEFAULT_AS_OF_DATE)
    run(parser.parse_args().as_of)


if __name__ == "__main__":
    main()
