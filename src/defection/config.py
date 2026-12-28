"""Configuration for the repeat-purchase defection model."""

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_DIR / "data"
SOURCE_PATH = DATA_DIR / "orders.parquet"

SQL_DIR = PROJECT_DIR / "sql"
BASE_FEATURES_SQL = SQL_DIR / "base_features.sql"
TRAINING_FEATURES_SQL = SQL_DIR / "training_features.sql"
PREDICTION_FEATURES_SQL = SQL_DIR / "prediction_features.sql"

# An explicit as-of date keeps labels and features reproducible.
DEFAULT_AS_OF_DATE = "2026-09-29"

# Prediction scores orders placed in the N days before the as-of date.
PREDICTION_WINDOW_DAYS = 7

# A customer has defected on a product if no reorder arrives by
# (last order date + days of supply + GRACE_DAYS).
GRACE_DAYS = 30

ID_COLUMNS = ["customer_id", "product_sku"]

NUMERIC_FEATURES = [
    "pack_size_qty",
    "last_unit_cost",
    "unit_cost_increased",
    "fill_number",
    "last_item_revenue",
    "item_revenue_increased",
    "discount_amount",
    "item_refund",
    "avg_days_in_transit",
    "last_days_in_transit",
    "transit_time_increased",
    "days_supply",
]

# Low-cardinality categoricals: one-hot encoded.
OHE_FEATURES = [
    "order_channel",
    "product_category",
    "customer_segment",
    "fulfillment_type",
]

# High-cardinality categoricals: target encoded.
TE_FEATURES = [
    "product_family",
    "manufacturer",
    "ship_to_region",
]

# Passed through without scaling or encoding.
PASSTHROUGH_FEATURES = ["is_subscription"]

FEATURE_COLUMNS = NUMERIC_FEATURES + OHE_FEATURES + TE_FEATURES + PASSTHROUGH_FEATURES
TARGET_COLUMN = "defector"

TEST_SIZE = 0.2
RANDOM_STATE = 42

LGBM_PARAMS = {
    "scale_pos_weight": 3,
    "num_leaves": 63,
    "n_estimators": 400,
    "min_child_samples": 20,
    "max_depth": 8,
    "learning_rate": 0.05,
    "random_state": RANDOM_STATE,
    "verbose": -1,
}

# Decision threshold. Missing a defector costs more than an extra
# retention message, so the threshold favors recall over precision.
DECISION_THRESHOLD = 0.35

SHAP_SAMPLE_SIZE = 1000

MODEL_NAME = "defection_model"
MODEL_VERSION_FORMAT = "lgbm_te_{as_of:%Y%m%d}"

ARTIFACT_DIR = PROJECT_DIR / "artifacts"
MODEL_DIR = ARTIFACT_DIR / "models"
OUTPUT_DIR = ARTIFACT_DIR / "outputs"
WAREHOUSE_PATH = ARTIFACT_DIR / "warehouse.duckdb"

METRICS_TABLE = "model_metrics"
FEATURE_IMPORTANCE_TABLE = "feature_importance"
PREDICTIONS_TABLE = "predictions"
PREDICTIONS_HISTORY_TABLE = "predictions_history"
