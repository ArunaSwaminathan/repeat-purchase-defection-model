"""Model pipeline, model store and warehouse helpers."""

from __future__ import annotations

import json
import pickle
import shutil
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

from defection import config


def _target_encoder() -> TargetEncoder:
    """Cross-fitted target encoder with reproducible folds across scikit-learn versions."""
    folds = KFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)
    try:
        return TargetEncoder(target_type="binary", cv=folds)  # scikit-learn >= 1.9
    except (TypeError, ValueError):
        return TargetEncoder(target_type="binary", random_state=config.RANDOM_STATE)


def build_pipeline() -> Pipeline:
    """Preprocessing and LightGBM in one object, so scoring can't drift from training."""
    preprocess = ColumnTransformer(
        [
            ("num", StandardScaler(), config.NUMERIC_FEATURES),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False), config.OHE_FEATURES),
            # Unseen categories fall back to the training target mean.
            ("te", _target_encoder(), config.TE_FEATURES),
            ("pass", "passthrough", config.PASSTHROUGH_FEATURES),
        ],
        verbose_feature_names_out=True,
    )
    return Pipeline([("preprocess", preprocess), ("model", LGBMClassifier(**config.LGBM_PARAMS))])


def prepare_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce feature dtypes so the pipeline sees consistent inputs."""
    out = df.copy()
    for col in config.NUMERIC_FEATURES:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0).astype(float)
    for col in config.OHE_FEATURES + config.TE_FEATURES:
        out[col] = out[col].fillna("Unknown").astype(str)
    for col in config.PASSTHROUGH_FEATURES:
        out[col] = out[col].fillna(False).astype(int)
    return out


class LocalModelStore:
    """Versioned model store on disk: <dir>/<version>/<name>.pkl plus a 'latest' copy.

    Swap for an object-store or MLflow registry in a cloud deployment.
    """

    def __init__(self, root: Path = config.MODEL_DIR, name: str = config.MODEL_NAME):
        self.root = Path(root)
        self.name = name

    def save(self, model: Pipeline, version: str, metadata: dict) -> Path:
        target = self.root / version
        target.mkdir(parents=True, exist_ok=True)
        with open(target / f"{self.name}.pkl", "wb") as f:
            pickle.dump(model, f)
        (target / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str))
        latest = self.root / "latest"
        if latest.exists():
            shutil.rmtree(latest)
        shutil.copytree(target, latest)
        return target

    def load(self, version: str = "latest") -> tuple[Pipeline, dict]:
        target = self.root / version
        with open(target / f"{self.name}.pkl", "rb") as f:
            model = pickle.load(f)
        return model, json.loads((target / "metadata.json").read_text())


def model_version(as_of_date: str) -> str:
    return config.MODEL_VERSION_FORMAT.format(as_of=date.fromisoformat(as_of_date))


def warehouse() -> duckdb.DuckDBPyConnection:
    config.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(config.WAREHOUSE_PATH.as_posix())


def replace_table(con: duckdb.DuckDBPyConnection, name: str, df: pd.DataFrame) -> None:
    con.register("_df", df)
    con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM _df")
    con.unregister("_df")


def append_table(con: duckdb.DuckDBPyConnection, name: str, df: pd.DataFrame) -> None:
    con.register("_df", df)
    exists = con.execute(
        "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = ?", [name]
    ).fetchone()[0]
    if exists:
        con.execute(f"INSERT INTO {name} BY NAME SELECT * FROM _df")
    else:
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM _df")
    con.unregister("_df")
