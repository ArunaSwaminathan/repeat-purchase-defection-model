"""Render the feature SQL and run it in DuckDB.

Training and prediction read the same base SQL, so both use identical
transformations.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import duckdb
import pandas as pd

from defection import config


def _render(template: str, **values: str) -> str:
    for key, value in values.items():
        template = template.replace("{{ " + key + " }}", value)
    return template


def render_base_sql(
    source_table: str,
    as_of_date: str,
    order_window_days: int | None = None,
    grace_days: int = config.GRACE_DAYS,
) -> str:
    """Return the base feature SQL for an as-of date.

    ``order_window_days`` limits rows to customer-products whose orders fall in
    the N days before the as-of date (used for scoring recent orders).
    """
    date.fromisoformat(as_of_date)  # validate before it goes into SQL
    window_filter = ""
    if order_window_days is not None:
        start = date.fromisoformat(as_of_date) - timedelta(days=int(order_window_days))
        window_filter = f"AND CAST(order_date AS DATE) > DATE '{start.isoformat()}'"
    return _render(
        config.BASE_FEATURES_SQL.read_text(),
        source_table=source_table,
        as_of_date=as_of_date,
        order_window_filter=window_filter,
        grace_days=str(int(grace_days)),
    )


def build_features(
    con: duckdb.DuckDBPyConnection,
    wrapper_sql: Path,
    as_of_date: str,
    source_table: str = "orders",
    order_window_days: int | None = None,
) -> pd.DataFrame:
    base = render_base_sql(source_table, as_of_date, order_window_days)
    sql = _render(wrapper_sql.read_text(), base_features=base)
    return con.execute(sql).fetchdf()


def connect(source_path: Path = config.SOURCE_PATH) -> duckdb.DuckDBPyConnection:
    """Open DuckDB with the order data registered as the view ``orders``."""
    con = duckdb.connect()
    con.execute(f"CREATE VIEW orders AS SELECT * FROM read_parquet('{source_path.as_posix()}')")
    return con
