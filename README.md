# Repeat-purchase defection model

Predicts which repeat customers have just placed their **last** order for a product, so a retention team can reach them before they lapse.

It is built for businesses with refill or replenishment cycles, such as pharmacy, supplements, pet care, consumables or subscriptions. The whole project runs locally on synthetic data: one command generates the data, and one more command trains or scores.

## The decision it supports

> Every two weeks, Marketing chooses which repeat customers enter a retention journey. The model ranks recent customer-product pairs by how likely they are to defect, so the team targets the at-risk few instead of messaging everyone.

Missing a customer who is about to lapse costs far more than one extra retention message, so the model is **tuned for recall**. It uses a lower decision threshold (0.35) and `scale_pos_weight` instead of optimizing F1 at 0.5.

## How "defection" is defined

A customer has defected on a product when no reorder arrives by

```
last order date + days of supply + 30-day grace period
```

The model works at the customer × product level, because a customer can stay loyal on one product and lapse on another. When a scheduled next-refill date exists, it replaces the days-of-supply estimate.

Rows are excluded when the label would be meaningless: cancelled orders, inactive customers, internal-use orders, and products with no refills left or an expired refill authorization.

## Design choices

| Choice | Why |
| --- | --- |
| **Explicit as-of date** instead of `CURRENT_DATE` | Labels and features can be reproduced for any past date, and training can be backtested. Orders after the as-of date are never used. |
| **One base SQL for training and scoring** | Both jobs run the same feature logic, so the features can't drift apart. |
| **"Last" values taken by order date** | They're deterministic. (`LAST_VALUE` with no meaningful `ORDER BY` returns an arbitrary row.) |
| **Preprocessing inside a scikit-learn `Pipeline`** | Scaling, one-hot encoding and target encoding are fit on the **training split only** and saved with the model, so nothing leaks from the test set. |
| **Target encoding for high-cardinality fields** | Product family, manufacturer and region have many levels. Cross-fitted encoding avoids overfitting, and unseen levels fall back to the training mean. |
| **SHAP feature importance on every run** | Stakeholders see which signals drive risk, such as fill number, subscription status and transit times. |
| **Versioned model store** | Every training run is saved as `lgbm_te_YYYYMMDD` with its metrics, and `latest` is what scoring uses. You can swap in MLflow or an S3 registry for production. |
| **Prediction history table** | Each scoring run is appended, so you can later measure how many flagged customers really lapsed and how many returned after outreach. |

## Run it

```bash
pip install -e ".[dev]"            # or: uv sync --extra dev

python scripts/generate_synthetic_data.py   # writes data/orders.parquet
pytest                                       # label and as-of checks
python -m defection.train                    # fits, evaluates, saves the model
python -m defection.predict                  # scores the last 7 days of orders
```

Both jobs take `--as-of YYYY-MM-DD`. Scoring also takes `--model-version`.

Example training output on the synthetic data:

```
Trained lgbm_te_20260929 on 7,161 rows
         roc_auc: 0.854
          pr_auc: 0.867
          recall: 0.834
       precision: 0.649
```

## Outputs

All outputs go to `artifacts/`, which git ignores.

| Output | Written by | Behavior |
| --- | --- | --- |
| `warehouse.duckdb` → `model_metrics` | train | One row appended per run |
| `warehouse.duckdb` → `feature_importance` | train | Replaced each run (mean and mean absolute SHAP) |
| `warehouse.duckdb` → `predictions` | predict | Replaced each run |
| `warehouse.duckdb` → `predictions_history` | predict | Appended each run, keyed by `run_date` |
| `outputs/at_risk_YYYYMMDD.csv` | predict | At-risk IDs and probabilities for the campaign tool |
| `models/<version>/` and `models/latest/` | train | Pickled pipeline plus `metadata.json` |

## Project layout

```
sql/                        feature SQL (DuckDB dialect, templated by as-of date)
src/defection/config.py     features, parameters, paths
src/defection/features.py   renders and runs the SQL
src/defection/pipeline.py   model pipeline, model store, warehouse helpers
src/defection/train.py      training job
src/defection/predict.py    scoring job
scripts/                    synthetic data generator
tests/                      label definition and as-of filtering
```

## Taking it to production

- Point `features.connect()` at your warehouse (Snowflake, Databricks or Iceberg on S3). The SQL is standard apart from `INTERVAL` syntax.
- Schedule `train` monthly and `predict` every one to two weeks with Airflow, ECS scheduled tasks or a Snowflake/Databricks job.
- Send the at-risk file to a marketing platform through a reverse-ETL step that is approved separately.
- Measure lift with a **holdout group** that receives no outreach. Recall shows that the model finds defectors, but only a holdout shows that the outreach changes behavior.
- Watch for drift: compare the predicted at-risk rate with the defection rate actually observed one cycle later, and retrain when they diverge.

## Data

`scripts/generate_synthetic_data.py` creates fictional customers, products and orders. Defection is more likely after a price increase, a slow delivery or a refund, and less likely for subscribers and long-tenured customers. No real customer data is included.
