-- One row per customer and product, built from orders on or before the as-of date.
-- "Last" values come from the most recent order by order date.
WITH filtered_orders AS (
    SELECT
        *,
        CAST(order_date AS TIMESTAMP) AS order_timestamp,
        CAST(next_refill_date AS TIMESTAMP) AS next_refill_timestamp,
        ROW_NUMBER() OVER (
            PARTITION BY customer_id, product_sku
            ORDER BY CAST(order_date AS TIMESTAMP) DESC NULLS LAST,
                     fill_number DESC NULLS LAST
        ) AS recency_rank
    FROM {{ source_table }}
    WHERE order_status = 'Ordered'
      AND COALESCE(NOT is_customer_inactive, TRUE)
      AND COALESCE(NOT is_internal_use, TRUE)
      AND refills_remaining >= 1
      AND CAST(order_date AS DATE) <= DATE '{{ as_of_date }}'
      AND CAST(refill_expire_date AS DATE) >= DATE '{{ as_of_date }}'
      {{ order_window_filter }}
),
aggregated AS (
    SELECT
        customer_id,
        product_sku,
        AVG(item_revenue) AS avg_item_revenue,
        AVG(days_in_transit) AS avg_days_in_transit,
        AVG(unit_cost) AS avg_unit_cost,
        MAX(fill_number) AS fill_number,
        DATE_TRUNC('day', MAX(order_timestamp)) AS latest_order_date,
        TRY_CAST(MAX(pack_size_qty) AS DOUBLE) AS pack_size_qty,
        MAX(CASE WHEN recency_rank = 1 THEN customer_segment END) AS customer_segment,
        MAX(CASE WHEN recency_rank = 1 THEN product_category END) AS product_category,
        MAX(CASE WHEN recency_rank = 1 THEN item_revenue END) AS last_item_revenue,
        MAX(CASE WHEN recency_rank = 1 THEN unit_cost END) AS last_unit_cost,
        MAX(CASE WHEN recency_rank = 1 THEN manufacturer END) AS manufacturer,
        MAX(CASE WHEN recency_rank = 1 THEN discount_amount END) AS discount_amount,
        MAX(CASE WHEN recency_rank = 1 THEN fulfillment_type END) AS fulfillment_type,
        MAX(CASE WHEN recency_rank = 1 THEN is_subscription END) AS is_subscription,
        MAX(CASE WHEN recency_rank = 1 THEN ship_to_region END) AS ship_to_region,
        MAX(CASE WHEN recency_rank = 1 THEN days_in_transit END) AS last_days_in_transit,
        MAX(CASE WHEN recency_rank = 1 THEN order_channel END) AS order_channel,
        MAX(CASE WHEN recency_rank = 1 THEN product_family END) AS product_family,
        COALESCE(MAX(CASE WHEN recency_rank = 1 THEN item_refund END), 0) AS item_refund,
        COALESCE(MAX(CASE WHEN recency_rank = 1 THEN days_supply END), 0) AS days_supply,
        MAX(CASE WHEN recency_rank = 1 THEN next_refill_timestamp END) AS next_refill_date
    FROM filtered_orders
    GROUP BY customer_id, product_sku
),
derived_features AS (
    SELECT
        *,
        CASE WHEN avg_item_revenue < last_item_revenue THEN 1 ELSE 0 END AS item_revenue_increased,
        CASE WHEN avg_days_in_transit < last_days_in_transit THEN 1 ELSE 0 END AS transit_time_increased,
        CASE WHEN avg_unit_cost < last_unit_cost THEN 1 ELSE 0 END AS unit_cost_increased,
        COALESCE(
            next_refill_date,
            latest_order_date + CAST(TRUNC(days_supply) AS BIGINT) * INTERVAL '1 day'
        ) AS expected_next_order_date
    FROM aggregated
),
labeled_features AS (
    SELECT
        *,
        expected_next_order_date + INTERVAL '{{ grace_days }} days' AS defection_date
    FROM derived_features
)
SELECT
    *,
    CASE WHEN DATE '{{ as_of_date }}' > CAST(defection_date AS DATE) THEN 1 ELSE 0 END AS defector
FROM labeled_features
