SELECT
    customer_id,
    product_sku,
    order_channel,
    pack_size_qty,
    product_family,
    product_category,
    manufacturer,
    last_unit_cost,
    unit_cost_increased,
    customer_segment,
    fulfillment_type,
    fill_number,
    last_item_revenue,
    item_revenue_increased,
    discount_amount,
    item_refund,
    is_subscription,
    avg_days_in_transit,
    last_days_in_transit,
    transit_time_increased,
    days_supply,
    ship_to_region,
    latest_order_date,
    expected_next_order_date,
    defection_date
FROM (
    {{ base_features }}
) AS base_features
