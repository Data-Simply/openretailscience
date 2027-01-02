"""Threshold segmentation: custom percentile-based segments with user-defined thresholds and names."""

import ibis
import numpy as np
import pandas as pd

from openretailscience.segmentation.threshold import ThresholdSegmentation

rng = np.random.default_rng(42)

num_customers = 60
num_transactions_per_customer = rng.integers(1, 8, size=num_customers)
customer_ids = np.repeat(np.arange(1, num_customers + 1), num_transactions_per_customer)
unit_spends = rng.uniform(5, 500, size=customer_ids.size).round(2)

transactions = pd.DataFrame({
    "customer_id": customer_ids,
    "unit_spend": unit_spends,
})

zero_customers = pd.DataFrame({"customer_id": [61, 62, 63], "unit_spend": [0.0, 0.0, 0.0]})
transactions = pd.concat([transactions, zero_customers], ignore_index=True)
transactions["transaction_id"] = range(1, len(transactions) + 1)
transactions["product_id"] = rng.integers(1, 20, size=len(transactions))
transactions = ibis.memtable(transactions)  # stands in for con.table("transactions")

# Example 1: Quartile Segmentation (25% splits)
seg_quartile = ThresholdSegmentation(
    df=transactions,
    thresholds=[0.25, 0.50, 0.75, 1.0],
    segments=["Q1_Bottom", "Q2", "Q3", "Q4_Top"],
    zero_value_customers="exclude"
)
# .table is lazy; .df would load one row per customer into memory
results_quartile = seg_quartile.table

# Example 2: Segment by Transaction Count
seg_frequency = ThresholdSegmentation(
    transactions,
    value_col="transaction_id",
    agg_func="count",
    thresholds=[0.33, 0.67, 1.0],
    segments=["Infrequent", "Regular", "Frequent"]
)
results_frequency = seg_frequency.table

# Example 3: Segment by Product Diversity
seg_variety = ThresholdSegmentation(
    transactions,
    value_col="product_id",
    agg_func="nunique",
    thresholds=[0.50, 1.0],
    segments=["Low_Variety", "High_Variety"]
)
results_variety = seg_variety.table

# Example 4: Handling Zero-Spend Customers
# Option 1: Separate segment
seg_separate = ThresholdSegmentation(
    df=transactions,
    thresholds=[0.50, 0.80, 1.0],
    segments=["Low", "Medium", "High"],
    zero_value_customers="separate_segment"
)

# Option 2: Exclude
seg_exclude = ThresholdSegmentation(
    df=transactions,
    thresholds=[0.50, 0.80, 1.0],
    segments=["Low", "Medium", "High"],
    zero_value_customers="exclude"
)

# Option 3: Include with lowest
seg_include = ThresholdSegmentation(
    df=transactions,
    thresholds=[0.50, 0.80, 1.0],
    segments=["Low", "Medium", "High"],
    zero_value_customers="include_with_light"
)

# Example 5: Add Segments Back to Transactions
seg = ThresholdSegmentation(
    df=transactions,
    thresholds=[0.33, 0.67, 1.0],
    segments=["Low", "Medium", "High"]
)

# A left join keeps sales with no segment, such as guest sales
transactions_with_segments = transactions.left_join(
    seg.table.select("customer_id", "segment_name"), "customer_id"
).drop("customer_id_right")
