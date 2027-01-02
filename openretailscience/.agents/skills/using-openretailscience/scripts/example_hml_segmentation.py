"""HML (Heavy-Medium-Light) segmentation: classify customers into value tiers by the Pareto principle."""

import ibis
import numpy as np
import pandas as pd

from openretailscience.segmentation.hml import HMLSegmentation

rng = np.random.default_rng(42)

num_customers = 50
num_transactions_per_customer = rng.integers(1, 11, size=num_customers)
customer_ids = np.repeat(np.arange(1, num_customers + 1), num_transactions_per_customer)
# Pareto: most spend little, few spend a lot; +10 sets a $10 spend floor
unit_spends = (rng.pareto(2.0, size=customer_ids.size) * 50 + 10).round(2)

transactions = pd.DataFrame({
    "customer_id": customer_ids,
    "unit_spend": unit_spends,
})

# Zero-spend (inactive) customers
zero_customers = pd.DataFrame({
    "customer_id": [num_customers + 1, num_customers + 2, num_customers + 3],
    "unit_spend": [0.0, 0.0, 0.0],
})

transactions = pd.concat([transactions, zero_customers], ignore_index=True)
transactions["transaction_id"] = range(1, len(transactions) + 1)
transactions = ibis.memtable(transactions)  # stands in for con.table("transactions")

# Example 1: Basic HML Segmentation (Heavy/Medium/Light/Zero)
seg_basic = HMLSegmentation(
    df=transactions,
    zero_value_customers="separate_segment"
)
# .table is lazy; .df would load one row per customer into memory
results_basic = seg_basic.table

# Example 2: Include Zero-Spend Customers with Light
seg_include = HMLSegmentation(
    df=transactions,
    zero_value_customers="include_with_light"
)
results_include = seg_include.table

# Example 3: Exclude Zero-Spend Customers
seg_exclude = HMLSegmentation(
    df=transactions,
    zero_value_customers="exclude"
)
results_exclude = seg_exclude.table

# Example 4: Add Segments Back to Transaction Data
seg = HMLSegmentation(df=transactions, zero_value_customers="include_with_light")

# A left join keeps sales with no segment, such as guest sales
transactions_with_segments = transactions.left_join(
    seg.table.select("customer_id", "segment_name"), "customer_id"
).drop("customer_id_right")

# Example 5: Segment by Transaction Frequency
seg_frequency = HMLSegmentation(
    transactions,
    value_col="transaction_id",
    agg_func="count"
)
results_frequency = seg_frequency.table
