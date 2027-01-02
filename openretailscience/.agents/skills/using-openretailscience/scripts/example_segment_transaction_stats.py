"""Example script demonstrating Segment Transaction Statistics."""

import ibis
import numpy as np
import pandas as pd

from openretailscience.options import option_context
from openretailscience.segmentation.hml import HMLSegmentation
from openretailscience.segmentation.segstats import SegTransactionStats

rng = np.random.default_rng(42)

num_transactions = 500
transactions = pd.DataFrame({
    "customer_id": rng.integers(1, 51, size=num_transactions),
    "transaction_id": range(1000, 1000 + num_transactions),
    "unit_spend": rng.uniform(10, 500, size=num_transactions).round(2),
    "unit_quantity": rng.integers(1, 10, size=num_transactions),
    "store_id": rng.choice(["Store_A", "Store_B", "Store_C"], size=num_transactions),
    "category": rng.choice(["Electronics", "Clothing", "Home"], size=num_transactions),
    "product_id": rng.integers(100, 200, size=num_transactions),
    "week_id": rng.integers(202601, 202605, size=num_transactions),
})
transactions = ibis.memtable(transactions)  # stands in for con.table("transactions")

# Example 1: Basic HML Segment Statistics
seg = HMLSegmentation(transactions)
# A left join keeps sales with no segment, such as guest sales
with_segments = transactions.left_join(
    seg.table.select("customer_id", "segment_name"), "customer_id"
).drop("customer_id_right")

stats = SegTransactionStats(data=with_segments, segment_col="segment_name", grouping_sets="total")
results = stats.df
# results columns include segment_name, spend, transactions, customers,
# spend_per_customer, transactions_per_customer

# Example 2: Multi-Dimensional Analysis (Store x Category)
stats_multi = SegTransactionStats(
    data=transactions,
    segment_col=["store_id", "category"],
    grouping_sets="total"
)
results_multi = stats_multi.df
# grouping_sets="total" adds a store_id="Total"/category="Total" row for the grand total

# Example 3: Add Custom Aggregations
stats_custom = SegTransactionStats(
    data=with_segments,
    segment_col="segment_name",
    extra_aggs={
        "unique_products": ("product_id", "nunique"),
        "unique_stores": ("store_id", "nunique"),
        "avg_quantity": ("unit_quantity", "mean")
    },
    grouping_sets="total"
)
results_custom = stats_custom.df

# Example 4: Hierarchical Rollups (Store -> Category)
stats_rollup = SegTransactionStats(
    data=transactions,
    segment_col=["store_id", "category"],
    grouping_sets="rollup",
    rollup_value=["All Stores", "All Categories"]
)
results_rollup = stats_rollup.df
# rollup rows use rollup_value ("All Stores"/"All Categories") as placeholders for the
# rolled-up dimension

# Example 5: Separate Metrics for Unknown/Guest Customers
# A fifth of transactions have no known customer (customer_id = -1)
transactions_with_unknown = transactions.mutate(
    customer_id=(transactions.transaction_id % 5 == 0).ifelse(-1, transactions.customer_id)
)

# Set once per dataset (in openretailscience.toml for a project); option_context scopes it here
with option_context("data.unknown_customer_value", -1):
    # Unknown customers get a null segment_name
    seg_unknown = HMLSegmentation(transactions_with_unknown)
    with_segments_unknown = transactions_with_unknown.left_join(
        seg_unknown.table.select("customer_id", "segment_name"), "customer_id"
    ).drop("customer_id_right")
    stats_unknown = SegTransactionStats(
        data=with_segments_unknown,
        segment_col="segment_name",
        grouping_sets="total"
    )
results_unknown = stats_unknown.df
# results_unknown adds spend_unknown/spend_total and transactions_unknown/transactions_total
# columns alongside the regular (known-customer) spend/transactions columns

# Example 6: Segment Stats Without Total Row (the default)
stats_no_total = SegTransactionStats(data=with_segments, segment_col="segment_name")
results_no_total = stats_no_total.df

# Example 7: Weekly Trend With Every Week Present
# A week with no sales has no row unless it's listed; take the weeks from a calendar, not the data
weekly = transactions.filter(transactions.week_id != 202603)
weeks = pd.DataFrame({"week_id": [202601, 202602, 202603, 202604]})
categories = pd.DataFrame({"category": ["Electronics", "Clothing", "Home"]})
stats_weekly = SegTransactionStats(
    data=weekly,
    segment_col=["category", "week_id"],
    expected_segments=categories.merge(weeks, how="cross"),
    grouping_sets="cube",
    rollup_value=["All", 0],
    sort_by=True,
)
results_weekly = stats_weekly.df
# every category, and the "All" weekly total, has a 202603 row with 0 spend/transactions and null ratios
