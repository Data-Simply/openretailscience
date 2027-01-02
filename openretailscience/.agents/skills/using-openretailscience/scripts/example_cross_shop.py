"""Example script for CrossShop analysis."""

import ibis
import numpy as np
import pandas as pd

from openretailscience.analysis.cross_shop import CrossShop
from openretailscience.plots import venn
from openretailscience.utils import filter_and_label_by_condition

rng = np.random.default_rng(42)

# Sample data: transaction lines, one product per line
catalogue = pd.DataFrame(
    {
        "product_id": [101, 102, 103, 201, 202, 301, 302, 401],
        "brand": ["Meadow Farm", "Meadow Farm", "Meadow Farm", "Greenvale", "Greenvale", "Hillcrest", "Hillcrest",
                  "Oakridge"],
        "category": ["Dairy", "Dairy", "Bakery", "Dairy", "Bakery", "Dairy", "Bakery", "Frozen"],
    },
)
n_lines = 500
lines = catalogue.iloc[rng.integers(0, len(catalogue), n_lines)].reset_index(drop=True)
lines["transaction_id"] = rng.integers(1, 300, n_lines)
lines["customer_id"] = lines["transaction_id"] % 150 + 1
lines["unit_quantity"] = rng.integers(1, 4, n_lines)
lines["unit_spend"] = (lines["unit_quantity"] * rng.uniform(1.5, 6.0, n_lines)).round(2)
transactions = ibis.memtable(lines)  # stands in for con.table("transactions")

# Example 1: groups that are values of an existing column. Filter to the groups wanted first;
# an unfiltered column with more than max_groups (25) values raises.
brands = transactions.filter(transactions.brand.isin(["Meadow Farm", "Greenvale", "Hillcrest"]))
cs = CrossShop(brands, label_col="brand")
print(cs.labels)  # ['Greenvale', 'Hillcrest', 'Meadow Farm']: group_1 is Greenvale
print(cs.df[["group_labels", "members", "members_share", "spend"]])

# Per-customer spend, and the share of Greenvale customers who also buy Hillcrest
spend_per_customer = cs.df["spend"] / cs.df["members"]
greenvale = cs.df["group_1"].eq(1)
also_hillcrest = cs.df.loc[greenvale & cs.df["group_2"].eq(1), "members"].sum() / cs.df.loc[greenvale, "members"].sum()

venn.plot(
    cs.df,
    labels=cs.labels,
    value_col="members_share",
    subset_label_formatter=lambda share: f"{share:.0%}",
    title="Customer overlap between dairy brands",
)

# Example 2: groups that are sets of products. Label the rows first
groups = {"Milk": [101, 201, 301], "Bread": [103, 202, 302]}
labelled = filter_and_label_by_condition(
    transactions,
    {name: transactions.product_id.isin(ids) for name, ids in groups.items()},
    label_col="product_group",
)
milk_bread = CrossShop(labelled, label_col="product_group")
print(milk_bread.df[["group_labels", "members", "members_share"]])

# Example 3: baskets instead of customers. The columns are the same; members are now baskets.
dairy_bakery = transactions.filter(transactions.category.isin(["Dairy", "Bakery"]))
baskets = CrossShop(dairy_bakery, label_col="category", group_col="transaction_id")
print(baskets.df[["group_labels", "members", "members_share"]])
