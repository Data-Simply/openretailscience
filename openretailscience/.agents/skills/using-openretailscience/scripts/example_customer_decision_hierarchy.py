"""Example script demonstrating Customer Decision Hierarchy analysis with openretailscience."""

import ibis
import numpy as np
import pandas as pd

from openretailscience.analysis.customer_decision_hierarchy import CustomerDecisionHierarchy

rng = np.random.default_rng(42)


# Example 1: Basic Substitutability Analysis - Beverages
beverages = {
    "sodas": ["Coke", "Pepsi", "RC Cola"],
    "diet_sodas": ["Diet Coke", "Diet Pepsi"],
    "juices": ["Orange Juice", "Apple Juice", "Cranberry Juice"],
    "water": ["Spring Water", "Sparkling Water"],
}

customer_ids = np.arange(1, 1001)
n_transactions = rng.integers(3, 9, size=customer_ids.size)

# Customers typically stick to one category but may try others
primary_category = np.select(
    [customer_ids <= 400, customer_ids <= 600, customer_ids <= 800],
    ["sodas", "juices", "diet_sodas"],
    default="water",
)
secondary_category = np.select(
    [customer_ids <= 400, customer_ids <= 600, customer_ids <= 800],
    ["diet_sodas", "water", "sodas"],
    default="juices",
)

customer_id_col = np.repeat(customer_ids, n_transactions)
transaction_id_col = np.arange(1, customer_id_col.size + 1)
primary_col = np.repeat(primary_category, n_transactions)
secondary_col = np.repeat(secondary_category, n_transactions)

use_primary = rng.random(customer_id_col.size) < 0.7
category_col = np.where(use_primary, primary_col, secondary_col)

product_col = np.empty(customer_id_col.size, dtype=object)
for category, items in beverages.items():
    mask = category_col == category
    product_col[mask] = rng.choice(items, size=mask.sum())

beverages_bought = ibis.memtable(  # stands in for con.table("transactions")
    pd.DataFrame({"customer_id": customer_id_col, "transaction_id": transaction_id_col, "product": product_col})
)
cdh = CustomerDecisionHierarchy(beverages_bought, product_col="product", exclude_same_transaction_products=True)

# Example 2: Plotting Vertical Dendrogram
cdh.plot(title="Beverage Product Substitutability Hierarchy", orientation="top", x_label="Products", y_label="Distance")

# Example 3: Horizontal Dendrogram Layout
cdh.plot(title="Product Hierarchy", orientation="left", x_label="Distance", y_label="Beverages")

# Example 4: Yogurt Analysis - Flavors vs Types
# Each customer prefers 1-2 of the 3 types and sometimes buys a second preferred type in the same transaction.
yogurt_flavors = ["Strawberry", "Vanilla", "Blueberry", "Peach"]
yogurt_types = np.array(["Regular", "Greek", "Kids"])

n_yogurt_customers = 800
n_txn = rng.integers(4, 10, size=n_yogurt_customers)
yogurt_customer_id_col = np.repeat(np.arange(1, n_yogurt_customers + 1), n_txn)
yogurt_transaction_id_col = np.arange(1, yogurt_customer_id_col.size + 1)

# Rank types randomly per customer, keep top 2 as preferred slots; num_preferred (1 or 2) sets how many are used.
num_preferred = rng.integers(1, 3, size=n_yogurt_customers)
preferred_slots = yogurt_types[np.argsort(rng.random((n_yogurt_customers, yogurt_types.size)), axis=1)[:, :2]]

num_preferred_txn = np.repeat(num_preferred, n_txn)
slots_txn = np.repeat(preferred_slots, n_txn, axis=0)
slot_idx = rng.integers(0, num_preferred_txn)
rows = np.arange(yogurt_customer_id_col.size)
yogurt_type_col = slots_txn[rows, slot_idx]
flavor_col = rng.choice(yogurt_flavors, size=yogurt_customer_id_col.size)

yogurt_df = pd.DataFrame({
    "customer_id": yogurt_customer_id_col,
    "transaction_id": yogurt_transaction_id_col,
    "product": yogurt_type_col + " " + flavor_col,
})

# Sometimes buy the other preferred type in the same transaction (only possible with 2)
extra_mask = (rng.random(yogurt_customer_id_col.size) < 0.3) & (num_preferred_txn > 1)
other_type_col = slots_txn[rows, 1 - slot_idx]
other_flavor_col = rng.choice(yogurt_flavors, size=yogurt_customer_id_col.size)
yogurt_extra_df = pd.DataFrame({
    "customer_id": yogurt_customer_id_col[extra_mask],
    "transaction_id": yogurt_transaction_id_col[extra_mask],
    "product": other_type_col[extra_mask] + " " + other_flavor_col[extra_mask],
})
yogurts_bought = ibis.memtable(pd.concat([yogurt_df, yogurt_extra_df], ignore_index=True))
cdh_yogurt = CustomerDecisionHierarchy(yogurts_bought, product_col="product")

# What do shoppers stay loyal to? The label that scores highest. Labels are often read from the product name.
labels = cdh_yogurt.df["product"].str.split(expand=True).set_index(cdh_yogurt.df["product"])
loyalty_to_type = cdh_yogurt.partition_strength(labels[0])
loyalty_to_flavor = cdh_yogurt.partition_strength(labels[1])

# Example 5: Comparing With and Without Transaction Exclusion
# exclude_same_transaction_products only matters with multi-item transactions, which beverages_bought doesn't have.
cdh_no_exclusion = CustomerDecisionHierarchy(
    yogurts_bought, product_col="product", exclude_same_transaction_products=False
)

# Example 6: Closest Substitutes and Groups
# Products with few buyers can sit at distance 0 by chance, so leave them out
closest_substitutes = cdh.substitutes.query("buyers_2 >= 50").drop_duplicates("product_1")
groups = cdh.df[["product", "buyers", "group"]]
number_of_groups = groups["group"].nunique()
coke_group = groups.loc[groups["product"] == "Coke", "group"].item()
interchangeable_with_coke = groups.loc[groups["group"] == coke_group, "product"]
