"""Example script demonstrating filter_and_label_by_condition usage."""

import ibis
import numpy as np
import pandas as pd
from openretailscience.utils.filter_and_label import filter_and_label_by_condition

rng = np.random.default_rng(42)
n_transactions = 1000

transactions = ibis.memtable(pd.DataFrame({  # stands in for con.table("transactions")
    "transaction_id": range(1, n_transactions + 1),
    "category": rng.choice(["toys", "shoes", "electronics", "clothing", "books"], n_transactions),
    "amount": rng.lognormal(mean=4, sigma=0.8, size=n_transactions),
    "quantity": rng.integers(1, 20, n_transactions),
    "has_promo": rng.choice([True, False], n_transactions, p=[0.3, 0.7]),
}))

# Example 1: Filter by category
category_filtered = filter_and_label_by_condition(
    transactions,
    conditions={
        "toys": transactions["category"] == "toys",
        "electronics": transactions["category"] == "electronics"
    }
)

# Example 2: Price tier segmentation
price_tiers = filter_and_label_by_condition(
    transactions,
    conditions={
        "budget": transactions["amount"] < 30,
        "mid_range": (transactions["amount"] >= 30) & (transactions["amount"] < 100),
        "premium": transactions["amount"] >= 100
    }
)

# Example 3: Transaction type classification
transaction_types = filter_and_label_by_condition(
    transactions,
    conditions={
        "high_value": transactions["amount"] >= 150,
        "promotional": (transactions["has_promo"] == True) & (transactions["amount"] < 150),  # noqa: E712
        "bulk_purchase": (transactions["quantity"] >= 10) & (transactions["has_promo"] == False) & (transactions["amount"] < 150),  # noqa: E712
        "regular": (transactions["amount"] < 150) & (transactions["quantity"] < 10) & (transactions["has_promo"] == False)  # noqa: E712
    }
)

# Example 4: Multi-criteria product filtering
product_df = pd.DataFrame({
    "product_id": range(1, 501),
    "category": rng.choice(["electronics", "clothing", "toys"], 500),
    "units_sold": rng.integers(10, 2000, 500),
    "margin_percent": rng.uniform(10, 70, 500),
    "is_clearance": rng.choice([True, False], 500, p=[0.1, 0.9])
})

product_table = ibis.memtable(product_df)

products_of_interest = filter_and_label_by_condition(
    product_table,
    conditions={
        "top_seller_electronics": (product_table["category"] == "electronics") &
                                  (product_table["units_sold"] >= 1000),
        "high_margin_clothing": (product_table["category"] == "clothing") &
                                (product_table["margin_percent"] >= 50),
        "clearance_items": product_table["is_clearance"] == True  # noqa: E712
    }
)

# Example 6: Seasonal transaction labeling
seasonal_df = pd.DataFrame({
    "transaction_id": range(1, 1001),
    "transaction_date": pd.date_range("2024-01-01", periods=1000, freq="D"),
})

seasonal_table = ibis.memtable(seasonal_df)

seasonal_data = filter_and_label_by_condition(
    seasonal_table,
    conditions={
        "holiday_season": seasonal_table["transaction_date"].month().isin([11, 12]),
        "back_to_school": seasonal_table["transaction_date"].month().isin([7, 8]),
        "spring": seasonal_table["transaction_date"].month().isin([3, 4, 5]),
        "summer": seasonal_table["transaction_date"].month() == 6
    }
)
