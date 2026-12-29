"""Integration tests for CustomerDecisionHierarchy across database backends."""

import pandas as pd
import pytest

from openretailscience.analysis.customer_decision_hierarchy import CustomerDecisionHierarchy


@pytest.mark.parametrize("exclude_same_transaction_products", [True, False])
def test_customer_decision_hierarchy_matches_duckdb(
    transactions_table, duckdb_transactions_table, exclude_same_transaction_products
):
    """The backend's pair counts and groups match DuckDB's on the same transactions."""
    expected, result = (
        CustomerDecisionHierarchy(
            # The data has "ASUS" and "Asus", which SQL Server's default collation treats as one brand
            table.mutate(brand_name=table["brand_name"].upper()),
            product_col="brand_name",
            exclude_same_transaction_products=exclude_same_transaction_products,
            min_buyers=5,
        )
        for table in (duckdb_transactions_table, transactions_table)
    )

    pd.testing.assert_frame_equal(result.substitutes, expected.substitutes)
    pd.testing.assert_frame_equal(result.df, expected.df)
