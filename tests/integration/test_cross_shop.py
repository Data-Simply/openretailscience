"""Integration tests for CrossShop across database backends."""

import pandas as pd
import pytest

from openretailscience.analysis.cross_shop import CrossShop
from openretailscience.options import ColumnHelper

cols = ColumnHelper()


@pytest.mark.parametrize(
    ("label_col", "labels", "group_col"),
    [
        pytest.param("brand_name", ["Apple", "Samsung", "Nike"], None, id="three_brands_by_customer"),
        pytest.param(
            "category_0_name",
            ["Beauty", "Music", "Electronics", "Movies"],
            cols.transaction_id,
            id="four_categories_by_basket",
        ),
    ],
)
def test_cross_shop_matches_duckdb(transactions_table, duckdb_transactions_table, label_col, labels, group_col):
    """The backend's regions match DuckDB's on the same transactions."""
    local = duckdb_transactions_table.filter(duckdb_transactions_table[label_col].isin(labels))
    expected = CrossShop(local, label_col=label_col, group_col=group_col).df

    rows = transactions_table.filter(transactions_table[label_col].isin(labels))
    result = CrossShop(rows, label_col=label_col, group_col=group_col).df

    pd.testing.assert_frame_equal(result, expected)
