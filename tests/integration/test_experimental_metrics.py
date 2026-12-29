"""Integration tests for the experimental metric classes across database backends."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd
import pytest

from openretailscience.experimental.metrics.baseline_metrics import BaselineMetrics
from openretailscience.experimental.metrics.item_distribution import ItemDistributionMetrics
from openretailscience.experimental.metrics.promo_decomposition import PromoDecomposition
from openretailscience.experimental.metrics.sales_metrics import SalesMetrics
from openretailscience.experimental.metrics.store_distribution import StoreDistributionMetrics
from openretailscience.experimental.metrics.weekly_distribution import WeeklyDistributionMetrics
from openretailscience.options import ColumnHelper

if TYPE_CHECKING:
    import ibis

cols = ColumnHelper()

# Not brand_name: it holds "ASUS" and "Asus", which SQL Server's default collation groups together.
SUBCATEGORY = "category_1_name"
CATEGORY = "category_0_name"
FEATURE = "feature"
DISPLAY = "display"
# The sample data has no discount or promotion flags, so they are derived from the ids: every sixth transaction is a
# 25% price cut, every fourth is featured and every third product is on display.
PRICE_CUT_EVERY = 6
PRICE_CUT_SHARE = 0.25
FEATURE_EVERY = 4
DISPLAY_EVERY = 3
RTOL = 1e-9


def _with_promotions(transactions: ibis.Table) -> ibis.Table:
    on_price_cut = transactions[cols.transaction_id] % PRICE_CUT_EVERY == 0
    return transactions.mutate(
        **{
            cols.unit_discount: on_price_cut.ifelse(transactions[cols.unit_spend] * PRICE_CUT_SHARE, 0.0),
            FEATURE: (transactions[cols.transaction_id] % FEATURE_EVERY == 0).ifelse(1, 0),
            DISPLAY: (transactions[cols.product_id] % DISPLAY_EVERY == 0).ifelse(1, 0),
        },
    )


@pytest.mark.parametrize(
    ("metric_class", "kwargs", "keys"),
    [
        (SalesMetrics, {"group_col": SUBCATEGORY}, [SUBCATEGORY]),
        (BaselineMetrics, {"group_col": SUBCATEGORY, "category_col": CATEGORY}, [SUBCATEGORY]),
        (
            PromoDecomposition,
            {"promo_flag_cols": [FEATURE, DISPLAY], "group_col": SUBCATEGORY},
            [SUBCATEGORY, "promo_condition"],
        ),
        (
            StoreDistributionMetrics,
            {"group_col": [CATEGORY, SUBCATEGORY], "category_col": CATEGORY},
            [CATEGORY, SUBCATEGORY],
        ),
        (ItemDistributionMetrics, {"group_col": SUBCATEGORY, "period": "week"}, [SUBCATEGORY]),
        (WeeklyDistributionMetrics, {"group_col": SUBCATEGORY, "period": "month"}, [SUBCATEGORY]),
    ],
    ids=["sales", "baseline", "promotion", "store_distribution", "item_distribution", "weekly_distribution"],
)
def test_experimental_metrics_match_duckdb(transactions_table, duckdb_transactions_table, metric_class, kwargs, keys):
    """Each class returns the same rows on the backend as on DuckDB."""
    expected = metric_class(_with_promotions(duckdb_transactions_table), **kwargs).df
    result = metric_class(_with_promotions(transactions_table), **kwargs).df

    pd.testing.assert_frame_equal(
        result.sort_values(keys, ignore_index=True),
        expected.sort_values(keys, ignore_index=True),
        rtol=RTOL,
    )
