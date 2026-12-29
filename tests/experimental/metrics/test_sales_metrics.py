"""Tests for openretailscience.experimental.metrics.sales_metrics."""

import ibis
import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pandas.testing import assert_frame_equal

from openretailscience.experimental.metrics.sales_metrics import SalesMetrics
from openretailscience.options import ColumnHelper
from strategies import REGION_COL, transactions

cols = ColumnHelper()

BRAND = "brand_name"
WEEK = "week"
ALL_METRIC_COLS = [
    "sales",
    "sales_share_of_category",
    "units",
    "avg_price",
    "markdown_spend",
    "weighted_avg_pct_price_cut",
    "weighted_avg_pct_price_reduction",
    "weighted_avg_base_price",
]

# (input data, group_col, expected output). The expected frame names the output columns under test.
VALUE_CASES = [
    pytest.param(
        {
            cols.store_id: [10, 10, 20, 20, 20],
            BRAND: ["Crunchy Bites", "Fizzy Pop", "Crunchy Bites", "Crunchy Bites", "Fizzy Pop"],
            cols.unit_spend: [5.99, 3.49, 5.99, 11.98, 6.98],
        },
        None,
        {"sales": [34.43]},
        id="sales-no_grouping",
    ),
    pytest.param(
        {
            BRAND: ["Crunchy Bites", "Fizzy Pop", "Crunchy Bites", "Crunchy Bites", "Fizzy Pop"],
            cols.unit_spend: [5.99, 3.49, 5.99, 11.98, 6.98],
        },
        BRAND,
        {BRAND: ["Crunchy Bites", "Fizzy Pop"], "sales": [23.96, 10.47]},
        id="sales-by_brand",
    ),
    pytest.param(
        {
            cols.store_id: [10, 10, 20],
            BRAND: ["Crunchy Bites", "Fizzy Pop", "Crunchy Bites"],
            cols.unit_spend: [100.0, 50.0, 200.0],
        },
        [cols.store_id, BRAND],
        {
            cols.store_id: [10, 10, 20],
            BRAND: ["Crunchy Bites", "Fizzy Pop", "Crunchy Bites"],
            "sales": [100.0, 50.0, 200.0],
        },
        id="sales-by_store_and_brand",
    ),
    pytest.param(
        {BRAND: ["Crunchy Bites", "Crunchy Bites", "Fizzy Pop"], cols.unit_spend: [100.0, np.nan, 50.0]},
        BRAND,
        {BRAND: ["Crunchy Bites", "Fizzy Pop"], "sales": [100.0, 50.0]},
        id="sales-nan_spend_excluded",
    ),
    pytest.param(
        {BRAND: ["Crunchy Bites", None, None], cols.unit_spend: [100.0, 30.0, 20.0]},
        BRAND,
        {BRAND: ["Crunchy Bites", None], "sales": [100.0, 50.0]},
        id="sales-null_brand_kept",
    ),
    pytest.param(
        {BRAND: ["Crunchy Bites", "Fizzy Pop", "Crunchy Bites"], cols.unit_spend: [200.0, 200.0, 100.0]},
        BRAND,
        {BRAND: ["Crunchy Bites", "Fizzy Pop"], "sales_share_of_category": [0.6, 0.4]},
        id="share-two_brands",
    ),
    pytest.param(
        {BRAND: ["ChipCo", "SnackBrand", "CrispCo", "ChipCo"], cols.unit_spend: [4.99, 2.99, 5.49, 3.49]},
        BRAND,
        {
            BRAND: ["ChipCo", "CrispCo", "SnackBrand"],
            "sales_share_of_category": [8.48 / 16.96, 5.49 / 16.96, 2.99 / 16.96],
        },
        id="share-three_brands",
    ),
    pytest.param(
        {BRAND: ["ChipCo", "ChipCo", "ChipCo"], cols.unit_spend: [4.99, 3.49, 4.99]},
        BRAND,
        {BRAND: ["ChipCo"], "sales_share_of_category": [1.0]},
        id="share-single_brand",
    ),
    pytest.param(
        {cols.unit_spend: [4.99, 3.49, 2.99]},
        None,
        {"sales_share_of_category": [1.0]},
        id="share-no_grouping",
    ),
    pytest.param(
        {BRAND: ["ChipCo", "SnackBrand"], cols.unit_spend: [0.0, 0.0]},
        BRAND,
        {BRAND: ["ChipCo", "SnackBrand"], "sales_share_of_category": [np.nan, np.nan]},
        id="share-zero_total_is_nan",
    ),
    pytest.param(
        {BRAND: ["Crunchy Bites", "Crunchy Bites", "Fizzy Pop"], cols.unit_spend: [200.0, np.nan, 200.0]},
        BRAND,
        {BRAND: ["Crunchy Bites", "Fizzy Pop"], "sales_share_of_category": [0.5, 0.5]},
        id="share-nan_spend_excluded",
    ),
    pytest.param(
        {BRAND: ["Crunchy Bites", None, "Fizzy Pop"], cols.unit_spend: [150.0, 50.0, 300.0]},
        BRAND,
        {BRAND: ["Crunchy Bites", "Fizzy Pop", None], "sales_share_of_category": [0.3, 0.6, 0.1]},
        id="share-null_brand_in_denominator",
    ),
    pytest.param(
        {
            BRAND: ["Crunchy Bites", "Fizzy Pop", "Crunchy Bites", "Crunchy Bites", "Fizzy Pop"],
            cols.unit_spend: [7.98, 3.49, 11.97, 3.99, 13.96],
            cols.unit_qty: [2, 1, 3, 1, 4],
        },
        None,
        {"units": [11]},
        id="units-no_grouping",
    ),
    pytest.param(
        {
            BRAND: ["Crunchy Bites", "Fizzy Pop", "Crunchy Bites", "Crunchy Bites", "Fizzy Pop"],
            cols.unit_spend: [7.98, 3.49, 11.97, 3.99, 13.96],
            cols.unit_qty: [2, 1, 3, 1, 4],
        },
        BRAND,
        {BRAND: ["Crunchy Bites", "Fizzy Pop"], "units": [6, 5]},
        id="units-by_brand",
    ),
    pytest.param(
        {
            BRAND: ["Crunchy Bites", "Crunchy Bites", "Fizzy Pop"],
            cols.unit_spend: [7.98, 3.99, 13.96],
            cols.unit_qty: [2.0, np.nan, 4.0],
        },
        BRAND,
        {BRAND: ["Crunchy Bites", "Fizzy Pop"], "units": [2.0, 4.0]},
        id="units-nan_quantity_excluded",
    ),
    pytest.param(
        {
            BRAND: ["Crunchy Bites", "Crunchy Bites", "Fizzy Pop", "Fizzy Pop"],
            cols.unit_spend: [5.99, 11.98, 3.49, 13.96],
            cols.unit_qty: [1, 2, 1, 4],
        },
        None,
        {"avg_price": [35.42 / 8]},
        id="avg_price-no_grouping",
    ),
    pytest.param(
        {
            BRAND: ["Crunchy Bites", "Crunchy Bites", "Fizzy Pop", "Fizzy Pop"],
            cols.unit_spend: [5.99, 11.98, 3.49, 13.96],
            cols.unit_qty: [1, 2, 1, 4],
        },
        BRAND,
        {BRAND: ["Crunchy Bites", "Fizzy Pop"], "avg_price": [5.99, 3.49]},
        id="avg_price-by_brand",
    ),
    pytest.param(
        {
            BRAND: ["Crunchy Bites", "Crunchy Bites", "Fizzy Pop"],
            cols.unit_spend: [5.0, -5.0, 10.0],
            cols.unit_qty: [2, -2, 5],
        },
        BRAND,
        {BRAND: ["Crunchy Bites", "Fizzy Pop"], "avg_price": [np.nan, 2.0]},
        id="avg_price-zero_quantity_is_nan",
    ),
    pytest.param(
        {cols.unit_spend: [10.0, 8.0], cols.unit_qty: [2.0, np.nan]},
        None,
        {"sales": [18.0], "units": [2.0], "avg_price": [9.0]},
        id="avg_price-is_sales_over_units_when_a_line_has_no_quantity",
    ),
    pytest.param(
        {
            cols.store_id: [10, 10, 20],
            BRAND: ["Crunchy Bites", "Fizzy Pop", "Crunchy Bites"],
            cols.unit_spend: [100.0, 50.0, 200.0],
            cols.unit_qty: [10, 5, 8],
        },
        [cols.store_id, BRAND],
        {
            cols.store_id: [10, 10, 20],
            BRAND: ["Crunchy Bites", "Fizzy Pop", "Crunchy Bites"],
            "avg_price": [10.0, 10.0, 25.0],
        },
        id="avg_price-by_store_and_brand",
    ),
    pytest.param(
        {cols.unit_spend: [5.0, 5.0, 5.0, 5.0], cols.unit_discount: [0.0, 0.0, 1.0, 3.0]},
        None,
        {"markdown_spend": [4.0]},
        id="markdown_spend-two_discounted_lines",
    ),
    pytest.param(
        {cols.unit_spend: [5.0, 5.0, 5.0], cols.unit_discount: [0.0, 0.0, 2.0]},
        None,
        {"markdown_spend": [2.0]},
        id="markdown_spend-one_discounted_line",
    ),
    pytest.param(
        {
            BRAND: ["Crunchy Bites", "Crunchy Bites", "Crunchy Bites", "Fizzy Pop", "Fizzy Pop"],
            cols.unit_spend: [5.0, 5.0, 4.0, 8.0, 6.0],
            cols.unit_discount: [0.0, 0.0, 2.0, 0.0, 3.0],
        },
        BRAND,
        {BRAND: ["Crunchy Bites", "Fizzy Pop"], "markdown_spend": [2.0, 3.0]},
        id="markdown_spend-by_brand",
    ),
    pytest.param(
        {cols.unit_spend: [4.0, 7.0], cols.unit_discount: [0.0, 0.0]},
        None,
        {"markdown_spend": [0.0]},
        id="markdown_spend-no_discounts_is_zero",
    ),
    pytest.param(
        {cols.unit_spend: [5.0, 5.0, 4.0, 3.5], cols.unit_discount: [0.0, 0.0, 1.0, 1.5]},
        None,
        {"weighted_avg_pct_price_cut": [0.25]},
        id="pct_price_cut-shallow",
    ),
    pytest.param(
        {cols.unit_spend: [5.0, 5.0, 4.0, 2.0], cols.unit_discount: [0.0, 0.0, 4.0, 6.0]},
        None,
        {"weighted_avg_pct_price_cut": [0.625]},
        id="pct_price_cut-deep",
    ),
    pytest.param(
        {
            BRAND: ["Crunchy Bites", "Crunchy Bites", "Crunchy Bites", "Fizzy Pop", "Fizzy Pop"],
            cols.unit_spend: [5.0, 5.0, 4.0, 8.0, 6.0],
            cols.unit_discount: [0.0, 0.0, 4.0, 0.0, 2.0],
        },
        BRAND,
        {BRAND: ["Crunchy Bites", "Fizzy Pop"], "weighted_avg_pct_price_cut": [0.5, 0.25]},
        id="pct_price_cut-by_brand",
    ),
    pytest.param(
        {cols.unit_spend: [4.0, 3.5], cols.unit_discount: [1.0, 1.5]},
        None,
        {"weighted_avg_pct_price_cut": [0.25]},
        id="pct_price_cut-all_promoted",
    ),
    pytest.param(
        {cols.unit_spend: [5.0, 4.0], cols.unit_discount: [0.0, 0.0]},
        None,
        {"weighted_avg_pct_price_cut": [np.nan], "weighted_avg_pct_price_reduction": [np.nan]},
        id="pct_price_cut_and_reduction-no_promoted_is_nan",
    ),
    pytest.param(
        {cols.unit_spend: [10.0, 10.0, 7.0, 6.0], cols.unit_discount: [0.0, 0.0, 3.0, 4.0]},
        None,
        {"weighted_avg_pct_price_reduction": [0.35]},
        id="pct_price_reduction-shallow",
    ),
    pytest.param(
        {cols.unit_spend: [5.0, 5.0, 4.0, 2.0], cols.unit_discount: [0.0, 0.0, 4.0, 6.0]},
        None,
        {"weighted_avg_pct_price_reduction": [0.625]},
        id="pct_price_reduction-deep",
    ),
    pytest.param(
        {
            BRAND: ["Crunchy Bites", "Crunchy Bites", "Fizzy Pop", "Fizzy Pop"],
            cols.unit_spend: [10.0, 6.0, 8.0, 6.0],
            cols.unit_discount: [0.0, 4.0, 0.0, 2.0],
        },
        BRAND,
        {BRAND: ["Crunchy Bites", "Fizzy Pop"], "weighted_avg_pct_price_reduction": [0.4, 0.25]},
        id="pct_price_reduction-by_brand",
    ),
    pytest.param(
        {cols.unit_spend: [5.0, 5.0, 4.0, 3.5], cols.unit_discount: [0.0, 0.0, 1.0, 1.5]},
        None,
        {"weighted_avg_pct_price_cut": [0.25], "weighted_avg_pct_price_reduction": [0.25]},
        id="pct_price_reduction-matches_cut",
    ),
    pytest.param(
        {
            BRAND: ["Crunchy Bites", "Crunchy Bites", "Crunchy Bites", "Fizzy Pop", "Fizzy Pop"],
            cols.unit_spend: [5.99, 5.99, 4.49, 3.49, 2.99],
            cols.unit_qty: [1, 1, 1, 1, 1],
            cols.unit_discount: [0.0, 0.0, 1.5, 0.0, 0.5],
        },
        None,
        {"weighted_avg_base_price": [(5.99 + 5.99 + 5.99 + 3.49 + 3.49) / 5]},
        id="base_price-no_grouping",
    ),
    pytest.param(
        {
            BRAND: ["Crunchy Bites", "Crunchy Bites", "Crunchy Bites", "Fizzy Pop", "Fizzy Pop"],
            cols.unit_spend: [5.99, 5.99, 4.49, 3.49, 2.99],
            cols.unit_qty: [1, 1, 1, 1, 1],
            cols.unit_discount: [0.0, 0.0, 1.5, 0.0, 0.5],
        },
        BRAND,
        {BRAND: ["Crunchy Bites", "Fizzy Pop"], "weighted_avg_base_price": [5.99, 3.49]},
        id="base_price-by_brand",
    ),
    pytest.param(
        {cols.unit_spend: [4.49, 2.99], cols.unit_qty: [1, 1], cols.unit_discount: [1.5, 0.5]},
        None,
        {"weighted_avg_base_price": [(5.99 + 3.49) / 2]},
        id="base_price-all_promoted",
    ),
    pytest.param(
        {cols.unit_spend: [10.0, 12.0], cols.unit_qty: [0, 0], cols.unit_discount: [2.0, 0.0]},
        None,
        {"weighted_avg_base_price": [np.nan]},
        id="base_price-no_units_is_nan",
    ),
    pytest.param(
        {cols.unit_spend: [10.0, 20.0, 30.0], cols.unit_qty: [2, 4, 6], cols.unit_discount: [0.0, 0.0, 0.0]},
        None,
        {"avg_price": [5.0], "weighted_avg_base_price": [5.0]},
        id="base_price-no_promoted_equals_avg_price",
    ),
    pytest.param(
        {cols.unit_spend: [99.0, 50.0], cols.unit_qty: [1, 1], cols.unit_discount: [1.0, 50.0]},
        None,
        {
            "markdown_spend": [50.0],
            "weighted_avg_pct_price_cut": [0.5],
            "weighted_avg_pct_price_reduction": [0.5],
            "weighted_avg_base_price": [99.5],
        },
        id="discount_under_five_percent_is_not_a_price_cut",
    ),
    pytest.param(
        {cols.unit_spend: [95.0, 99.0], cols.unit_discount: [5.0, 1.0]},
        None,
        {"markdown_spend": [5.0], "weighted_avg_pct_price_cut": [0.05]},
        id="discount_of_exactly_five_percent_is_a_price_cut",
    ),
    pytest.param(
        {cols.unit_spend: [2.85, 99.0], cols.unit_discount: [0.15, 1.0]},
        None,
        {"markdown_spend": [0.15]},
        id="five_percent_in_binary_floats_is_a_price_cut",
    ),
    pytest.param(
        {cols.unit_spend: [8.0, 8.0, -8.0], cols.unit_qty: [1, 1, -1], cols.unit_discount: [2.0, 2.0, -2.0]},
        None,
        {"markdown_spend": [2.0], "weighted_avg_pct_price_cut": [0.2], "weighted_avg_base_price": [10.0]},
        id="return_of_a_price_cut_reverses_its_markdown",
    ),
    pytest.param(
        {cols.unit_spend: [10.0, 12.0], cols.unit_discount: [-2.0, 3.0]},
        None,
        {"markdown_spend": [3.0], "weighted_avg_pct_price_cut": [0.2]},
        id="surcharge_is_not_a_price_cut",
    ),
    pytest.param(
        {cols.unit_spend: [1.0, 8.0], cols.unit_discount: [-2.0, 2.0]},
        None,
        {"markdown_spend": [2.0], "weighted_avg_pct_price_cut": [0.2]},
        id="surcharge_above_the_price_is_not_a_price_cut",
    ),
    pytest.param(
        {cols.unit_spend: [10.0, 8.0], cols.unit_qty: [2, 1], cols.unit_discount: [np.nan, 2.0]},
        None,
        {"markdown_spend": [2.0], "weighted_avg_base_price": [20.0 / 3]},
        id="nan_discount_is_no_discount",
    ),
    pytest.param(
        {cols.unit_spend: [10.0, 8.0], cols.unit_qty: [2, np.nan], cols.unit_discount: [0.0, 2.0]},
        None,
        # The line with no quantity adds its spend and markdown but no units: (18 + 2) / 2.
        {"markdown_spend": [2.0], "weighted_avg_base_price": [10.0]},
        id="line_without_quantity_adds_spend_and_markdown_to_the_base_price",
    ),
    pytest.param(
        {cols.unit_spend: [10.0, np.nan, 6.0], cols.unit_qty: [2, 1, 1], cols.unit_discount: [0.0, 2.0, 2.0]},
        None,
        {
            "sales": [16.0],
            # The NULL-spend line's unit is not sold at a known price: 16 / 3.
            "units": [3],
            "avg_price": [16.0 / 3],
            "markdown_spend": [2.0],
            "weighted_avg_pct_price_cut": [0.25],
            "weighted_avg_pct_price_reduction": [0.25],
            # The NULL-spend line leaves the base price entirely: (16 + 2) / 3.
            "weighted_avg_base_price": [6.0],
        },
        id="nan_spend_line_is_not_a_price_cut",
    ),
    pytest.param(
        {cols.unit_spend: [10.0, np.nan, 6.0], cols.unit_qty: [2, 1, 1], cols.unit_discount: [0.0, 2.0, np.nan]},
        None,
        {
            "markdown_spend": [0.0],
            "weighted_avg_pct_price_cut": [np.nan],
            "weighted_avg_pct_price_reduction": [np.nan],
            # The NULL-spend line is removed and the NULL discount counts as 0: (10 + 6) / 3.
            "weighted_avg_base_price": [16.0 / 3],
        },
        id="nan_spend_line_is_removed_and_nan_discount_is_zero",
    ),
    pytest.param(
        {
            cols.store_id: [10, 10, 20, 20],
            BRAND: ["Crunchy Bites", "Fizzy Pop", "Crunchy Bites", "Fizzy Pop"],
            cols.unit_spend: [100.0, 100.0, 50.0, 750.0],
        },
        [cols.store_id, BRAND],
        {
            cols.store_id: [10, 10, 20, 20],
            BRAND: ["Crunchy Bites", "Fizzy Pop", "Crunchy Bites", "Fizzy Pop"],
            "sales_share_of_category": [0.1, 0.1, 0.05, 0.75],
        },
        id="share-across_stores_without_geography",
    ),
]


class TestSalesMetrics:
    """Tests for the SalesMetrics class."""

    @pytest.mark.parametrize(("data", "group_col", "expected"), VALUE_CASES)
    def test_values(self, data, group_col, expected):
        """Each output column has the value its formula gives, including for NaN inputs and NULL groups."""
        expected_df = pd.DataFrame(expected)
        group_cols = [] if group_col is None else [group_col] if isinstance(group_col, str) else group_col
        value_cols = [col for col in expected_df.columns if col not in group_cols]
        result = SalesMetrics(pd.DataFrame(data), group_col=group_col).df[[*group_cols, *value_cols]]
        if len(group_cols) > 0:
            result = result.sort_values(group_cols).reset_index(drop=True)
        assert_frame_equal(result, expected_df)

    @pytest.mark.parametrize("money_type", ["float64", "int64", "decimal(38, 2)"])
    def test_spend_and_discount_type_gives_float_metrics(self, money_type):
        """Integer and decimal spend and discount give the same float64 sums and ratios as float input."""
        pdf = pd.DataFrame(
            {
                BRAND: ["Crunchy Bites", "Fizzy Pop", "Crunchy Bites"],
                cols.unit_spend: [12.0, 8.0, 30.0],
                cols.unit_qty: [3, 2, 5],
                cols.unit_discount: [0.0, 2.0, 0.0],
            }
        )
        table = ibis.memtable(pdf).cast({cols.unit_spend: money_type, cols.unit_discount: money_type})
        result = SalesMetrics(table, group_col=BRAND).df.sort_values(BRAND).reset_index(drop=True)
        expected = pd.DataFrame(
            {
                BRAND: ["Crunchy Bites", "Fizzy Pop"],
                "sales": [42.0, 8.0],
                "sales_share_of_category": [0.84, 0.16],
                "units": [8, 2],
                "avg_price": [5.25, 4.0],
                "markdown_spend": [0.0, 2.0],
                "weighted_avg_pct_price_cut": [np.nan, 0.2],
                "weighted_avg_pct_price_reduction": [np.nan, 0.2],
                "weighted_avg_base_price": [5.25, 5.0],
            }
        )
        assert_frame_equal(result, expected)

    def test_decimal_quantity_gives_float_metrics(self, float_transactions, decimal_transactions):
        """Decimal quantities, as for goods sold by weight, give the same float64 metrics as float ones."""
        result, expected = (
            SalesMetrics(transactions, group_col="category_name").df.sort_values("category_name").reset_index(drop=True)
            for transactions in (decimal_transactions, float_transactions)
        )

        assert_frame_equal(result, expected, rtol=1e-9)

    def test_decimal_sales_that_cancel_give_a_nan_share(self):
        """Brands whose decimal sales net to 0 have no share: as floats, 0.10 + 0.20 - 0.30 is not 0."""
        table = ibis.memtable(
            {BRAND: ["Crunchy Bites", "Fizzy Pop", "Oat Bars"], cols.unit_spend: [0.10, 0.20, -0.30]},
        ).cast({cols.unit_spend: "decimal(18, 2)"})

        result = SalesMetrics(table, group_col=BRAND).df.sort_values(BRAND).reset_index(drop=True)

        expected = pd.DataFrame(
            {
                BRAND: ["Crunchy Bites", "Fizzy Pop", "Oat Bars"],
                "sales": [0.10, 0.20, -0.30],
                "sales_share_of_category": np.nan,
            }
        )
        assert_frame_equal(result, expected)

    def test_geography_cols_scope_the_category_share(self):
        """With geography_cols, a brand's share is of the sales in its own store, not of every store's."""
        df = pd.DataFrame(
            {
                cols.store_id: [10, 10, 20, 20],
                BRAND: ["Crunchy Bites", "Fizzy Pop", "Crunchy Bites", "Fizzy Pop"],
                cols.unit_spend: [100.0, 100.0, 50.0, 750.0],
            }
        )
        result = SalesMetrics(df, group_col=[cols.store_id, BRAND], geography_cols=cols.store_id).df
        result = result.sort_values([cols.store_id, BRAND]).reset_index(drop=True)
        assert result["sales_share_of_category"].tolist() == [0.5, 0.5, 0.0625, 0.9375]

    @given(df=transactions(), geography_cols=st.sampled_from([REGION_COL, WEEK, [REGION_COL, WEEK]]))
    def test_category_shares_sum_to_one_within_each_geography(self, df, geography_cols):
        """With a region, a week or both as geography, the brands' shares of category sum to 1 in each of them."""
        df = df.assign(**{WEEK: df[cols.transaction_date].dt.to_period("W").dt.start_time})
        geography = [geography_cols] if isinstance(geography_cols, str) else geography_cols
        result = SalesMetrics(df, group_col=[*geography, BRAND], geography_cols=geography_cols).df
        np.testing.assert_allclose(result.groupby(geography)["sales_share_of_category"].sum(), 1.0)

    def test_base_price_is_sales_plus_markdown_per_unit(self):
        """On complete lines the base price equals (sales + markdown_spend) / units from the class's own columns."""
        df = pd.DataFrame(
            {
                BRAND: ["Crunchy Bites", "Crunchy Bites", "Fizzy Pop", "Fizzy Pop"],
                cols.unit_spend: [99.0, 50.0, 8.0, 6.0],
                cols.unit_qty: [1, 1, 2, 3],
                cols.unit_discount: [1.0, 50.0, 0.0, 2.0],
            }
        )
        result = SalesMetrics(df, group_col=BRAND).df.sort_values(BRAND).reset_index(drop=True)
        from_own_columns = (result["sales"] + result["markdown_spend"]) / result["units"]
        assert result["weighted_avg_base_price"].tolist() == [99.5, 3.2]
        assert result["weighted_avg_base_price"].tolist() == from_own_columns.tolist()

    def test_geography_col_outside_group_col_raises(self):
        """A geography column that is not grouped by cannot scope the share."""
        df = pd.DataFrame({cols.store_id: [10, 20], BRAND: ["Crunchy Bites", "Fizzy Pop"], cols.unit_spend: [5.0, 7.0]})
        with pytest.raises(ValueError, match=f"geography_cols column '{cols.store_id}' must also be in group_col"):
            SalesMetrics(df, group_col=BRAND, geography_cols=cols.store_id)

    def test_accepts_ibis_table(self):
        """An ibis Table input gives the same result as the pandas frame it wraps."""
        pdf = pd.DataFrame(
            {
                BRAND: ["Crunchy Bites", "Fizzy Pop", "Crunchy Bites"],
                cols.unit_spend: [300.0, 200.0, 100.0],
            }
        )
        result = SalesMetrics(ibis.memtable(pdf), group_col=BRAND).df.sort_values(BRAND).reset_index(drop=True)
        expected = SalesMetrics(pdf, group_col=BRAND).df.sort_values(BRAND).reset_index(drop=True)
        assert_frame_equal(result, expected)
        assert result["sales"].tolist() == [400.0, 200.0]

    @pytest.mark.parametrize(
        ("optional_cols", "expected_cols"),
        [
            ([], [BRAND, "sales", "sales_share_of_category"]),
            ([cols.unit_qty], [BRAND, "sales", "sales_share_of_category", "units", "avg_price"]),
            (
                [cols.unit_discount],
                [
                    BRAND,
                    "sales",
                    "sales_share_of_category",
                    "markdown_spend",
                    "weighted_avg_pct_price_cut",
                    "weighted_avg_pct_price_reduction",
                ],
            ),
            ([cols.unit_qty, cols.unit_discount], [BRAND, *ALL_METRIC_COLS]),
        ],
        ids=["spend_only", "quantity", "discount", "quantity_and_discount"],
    )
    def test_output_columns_follow_present_inputs(self, optional_cols, expected_cols):
        """Only spend is required; each optional input adds exactly the columns that need it."""
        data = {
            BRAND: ["Crunchy Bites", "Fizzy Pop"],
            cols.unit_spend: [12.0, 8.0],
            cols.unit_qty: [3, 2],
            cols.unit_discount: [0.0, 1.0],
        }
        df = pd.DataFrame({col: data[col] for col in [BRAND, cols.unit_spend, *optional_cols]})
        assert list(SalesMetrics(df, group_col=BRAND).df.columns) == expected_cols

    @pytest.mark.parametrize(
        ("group_col", "expected"),
        [
            (
                None,
                pd.DataFrame(
                    {
                        "sales": [np.nan],
                        "sales_share_of_category": [np.nan],
                        "units": pd.Series([None], dtype="object"),
                        "avg_price": [np.nan],
                        "markdown_spend": [np.nan],
                        "weighted_avg_pct_price_cut": [np.nan],
                        "weighted_avg_pct_price_reduction": [np.nan],
                        "weighted_avg_base_price": [np.nan],
                    }
                ),
            ),
            (
                BRAND,
                pd.DataFrame(
                    {
                        BRAND: pd.Series([], dtype="object"),
                        **{col: pd.Series([], dtype="float64") for col in ALL_METRIC_COLS},
                    }
                ).astype({"units": "int64"}),
            ),
        ],
        ids=["no_grouping_gives_one_null_row", "grouped_gives_no_rows"],
    )
    def test_empty_input(self, group_col, expected):
        """Empty input gives one all-NULL total row ungrouped and an empty typed frame grouped."""
        df = pd.DataFrame(
            {
                BRAND: pd.Series([], dtype="object"),
                cols.unit_spend: pd.Series([], dtype="float64"),
                cols.unit_qty: pd.Series([], dtype="int64"),
                cols.unit_discount: pd.Series([], dtype="float64"),
            }
        )
        assert_frame_equal(SalesMetrics(df, group_col=group_col).df, expected)

    @pytest.mark.parametrize(
        ("columns", "group_col", "match"),
        [
            ([cols.store_id, cols.unit_qty, cols.unit_discount], None, "Input data is missing required columns"),
            ([cols.unit_spend], BRAND, "group_col references columns not present"),
        ],
        ids=["missing_unit_spend", "missing_group_col"],
    )
    def test_missing_column_raises(self, columns, group_col, match):
        """unit_spend and every group_col column are required."""
        df = pd.DataFrame({col: [10.0, 20.0] for col in columns})
        with pytest.raises(ValueError, match=match):
            SalesMetrics(df, group_col=group_col)

    @pytest.mark.parametrize("geography_cols", [None, BRAND], ids=["whole_input", "within_geography"])
    def test_reads_table_once(self, count_table_reads, geography_cols):
        """Every column, the category share included, comes from one read of the transactions table."""
        df = pd.DataFrame(
            {
                BRAND: ["Crunchy Bites", "Fizzy Pop"],
                cols.unit_spend: [12.0, 8.0],
                cols.unit_qty: [3, 2],
                cols.unit_discount: [0.0, 1.0],
            }
        )
        assert count_table_reads(SalesMetrics(df, group_col=BRAND, geography_cols=geography_cols).table) == 1
