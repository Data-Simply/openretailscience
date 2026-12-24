"""Tests for openretailscience.experimental.metrics.store_distribution."""

import ibis
import pandas as pd
import pytest
import sqlglot
from pandas.testing import assert_frame_equal
from sqlglot import exp

from openretailscience.experimental.metrics.base import ACV_PER_MM
from openretailscience.experimental.metrics.store_distribution import PER_THOUSAND, StoreDistributionMetrics
from openretailscience.options import ColumnHelper, get_option

cols = ColumnHelper()

STORES_COL = get_option("column.agg.store_id")
STORES_PCT_COL = ColumnHelper.join_options("column.agg.store_id", "column.suffix.percent")
CATEGORY_COL = "category_0_name"
NAN = float("nan")
# Store ACV 10=300, 20=150, 30=130; whole-table ACV 580.
TWO_BRAND_THREE_STORES = {
    cols.store_id: [10, 10, 20, 30, 30],
    cols.product_id: [501, 502, 501, 502, 503],
    "brand_name": ["Heinz", "Kraft", "Heinz", "Kraft", "Heinz"],
    cols.unit_spend: [200.0, 100.0, 150.0, 80.0, 50.0],
}
# Store ACV 101=8.48, 102=7.01, 103=5.00. Store 102's only 501 line is a return and store 103's is a zero-value line,
# so only 101 sells 501; every store sells 502.
RETURNS_AND_ZERO_LINES = {
    cols.store_id: [101, 101, 102, 102, 103, 103],
    cols.product_id: [501, 502, 501, 502, 501, 502],
    cols.unit_qty: [2, 1, -1, 4, 0, 2],
    cols.unit_spend: [5.98, 2.50, -2.99, 10.00, 0.0, 5.00],
}
# Store ACV 101=5.98, 102=7.01, all Sauces. Product 502's only line is a return, so no store sells it.
UNSOLD_PRODUCT = {
    cols.store_id: [101, 102, 102],
    cols.product_id: [501, 501, 502],
    CATEGORY_COL: ["Sauces"] * 3,
    cols.unit_qty: [2, 4, -1],
    cols.unit_spend: [5.98, 10.00, -2.99],
}
EDGE_COLS = [
    STORES_COL,
    STORES_PCT_COL,
    "pct_acv",
    "pct_cwd",
    "avg_sales_per_store_selling",
    "sales_per_mm_acv",
    "sales_per_point_acv_distribution",
    "sales_per_point_cwd",
    "added_sales_if_100pct_dist",
    "sales_per_1k_category_sales",
]


def _select(result: pd.DataFrame, group_cols: list[str], metric_cols: list[str]) -> pd.DataFrame:
    """Returns the group and metric columns of ``result`` sorted by group, NULL groups last."""
    selected = result[[*group_cols, *metric_cols]]
    if len(group_cols) > 0:
        selected = selected.sort_values(group_cols)
    return selected.reset_index(drop=True)


@pytest.fixture
def regional_products():
    """Two products sold across a North and a South region."""
    return pd.DataFrame(
        {
            cols.store_id: [10, 20, 30, 40, 10],
            cols.product_id: [501, 501, 502, 502, 502],
            "region": ["North", "North", "South", "South", "North"],
            cols.unit_spend: [5.99, 3.49, 4.00, 6.00, 2.50],
        },
    )


class TestStoreCounts:
    """Store counts and the share of stores selling each group."""

    @pytest.mark.parametrize(
        ("frame", "group_col", "expected"),
        [
            (
                {
                    cols.store_id: [10, 20, 20, 30, 40],
                    cols.product_id: [501, 501, 502, 502, 503],
                    cols.unit_spend: [5.99, 3.49, 4.00, 6.00, 2.50],
                },
                cols.product_id,
                {cols.product_id: [501, 502, 503], STORES_COL: [2, 2, 1], STORES_PCT_COL: [0.5, 0.5, 0.25]},
            ),
            (
                {cols.store_id: [10, 20, 30, 40], cols.product_id: [501] * 4, cols.unit_spend: [5.99] * 4},
                cols.product_id,
                {cols.product_id: [501], STORES_COL: [4], STORES_PCT_COL: [1.0]},
            ),
            (
                {cols.store_id: [10], cols.product_id: [501], cols.unit_spend: [5.99]},
                cols.product_id,
                {cols.product_id: [501], STORES_COL: [1], STORES_PCT_COL: [1.0]},
            ),
            (
                {
                    cols.store_id: [10, 20, 30, 40, 10],
                    cols.product_id: [501, 501, 502, 502, 502],
                    "region": ["North", "North", "South", "South", "North"],
                    cols.unit_spend: [5.99, 3.49, 4.00, 6.00, 2.50],
                },
                [cols.product_id, "region"],
                {
                    cols.product_id: [501, 502, 502],
                    "region": ["North", "North", "South"],
                    STORES_COL: [2, 1, 2],
                    STORES_PCT_COL: [0.5, 0.25, 0.5],
                },
            ),
            (
                {
                    cols.store_id: [10, 20, 30],
                    "brand_name": ["Coca-Cola", "Coca-Cola", "Pepsi"],
                    cols.unit_spend: [5.99, 3.49, 4.00],
                },
                "brand_name",
                {"brand_name": ["Coca-Cola", "Pepsi"], STORES_COL: [2, 1], STORES_PCT_COL: [2 / 3, 1 / 3]},
            ),
            (
                {
                    cols.store_id: [10, 20, 30, 10],
                    "brand_name": ["Coca-Cola", "Coca-Cola", "Pepsi", "Pepsi"],
                    "pack_size": ["330ml", "330ml", "500ml", "500ml"],
                    cols.unit_spend: [1.50, 1.50, 2.00, 2.00],
                },
                ["brand_name", "pack_size"],
                {
                    "brand_name": ["Coca-Cola", "Pepsi"],
                    "pack_size": ["330ml", "500ml"],
                    STORES_COL: [2, 2],
                    STORES_PCT_COL: [2 / 3, 2 / 3],
                },
            ),
            (
                {
                    cols.store_id: [10, 10, 10, 20],
                    cols.product_id: [501, 501, 501, 502],
                    cols.unit_spend: [5.99, 3.49, 2.00, 6.00],
                },
                cols.product_id,
                {cols.product_id: [501, 502], STORES_COL: [1, 1], STORES_PCT_COL: [0.5, 0.5]},
            ),
        ],
        ids=[
            "product_over_all_stores",
            "product_in_every_store",
            "single_store_dataset",
            "extra_group_column_keeps_all_store_denominator",
            "brand",
            "brand_and_size",
            "repeat_store_rows_counted_once",
        ],
    )
    def test_counts_distinct_stores_over_all_stores(self, frame, group_col, expected):
        """Each group counts its distinct stores, divided by every store in the data whatever the group columns."""
        group_cols = [group_col] if isinstance(group_col, str) else group_col
        result = StoreDistributionMetrics(pd.DataFrame(frame), group_col=group_col).df
        assert_frame_equal(_select(result, group_cols, [STORES_COL, STORES_PCT_COL]), pd.DataFrame(expected))

    @pytest.mark.parametrize("input_type", ["pandas", "ibis"])
    def test_accepts_pandas_and_ibis(self, input_type):
        """Pandas and ibis inputs give the same store shares."""
        pdf = pd.DataFrame(
            {
                cols.store_id: [10, 20, 20, 30],
                cols.product_id: [501, 501, 502, 502],
                cols.unit_spend: [5.99, 3.49, 4.00, 6.00],
            },
        )
        df = ibis.memtable(pdf) if input_type == "ibis" else pdf
        result = StoreDistributionMetrics(df, group_col=cols.product_id).df
        expected = pd.DataFrame({cols.product_id: [501, 502], STORES_COL: [2, 2], STORES_PCT_COL: [2 / 3, 2 / 3]})
        assert_frame_equal(_select(result, [cols.product_id], [STORES_COL, STORES_PCT_COL]), expected)


class TestSellingStore:
    """A store sells a group only when its net quantity there, or net spend without a quantity column, is positive."""

    @pytest.mark.parametrize("has_quantity", [True, False], ids=["net_quantity", "net_spend"])
    def test_returns_and_zero_value_lines_do_not_sell(self, has_quantity):
        """Only store 101 sells 501, so it alone carries 501's store count and % ACV."""
        df = pd.DataFrame(RETURNS_AND_ZERO_LINES)
        if not has_quantity:
            df = df.drop(columns=cols.unit_qty)
        result = StoreDistributionMetrics(df, group_col=cols.product_id).df
        expected = pd.DataFrame({cols.product_id: [501, 502], STORES_COL: [1, 3], "pct_acv": [8.48 / 20.49, 1.0]})
        assert_frame_equal(_select(result, [cols.product_id], [STORES_COL, "pct_acv"]), expected, rtol=1e-9)

    @pytest.mark.parametrize(("has_quantity", "expected_stores"), [(True, 2), (False, 1)], ids=["quantity", "spend"])
    def test_quantity_decides_when_present(self, has_quantity, expected_stores):
        """A free unit (one unit, no spend) in store 102 sells by quantity but not by spend."""
        df = pd.DataFrame(
            {
                cols.store_id: [101, 102, 102],
                cols.product_id: [501, 501, 502],
                cols.unit_qty: [1, 1, 3],
                cols.unit_spend: [2.99, 0.0, 6.00],
            },
        )
        if not has_quantity:
            df = df.drop(columns=cols.unit_qty)
        result = StoreDistributionMetrics(df, group_col=cols.product_id).df
        assert_frame_equal(
            _select(result, [cols.product_id], [STORES_COL]),
            pd.DataFrame({cols.product_id: [501, 502], STORES_COL: [expected_stores, 1]}),
        )

    def test_store_with_no_recorded_quantity_is_judged_on_spend(self):
        """Store 102 records no quantity for 501, so its positive spend there makes it a selling store."""
        df = pd.DataFrame(
            {
                cols.store_id: [101, 102, 102],
                cols.product_id: [501, 501, 502],
                cols.unit_qty: [2, None, 3],
                cols.unit_spend: [5.98, 2.99, 6.00],
            },
        )
        result = StoreDistributionMetrics(df, group_col=cols.product_id).df
        assert_frame_equal(
            _select(result, [cols.product_id], [STORES_COL]),
            pd.DataFrame({cols.product_id: [501, 502], STORES_COL: [2, 1]}),
        )

    def test_line_without_spend_does_not_sell(self):
        """Store 102's only 501 line has a unit but no spend, so store 101 alone sells 501: 100 of 150 ACV."""
        df = pd.DataFrame(
            {
                cols.store_id: [101, 102, 102],
                cols.product_id: [501, 501, 502],
                cols.unit_qty: [1, 1, 1],
                cols.unit_spend: [100.0, None, 50.0],
            },
        )
        result = StoreDistributionMetrics(df, group_col=cols.product_id).df
        expected = pd.DataFrame(
            {
                cols.product_id: [501, 502],
                STORES_COL: [1, 1],
                STORES_PCT_COL: [0.5, 0.5],
                "pct_acv": [100 / 150, 50 / 150],
            },
        )
        assert_frame_equal(_select(result, [cols.product_id], [STORES_COL, STORES_PCT_COL, "pct_acv"]), expected)

    @pytest.mark.parametrize("has_quantity", [True, False], ids=["net_quantity", "net_spend"])
    def test_full_return_netting_to_a_float_residue_does_not_sell(self, has_quantity):
        """Store 101 returned both of its 501 lines: 0.1 + 0.2 - 0.1 - 0.2 is 2.8e-17 in floats, not a sale."""
        df = pd.DataFrame(
            {
                cols.store_id: [101, 101, 101, 101, 102, 102],
                cols.product_id: [501, 501, 501, 501, 501, 502],
                cols.unit_qty: [0.1, 0.2, -0.1, -0.2, 1.0, 3.0],
                cols.unit_spend: [0.1, 0.2, -0.1, -0.2, 2.99, 6.00],
            },
        )
        if not has_quantity:
            df = df.drop(columns=cols.unit_qty)
        result = StoreDistributionMetrics(df, group_col=cols.product_id).df
        assert_frame_equal(
            _select(result, [cols.product_id], [STORES_COL]),
            pd.DataFrame({cols.product_id: [501, 502], STORES_COL: [1, 1]}),
        )

    def test_store_with_negative_spend_carries_no_weight(self):
        """Store 102 only took a return, so store 101 is the whole of total ACV and of Sauces: 501 is everywhere."""
        df = pd.DataFrame(
            {
                cols.store_id: [101, 102],
                cols.product_id: [501, 502],
                CATEGORY_COL: ["Sauces", "Sauces"],
                cols.unit_spend: [100.0, -30.0],
            },
        )
        result = StoreDistributionMetrics(df, group_col=[CATEGORY_COL, cols.product_id], category_col=CATEGORY_COL).df
        expected = pd.DataFrame(
            {
                cols.product_id: [501, 502],
                "total_acv": [100 / ACV_PER_MM] * 2,
                "pct_acv": [1.0, 0.0],
                "pct_cwd": [1.0, 0.0],
            },
        )
        assert_frame_equal(_select(result, [cols.product_id], ["total_acv", "pct_acv", "pct_cwd"]), expected)


class TestGeography:
    """With ``geography_cols``, every all-stores denominator covers only the stores in the group's geography."""

    @pytest.mark.parametrize(
        ("geography_cols", "expected"),
        [
            (
                "region",
                {
                    "region": ["North", "North", "South"],
                    CATEGORY_COL: ["Sauces"] * 3,
                    cols.product_id: [501, 502, 502],
                    STORES_PCT_COL: [0.5, 1.0, 1.0],
                    "pct_acv": [0.5, 1.0, 1.0],
                    "pct_cwd": [0.5, 1.0, 1.0],
                    "added_sales_if_100pct_dist": [20.0, 0.0, 0.0],
                    "sales_per_point_acv_distribution": [0.4, 1.8, 8.0],
                },
            ),
            (
                None,
                {
                    "region": ["North", "North", "South"],
                    CATEGORY_COL: ["Sauces"] * 3,
                    cols.product_id: [501, 502, 502],
                    STORES_PCT_COL: [1 / 3, 2 / 3, 1 / 3],
                    "pct_acv": [0.1, 0.2, 0.8],
                    "pct_cwd": [0.1, 0.2, 0.8],
                    "added_sales_if_100pct_dist": [180.0, 720.0, 200.0],
                    "sales_per_point_acv_distribution": [2.0, 9.0, 10.0],
                },
            ),
        ],
        ids=["within_region", "whole_input"],
    )
    def test_denominators_cover_the_geography(self, north_south_stores, geography_cols, expected):
        """North stores 101 and 102 weigh 100 each and South store 201 800; 501 sells only in 101."""
        df = north_south_stores.assign(**{CATEGORY_COL: "Sauces"})
        group_cols = ["region", CATEGORY_COL, cols.product_id]
        result = StoreDistributionMetrics(
            df,
            group_col=group_cols,
            category_col=CATEGORY_COL,
            geography_cols=geography_cols,
        ).df
        expected = pd.DataFrame(expected)
        assert_frame_equal(_select(result, group_cols, list(expected.columns[len(group_cols) :])), expected)

    def test_store_share_within_region(self, regional_products):
        """North has stores 10 and 20, South has 30 and 40."""
        result = StoreDistributionMetrics(
            regional_products,
            group_col=[cols.product_id, "region"],
            geography_cols="region",
        ).df
        expected = pd.DataFrame(
            {
                cols.product_id: [501, 502, 502],
                "region": ["North", "North", "South"],
                STORES_PCT_COL: [1.0, 0.5, 1.0],
            },
        )
        assert_frame_equal(_select(result, [cols.product_id, "region"], [STORES_PCT_COL]), expected)

    def test_null_geography_value_is_kept_as_a_geography(self):
        """Rows with no region form their own geography instead of being dropped."""
        df = pd.DataFrame(
            {
                cols.store_id: [10, 20, 30, 30, 40],
                cols.product_id: [501, 502, 501, 503, 503],
                "region": ["North", "North", None, None, None],
                cols.unit_spend: [5.99, 3.49, 4.00, 6.00, 2.50],
            },
        )
        result = StoreDistributionMetrics(df, group_col=["region", cols.product_id], geography_cols="region").df
        expected = pd.DataFrame(
            {
                "region": ["North", "North", None, None],
                cols.product_id: [501, 502, 501, 503],
                STORES_PCT_COL: [0.5, 0.5, 0.5, 1.0],
                "pct_acv": [5.99 / 9.48, 3.49 / 9.48, 10.0 / 12.5, 1.0],
            },
        )
        assert_frame_equal(_select(result, ["region", cols.product_id], [STORES_PCT_COL, "pct_acv"]), expected)


class TestAcv:
    """ACV of the selling stores, total ACV and % ACV weighted distribution."""

    @pytest.mark.parametrize(
        ("frame", "group_col", "expected"),
        [
            (
                {
                    cols.store_id: [101, 101, 102, 102, 103],
                    cols.unit_spend: [400_000.0, 600_000.0, 300_000.0, 200_000.0, 500_000.0],
                },
                cols.store_id,
                {cols.store_id: [101, 102, 103], "selling_store_weight": [1.0, 0.5, 0.5]},
            ),
            (
                {
                    cols.store_id: [101, 101, 102],
                    "region": ["North", "North", "South"],
                    cols.unit_spend: [1_000_000.0, 500_000.0, 2_000_000.0],
                },
                [cols.store_id, "region"],
                {cols.store_id: [101, 102], "region": ["North", "South"], "selling_store_weight": [1.5, 2.0]},
            ),
            (
                {cols.store_id: [101, 101, 102], cols.unit_spend: [1_000_000.0, None, 500_000.0]},
                cols.store_id,
                {cols.store_id: [101, 102], "selling_store_weight": [1.0, 0.5]},
            ),
        ],
        ids=["by_store", "by_store_and_region", "null_spend_skipped"],
    )
    def test_selling_store_weight_by_store_attribute(self, frame, group_col, expected):
        """Grouped by a store attribute, the selling store weight is that store set's spend, in millions."""
        group_cols = [group_col] if isinstance(group_col, str) else group_col
        result = StoreDistributionMetrics(pd.DataFrame(frame), group_col=group_col).df
        assert_frame_equal(_select(result, group_cols, ["selling_store_weight"]), pd.DataFrame(expected))

    def test_total_acv_is_all_spend(self):
        """Total ACV sums every row's spend, in millions."""
        df = pd.DataFrame(
            {
                cols.store_id: [101, 101, 102, 102, 103],
                cols.unit_spend: [500_000.0, 750_000.0, 300_000.0, 600_000.0, 350_000.0],
            },
        )
        result = StoreDistributionMetrics(df).df
        assert_frame_equal(result[["total_acv"]], pd.DataFrame({"total_acv": [2.5]}))

    @pytest.mark.parametrize(
        ("frame", "group_col", "expected"),
        [
            (
                {
                    cols.store_id: [10, 10, 10, 20, 20, 30, 30],
                    cols.product_id: [501, 502, 503, 501, 503, 502, 503],
                    cols.unit_spend: [4.99, 3.49, 2.00, 5.99, 1.50, 6.00, 3.00],
                },
                cols.product_id,
                {cols.product_id: [501, 502, 503], "pct_acv": [(10.48 + 7.49) / 26.97, (10.48 + 9.00) / 26.97, 1.0]},
            ),
            (
                {cols.store_id: [10, 20, 30], cols.product_id: [501, 501, 501], cols.unit_spend: [12.0, 8.0, 5.0]},
                cols.product_id,
                {cols.product_id: [501], "pct_acv": [1.0]},
            ),
            (
                {
                    cols.store_id: [10, 10, 20, 30],
                    "brand_name": ["Coca-Cola", "Coca-Cola", "Coca-Cola", "Pepsi"],
                    cols.product_id: [501, 502, 501, 601],
                    cols.unit_spend: [6.0, 4.0, 8.0, 5.0],
                },
                "brand_name",
                {"brand_name": ["Coca-Cola", "Pepsi"], "pct_acv": [18.0 / 23.0, 5.0 / 23.0]},
            ),
            (
                {
                    cols.store_id: [10, 20, 10, 20],
                    CATEGORY_COL: ["Beverages", "Beverages", "Snacks", "Snacks"],
                    cols.product_id: [501, 501, 601, 601],
                    cols.unit_spend: [6.0, 4.0, 6.0, 4.0],
                },
                [cols.product_id, CATEGORY_COL],
                {cols.product_id: [501, 601], CATEGORY_COL: ["Beverages", "Snacks"], "pct_acv": [1.0, 1.0]},
            ),
        ],
        ids=["three_stores", "every_store", "brand", "product_and_category"],
    )
    def test_pct_acv(self, frame, group_col, expected):
        """% ACV is the selling stores' total spend over all stores' total spend."""
        group_cols = [group_col] if isinstance(group_col, str) else group_col
        result = StoreDistributionMetrics(pd.DataFrame(frame), group_col=group_col).df
        assert_frame_equal(_select(result, group_cols, ["pct_acv"]), pd.DataFrame(expected))


class TestPctCwd:
    """% category weighted distribution."""

    @pytest.mark.parametrize(
        ("frame", "group_col", "expected"),
        [
            (
                {
                    cols.store_id: [10, 10, 10, 20, 20, 30, 30],
                    cols.product_id: [501, 502, 601, 501, 601, 502, 601],
                    CATEGORY_COL: ["Beverages", "Beverages", "Snacks", "Beverages", "Snacks", "Beverages", "Snacks"],
                    cols.unit_spend: [8.0, 4.0, 5.0, 12.0, 3.0, 6.0, 7.0],
                },
                cols.product_id,
                {
                    CATEGORY_COL: ["Beverages", "Beverages", "Snacks"],
                    cols.product_id: [501, 502, 601],
                    "pct_cwd": [24.0 / 30.0, 18.0 / 30.0, 1.0],
                },
            ),
            (
                {
                    cols.store_id: [10, 20, 30],
                    cols.product_id: [501, 501, 501],
                    CATEGORY_COL: ["Dairy", "Dairy", "Dairy"],
                    cols.unit_spend: [10.0, 6.0, 4.0],
                },
                cols.product_id,
                {CATEGORY_COL: ["Dairy"], cols.product_id: [501], "pct_cwd": [1.0]},
            ),
            (
                {
                    cols.store_id: [10, 20, 10, 20],
                    cols.product_id: [501, 501, 601, 601],
                    CATEGORY_COL: ["Beverages", "Beverages", "Snacks", "Snacks"],
                    cols.unit_spend: [8.0, 2.0, 1.0, 9.0],
                },
                cols.product_id,
                {CATEGORY_COL: ["Beverages", "Snacks"], cols.product_id: [501, 601], "pct_cwd": [1.0, 1.0]},
            ),
            (
                {
                    cols.store_id: [10, 20],
                    cols.product_id: [501, 501],
                    CATEGORY_COL: ["Beverages", "Beverages"],
                    cols.unit_spend: [0.0, 0.0],
                },
                cols.product_id,
                {CATEGORY_COL: ["Beverages"], cols.product_id: [501], "pct_cwd": [NAN]},
            ),
            (
                {
                    cols.store_id: [101, 101, 102, 102, 102],
                    "brand_name": ["Heinz", "Walkers", "Hellmann's", "Heinz", "Walkers"],
                    CATEGORY_COL: ["Sauces", "Snacks", "Sauces", "Snacks", "Snacks"],
                    cols.unit_spend: [10.0, 90.0, 50.0, 20.0, 30.0],
                },
                "brand_name",
                {
                    CATEGORY_COL: ["Sauces", "Sauces", "Snacks", "Snacks"],
                    "brand_name": ["Heinz", "Hellmann's", "Heinz", "Walkers"],
                    "pct_cwd": [10 / 60, 50 / 60, 50 / 140, 1.0],
                },
            ),
        ],
        ids=["two_categories", "every_store", "own_category_each", "zero_category_sales", "brand_in_two_categories"],
    )
    def test_pct_cwd(self, frame, group_col, expected):
        """% CWD is the selling stores' spend in the row's category over the category's total spend."""
        group_cols = [CATEGORY_COL, group_col]
        result = StoreDistributionMetrics(pd.DataFrame(frame), group_col=group_cols, category_col=CATEGORY_COL).df
        assert_frame_equal(_select(result, group_cols, ["pct_cwd"]), pd.DataFrame(expected))


@pytest.fixture
def two_brand_three_stores():
    """Two brands across three stores."""
    return pd.DataFrame(TWO_BRAND_THREE_STORES)


@pytest.fixture
def snack_brands():
    """Snacks brands in three stores plus one Beverages row in store 20."""
    return pd.DataFrame(
        {
            cols.store_id: [10, 10, 20, 20, 30],
            cols.product_id: [501, 502, 501, 503, 502],
            "brand_name": ["Walkers", "Pringles", "Walkers", "Tropicana", "Pringles"],
            CATEGORY_COL: ["Snacks", "Snacks", "Snacks", "Beverages", "Snacks"],
            cols.unit_spend: [120.0, 80.0, 90.0, 200.0, 60.0],
        },
    )


@pytest.fixture
def null_store_rows():
    """Rows with no store, a NULL brand and a NULL category alongside ordinary rows."""
    return pd.DataFrame(
        {
            cols.store_id: [10, 10, 20, None, None, 30, 20, None],
            cols.product_id: [501, 502, 501, 501, 503, 502, 504, 504],
            "brand_name": ["Heinz", "Kraft", "Heinz", "Heinz", None, "Kraft", None, None],
            CATEGORY_COL: ["Sauces", "Sauces", "Sauces", "Sauces", "Snacks", None, "Snacks", "Snacks"],
            cols.unit_spend: [12.0, 8.0, 6.0, 4.0, 5.0, 10.0, 3.0, 2.0],
        },
    )


class TestVelocity:
    """Sales normalised by stores, ACV and distribution."""

    @pytest.mark.parametrize(
        ("store_ids", "unit_spend", "expected_value"),
        [
            ([10, 10, 20, 30], [150.0, 200.0, 100.0, 75.0], 525.0 / 3),
            ([10, 10, 10], [100.0, 50.0, 25.0], 175.0),
        ],
        ids=["distinct_stores", "single_store_equals_total"],
    )
    def test_avg_sales_per_store_selling_ungrouped(self, store_ids, unit_spend, expected_value):
        """Total sales are divided by the distinct stores selling."""
        df = pd.DataFrame({cols.store_id: store_ids, cols.unit_spend: unit_spend})
        result = StoreDistributionMetrics(df).df
        expected = pd.DataFrame({"avg_sales_per_store_selling": [expected_value]})
        assert_frame_equal(result[["avg_sales_per_store_selling"]], expected)

    @pytest.mark.parametrize("input_type", ["pandas", "ibis"])
    def test_avg_sales_per_store_selling_by_brand(self, input_type):
        """Each brand divides its sales by its own selling-store count."""
        pdf = pd.DataFrame(
            {
                "brand_name": ["Heinz", "Heinz", "Heinz", "Kraft", "Kraft"],
                cols.store_id: [10, 10, 20, 30, 30],
                cols.unit_spend: [150.0, 200.0, 100.0, 75.0, 50.0],
            },
        )
        df = ibis.memtable(pdf) if input_type == "ibis" else pdf
        result = StoreDistributionMetrics(df, group_col="brand_name").df
        expected = pd.DataFrame({"brand_name": ["Heinz", "Kraft"], "avg_sales_per_store_selling": [225.0, 125.0]})
        assert_frame_equal(_select(result, ["brand_name"], ["avg_sales_per_store_selling"]), expected)

    @pytest.mark.parametrize(
        ("frame", "group_col", "expected"),
        [
            (TWO_BRAND_THREE_STORES, None, {"sales_per_mm_acv": [580.0 / (580.0 / ACV_PER_MM)]}),
            (
                TWO_BRAND_THREE_STORES,
                "brand_name",
                {
                    "brand_name": ["Heinz", "Kraft"],
                    "sales_per_mm_acv": [400.0 / (580.0 / ACV_PER_MM), 180.0 / (430.0 / ACV_PER_MM)],
                },
            ),
            (
                {cols.store_id: [10, 10], cols.product_id: [501, 502], cols.unit_spend: [40.0, 60.0]},
                None,
                {"sales_per_mm_acv": [100.0 / (100.0 / ACV_PER_MM)]},
            ),
        ],
        ids=["ungrouped", "by_brand", "single_store"],
    )
    def test_sales_per_mm_acv_uses_selling_store_weight(self, frame, group_col, expected):
        """Each group's sales are divided by the weight of the stores selling it, in millions."""
        group_cols = [group_col] if group_col is not None else []
        result = StoreDistributionMetrics(pd.DataFrame(frame), group_col=group_col).df
        assert_frame_equal(_select(result, group_cols, ["sales_per_mm_acv"]), pd.DataFrame(expected))

    def test_explicit_store_acv_is_taken_once_per_store(self):
        """Kraft sells 180 in stores 10 and 30, whose yearly ACV is 430 of the 580 in the store column."""
        df = pd.DataFrame(
            {
                cols.store_id: [10, 10, 20, 30, 30],
                "brand_name": ["Kraft", "Heinz", "Heinz", "Kraft", "Heinz"],
                "store_acv": [300.0, 300.0, 150.0, 130.0, 130.0],
                cols.unit_spend: [100.0, 5.0, 7.0, 80.0, 9.0],
            },
        )
        result = StoreDistributionMetrics(df, group_col="brand_name", store_acv_col="store_acv").df
        expected = pd.DataFrame(
            {
                "brand_name": ["Heinz", "Kraft"],
                "selling_store_weight": [580.0 / ACV_PER_MM, 430.0 / ACV_PER_MM],
                "total_acv": [580.0 / ACV_PER_MM, 580.0 / ACV_PER_MM],
                "pct_acv": [1.0, 430.0 / 580.0],
                "sales_per_mm_acv": [21.0 / 580.0 * ACV_PER_MM, 418_604.65116279072],
            },
        )
        assert_frame_equal(_select(result, ["brand_name"], list(expected.columns[1:])), expected)

    @pytest.mark.parametrize(
        ("store_ids", "expected_value"),
        [([101, 101], 200.0), ([101, 102], 100.0)],
        ids=["one_store_sells", "both_stores_sell"],
    )
    def test_sales_per_mm_acv_doubles_when_half_the_stores_sell(self, store_ids, expected_value):
        """Stores 101 and 102 each have a yearly ACV of 500,000; 501 sells 100 in one of them or across both."""
        df = pd.DataFrame(
            {
                cols.store_id: [*store_ids, 102],
                cols.product_id: [501, 501, 502],
                "store_acv": [500_000.0] * 3,
                cols.unit_spend: [50.0, 50.0, 30.0],
            },
        )
        result = StoreDistributionMetrics(df, group_col=cols.product_id, store_acv_col="store_acv").df
        expected = pd.DataFrame({cols.product_id: [501, 502], "sales_per_mm_acv": [expected_value, 60.0]})
        assert_frame_equal(_select(result, [cols.product_id], ["sales_per_mm_acv"]), expected)

    @pytest.mark.parametrize(
        ("group_col", "expected"),
        [
            (None, {"sales_per_point_acv_distribution": [580.0 / 100.0], "added_sales_if_100pct_dist": [0.0]}),
            (
                "brand_name",
                {
                    "brand_name": ["Heinz", "Kraft"],
                    "sales_per_point_acv_distribution": [400.0 / 100.0, 180.0 / (430.0 / 580.0 * 100)],
                    "added_sales_if_100pct_dist": [0.0, (180.0 / (430.0 / 580.0)) * (1 - 430.0 / 580.0)],
                },
            ),
        ],
        ids=["ungrouped", "by_brand"],
    )
    def test_sales_per_point_and_added_sales(self, two_brand_three_stores, group_col, expected):
        """Sales per point of % ACV, and the sales the group would add at full distribution."""
        group_cols = [group_col] if group_col is not None else []
        result = StoreDistributionMetrics(two_brand_three_stores, group_col=group_col).df
        assert_frame_equal(
            _select(result, group_cols, ["sales_per_point_acv_distribution", "added_sales_if_100pct_dist"]),
            pd.DataFrame(expected),
        )

    def test_added_sales_with_a_gap_per_brand(self):
        """Each brand's added sales use its own % ACV gap."""
        df = pd.DataFrame(
            {
                "brand_name": ["Heinz", "Kraft", "Heinz", "Kraft", "Branston", "Branston"],
                cols.store_id: [10, 10, 20, 30, 30, 40],
                cols.unit_spend: [200.0, 100.0, 150.0, 80.0, 50.0, 70.0],
            },
        )
        total_acv = 300.0 + 150.0 + 130.0 + 70.0
        pct_branston = (130.0 + 70.0) / total_acv
        pct_heinz = (300.0 + 150.0) / total_acv
        pct_kraft = (300.0 + 130.0) / total_acv
        result = StoreDistributionMetrics(df, group_col="brand_name").df
        expected = pd.DataFrame(
            {
                "brand_name": ["Branston", "Heinz", "Kraft"],
                "added_sales_if_100pct_dist": [
                    (120.0 / pct_branston) * (1 - pct_branston),
                    (350.0 / pct_heinz) * (1 - pct_heinz),
                    (180.0 / pct_kraft) * (1 - pct_kraft),
                ],
            },
        )
        assert_frame_equal(_select(result, ["brand_name"], ["added_sales_if_100pct_dist"]), expected)

    @pytest.mark.parametrize(
        ("snacks_only", "kwargs", "metric_col", "expected"),
        [
            (
                False,
                {"group_col": [CATEGORY_COL, "brand_name"], "category_col": CATEGORY_COL},
                "sales_per_point_cwd",
                {
                    "brand_name": ["Pringles", "Tropicana", "Walkers"],
                    "value": [1.8846153846153846, 2.0, 2.5344827586206895],
                },
            ),
            (
                True,
                {"group_col": "brand_name"},
                "sales_per_point_acv_distribution",
                {"brand_name": ["Pringles", "Walkers"], "value": [1.8846153846153846, 2.5344827586206895]},
            ),
        ],
        ids=["cwd_column", "filter_to_category_then_acv"],
    )
    def test_sales_per_point_cwd_matches_filter_first(self, snack_brands, snacks_only, kwargs, metric_col, expected):
        """Pringles sells 140 in stores holding 260 of the 350 Snacks spend: 140 per 74.29 points is 1.8846."""
        df = snack_brands[snack_brands[CATEGORY_COL] == "Snacks"] if snacks_only else snack_brands
        result = StoreDistributionMetrics(df, **kwargs).df
        expected = pd.DataFrame(expected).rename(columns={"value": metric_col})
        assert_frame_equal(_select(result, ["brand_name"], [metric_col]), expected)


class TestSalesPerThousandCategorySales:
    """Sales per 1,000 of category sales in the stores selling the group."""

    def test_by_brand_uses_selling_store_category_sales(self):
        """Snacks sales in stores 10 and 20 are 145; in stores 10 and 30 they are 80."""
        df = pd.DataFrame(
            {
                cols.store_id: [10, 10, 10, 20, 20, 30],
                cols.product_id: [501, 502, 601, 501, 502, 601],
                "brand_name": ["Walkers", "Pringles", "Tropicana", "Walkers", "Pringles", "Tropicana"],
                CATEGORY_COL: ["Snacks", "Snacks", "Beverages", "Snacks", "Snacks", "Beverages"],
                cols.unit_spend: [50.0, 30.0, 200.0, 40.0, 25.0, 150.0],
            },
        )
        result = StoreDistributionMetrics(
            df,
            group_col=[CATEGORY_COL, "brand_name"],
            category_col=CATEGORY_COL,
            category_value="Snacks",
        ).df
        expected = pd.DataFrame(
            {
                "brand_name": ["Pringles", "Tropicana", "Walkers"],
                "sales_per_1k_category_sales": [
                    55.0 / (145.0 / PER_THOUSAND),
                    350.0 / (80.0 / PER_THOUSAND),
                    90.0 / (145.0 / PER_THOUSAND),
                ],
            },
        )
        assert_frame_equal(_select(result, ["brand_name"], ["sales_per_1k_category_sales"]), expected)

    @pytest.mark.parametrize(
        ("frame", "group_cols", "expected"),
        [
            (
                {
                    cols.store_id: [10, 10, 20],
                    CATEGORY_COL: ["Snacks", "Snacks", "Snacks"],
                    cols.unit_spend: [50.0, 30.0, 40.0],
                },
                [CATEGORY_COL],
                {CATEGORY_COL: ["Snacks"], "sales_per_1k_category_sales": [120.0 / (120.0 / PER_THOUSAND)]},
            ),
            (
                {
                    cols.store_id: [10, 20],
                    "brand_name": ["Tropicana", "Tropicana"],
                    CATEGORY_COL: ["Beverages", "Beverages"],
                    cols.unit_spend: [200.0, 150.0],
                },
                [CATEGORY_COL, "brand_name"],
                {CATEGORY_COL: ["Beverages"], "brand_name": ["Tropicana"], "sales_per_1k_category_sales": [NAN]},
            ),
            (
                # Store 20's Snacks net to -50 after a Walkers return, so only store 10's 150 is behind Lays' 110.
                {
                    cols.store_id: [10, 10, 20, 20],
                    "brand_name": ["Lays", "Walkers", "Lays", "Walkers"],
                    CATEGORY_COL: ["Snacks"] * 4,
                    cols.unit_spend: [100.0, 50.0, 10.0, -60.0],
                },
                [CATEGORY_COL, "brand_name"],
                {
                    CATEGORY_COL: ["Snacks"] * 2,
                    "brand_name": ["Lays", "Walkers"],
                    "sales_per_1k_category_sales": [110.0 / (150.0 / PER_THOUSAND), -10.0 / (150.0 / PER_THOUSAND)],
                },
            ),
        ],
        ids=[
            "category_sold_in_every_store",
            "no_category_sales_in_selling_stores",
            "store_with_negative_category_sales_adds_nothing",
        ],
    )
    def test_denominator_edges(self, frame, group_cols, expected):
        """Grouped by the category itself every store sells; a group whose stores have no category sales is NaN."""
        result = StoreDistributionMetrics(
            pd.DataFrame(frame),
            group_col=group_cols,
            category_col=CATEGORY_COL,
            category_value="Snacks",
        ).df
        assert_frame_equal(_select(result, group_cols, ["sales_per_1k_category_sales"]), pd.DataFrame(expected))


class TestNullsOverlapsAndZeroDenominators:
    """NULL stores, groups that overlap the category or store column, and zero denominators.

    A group whose only stores are NULL has a row, with zero distribution and NaN for the ratios over it.
    """

    def test_null_store_rows(self, null_store_rows):
        """NULL-store rows count only toward sales: known stores hold ACV 39 of the 50 spent, Sauces 26, Snacks 3.

        503 sells only at an unknown store, so it has zero CWD in Snacks, which has spend at store 20.
        """
        group_cols = [CATEGORY_COL, cols.product_id]
        result = StoreDistributionMetrics(
            null_store_rows,
            group_col=group_cols,
            category_col=CATEGORY_COL,
            category_value="Sauces",
        ).df
        expected = pd.DataFrame(
            {
                CATEGORY_COL: ["Sauces", "Sauces", "Snacks", "Snacks", None],
                cols.product_id: [501, 502, 503, 504, 502],
                STORES_COL: [2, 1, 0, 1, 1],
                STORES_PCT_COL: [2 / 3, 1 / 3, 0.0, 1 / 3, 1 / 3],
                "pct_acv": [29 / 39, 20 / 39, 0.0, 9 / 39, 10 / 39],
                "pct_cwd": [1.0, 20 / 26, 0.0, 1.0, 1.0],
                "avg_sales_per_store_selling": [11.0, 8.0, NAN, 5.0, 10.0],
                "sales_per_mm_acv": [
                    22 / 29 * ACV_PER_MM,
                    8 / 20 * ACV_PER_MM,
                    NAN,
                    5 / 9 * ACV_PER_MM,
                    10 / 10 * ACV_PER_MM,
                ],
                "sales_per_point_acv_distribution": [
                    22 / 29 * 39 / 100,
                    8 / 20 * 39 / 100,
                    NAN,
                    5 / 9 * 39 / 100,
                    10 / 10 * 39 / 100,
                ],
                "sales_per_point_cwd": [0.22, 8 / (20 / 26) / 100, NAN, 0.05, 0.1],
                "added_sales_if_100pct_dist": [22 / 29 * 10, 8 / 20 * 19, NAN, 5 / 9 * 30, 10 / 10 * 29],
                "sales_per_1k_category_sales": [846.1538461538462, 400.0, NAN, 833.3333333333334, NAN],
            },
        )
        assert_frame_equal(_select(result, group_cols, EDGE_COLS), expected)

    def test_group_without_a_selling_store_has_zero_distribution(self):
        """502 has rows but no selling store: its distribution is 0.0 and every ratio over that zero is NaN."""
        result = StoreDistributionMetrics(
            pd.DataFrame(UNSOLD_PRODUCT), group_col=[CATEGORY_COL, cols.product_id], category_col=CATEGORY_COL
        ).df
        expected = pd.DataFrame(
            {
                cols.product_id: [501, 502],
                STORES_COL: [2, 0],
                STORES_PCT_COL: [1.0, 0.0],
                "selling_store_weight": [12.99 / ACV_PER_MM, 0.0],
                "pct_acv": [1.0, 0.0],
                "pct_cwd": [1.0, 0.0],
                "avg_sales_per_store_selling": [15.98 / 2, NAN],
                "sales_per_mm_acv": [15.98 / 12.99 * ACV_PER_MM, NAN],
                "sales_per_point_acv_distribution": [15.98 / 100, NAN],
                "sales_per_point_cwd": [15.98 / 100, NAN],
                "added_sales_if_100pct_dist": [0.0, NAN],
            },
        )
        assert_frame_equal(_select(result, [cols.product_id], list(expected.columns[1:])), expected)

    @pytest.mark.parametrize("group_col", [None, "brand_name"], ids=["ungrouped", "by_brand"])
    def test_null_store_spend_counts_only_in_sales(self, group_col):
        """Store 101 sells 100 of Heinz and an unknown store 50: full distribution, with all 150 in sales."""
        df = pd.DataFrame(
            {
                cols.store_id: [101.0, None],
                "brand_name": ["Heinz", "Heinz"],
                cols.unit_spend: [100.0, 50.0],
            },
        )
        group_cols = [group_col] if group_col is not None else []
        result = StoreDistributionMetrics(df, group_col=group_col).df
        expected = pd.DataFrame(
            {
                **({"brand_name": ["Heinz"]} if group_col is not None else {}),
                "sales": [150.0],
                "total_acv": [100.0 / ACV_PER_MM],
                "pct_acv": [1.0],
                "added_sales_if_100pct_dist": [0.0],
            },
        )
        assert_frame_equal(
            _select(result, group_cols, ["sales", "total_acv", "pct_acv", "added_sales_if_100pct_dist"]),
            expected,
        )

    @pytest.mark.parametrize(
        ("group_col", "expected"),
        [
            (
                CATEGORY_COL,
                {
                    CATEGORY_COL: ["Sauces", "Snacks", None],
                    STORES_COL: [2, 1, 1],
                    STORES_PCT_COL: [2 / 3, 1 / 3, 1 / 3],
                    "pct_acv": [29 / 39, 9 / 39, 10 / 39],
                    "pct_cwd": [1.0, 1.0, 1.0],
                    "avg_sales_per_store_selling": [15.0, 10.0, 10.0],
                    "sales_per_mm_acv": [30 / 29 * ACV_PER_MM, 10 / 9 * ACV_PER_MM, 10 / 10 * ACV_PER_MM],
                    "sales_per_point_acv_distribution": [30 / 29 * 39 / 100, 10 / 9 * 39 / 100, 10 / 10 * 39 / 100],
                    "sales_per_point_cwd": [0.3, 0.1, 0.1],
                    "added_sales_if_100pct_dist": [30 / 29 * 10, 10 / 9 * 30, 10 / 10 * 29],
                    "sales_per_1k_category_sales": [1153.8461538461538, 1666.6666666666667, NAN],
                },
            ),
            (
                ["brand_name", CATEGORY_COL],
                {
                    "brand_name": ["Heinz", "Kraft", "Kraft", None],
                    CATEGORY_COL: ["Sauces", "Sauces", None, "Snacks"],
                    STORES_COL: [2, 1, 1, 1],
                    STORES_PCT_COL: [2 / 3, 1 / 3, 1 / 3, 1 / 3],
                    "pct_acv": [29 / 39, 20 / 39, 10 / 39, 9 / 39],
                    "pct_cwd": [1.0, 20 / 26, 1.0, 1.0],
                    "avg_sales_per_store_selling": [11.0, 8.0, 10.0, 10.0],
                    "sales_per_mm_acv": [
                        22 / 29 * ACV_PER_MM,
                        8 / 20 * ACV_PER_MM,
                        10 / 10 * ACV_PER_MM,
                        10 / 9 * ACV_PER_MM,
                    ],
                    "sales_per_point_acv_distribution": [
                        22 / 29 * 39 / 100,
                        8 / 20 * 39 / 100,
                        10 / 10 * 39 / 100,
                        10 / 9 * 39 / 100,
                    ],
                    "sales_per_point_cwd": [0.22, 8 / (20 / 26) / 100, 0.1, 0.1],
                    "added_sales_if_100pct_dist": [22 / 29 * 10, 8 / 20 * 19, 10 / 10 * 29, 10 / 9 * 30],
                    "sales_per_1k_category_sales": [846.1538461538462, 400.0, NAN, 1666.6666666666667],
                },
            ),
            (
                [CATEGORY_COL, cols.store_id],
                {
                    CATEGORY_COL: ["Sauces", "Sauces", "Sauces", "Snacks", "Snacks", None],
                    cols.store_id: [10.0, 20.0, NAN, 20.0, NAN, 30.0],
                    STORES_COL: [1, 1, 0, 1, 0, 1],
                    STORES_PCT_COL: [1 / 3, 1 / 3, 0.0, 1 / 3, 0.0, 1 / 3],
                    "pct_acv": [20 / 39, 9 / 39, 0.0, 9 / 39, 0.0, 10 / 39],
                    "pct_cwd": [20 / 26, 6 / 26, 0.0, 1.0, 0.0, 1.0],
                    "avg_sales_per_store_selling": [20.0, 6.0, NAN, 3.0, NAN, 10.0],
                    "sales_per_mm_acv": [ACV_PER_MM, 6 / 9 * ACV_PER_MM, NAN, 3 / 9 * ACV_PER_MM, NAN, ACV_PER_MM],
                    "sales_per_point_acv_distribution": [0.39, 6 / 9 * 39 / 100, NAN, 3 / 9 * 39 / 100, NAN, 0.39],
                    "sales_per_point_cwd": [0.26, 0.26, NAN, 0.03, NAN, 0.1],
                    "added_sales_if_100pct_dist": [19.0, 6 / 9 * 30, NAN, 3 / 9 * 30, NAN, 29.0],
                    "sales_per_1k_category_sales": [1000.0, 1000.0, NAN, 500.0, NAN, NAN],
                },
            ),
        ],
        ids=["category", "brand_and_category", "category_and_store"],
    )
    def test_group_overlaps_category_or_store(self, null_store_rows, group_col, expected):
        """A group column may be the category column or the store column itself."""
        group_cols = [group_col] if isinstance(group_col, str) else group_col
        result = StoreDistributionMetrics(
            null_store_rows,
            group_col=group_col,
            category_col=CATEGORY_COL,
            category_value="Sauces",
        ).df
        assert_frame_equal(_select(result, group_cols, EDGE_COLS), pd.DataFrame(expected))

    @pytest.mark.parametrize(
        ("store_ids", "unit_spend", "expected"),
        [
            (
                [10, 20, None],
                [0.0, 0.0, 0.0],
                {
                    "brand_name": ["Branston", "Heinz", "Kraft"],
                    STORES_COL: [0, 0, 0],
                    STORES_PCT_COL: [0.0, 0.0, 0.0],
                    "pct_acv": [NAN, NAN, NAN],
                    "pct_cwd": [NAN, NAN, NAN],
                    "avg_sales_per_store_selling": [NAN, NAN, NAN],
                    "sales_per_mm_acv": [NAN, NAN, NAN],
                    "sales_per_point_acv_distribution": [NAN, NAN, NAN],
                    "sales_per_point_cwd": [NAN, NAN, NAN],
                    "added_sales_if_100pct_dist": [NAN, NAN, NAN],
                    "sales_per_1k_category_sales": [NAN, NAN, NAN],
                },
            ),
            (
                [None, None, None],
                [5.0, 7.0, 3.0],
                {
                    "brand_name": ["Branston", "Heinz", "Kraft"],
                    STORES_COL: [0, 0, 0],
                    STORES_PCT_COL: [NAN, NAN, NAN],
                    "pct_acv": [NAN, NAN, NAN],
                    "pct_cwd": [NAN, NAN, NAN],
                    "avg_sales_per_store_selling": [NAN, NAN, NAN],
                    "sales_per_mm_acv": [NAN, NAN, NAN],
                    "sales_per_point_acv_distribution": [NAN, NAN, NAN],
                    "sales_per_point_cwd": [NAN, NAN, NAN],
                    "added_sales_if_100pct_dist": [NAN, NAN, NAN],
                    "sales_per_1k_category_sales": [NAN, NAN, NAN],
                },
            ),
        ],
        ids=["zero_spend", "no_store_ids"],
    )
    def test_zero_and_null_denominators(self, store_ids, unit_spend, expected):
        """Zero spend (so no store sells) or no known store gives NaN rather than a division error."""
        df = pd.DataFrame(
            {
                cols.store_id: pd.Series(store_ids, dtype="float64"),
                "brand_name": ["Heinz", "Kraft", "Branston"],
                CATEGORY_COL: ["Sauces", "Sauces", "Pickles"],
                cols.unit_spend: unit_spend,
            },
        )
        result = StoreDistributionMetrics(
            df,
            group_col=[CATEGORY_COL, "brand_name"],
            category_col=CATEGORY_COL,
            category_value="Sauces",
        ).df
        assert_frame_equal(_select(result, ["brand_name"], EDGE_COLS), pd.DataFrame(expected))


class TestShape:
    """Output columns, empty input and the one-read guarantee."""

    @pytest.mark.parametrize(
        ("kwargs", "expected_columns"),
        [
            (
                {"group_col": "brand_name"},
                [
                    "brand_name",
                    "sales",
                    STORES_COL,
                    STORES_PCT_COL,
                    "selling_store_weight",
                    "total_acv",
                    "pct_acv",
                    "avg_sales_per_store_selling",
                    "sales_per_mm_acv",
                    "sales_per_point_acv_distribution",
                    "added_sales_if_100pct_dist",
                ],
            ),
            (
                {
                    "group_col": ["brand_name", CATEGORY_COL, cols.product_id],
                    "category_col": CATEGORY_COL,
                    "category_value": "Sauces",
                    "geography_cols": "brand_name",
                },
                [
                    "brand_name",
                    CATEGORY_COL,
                    cols.product_id,
                    "sales",
                    STORES_COL,
                    STORES_PCT_COL,
                    "selling_store_weight",
                    "total_acv",
                    "pct_acv",
                    "pct_cwd",
                    "avg_sales_per_store_selling",
                    "sales_per_mm_acv",
                    "sales_per_point_acv_distribution",
                    "sales_per_point_cwd",
                    "added_sales_if_100pct_dist",
                    "sales_per_1k_category_sales",
                ],
            ),
        ],
        ids=["minimum", "every_option"],
    )
    def test_columns_follow_arguments(self, null_store_rows, kwargs, expected_columns):
        """Category columns appear only when their arguments are given."""
        assert list(StoreDistributionMetrics(null_store_rows, **kwargs).table.columns) == expected_columns

    def test_empty_grouped_input_gives_no_rows(self):
        """An empty table grouped by product gives an empty frame with every column typed."""
        df = pd.DataFrame(
            {
                cols.store_id: pd.Series([], dtype="int64"),
                cols.product_id: pd.Series([], dtype="int64"),
                cols.unit_spend: pd.Series([], dtype="float64"),
            },
        )
        result = StoreDistributionMetrics(df, group_col=cols.product_id).df
        expected = pd.DataFrame(
            {
                cols.product_id: pd.Series([], dtype="int64"),
                "sales": pd.Series([], dtype="float64"),
                STORES_COL: pd.Series([], dtype="int64"),
                STORES_PCT_COL: pd.Series([], dtype="float64"),
                "selling_store_weight": pd.Series([], dtype="float64"),
                "total_acv": pd.Series([], dtype="float64"),
                "pct_acv": pd.Series([], dtype="float64"),
                "avg_sales_per_store_selling": pd.Series([], dtype="float64"),
                "sales_per_mm_acv": pd.Series([], dtype="float64"),
                "sales_per_point_acv_distribution": pd.Series([], dtype="float64"),
                "added_sales_if_100pct_dist": pd.Series([], dtype="float64"),
            },
        )
        assert_frame_equal(result, expected)

    def test_empty_ungrouped_input_gives_one_nan_row(self):
        """An empty table without a group gives one row: no stores and NaN for every ratio."""
        df = pd.DataFrame(
            {
                cols.store_id: pd.Series([], dtype="int64"),
                cols.unit_spend: pd.Series([], dtype="float64"),
            },
        )
        result = StoreDistributionMetrics(df).df
        expected = pd.DataFrame(
            {
                "sales": [NAN],
                STORES_COL: [0],
                STORES_PCT_COL: [NAN],
                "selling_store_weight": [0.0],
                "total_acv": [NAN],
                "pct_acv": [NAN],
                "avg_sales_per_store_selling": [NAN],
                "sales_per_mm_acv": [NAN],
                "sales_per_point_acv_distribution": [NAN],
                "added_sales_if_100pct_dist": [NAN],
            },
        )
        assert_frame_equal(result, expected)

    def test_reads_the_table_once(self, null_store_rows, count_table_reads):
        """Every optional argument supplied, the query still reads the transactions once."""
        metric = StoreDistributionMetrics(
            null_store_rows,
            group_col=["brand_name", CATEGORY_COL, cols.product_id],
            category_col=CATEGORY_COL,
            category_value="Sauces",
            geography_cols="brand_name",
            store_acv_col=cols.unit_spend,
        )
        assert count_table_reads(metric.table) == 1

    def test_sql_server_select_has_no_boolean_columns(self, null_store_rows, distribution_boolean_select_aliases):
        """SQL Server has no boolean select-list values, so no flag may be a bare predicate."""
        metric = StoreDistributionMetrics(
            null_store_rows,
            group_col=["brand_name", CATEGORY_COL, cols.product_id],
            category_col=CATEGORY_COL,
            category_value="Sauces",
            geography_cols="brand_name",
            store_acv_col=cols.unit_spend,
        )
        assert distribution_boolean_select_aliases(metric.table) == []

    def test_store_share_divides_as_floats_on_snowflake(self, null_store_rows):
        """Snowflake divides two integers to 6 decimal places, so the store count is cast to a float first."""
        metric = StoreDistributionMetrics(null_store_rows, group_col="brand_name", geography_cols="brand_name")
        tree = sqlglot.parse_one(ibis.to_sql(metric.table, dialect="snowflake"), read="snowflake")
        share = next(alias.this for alias in tree.find_all(exp.Alias) if alias.alias == STORES_PCT_COL)
        assert [cast.to.sql(dialect="snowflake") for cast in share.left.find_all(exp.Cast)] == ["DOUBLE"]

    @pytest.mark.parametrize("spend_type", ["float64", "int64", "decimal(38, 2)"])
    def test_ratios_are_float_for_any_spend_type(self, two_brand_three_stores, spend_type):
        """Integer and decimal spend give the same float results as float spend."""
        table = ibis.memtable(two_brand_three_stores).cast({cols.unit_spend: spend_type})
        result = StoreDistributionMetrics(table, group_col="brand_name").df
        pct_kraft = 430.0 / 580.0
        expected = pd.DataFrame(
            {
                "brand_name": ["Heinz", "Kraft"],
                "sales": [400.0, 180.0],
                STORES_COL: [3, 2],
                STORES_PCT_COL: [1.0, 2 / 3],
                "selling_store_weight": [580.0 / ACV_PER_MM, 430.0 / ACV_PER_MM],
                "total_acv": [580.0 / ACV_PER_MM, 580.0 / ACV_PER_MM],
                "pct_acv": [1.0, pct_kraft],
                "avg_sales_per_store_selling": [400.0 / 3, 90.0],
                "sales_per_mm_acv": [400.0 / 580.0 * ACV_PER_MM, 180.0 / 430.0 * ACV_PER_MM],
                "sales_per_point_acv_distribution": [4.0, 180.0 / (pct_kraft * 100)],
                "added_sales_if_100pct_dist": [0.0, (180.0 / pct_kraft) * (1 - pct_kraft)],
            },
        )
        assert_frame_equal(_select(result, ["brand_name"], list(expected.columns[1:])), expected)


class TestValidation:
    """Input validation at the class boundary."""

    @pytest.mark.parametrize(
        ("frame", "kwargs", "error", "match"),
        [
            (
                {cols.product_id: [501, 502], cols.unit_spend: [5.99, 3.49]},
                {},
                ValueError,
                "Input data is missing required columns",
            ),
            (
                {cols.store_id: [10, 20], cols.product_id: [501, 502]},
                {},
                ValueError,
                "Input data is missing required columns",
            ),
            (
                {cols.store_id: [10, 20], cols.unit_spend: [100.0, 200.0]},
                {"group_col": cols.product_id},
                ValueError,
                "group_col references columns not present in the data",
            ),
            (
                {cols.store_id: [10, 20], cols.unit_spend: [100.0, 200.0]},
                {"category_col": CATEGORY_COL},
                ValueError,
                "category_col references columns not present in the data",
            ),
            (
                {cols.store_id: [10, 20], "region": ["North", "South"], cols.unit_spend: [100.0, 200.0]},
                {"geography_cols": "region"},
                ValueError,
                "geography_cols column 'region' must also be in group_col",
            ),
            (
                {
                    cols.store_id: [10, 20],
                    cols.product_id: [501, 502],
                    "region": ["North", "South"],
                    cols.unit_spend: [100.0, 200.0],
                },
                {"group_col": cols.product_id, "geography_cols": "region"},
                ValueError,
                "geography_cols column 'region' must also be in group_col",
            ),
            (
                {cols.store_id: [10, 20], CATEGORY_COL: ["Snacks", "Sauces"], cols.unit_spend: [100.0, 200.0]},
                {"category_col": CATEGORY_COL},
                ValueError,
                f"category_col column '{CATEGORY_COL}' must also be in group_col",
            ),
            (
                {
                    cols.store_id: [10, 20],
                    "brand_name": ["Walkers", "Heinz"],
                    CATEGORY_COL: ["Snacks", "Sauces"],
                    cols.unit_spend: [100.0, 200.0],
                },
                {"group_col": "brand_name", "category_col": CATEGORY_COL},
                ValueError,
                f"category_col column '{CATEGORY_COL}' must also be in group_col",
            ),
            (
                {cols.store_id: [10, 20], CATEGORY_COL: ["Snacks", "Sauces"], cols.unit_spend: [100.0, 200.0]},
                {"category_value": "Snacks"},
                ValueError,
                "category_value requires category_col",
            ),
            (
                {
                    cols.store_id: [10, 20],
                    CATEGORY_COL: ["Snacks", "Sauces"],
                    "region": ["North", "South"],
                    cols.unit_spend: [100.0, 200.0],
                },
                {"category_col": [CATEGORY_COL, "region"], "category_value": "Snacks"},
                TypeError,
                "category_col must be a single column name",
            ),
            (
                {cols.store_id: [10, 20], cols.unit_spend: [100.0, 200.0]},
                {"store_acv_col": "store_acv"},
                ValueError,
                "store_acv_col references columns not present in the data",
            ),
            (
                {cols.store_id: [10, 20], "store_acv": [1e6, 2e6], cols.unit_spend: [100.0, 200.0]},
                {"store_acv_col": ["store_acv"]},
                TypeError,
                "store_acv_col must be a single column name",
            ),
            (
                {cols.store_id: [10, 20], "store_size": ["Large", "Small"], cols.unit_spend: [100.0, 200.0]},
                {"store_acv_col": "store_size"},
                TypeError,
                "store_acv_col must be a numeric column",
            ),
        ],
        ids=[
            "missing_store_id",
            "missing_unit_spend",
            "missing_group_col",
            "missing_category_col",
            "geography_without_group",
            "geography_outside_group",
            "category_without_group",
            "category_outside_group",
            "category_value_without_category_col",
            "category_col_list",
            "missing_store_acv_col",
            "store_acv_col_list",
            "store_acv_col_text",
        ],
    )
    def test_invalid_input_raises(self, frame, kwargs, error, match):
        """Missing columns and misused group_col, geography_cols, category_col or category_value raise."""
        with pytest.raises(error, match=match):
            StoreDistributionMetrics(pd.DataFrame(frame), **kwargs)

    def test_non_table_input_raises(self):
        """A plain dict is rejected."""
        with pytest.raises(TypeError, match="pandas DataFrame or an Ibis Table"):
            StoreDistributionMetrics({cols.store_id: [10], cols.unit_spend: [5.99]})
