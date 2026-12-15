"""Tests for openretailscience.experimental.metrics.item_distribution."""

import ibis
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from openretailscience.experimental.metrics.item_distribution import ItemDistributionMetrics
from openretailscience.options import ColumnHelper

cols = ColumnHelper()

CATEGORY_COL = "category_0_name"
NAN = float("nan")
FULL_PERIOD_COLS = [
    "tdp",
    "tdp_cwd",
    "avg_items_per_store",
    "avg_items_per_store_cwd",
    "sales_per_tdp",
    "sales_per_tdp_cwd",
]
WEEKLY_COLS = ["avg_weekly_items", "avg_weekly_items_cwd", "items_moved"]
# Store ACV 10=50, 20=30, 30=20. 501 in {10, 20} = 80%, 502 in {10, 20, 30} = 100%, 503 in {10} = 50%; the brand is
# in every store.
BRAND_PRODUCTS = {
    cols.store_id: [10, 20, 10, 20, 30, 10],
    cols.product_id: [501, 501, 502, 502, 502, 503],
    "brand_name": ["Heinz"] * 6,
    cols.unit_spend: [10.0, 10.0, 10.0, 20.0, 20.0, 30.0],
}
# Beverages spend 10=12, 20=12, 30=6. 501 sells in stores 10 and 20; 502 sells only in 30, its lines in 10 and 20 having
# no spend.
BEVERAGE_PRODUCTS = {
    cols.store_id: [10, 20, 10, 20, 30],
    cols.product_id: [501, 501, 502, 502, 502],
    CATEGORY_COL: ["Beverages"] * 5,
    cols.unit_spend: [12.0, 12.0, 0.0, 0.0, 6.0],
}
# Sauces spend 101=10, 102=10: 501 sells in both (100 points), 503 only in 101 (50). Snacks spend 101=10, 102=30:
# 502 sells only in 102 (75 points), 504 in both (100).
SAUCES_AND_SNACKS = {
    cols.store_id: [101, 102, 101, 102, 101, 102],
    cols.product_id: [501, 501, 503, 502, 504, 504],
    CATEGORY_COL: ["Sauces", "Sauces", "Sauces", "Snacks", "Snacks", "Snacks"],
    cols.unit_spend: [5.0, 10.0, 5.0, 20.0, 10.0, 10.0],
}

# Store ACV 101=5.98, 102=7.01, all Sauces. Product 502's only line is a return, so no store sells it.
UNSOLD_PRODUCT = {
    cols.store_id: [101, 102, 102],
    cols.product_id: [501, 501, 502],
    CATEGORY_COL: ["Sauces"] * 3,
    cols.unit_qty: [2, 4, -1],
    cols.unit_spend: [5.98, 10.00, -2.99],
}


def _select(result: pd.DataFrame, group_cols: list[str], metric_cols: list[str]) -> pd.DataFrame:
    """Returns the group and metric columns of ``result`` sorted by group, NULL groups last."""
    selected = result[[*group_cols, *metric_cols]]
    if len(group_cols) > 0:
        selected = selected.sort_values(group_cols)
    return selected.reset_index(drop=True)


@pytest.fixture
def brand_products():
    """Three products of one brand across three stores."""
    return pd.DataFrame(BRAND_PRODUCTS)


@pytest.fixture
def null_store_rows():
    """Rows with no store, no date, a NULL brand and a NULL category alongside ordinary rows over two weeks."""
    return pd.DataFrame(
        {
            cols.store_id: [10, 10, 20, None, None, 30, 20, None, 10],
            cols.product_id: [501, 502, 501, 501, 503, 502, 504, 504, 504],
            "brand_name": ["Heinz", "Kraft", "Heinz", "Heinz", None, "Kraft", None, None, None],
            CATEGORY_COL: ["Sauces", "Sauces", "Sauces", "Sauces", "Snacks", None, "Snacks", "Snacks", "Sauces"],
            cols.transaction_date: pd.to_datetime(
                [
                    "2025-01-06",
                    "2025-01-06",
                    "2025-01-13",
                    "2025-01-13",
                    "2025-01-06",
                    None,
                    "2025-01-13",
                    "2025-01-06",
                    "2025-01-13",
                ],
            ),
            cols.unit_spend: [12.0, 8.0, 6.0, 4.0, 5.0, 10.0, 3.0, 2.0, 1.0],
        },
    )


class TestTotalPointsOfDistribution:
    """TDP: the sum of each item's weighted distribution, in points."""

    @pytest.mark.parametrize(
        ("frame", "kwargs", "expected"),
        [
            (BRAND_PRODUCTS, {}, {"tdp": [230.0]}),
            (
                # Store ACV 10=20, 20=20, 30=10.
                {
                    cols.store_id: [10, 20, 10, 20, 30],
                    cols.product_id: [501, 501, 601, 601, 601],
                    "brand_name": ["Heinz", "Heinz", "Kraft", "Kraft", "Kraft"],
                    cols.unit_spend: [10.0, 10.0, 10.0, 10.0, 10.0],
                },
                {"group_col": "brand_name"},
                {"brand_name": ["Heinz", "Kraft"], "tdp": [80.0, 100.0]},
            ),
            # 501 holds 24 of 30 Beverages spend (80 points), 502 the other 6 (20 points).
            (
                BEVERAGE_PRODUCTS,
                {"group_col": CATEGORY_COL, "category_col": CATEGORY_COL},
                {CATEGORY_COL: ["Beverages"], "tdp_cwd": [100.0]},
            ),
        ],
        ids=["acv_ungrouped", "acv_by_brand_sums_own_products", "cwd_by_category"],
    )
    def test_sums_item_distribution_in_points(self, frame, kwargs, expected):
        """Each item adds 0-100 points, weighted by store ACV or, for the CWD column, by category spend."""
        group_cols = [kwargs["group_col"]] if "group_col" in kwargs else []
        result = ItemDistributionMetrics(pd.DataFrame(frame), **kwargs).df
        expected = pd.DataFrame(expected)
        assert_frame_equal(_select(result, group_cols, list(expected.columns[len(group_cols) :])), expected)

    def test_explicit_store_acv_is_taken_once_per_store(self, brand_products):
        """Yearly ACV 10=1.0M, 20=0.5M, 30=0.5M: 501 in {10, 20} is 75 points, 502 everywhere 100, 503 in {10} 50."""
        df = brand_products.assign(store_acv=brand_products[cols.store_id].map({10: 1e6, 20: 5e5, 30: 5e5}))
        result = ItemDistributionMetrics(df, store_acv_col="store_acv").df
        assert_frame_equal(
            result[["tdp", "avg_items_per_store"]], pd.DataFrame({"tdp": [225.0], "avg_items_per_store": [2.25]})
        )

    @pytest.mark.parametrize("spend_type", ["float64", "int64", "decimal(38, 2)"])
    def test_ratios_are_float_for_any_spend_type(self, spend_type):
        """Integer and decimal spend give the same float results as float spend."""
        table = ibis.memtable(pd.DataFrame(BRAND_PRODUCTS)).cast({cols.unit_spend: spend_type})
        result = ItemDistributionMetrics(table).df
        expected = pd.DataFrame({"tdp": [230.0], "avg_items_per_store": [2.3], "sales_per_tdp": [100.0 / 230.0]})
        assert_frame_equal(result[list(expected.columns)], expected)

    def test_returns_and_zero_value_lines_add_no_distribution(self):
        """Store ACV 101=8.48, 102=7.01, 103=5.00: 501 sells only in 101 (102 returns it, 103 has a zero line)."""
        df = pd.DataFrame(
            {
                cols.store_id: [101, 101, 102, 102, 103, 103],
                cols.product_id: [501, 502, 501, 502, 501, 502],
                cols.unit_qty: [2, 1, -1, 4, 0, 2],
                cols.unit_spend: [5.98, 2.50, -2.99, 10.00, 0.0, 5.00],
            },
        )
        result = ItemDistributionMetrics(df).df
        expected = pd.DataFrame({"tdp": [(8.48 / 20.49 + 1.0) * 100], "avg_items_per_store": [8.48 / 20.49 + 1.0]})
        assert_frame_equal(result[["tdp", "avg_items_per_store"]], expected)

    def test_line_without_spend_adds_no_distribution(self):
        """Store 102's only 501 line has a unit but no spend, so 501 is in store 101 alone: 100 of 150 ACV."""
        df = pd.DataFrame(
            {
                cols.store_id: [101, 102, 102],
                cols.product_id: [501, 501, 502],
                cols.unit_qty: [1, 1, 1],
                cols.unit_spend: [100.0, None, 50.0],
            },
        )
        result = ItemDistributionMetrics(df, group_col=cols.product_id).df
        expected = pd.DataFrame({cols.product_id: [501, 502], "tdp": [100 / 150 * 100, 50 / 150 * 100]})
        assert_frame_equal(_select(result, [cols.product_id], ["tdp"]), expected)


class TestAvgItemsPerStore:
    """TDP over the group's own weighted distribution."""

    @pytest.mark.parametrize(
        ("frame", "group_col", "expected"),
        [
            (
                {
                    cols.store_id: [10, 20, 10, 20, 30, 10],
                    cols.product_id: [501, 501, 502, 502, 502, 503],
                    cols.unit_spend: [10.0, 10.0, 10.0, 20.0, 20.0, 30.0],
                },
                None,
                {"avg_items_per_store": [2.3]},
            ),
            (
                {cols.store_id: [10, 20, 30], cols.product_id: [501, 501, 501], cols.unit_spend: [10.0, 10.0, 10.0]},
                None,
                {"avg_items_per_store": [1.0]},
            ),
            (
                {
                    cols.store_id: [10, 20, 10, 20, 30, 40, 50],
                    cols.product_id: [501, 501, 502, 502, 502, 601, 601],
                    "brand_name": ["Heinz", "Heinz", "Heinz", "Heinz", "Heinz", "Kraft", "Kraft"],
                    cols.unit_spend: [10.0, 10.0, 40.0, 20.0, 20.0, 7.0, 7.0],
                },
                "brand_name",
                {"brand_name": ["Heinz", "Kraft"], "avg_items_per_store": [1.8, 1.0]},
            ),
        ],
        ids=["three_products", "single_product", "by_brand_in_disjoint_stores"],
    )
    def test_acv(self, frame, group_col, expected):
        """ACV-weighted items per selling store."""
        group_cols = [group_col] if group_col is not None else []
        result = ItemDistributionMetrics(pd.DataFrame(frame), group_col=group_col).df
        assert_frame_equal(_select(result, group_cols, ["avg_items_per_store"]), pd.DataFrame(expected))

    @pytest.mark.parametrize(
        ("frame", "expected"),
        [
            (BEVERAGE_PRODUCTS, {CATEGORY_COL: ["Beverages"], "tdp_cwd": [100.0], "avg_items_per_store_cwd": [1.0]}),
            (
                SAUCES_AND_SNACKS,
                {CATEGORY_COL: ["Sauces", "Snacks"], "tdp_cwd": [150.0, 175.0], "avg_items_per_store_cwd": [1.5, 1.75]},
            ),
        ],
        ids=["items_in_disjoint_stores", "store_weights_per_category"],
    )
    def test_cwd(self, frame, expected):
        """``tdp_cwd`` over the CWD points of the category's selling stores, each weighted by its own category spend."""
        result = ItemDistributionMetrics(pd.DataFrame(frame), group_col=CATEGORY_COL, category_col=CATEGORY_COL).df
        assert_frame_equal(
            _select(result, [CATEGORY_COL], ["tdp_cwd", "avg_items_per_store_cwd"]), pd.DataFrame(expected)
        )


class TestAvgWeeklyItems:
    """Items per store formed each week and averaged over the group's weeks."""

    @pytest.mark.parametrize(
        ("frame", "expected_value"),
        [
            (
                {
                    cols.store_id: [10, 20, 10, 20, 30, 10, 10, 10, 20],
                    cols.product_id: [501, 501, 502, 502, 502, 503, 501, 502, 502],
                    cols.transaction_date: pd.to_datetime(["2025-01-06"] * 6 + ["2025-01-13"] * 3),
                    cols.unit_spend: [20.0, 30.0, 15.0, 0.0, 20.0, 15.0, 0.0, 0.0, 0.0],
                },
                # Week 1: 501 in {10, 20}, 502 in {10, 30}, 503 in {10}: 200 points over 100 = 2.0. Week 2 has only
                # lines without spend, so no store sells and it leaves the average.
                2.0,
            ),
            (
                {
                    cols.store_id: [10, 20, 10, 20],
                    cols.product_id: [501, 501, 501, 501],
                    cols.transaction_date: pd.to_datetime(["2025-01-06", "2025-01-06", "2025-01-13", "2025-01-13"]),
                    cols.unit_spend: [10.0, 10.0, 10.0, 10.0],
                },
                1.0,
            ),
        ],
        ids=["two_weeks", "single_product"],
    )
    def test_acv(self, frame, expected_value):
        """Store weights stay full-period; only the selling stores change by week."""
        result = ItemDistributionMetrics(pd.DataFrame(frame), period="W").df
        assert_frame_equal(result[["avg_weekly_items"]], pd.DataFrame({"avg_weekly_items": [expected_value]}))


class TestItemsMoved:
    """Items moved: the group's weekly summed item distribution, averaged over every week in the period."""

    @pytest.mark.parametrize(
        ("dates", "expected_value"),
        [(["2025-01-06"] * 4, 1.0), (["2025-01-06"] * 2 + ["2025-01-20"] * 2, 2 / 3)],
        ids=["one_week", "middle_week_without_rows"],
    )
    def test_averages_weekly_summed_distribution(self, dates, expected_value):
        """501 sells in store 101 and 502 in store 102, each holding half the store weight, in each dated week."""
        df = pd.DataFrame(
            {
                cols.store_id: [101, 102, 101, 102],
                cols.product_id: [501, 502, 501, 502],
                cols.transaction_date: pd.to_datetime(dates),
                cols.unit_qty: [100, 100, 100, 100],
                cols.unit_spend: [100.0, 100.0, 100.0, 100.0],
            },
        )
        result = ItemDistributionMetrics(df, period="W").df
        assert_frame_equal(result[["items_moved"]], pd.DataFrame({"items_moved": [expected_value]}))


class TestSalesPerTdp:
    """Sales per total distribution point."""

    def test_by_brand(self):
        """Each brand's sales over its own TDP. Store ACV 10=160, 20=130, 30=40."""
        df = pd.DataFrame(
            {
                cols.store_id: [10, 10, 20, 20, 30],
                cols.product_id: [501, 502, 501, 503, 503],
                "brand_name": ["Heinz", "Heinz", "Heinz", "Kraft", "Kraft"],
                cols.unit_spend: [100.0, 60.0, 80.0, 50.0, 40.0],
            },
        )
        total_acv = 160.0 + 130.0 + 40.0
        tdp_heinz = (160.0 + 130.0) / total_acv * 100 + 160.0 / total_acv * 100
        tdp_kraft = (130.0 + 40.0) / total_acv * 100
        result = ItemDistributionMetrics(df, group_col="brand_name").df
        expected = pd.DataFrame(
            {"brand_name": ["Heinz", "Kraft"], "sales_per_tdp": [240.0 / tdp_heinz, 90.0 / tdp_kraft]}
        )
        assert_frame_equal(_select(result, ["brand_name"], ["sales_per_tdp"]), expected)

    def test_single_product_in_every_store(self):
        """One product in every store has 100 points, so 300 of sales is 3.0 per point."""
        df = pd.DataFrame(
            {
                cols.store_id: [10, 20, 30],
                cols.product_id: [501, 501, 501],
                "brand_name": ["Heinz", "Heinz", "Heinz"],
                cols.unit_spend: [100.0, 150.0, 50.0],
            },
        )
        result = ItemDistributionMetrics(df, group_col="brand_name").df
        assert_frame_equal(result[["sales_per_tdp"]], pd.DataFrame({"sales_per_tdp": [3.0]}))

    @pytest.mark.parametrize(
        ("snacks_only", "group_cols", "kwargs", "metric_col", "expected"),
        [
            (
                False,
                ["brand_name", CATEGORY_COL],
                {"category_col": CATEGORY_COL},
                "sales_per_tdp_cwd",
                {
                    "brand_name": ["Pringles", "Tropicana", "Walkers"],
                    CATEGORY_COL: ["Snacks", "Beverages", "Snacks"],
                    "value": [1.8846153846153846, 2.0, 2.5344827586206895],
                },
            ),
            (
                True,
                ["brand_name"],
                {},
                "sales_per_tdp",
                {"brand_name": ["Pringles", "Walkers"], "value": [1.8846153846153846, 2.5344827586206895]},
            ),
        ],
        ids=["cwd_column", "filter_to_category_then_acv"],
    )
    def test_sales_per_tdp_cwd_matches_filter_first(self, snacks_only, group_cols, kwargs, metric_col, expected):
        """Pringles sells 140 in stores holding 260 of the 350 Snacks spend: 140 per 74.29 points is 1.8846."""
        df = pd.DataFrame(
            {
                cols.store_id: [10, 10, 20, 20, 30],
                cols.product_id: [501, 502, 501, 503, 502],
                "brand_name": ["Walkers", "Pringles", "Walkers", "Tropicana", "Pringles"],
                CATEGORY_COL: ["Snacks", "Snacks", "Snacks", "Beverages", "Snacks"],
                cols.unit_spend: [120.0, 80.0, 90.0, 200.0, 60.0],
            },
        )
        df = df[df[CATEGORY_COL] == "Snacks"] if snacks_only else df
        result = ItemDistributionMetrics(df, group_col=group_cols, **kwargs).df
        expected = pd.DataFrame(expected).rename(columns={"value": metric_col})
        assert_frame_equal(_select(result, group_cols, [metric_col]), expected)


class TestGeography:
    """With ``geography_cols``, the store weight and category totals cover only the group's geography."""

    @pytest.mark.parametrize(
        ("geography_cols", "expected"),
        [
            (
                "region",
                {
                    "region": ["North", "South"],
                    CATEGORY_COL: ["Sauces", "Sauces"],
                    "tdp": [150.0, 100.0],
                    "tdp_cwd": [150.0, 100.0],
                    "avg_items_per_store": [1.5, 1.0],
                    "sales_per_tdp": [200 / 150, 8.0],
                },
            ),
            (
                None,
                {
                    "region": ["North", "South"],
                    CATEGORY_COL: ["Sauces", "Sauces"],
                    "tdp": [30.0, 80.0],
                    "tdp_cwd": [30.0, 80.0],
                    "avg_items_per_store": [1.5, 1.0],
                    "sales_per_tdp": [200 / 30, 10.0],
                },
            ),
        ],
        ids=["within_region", "whole_input"],
    )
    def test_denominators_cover_the_geography(self, north_south_stores, geography_cols, expected):
        """North stores 101 and 102 weigh 100 each and South store 201 800; 501 sells only in 101, 502 everywhere."""
        df = north_south_stores.assign(**{CATEGORY_COL: "Sauces"})
        group_cols = ["region", CATEGORY_COL]
        result = ItemDistributionMetrics(
            df, group_col=group_cols, category_col=CATEGORY_COL, geography_cols=geography_cols
        ).df
        expected = pd.DataFrame(expected)
        assert_frame_equal(_select(result, group_cols, list(expected.columns[2:])), expected)


class TestNullsOverlapsAndZeroDenominators:
    """NULL stores and dates, groups overlapping the category or store column, and zero denominators.

    A group whose only stores are NULL has a row, with zero distribution and NaN for the ratios over it.
    """

    @pytest.mark.parametrize(
        ("group_col", "expected"),
        [
            (
                CATEGORY_COL,
                {
                    CATEGORY_COL: ["Sauces", "Snacks", None],
                    "tdp": [180.0, 22.5, 25.0],
                    "tdp_cwd": [(1 + 42 / 27) * 100, 100.0, 100.0],
                    "avg_items_per_store": [2.4, 1.0, 1.0],
                    "avg_items_per_store_cwd": [1 + 42 / 27, 1.0, 1.0],
                    "sales_per_tdp": [31 / 180, 10 / 22.5, 10 / 25],
                    "sales_per_tdp_cwd": [31 / ((1 + 42 / 27) * 100), 0.1, 0.1],
                },
            ),
            (
                ["brand_name", CATEGORY_COL],
                {
                    "brand_name": ["Heinz", "Kraft", "Kraft", None, None],
                    CATEGORY_COL: ["Sauces", "Sauces", None, "Sauces", "Snacks"],
                    "tdp": [75.0, 52.5, 25.0, 52.5, 22.5],
                    "tdp_cwd": [100.0, 21 / 27 * 100, 100.0, 21 / 27 * 100, 100.0],
                    "avg_items_per_store": [1.0, 1.0, 1.0, 1.0, 1.0],
                    "avg_items_per_store_cwd": [1.0, 1.0, 1.0, 1.0, 1.0],
                    "sales_per_tdp": [22 / 75, 8 / 52.5, 10 / 25, 1 / 52.5, 10 / 22.5],
                    "sales_per_tdp_cwd": [0.22, 8 / (21 / 27 * 100), 0.1, 1 / (21 / 27 * 100), 0.1],
                },
            ),
            (
                # The NULL-store groups have no selling store in categories with known spend: zero CWD points.
                [cols.store_id, CATEGORY_COL],
                {
                    cols.store_id: [10.0, 20.0, 20.0, 30.0, NAN, NAN],
                    CATEGORY_COL: ["Sauces", "Sauces", "Snacks", None, "Sauces", "Snacks"],
                    "tdp": [157.5, 22.5, 22.5, 25.0, 0.0, 0.0],
                    "tdp_cwd": [63 / 27 * 100, 6 / 27 * 100, 100.0, 100.0, 0.0, 0.0],
                    "avg_items_per_store": [3.0, 1.0, 1.0, 1.0, NAN, NAN],
                    "avg_items_per_store_cwd": [3.0, 1.0, 1.0, 1.0, NAN, NAN],
                    "sales_per_tdp": [21 / 157.5, 6 / 22.5, 3 / 22.5, 0.4, NAN, NAN],
                    "sales_per_tdp_cwd": [21 / (63 / 27 * 100), 6 / (6 / 27 * 100), 0.03, 0.1, NAN, NAN],
                },
            ),
        ],
        ids=["category", "brand_and_category", "store_and_category"],
    )
    def test_full_period_columns(self, null_store_rows, group_col, expected):
        """NULL-store rows count only toward sales: known stores hold ACV 40 of 51, Sauces 27, Snacks 3."""
        group_cols = [group_col] if isinstance(group_col, str) else group_col
        result = ItemDistributionMetrics(null_store_rows, group_col=group_col, category_col=CATEGORY_COL).df
        assert_frame_equal(_select(result, group_cols, FULL_PERIOD_COLS), pd.DataFrame(expected))

    def test_group_without_a_selling_store_has_zero_distribution(self):
        """502 has rows but no selling store: it adds 0.0 points and every ratio over them is NaN."""
        group_cols = [cols.product_id, CATEGORY_COL]
        result = ItemDistributionMetrics(
            pd.DataFrame(UNSOLD_PRODUCT), group_col=group_cols, category_col=CATEGORY_COL
        ).df
        expected = pd.DataFrame(
            {
                cols.product_id: [501, 502],
                CATEGORY_COL: ["Sauces", "Sauces"],
                "tdp": [100.0, 0.0],
                "tdp_cwd": [100.0, 0.0],
                "avg_items_per_store": [1.0, NAN],
                "avg_items_per_store_cwd": [1.0, NAN],
                "sales_per_tdp": [15.98 / 100, NAN],
                "sales_per_tdp_cwd": [15.98 / 100, NAN],
            },
        )
        assert_frame_equal(_select(result, group_cols, FULL_PERIOD_COLS), expected)

    def test_null_store_spend_leaves_the_store_weights(self):
        """Store 101 sells 90 of item 501 and an unknown store 10 of 502: 501 holds all known ACV, 502 none."""
        df = pd.DataFrame(
            {
                cols.store_id: [101.0, None],
                cols.product_id: [501, 502],
                cols.unit_spend: [90.0, 10.0],
            },
        )
        result = ItemDistributionMetrics(df).df
        assert_frame_equal(result[["tdp", "sales_per_tdp"]], pd.DataFrame({"tdp": [100.0], "sales_per_tdp": [1.0]}))

    @pytest.mark.parametrize(
        ("group_col", "expected"),
        [
            (
                ["brand_name", CATEGORY_COL],
                {
                    "brand_name": ["Heinz", "Kraft", None, None],
                    CATEGORY_COL: ["Sauces", "Sauces", "Sauces", "Snacks"],
                    "avg_weekly_items": [1.0, 1.0, 1.0, 1.0],
                    "avg_weekly_items_cwd": [1.0, 1.0, 1.0, 1.0],
                    "items_moved": [0.5, 0.35, 0.35, 0.15],
                },
            ),
            (
                CATEGORY_COL,
                {
                    CATEGORY_COL: ["Sauces", "Snacks"],
                    "avg_weekly_items": [1.5, 1.0],
                    "avg_weekly_items_cwd": [1.5, 1.0],
                    "items_moved": [1.2, 0.15],
                },
            ),
            (
                [cols.store_id, CATEGORY_COL],
                {
                    cols.store_id: [10.0, 20.0, 20.0, NAN, NAN],
                    CATEGORY_COL: ["Sauces", "Sauces", "Snacks", "Sauces", "Snacks"],
                    "avg_weekly_items": [1.5, 1.0, 1.0, NAN, NAN],
                    "avg_weekly_items_cwd": [1.5, 1.0, 1.0, NAN, NAN],
                    "items_moved": [1.05, 0.15, 0.15, 0.0, 0.0],
                },
            ),
        ],
        ids=["brand_and_category", "category", "store_and_category"],
    )
    def test_weekly_columns(self, null_store_rows, group_col, expected):
        """Undated rows are dropped (store 30 and the NULL category with them); NULL-store rows count in no week."""
        group_cols = [group_col] if isinstance(group_col, str) else group_col
        result = ItemDistributionMetrics(
            null_store_rows,
            group_col=group_col,
            category_col=CATEGORY_COL,
            period="W",
        ).df
        assert_frame_equal(_select(result, group_cols, WEEKLY_COLS), pd.DataFrame(expected))

    @pytest.mark.parametrize(
        ("period", "metric_cols"),
        [(None, FULL_PERIOD_COLS), ("W", WEEKLY_COLS)],
        ids=["full_period", "weekly"],
    )
    def test_zero_spend_is_nan(self, period, metric_cols):
        """Zero ACV and zero category spend give NaN; a brand sold only without a store is NaN too."""
        df = pd.DataFrame(
            {
                cols.store_id: [10, 20, None],
                cols.product_id: [501, 502, 503],
                "brand_name": ["Heinz", "Kraft", "Branston"],
                CATEGORY_COL: ["Sauces", "Sauces", "Pickles"],
                cols.transaction_date: pd.to_datetime(["2025-01-06"] * 3),
                cols.unit_spend: [0.0, 0.0, 0.0],
            },
        )
        group_cols = ["brand_name", CATEGORY_COL]
        result = ItemDistributionMetrics(df, group_col=group_cols, category_col=CATEGORY_COL, period=period).df
        expected = pd.DataFrame(
            {
                "brand_name": ["Branston", "Heinz", "Kraft"],
                CATEGORY_COL: ["Pickles", "Sauces", "Sauces"],
                **{col: [NAN] * 3 for col in metric_cols},
            },
        )
        assert_frame_equal(_select(result, group_cols, metric_cols), expected)


class TestShape:
    """Output columns, empty input and the one-read guarantee."""

    @pytest.mark.parametrize(
        ("kwargs", "expected_columns"),
        [
            ({"group_col": "brand_name"}, ["brand_name", "tdp", "avg_items_per_store", "sales_per_tdp"]),
            (
                {"group_col": ["brand_name", CATEGORY_COL], "category_col": CATEGORY_COL},
                [
                    "brand_name",
                    CATEGORY_COL,
                    "tdp",
                    "tdp_cwd",
                    "avg_items_per_store",
                    "avg_items_per_store_cwd",
                    "sales_per_tdp",
                    "sales_per_tdp_cwd",
                ],
            ),
            ({"group_col": "brand_name", "period": "W"}, ["brand_name", "avg_weekly_items", "items_moved"]),
            (
                {"group_col": ["brand_name", CATEGORY_COL], "category_col": CATEGORY_COL, "period": "W"},
                ["brand_name", CATEGORY_COL, "avg_weekly_items", "avg_weekly_items_cwd", "items_moved"],
            ),
        ],
        ids=["minimum", "category", "weekly", "weekly_category"],
    )
    def test_columns_follow_arguments(self, null_store_rows, kwargs, expected_columns):
        """CWD columns need a category; ``period`` swaps the full-period columns for the weekly ones."""
        assert list(ItemDistributionMetrics(null_store_rows, **kwargs).table.columns) == expected_columns

    def test_custom_product_col(self):
        """Items can be defined by another column, here brand within category."""
        df = pd.DataFrame(
            {
                cols.store_id: [10, 20, 10, 30],
                "brand_name": ["Heinz", "Heinz", "Kraft", "Kraft"],
                CATEGORY_COL: ["Sauces"] * 4,
                cols.unit_spend: [10.0, 10.0, 10.0, 20.0],
            },
        )
        # Store ACV 10=20, 20=10, 30=20 of 50: Heinz 60 points, Kraft 80; the category is in every store.
        result = ItemDistributionMetrics(df, group_col=CATEGORY_COL, product_col="brand_name").df
        expected = pd.DataFrame({CATEGORY_COL: ["Sauces"], "tdp": [140.0], "avg_items_per_store": [1.4]})
        assert_frame_equal(_select(result, [CATEGORY_COL], ["tdp", "avg_items_per_store"]), expected)

    def test_empty_grouped_input_gives_no_rows(self):
        """An empty table grouped by brand gives an empty frame with float metric columns."""
        df = pd.DataFrame(
            {
                cols.store_id: pd.Series([], dtype="int64"),
                cols.product_id: pd.Series([], dtype="int64"),
                "brand_name": pd.Series([], dtype="object"),
                cols.unit_spend: pd.Series([], dtype="float64"),
            },
        )
        result = ItemDistributionMetrics(df, group_col="brand_name").df
        expected = pd.DataFrame(
            {
                "brand_name": pd.Series([], dtype="object"),
                "tdp": pd.Series([], dtype="float64"),
                "avg_items_per_store": pd.Series([], dtype="float64"),
                "sales_per_tdp": pd.Series([], dtype="float64"),
            },
        )
        assert_frame_equal(result, expected)

    @pytest.mark.parametrize("input_type", ["pandas", "ibis"])
    def test_accepts_pandas_and_ibis(self, brand_products, input_type):
        """Pandas and ibis inputs give the same TDP."""
        df = ibis.memtable(brand_products) if input_type == "ibis" else brand_products
        result = ItemDistributionMetrics(df).df
        assert_frame_equal(result[["tdp"]], pd.DataFrame({"tdp": [230.0]}))

    @pytest.mark.parametrize("period", [None, "W"], ids=["full_period", "weekly"])
    def test_reads_the_table_once(self, null_store_rows, count_table_reads, period):
        """Every optional argument supplied, the query still reads the transactions once."""
        metric = ItemDistributionMetrics(
            null_store_rows,
            group_col=["brand_name", CATEGORY_COL],
            product_col=cols.product_id,
            category_col=CATEGORY_COL,
            period=period,
            geography_cols="brand_name",
            store_acv_col=cols.unit_spend,
        )
        assert count_table_reads(metric.table) == 1

    @pytest.mark.parametrize("period", [None, "W"], ids=["full_period", "weekly"])
    def test_sql_server_select_has_no_boolean_columns(
        self, null_store_rows, distribution_boolean_select_aliases, period
    ):
        """SQL Server has no boolean select-list values, so no flag may be a bare predicate."""
        metric = ItemDistributionMetrics(
            null_store_rows,
            group_col=["brand_name", CATEGORY_COL],
            product_col=cols.product_id,
            category_col=CATEGORY_COL,
            period=period,
            geography_cols="brand_name",
            store_acv_col=cols.unit_spend,
        )
        assert distribution_boolean_select_aliases(metric.table) == []


class TestValidation:
    """Input validation at the class boundary."""

    @pytest.mark.parametrize(
        ("frame", "kwargs", "error", "match"),
        [
            (
                {cols.product_id: [501, 502], cols.unit_spend: [10.0, 20.0]},
                {},
                ValueError,
                "Input data is missing required columns",
            ),
            (
                {cols.store_id: [10, 20], cols.unit_spend: [10.0, 20.0]},
                {},
                ValueError,
                "Input data is missing required columns",
            ),
            (
                {cols.store_id: [10, 20], cols.product_id: [501, 502], cols.unit_spend: [10.0, 20.0]},
                {"period": "W"},
                ValueError,
                "Input data is missing required columns",
            ),
            (
                {cols.store_id: [10, 20], cols.product_id: [501, 502], cols.unit_spend: [10.0, 20.0]},
                {"category_col": CATEGORY_COL},
                ValueError,
                "category_col references columns not present in the data",
            ),
            (
                {
                    cols.store_id: [10, 20],
                    cols.product_id: [501, 502],
                    CATEGORY_COL: ["Sauces", "Snacks"],
                    "brand_name": ["Heinz", "Walkers"],
                    cols.unit_spend: [10.0, 20.0],
                },
                {"category_col": [CATEGORY_COL, "brand_name"]},
                TypeError,
                "category_col must be a single column name",
            ),
            (
                {
                    cols.store_id: [10, 20],
                    cols.product_id: [501, 502],
                    cols.transaction_date: pd.to_datetime(["2025-01-06", "2025-01-13"]),
                    cols.unit_spend: [10.0, 20.0],
                },
                {"period": "M"},
                ValueError,
                "period must be one of",
            ),
            (
                {
                    cols.store_id: [10, 20],
                    cols.product_id: [501, 502],
                    cols.transaction_date: pd.to_datetime(["2025-01-06", "2025-01-13"]),
                    cols.unit_spend: [10.0, 20.0],
                },
                {"period": 7},
                TypeError,
                "period must be a string",
            ),
            (
                {
                    cols.store_id: [10, 20],
                    cols.product_id: [501, 502],
                    cols.transaction_date: ["2025-01-06", "2025-01-13"],
                    cols.unit_spend: [10.0, 20.0],
                },
                {"period": "W"},
                TypeError,
                "must be a date or datetime type",
            ),
            (
                {
                    cols.store_id: [10, 20],
                    cols.product_id: [501, 502],
                    cols.transaction_date: pd.to_datetime(["2025-01-06", "2025-01-13"]).tz_localize("Europe/London"),
                    cols.unit_spend: [10.0, 20.0],
                },
                {"period": "W"},
                ValueError,
                "timezone-aware",
            ),
            (
                {
                    cols.store_id: [10, 20],
                    cols.product_id: [501, 502],
                    "region": ["North", "South"],
                    cols.unit_spend: [10.0, 20.0],
                },
                {"group_col": cols.store_id, "geography_cols": "region"},
                ValueError,
                "geography_cols column 'region' must also be in group_col",
            ),
            (
                {
                    cols.store_id: [10, 20],
                    cols.product_id: [501, 502],
                    CATEGORY_COL: ["Sauces", "Snacks"],
                    "brand_name": ["Heinz", "Walkers"],
                    cols.unit_spend: [10.0, 20.0],
                },
                {"group_col": "brand_name", "category_col": CATEGORY_COL},
                ValueError,
                f"category_col column '{CATEGORY_COL}' must also be in group_col",
            ),
            (
                {cols.store_id: [10, 20], cols.product_id: [501, 502], cols.unit_spend: [10.0, 20.0]},
                {"store_acv_col": [cols.unit_spend]},
                TypeError,
                "store_acv_col must be a single column name",
            ),
            (
                {
                    cols.store_id: [10, 20],
                    cols.product_id: [501, 502],
                    "store_size": ["Large", "Small"],
                    cols.unit_spend: [10.0, 20.0],
                },
                {"store_acv_col": "store_size"},
                TypeError,
                "store_acv_col must be a numeric column",
            ),
        ],
        ids=[
            "missing_store_id",
            "missing_product_id",
            "missing_date_with_period",
            "missing_category_col",
            "category_col_list",
            "monthly",
            "period_not_a_string",
            "date_column_not_a_date",
            "timezone_aware_date",
            "geography_outside_group",
            "category_outside_group",
            "store_acv_col_list",
            "store_acv_col_text",
        ],
    )
    def test_invalid_input_raises(self, frame, kwargs, error, match):
        """Missing or mistyped columns and arguments raise."""
        with pytest.raises(error, match=match):
            ItemDistributionMetrics(pd.DataFrame(frame), **kwargs)
