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
FULL_PERIOD_COLS = ["tdp", "tdp_cwd", "avg_items_per_store", "avg_items_per_store_cwd", "sales_per_tdp"]
WEEKLY_COLS = ["avg_weekly_items", "avg_weekly_items_cwd"]
# Store ACV 10=50, 20=30, 30=20. 501 in {10, 20} = 80%, 502 in {10, 20, 30} = 100%, 503 in {10} = 50%; the brand is
# in every store.
BRAND_PRODUCTS = {
    cols.store_id: [10, 20, 10, 20, 30, 10],
    cols.product_id: [501, 501, 502, 502, 502, 503],
    "brand_name": ["Heinz"] * 6,
    cols.unit_spend: [10.0, 10.0, 10.0, 20.0, 20.0, 30.0],
}
# 501 in stores 10 and 20, 502 in all three; Beverages spend 10=12, 20=12, 30=6.
BEVERAGE_PRODUCTS = {
    cols.store_id: [10, 20, 10, 20, 30],
    cols.product_id: [501, 501, 502, 502, 502],
    CATEGORY_COL: ["Beverages"] * 5,
    cols.unit_spend: [12.0, 12.0, 0.0, 0.0, 6.0],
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
def beverage_products():
    """Two Beverages products sold in different store sets."""
    return pd.DataFrame(BEVERAGE_PRODUCTS)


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
            # 501 holds 24 of 30 Beverages spend (80 points), 502 all of it (100 points).
            (BEVERAGE_PRODUCTS, {"category_col": CATEGORY_COL}, {"tdp_cwd": [180.0]}),
        ],
        ids=["acv_ungrouped", "acv_by_brand_sums_own_products", "cwd_ungrouped"],
    )
    def test_sums_item_distribution_in_points(self, frame, kwargs, expected):
        """Each item adds 0-100 points, weighted by store ACV or, for the CWD column, by category spend."""
        group_cols = [kwargs["group_col"]] if "group_col" in kwargs else []
        result = ItemDistributionMetrics(pd.DataFrame(frame), **kwargs).df
        expected = pd.DataFrame(expected)
        assert_frame_equal(_select(result, group_cols, list(expected.columns[len(group_cols) :])), expected)

    @pytest.mark.parametrize("spend_type", ["float64", "int64", "decimal(38, 2)"])
    def test_ratios_are_float_for_any_spend_type(self, spend_type):
        """Integer and decimal spend give the same float results as float spend."""
        table = ibis.memtable(pd.DataFrame(BRAND_PRODUCTS)).cast({cols.unit_spend: spend_type})
        result = ItemDistributionMetrics(table).df
        expected = pd.DataFrame({"tdp": [230.0], "avg_items_per_store": [2.3], "sales_per_tdp": [100.0 / 230.0]})
        assert_frame_equal(result[list(expected.columns)], expected)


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

    def test_cwd(self, beverage_products):
        """180 CWD points over a group present in every Beverages store."""
        result = ItemDistributionMetrics(beverage_products, category_col=CATEGORY_COL).df
        expected = pd.DataFrame({"avg_items_per_store_cwd": [1.8]})
        assert_frame_equal(result[["avg_items_per_store_cwd"]], expected)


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
                # Week 1: 230 points over 100 = 2.3. Week 2: 130 points over 80 = 1.625.
                (2.3 + 1.625) / 2,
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

    def test_cwd_variant_is_filter_then_acv(self):
        """Sales per TDP point on the category alone: filter to Snacks, then read the ACV column."""
        df = pd.DataFrame(
            {
                cols.store_id: [10, 10, 20, 20, 30],
                cols.product_id: [501, 502, 501, 503, 502],
                "brand_name": ["Walkers", "Pringles", "Walkers", "Tropicana", "Pringles"],
                CATEGORY_COL: ["Snacks", "Snacks", "Snacks", "Beverages", "Snacks"],
                cols.unit_spend: [120.0, 80.0, 90.0, 200.0, 60.0],
            },
        )
        snacks = df[df[CATEGORY_COL] == "Snacks"]
        result = ItemDistributionMetrics(snacks, group_col="brand_name").df
        expected = pd.DataFrame(
            {
                "brand_name": ["Pringles", "Walkers"],
                "sales_per_tdp": [140.0 / (260.0 / 350.0 * 100), 210.0 / (290.0 / 350.0 * 100)],
            },
        )
        assert_frame_equal(_select(result, ["brand_name"], ["sales_per_tdp"]), expected)


class TestNullsOverlapsAndZeroDenominators:
    """NULL stores and dates, groups overlapping the category or store column, and zero denominators.

    A group whose only stores are NULL has a row, with NaN for the ACV columns.
    """

    @pytest.mark.parametrize(
        ("group_col", "expected"),
        [
            (
                None,
                {
                    "tdp": [178.43137254901958],
                    "tdp_cwd": [321.2195121951219],
                    "avg_items_per_store": [2.275],
                    "avg_items_per_store_cwd": [3.2121951219512193],
                    "sales_per_tdp": [0.28582417582417585],
                },
            ),
            (
                "brand_name",
                {
                    "brand_name": ["Heinz", "Kraft", None],
                    "tdp": [58.82352941176471, 60.78431372549019, 58.82352941176471],
                    "tdp_cwd": [100.0, 75.60975609756098, 145.60975609756096],
                    "avg_items_per_store": [1.0, 1.0, 1.0],
                    "avg_items_per_store_cwd": [1.0, 1.0, 1.9258064516129032],
                    "sales_per_tdp": [0.374, 0.29612903225806453, 0.187],
                },
            ),
            (
                CATEGORY_COL,
                {
                    CATEGORY_COL: ["Sauces", "Snacks", None],
                    "tdp": [141.17647058823528, 17.647058823529413, 19.607843137254903],
                    "tdp_cwd": [235.4838709677419, 170.0, 100.0],
                    "avg_items_per_store": [2.4, 1.0, 1.0],
                    "avg_items_per_store_cwd": [2.354838709677419, 1.7, 1.0],
                    "sales_per_tdp": [0.21958333333333335, 0.5666666666666667, 0.51],
                },
            ),
            (
                ["brand_name", CATEGORY_COL],
                {
                    "brand_name": ["Heinz", "Kraft", "Kraft", None, None],
                    CATEGORY_COL: ["Sauces", "Sauces", None, "Sauces", "Snacks"],
                    "tdp": [
                        58.82352941176471,
                        41.17647058823529,
                        19.607843137254903,
                        41.17647058823529,
                        17.647058823529413,
                    ],
                    "tdp_cwd": [100.0, 67.74193548387096, 100.0, 67.74193548387096, 170.0],
                    "avg_items_per_store": [1.0, 1.0, 1.0, 1.0, 1.0],
                    "avg_items_per_store_cwd": [1.0, 1.0, 1.0, 1.0, 1.7],
                    "sales_per_tdp": [0.374, 0.1942857142857143, 0.51, 0.02428571428571429, 0.5666666666666667],
                },
            ),
            (
                cols.store_id,
                {
                    cols.store_id: [10.0, 20.0, 30.0, NAN],
                    "tdp": [123.52941176470588, 35.294117647058826, 19.607843137254903, NAN],
                    "tdp_cwd": [203.2258064516129, 49.354838709677416, 100.0, 152.9032258064516],
                    "avg_items_per_store": [3.0, 2.0, 1.0, NAN],
                    "avg_items_per_store_cwd": [3.0, 2.2483870967741937, 1.0, 5.699120234604105],
                    "sales_per_tdp": [0.17, 0.255, 0.51, NAN],
                },
            ),
        ],
        ids=["ungrouped", "brand", "category", "brand_and_category", "store"],
    )
    def test_full_period_columns(self, null_store_rows, group_col, expected):
        """NULL stores leave the ACV columns but count as a store for the CWD columns."""
        group_cols = [] if group_col is None else [group_col] if isinstance(group_col, str) else group_col
        result = ItemDistributionMetrics(null_store_rows, group_col=group_col, category_col=CATEGORY_COL).df
        assert_frame_equal(_select(result, group_cols, FULL_PERIOD_COLS), pd.DataFrame(expected))

    @pytest.mark.parametrize(
        ("group_col", "expected"),
        [
            (None, {"avg_weekly_items": [1.4333333333333333], "avg_weekly_items_cwd": [2.04291587602783]}),
            (
                "brand_name",
                {
                    "brand_name": ["Heinz", "Kraft", None],
                    "avg_weekly_items": [1.0, 1.0, 1.0],
                    "avg_weekly_items_cwd": [1.0, 1.0, 1.5],
                },
            ),
            (
                CATEGORY_COL,
                {
                    CATEGORY_COL: ["Sauces", "Snacks", None],
                    "avg_weekly_items": [1.5, 1.0, 1.0],
                    "avg_weekly_items_cwd": [1.5, 1.5, 1.0],
                },
            ),
            (
                cols.store_id,
                {
                    cols.store_id: [10.0, 20.0, 30.0, NAN],
                    "avg_weekly_items": [1.5, 2.0, 1.0, NAN],
                    "avg_weekly_items_cwd": [1.5, 2.2483870967741937, 1.0, 1.5],
                },
            ),
        ],
        ids=["ungrouped", "brand", "category", "store"],
    )
    def test_weekly_columns(self, null_store_rows, group_col, expected):
        """A NULL date is a week of its own; NULL stores count only for the CWD variant."""
        group_cols = [] if group_col is None else [group_col]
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
        result = ItemDistributionMetrics(df, group_col="brand_name", category_col=CATEGORY_COL, period=period).df
        expected = pd.DataFrame(
            {"brand_name": ["Branston", "Heinz", "Kraft"], **{col: [NAN] * 3 for col in metric_cols}}
        )
        assert_frame_equal(_select(result, ["brand_name"], metric_cols), expected)


class TestShape:
    """Output columns, empty input and the one-read guarantee."""

    @pytest.mark.parametrize(
        ("kwargs", "expected_columns"),
        [
            ({"group_col": "brand_name"}, ["brand_name", "tdp", "avg_items_per_store", "sales_per_tdp"]),
            (
                {"group_col": "brand_name", "category_col": CATEGORY_COL},
                ["brand_name", "tdp", "tdp_cwd", "avg_items_per_store", "avg_items_per_store_cwd", "sales_per_tdp"],
            ),
            ({"group_col": "brand_name", "period": "W"}, ["brand_name", "avg_weekly_items"]),
            (
                {"group_col": "brand_name", "category_col": CATEGORY_COL, "period": "W"},
                ["brand_name", "avg_weekly_items", "avg_weekly_items_cwd"],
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
            group_col="brand_name",
            product_col=cols.product_id,
            category_col=CATEGORY_COL,
            period=period,
        )
        assert count_table_reads(metric.table) == 1

    @pytest.mark.parametrize("period", [None, "W"], ids=["full_period", "weekly"])
    def test_sql_server_select_has_no_boolean_columns(
        self, null_store_rows, distribution_boolean_select_aliases, period
    ):
        """SQL Server has no boolean select-list values, so no flag may be a bare predicate."""
        metric = ItemDistributionMetrics(
            null_store_rows,
            group_col="brand_name",
            product_col=cols.product_id,
            category_col=CATEGORY_COL,
            period=period,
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
        ],
    )
    def test_invalid_input_raises(self, frame, kwargs, error, match):
        """Missing or mistyped columns and arguments raise."""
        with pytest.raises(error, match=match):
            ItemDistributionMetrics(pd.DataFrame(frame), **kwargs)
