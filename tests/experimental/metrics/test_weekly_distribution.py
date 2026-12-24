"""Tests for openretailscience.experimental.metrics.weekly_distribution."""

import ibis
import pandas as pd
import pytest
import sqlglot
from pandas.testing import assert_frame_equal

from openretailscience.experimental.metrics.weekly_distribution import WeeklyDistributionMetrics
from openretailscience.options import ColumnHelper

cols = ColumnHelper()

CATEGORY_COL = "category_0_name"
NAN = float("nan")
# ibis dialect name to the sqlglot dialect that reads it back.
WAREHOUSE_DIALECTS = {
    "mssql": "tsql",
    "databricks": "databricks",
    "snowflake": "snowflake",
    "bigquery": "bigquery",
    "oracle": "oracle",
}
# Store ACV 10=40, 20=90 of 130. Selling stores by week: {10, 20} = 1.0, {10} = 40/130, {20} = 90/130 (store 10's
# line that week has no spend), {20} = 90/130.
FOUR_WEEK_SHARE = (1.0 + 40 / 130 + 90 / 130 + 90 / 130) / 4
FOUR_WEEK_PRODUCT = {
    cols.store_id: [10, 20, 10, 10, 20, 20],
    cols.product_id: [501] * 6,
    cols.transaction_date: pd.to_datetime(
        ["2025-01-06", "2025-01-06", "2025-01-13", "2025-01-20", "2025-01-20", "2025-01-27"],
    ),
    cols.unit_spend: [20.0, 30.0, 20.0, 0.0, 30.0, 30.0],
}
# Store ACV 101=5.98, 102=7.01, all Sauces, one week. Product 502's only line is a return, so no store sells it.
UNSOLD_PRODUCT = {
    cols.store_id: [101, 102, 102],
    cols.product_id: [501, 501, 502],
    CATEGORY_COL: ["Sauces"] * 3,
    cols.transaction_date: pd.to_datetime(["2025-01-06"] * 3),
    cols.unit_qty: [2, 4, -1],
    cols.unit_spend: [5.98, 10.00, -2.99],
}
WEEKLY_COLS = [
    "weeks_in_dist",
    "avg_weekly_share_all_weeks",
    "distribution_weeks",
    "avg_weekly_pct_acv",
    "avg_weekly_share_all_weeks_cwd",
    "distribution_weeks_cwd",
    "avg_weekly_cwd",
]


def _select(result: pd.DataFrame, group_cols: list[str], metric_cols: list[str]) -> pd.DataFrame:
    """Returns the group and metric columns of ``result`` sorted by group, NULL groups last."""
    selected = result[[*group_cols, *metric_cols]]
    if len(group_cols) > 0:
        selected = selected.sort_values(group_cols)
    return selected.reset_index(drop=True)


@pytest.fixture
def four_week_product():
    """Product 501 over four weeks in two stores."""
    return pd.DataFrame(FOUR_WEEK_PRODUCT)


@pytest.fixture
def null_store_rows():
    """Rows with no store, no date, a NULL brand and a NULL category alongside ordinary rows over three weeks."""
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
                    "2025-01-20",
                ],
            ),
            cols.unit_spend: [12.0, 8.0, 6.0, 4.0, 5.0, 10.0, 3.0, 2.0, 1.0],
        },
    )


class TestWeeksInDistribution:
    """Distinct weeks in which the group sold."""

    def test_counts_distinct_weeks_per_product(self):
        """501 sold in three distinct weeks (6 and 7 January share a week), 502 in four."""
        df = pd.DataFrame(
            {
                cols.product_id: [501, 501, 501, 501, 502, 502, 502, 502],
                cols.transaction_date: pd.to_datetime(
                    [
                        "2025-01-06",
                        "2025-01-07",
                        "2025-01-13",
                        "2025-01-27",
                        "2025-01-06",
                        "2025-01-13",
                        "2025-01-20",
                        "2025-01-27",
                    ],
                ),
                cols.store_id: [10, 20, 10, 10, 10, 20, 10, 30],
                cols.unit_spend: [5.99, 3.49, 5.99, 5.99, 4.0, 4.0, 4.0, 4.0],
            },
        )
        result = WeeklyDistributionMetrics(df, group_col=cols.product_id).df
        expected = pd.DataFrame({cols.product_id: [501, 502], "weeks_in_dist": [3, 4]})
        assert_frame_equal(_select(result, [cols.product_id], ["weeks_in_dist"]), expected)

    @pytest.mark.parametrize(
        ("dates", "expected_weeks"),
        [
            (["2025-01-06", "2025-01-13", "2025-01-20", "2025-01-27"], 4),
            (["2025-01-06", "2025-01-07", "2025-01-08"], 1),
        ],
        ids=["four_distinct_weeks", "multiple_transactions_one_week"],
    )
    def test_same_week_transactions_collapse(self, dates, expected_weeks):
        """Transactions in one week count once."""
        df = pd.DataFrame(
            {
                cols.product_id: [501] * len(dates),
                cols.store_id: [10] * len(dates),
                cols.transaction_date: pd.to_datetime(dates),
                cols.unit_spend: [5.99] * len(dates),
            },
        )
        result = WeeklyDistributionMetrics(df, group_col=cols.product_id).df
        expected = pd.DataFrame({cols.product_id: [501], "weeks_in_dist": [expected_weeks]})
        assert_frame_equal(_select(result, [cols.product_id], ["weeks_in_dist"]), expected)

    def test_product_and_brand_group(self):
        """Weeks are counted within each product and brand."""
        df = pd.DataFrame(
            {
                cols.product_id: [501, 501, 601, 601],
                "brand_name": ["Coca-Cola", "Coca-Cola", "Pepsi", "Pepsi"],
                cols.store_id: [10, 10, 10, 20],
                cols.transaction_date: pd.to_datetime(["2025-01-06", "2025-01-13", "2025-01-06", "2025-01-06"]),
                cols.unit_spend: [1.5, 1.5, 2.0, 2.0],
            },
        )
        result = WeeklyDistributionMetrics(df, group_col=[cols.product_id, "brand_name"]).df
        expected = pd.DataFrame(
            {cols.product_id: [501, 601], "brand_name": ["Coca-Cola", "Pepsi"], "weeks_in_dist": [2, 1]},
        )
        assert_frame_equal(_select(result, [cols.product_id, "brand_name"], ["weeks_in_dist"]), expected)

    def test_a_week_with_only_a_return_is_not_in_distribution(self):
        """501 sells in store 101 in week 1; in week 2 its only line is a return in store 102."""
        df = pd.DataFrame(
            {
                cols.store_id: [101, 102, 102],
                cols.product_id: [501, 501, 502],
                cols.transaction_date: pd.to_datetime(["2025-01-06", "2025-01-13", "2025-01-13"]),
                cols.unit_qty: [2, -1, 3],
                cols.unit_spend: [5.98, -2.99, 7.50],
            },
        )
        result = WeeklyDistributionMetrics(df, group_col=cols.product_id).df
        expected = pd.DataFrame(
            {
                cols.product_id: [501, 502],
                "weeks_in_dist": [1, 1],
                "avg_weekly_share_all_weeks": [5.98 / 10.49 / 2, 4.51 / 10.49 / 2],
            },
        )
        assert_frame_equal(
            _select(result, [cols.product_id], ["weeks_in_dist", "avg_weekly_share_all_weeks"]), expected
        )

    def test_a_line_without_spend_is_not_in_distribution(self):
        """Store 102's only 501 line has a unit but no spend, so 501 is in store 101 alone: 100 of 150 ACV."""
        df = pd.DataFrame(
            {
                cols.store_id: [101, 102, 102],
                cols.product_id: [501, 501, 502],
                cols.transaction_date: pd.to_datetime(["2025-01-06"] * 3),
                cols.unit_qty: [1, 1, 1],
                cols.unit_spend: [100.0, None, 50.0],
            },
        )
        result = WeeklyDistributionMetrics(df, group_col=cols.product_id).df
        expected = pd.DataFrame({cols.product_id: [501, 502], "distribution_weeks": [100 / 150, 50 / 150]})
        assert_frame_equal(_select(result, [cols.product_id], ["distribution_weeks"]), expected)


class TestWeeklyShares:
    """Weekly % ACV and % CWD summed over the weeks, averaged over every week and over the weeks in distribution."""

    @pytest.mark.parametrize(
        ("frame", "expected"),
        [
            (
                FOUR_WEEK_PRODUCT,
                {
                    cols.product_id: [501],
                    "avg_weekly_share_all_weeks": [FOUR_WEEK_SHARE],
                    "distribution_weeks": [FOUR_WEEK_SHARE * 4],
                    "avg_weekly_pct_acv": [FOUR_WEEK_SHARE],
                },
            ),
            (
                {
                    cols.store_id: [10, 20],
                    cols.product_id: [501, 501],
                    cols.transaction_date: pd.to_datetime(["2025-01-06", "2025-01-06"]),
                    cols.unit_spend: [40.0, 60.0],
                },
                {
                    cols.product_id: [501],
                    "avg_weekly_share_all_weeks": [1.0],
                    "distribution_weeks": [1.0],
                    "avg_weekly_pct_acv": [1.0],
                },
            ),
            # 501 sells in both stores in weeks 1 and 3; only 999 sells in week 2.
            (
                {
                    cols.store_id: [10, 20, 10, 20, 10, 20],
                    cols.product_id: [501, 501, 999, 999, 501, 501],
                    cols.transaction_date: pd.to_datetime(
                        ["2025-01-06", "2025-01-06", "2025-01-13", "2025-01-13", "2025-01-20", "2025-01-20"],
                    ),
                    cols.unit_spend: [20.0, 30.0, 5.0, 5.0, 20.0, 30.0],
                },
                {
                    cols.product_id: [501, 999],
                    "avg_weekly_share_all_weeks": [2 / 3, 1 / 3],
                    "distribution_weeks": [2.0, 1.0],
                    "avg_weekly_pct_acv": [1.0, 1.0],
                },
            ),
            # Store ACV 101=980, 102=310: 501 sells only in 101, in weeks 1 and 3; 502 sells in 102 every week.
            (
                {
                    cols.store_id: [101, 101, 102, 102, 102],
                    cols.product_id: [501, 501, 502, 502, 502],
                    cols.transaction_date: pd.to_datetime(
                        ["2025-01-06", "2025-01-20", "2025-01-06", "2025-01-13", "2025-01-20"],
                    ),
                    cols.unit_spend: [490.0, 490.0, 100.0, 110.0, 100.0],
                },
                {
                    cols.product_id: [501, 502],
                    "avg_weekly_share_all_weeks": [2 * 980 / 1290 / 3, 310 / 1290],
                    "distribution_weeks": [2 * 980 / 1290, 3 * 310 / 1290],
                    "avg_weekly_pct_acv": [980 / 1290, 310 / 1290],
                },
            ),
            # Store ACV 10=15, 20=20 of 35: weekly presence {10, 20}, {10}, {20}.
            (
                {
                    cols.store_id: [10, 20, 10, 20],
                    cols.product_id: [501, 501, 501, 501],
                    cols.transaction_date: pd.to_datetime(["2025-01-06", "2025-01-06", "2025-01-13", "2025-01-20"]),
                    cols.unit_spend: [10.0, 15.0, 5.0, 5.0],
                },
                {
                    cols.product_id: [501],
                    "avg_weekly_share_all_weeks": [(1.0 + 15.0 / 35.0 + 20.0 / 35.0) / 3],
                    "distribution_weeks": [1.0 + 15.0 / 35.0 + 20.0 / 35.0],
                    "avg_weekly_pct_acv": [(1.0 + 15.0 / 35.0 + 20.0 / 35.0) / 3],
                },
            ),
        ],
        ids=[
            "four_weeks",
            "single_week_in_every_store",
            "week_without_sales_counts_as_zero",
            "absent_middle_week",
            "partial_weeks",
        ],
    )
    def test_acv(self, frame, expected):
        """The weekly % ACV summed, divided by every week in the period, and divided by the weeks in distribution."""
        result = WeeklyDistributionMetrics(pd.DataFrame(frame), group_col=cols.product_id).df
        assert_frame_equal(
            _select(
                result, [cols.product_id], ["avg_weekly_share_all_weeks", "distribution_weeks", "avg_weekly_pct_acv"]
            ),
            pd.DataFrame(expected),
        )

    @pytest.mark.parametrize(
        ("period", "dates"),
        [
            ("day", ["2025-01-06", "2025-01-08"]),
            ("week", ["2025-01-06", "2025-01-22"]),
            ("month", ["2025-01-15", "2025-03-03"]),
            ("quarter", ["2025-02-14", "2025-07-01"]),
            ("year", ["2023-06-30", "2025-01-02"]),
        ],
    )
    def test_period_count_spans_the_calendar(self, period, dates):
        """With no rows in the middle period, every store sells 501 in two of three periods."""
        df = pd.DataFrame(
            {
                cols.store_id: [101, 102, 101, 102],
                cols.product_id: [501] * 4,
                cols.transaction_date: pd.to_datetime([dates[0], dates[0], dates[1], dates[1]]),
                cols.unit_spend: [20.0, 30.0, 20.0, 30.0],
            },
        )
        result = WeeklyDistributionMetrics(df, group_col=cols.product_id, period=period).df
        expected = pd.DataFrame(
            {
                cols.product_id: [501],
                "weeks_in_dist": [2],
                "avg_weekly_share_all_weeks": [2 / 3],
                "distribution_weeks": [2.0],
            }
        )
        assert_frame_equal(
            _select(result, [cols.product_id], ["weeks_in_dist", "avg_weekly_share_all_weeks", "distribution_weeks"]),
            expected,
        )

    def test_explicit_store_acv_is_taken_once_per_store(self):
        """Yearly ACV 101=0.3M over two rows, 102=0.7M over one: 501 sells in 101 in week 1 and in both in week 2."""
        df = pd.DataFrame(
            {
                cols.store_id: [101, 101, 102],
                cols.product_id: [501, 501, 501],
                "store_acv": [3e5, 3e5, 7e5],
                cols.transaction_date: pd.to_datetime(["2025-01-06", "2025-01-13", "2025-01-13"]),
                cols.unit_spend: [10.0, 10.0, 30.0],
            },
        )
        result = WeeklyDistributionMetrics(df, group_col=cols.product_id, store_acv_col="store_acv").df
        expected = pd.DataFrame(
            {
                cols.product_id: [501],
                "avg_weekly_share_all_weeks": [0.65],
                "distribution_weeks": [1.3],
                "avg_weekly_pct_acv": [0.65],
            }
        )
        assert_frame_equal(
            _select(
                result, [cols.product_id], ["avg_weekly_share_all_weeks", "distribution_weeks", "avg_weekly_pct_acv"]
            ),
            expected,
        )

    @pytest.mark.parametrize("spend_type", ["float64", "int64", "decimal(38, 2)"])
    def test_ratios_are_float_for_any_spend_type(self, spend_type):
        """Integer and decimal spend give the same float results as float spend."""
        table = ibis.memtable(pd.DataFrame(FOUR_WEEK_PRODUCT)).cast({cols.unit_spend: spend_type})
        result = WeeklyDistributionMetrics(table, group_col=cols.product_id).df
        expected = pd.DataFrame(
            {
                cols.product_id: [501],
                "weeks_in_dist": [4],
                "avg_weekly_share_all_weeks": [FOUR_WEEK_SHARE],
                "distribution_weeks": [FOUR_WEEK_SHARE * 4],
                "avg_weekly_pct_acv": [FOUR_WEEK_SHARE],
            },
        )
        assert_frame_equal(_select(result, [cols.product_id], list(expected.columns[1:])), expected)

    @pytest.mark.parametrize(
        ("frame", "group_cols", "expected"),
        [
            (
                {
                    cols.store_id: [10, 20, 10],
                    cols.product_id: [501, 501, 501],
                    CATEGORY_COL: ["Frozen", "Frozen", "Frozen"],
                    cols.transaction_date: pd.to_datetime(["2025-01-06", "2025-01-06", "2025-01-13"]),
                    cols.unit_spend: [40.0, 60.0, 0.0],
                },
                [cols.product_id, CATEGORY_COL],
                # Store 10's week-2 line has no spend, so only week 1 is in distribution.
                {
                    cols.product_id: [501],
                    CATEGORY_COL: ["Frozen"],
                    "avg_weekly_share_all_weeks_cwd": [0.5],
                    "distribution_weeks_cwd": [1.0],
                    "avg_weekly_cwd": [1.0],
                },
            ),
            (
                {
                    cols.store_id: [10, 20, 10, 20],
                    cols.product_id: [501, 501, 999, 999],
                    CATEGORY_COL: ["Frozen", "Frozen", "Frozen", "Frozen"],
                    cols.transaction_date: pd.to_datetime(["2025-01-06", "2025-01-06", "2025-01-13", "2025-01-13"]),
                    cols.unit_spend: [15.0, 25.0, 5.0, 5.0],
                },
                [cols.product_id, CATEGORY_COL],
                {
                    cols.product_id: [501, 999],
                    CATEGORY_COL: ["Frozen", "Frozen"],
                    "avg_weekly_share_all_weeks_cwd": [0.5, 0.5],
                    "distribution_weeks_cwd": [1.0, 1.0],
                    "avg_weekly_cwd": [1.0, 1.0],
                },
            ),
            # Store 1 spends 10 on Sauces and 90 on Snacks, store 2 50 on each; Heinz sells Sauces in store 1 only and
            # Snacks in store 2 only.
            (
                {
                    cols.store_id: [1, 1, 2, 2],
                    "brand_name": ["Heinz", "Walkers", "Branston", "Heinz"],
                    CATEGORY_COL: ["Sauces", "Snacks", "Sauces", "Snacks"],
                    cols.transaction_date: pd.to_datetime(["2025-01-06"] * 4),
                    cols.unit_spend: [10.0, 90.0, 50.0, 50.0],
                },
                [CATEGORY_COL, "brand_name"],
                {
                    CATEGORY_COL: ["Sauces", "Sauces", "Snacks", "Snacks"],
                    "brand_name": ["Branston", "Heinz", "Heinz", "Walkers"],
                    "avg_weekly_share_all_weeks_cwd": [50 / 60, 10 / 60, 50 / 140, 90 / 140],
                    "distribution_weeks_cwd": [50 / 60, 10 / 60, 50 / 140, 90 / 140],
                    "avg_weekly_cwd": [50 / 60, 10 / 60, 50 / 140, 90 / 140],
                },
            ),
        ],
        ids=["two_weeks", "absent_one_week", "brand_in_two_categories"],
    )
    def test_cwd(self, frame, group_cols, expected):
        """Category spend weights the stores; a week without the group counts as zero except in the average."""
        result = WeeklyDistributionMetrics(pd.DataFrame(frame), group_col=group_cols, category_col=CATEGORY_COL).df
        assert_frame_equal(
            _select(result, group_cols, ["avg_weekly_share_all_weeks_cwd", "distribution_weeks_cwd", "avg_weekly_cwd"]),
            pd.DataFrame(expected),
        )


class TestGeography:
    """With ``geography_cols``, the store weight and category totals cover only the group's geography."""

    @pytest.mark.parametrize(
        ("geography_cols", "expected"),
        [
            (
                "region",
                {
                    "region": ["North", "North", "South"],
                    cols.product_id: [501, 502, 502],
                    "avg_weekly_share_all_weeks": [0.5, 1.0, 1.0],
                    "distribution_weeks": [0.5, 1.0, 1.0],
                    "avg_weekly_pct_acv": [0.5, 1.0, 1.0],
                    "avg_weekly_share_all_weeks_cwd": [0.5, 1.0, 1.0],
                    "avg_weekly_cwd": [0.5, 1.0, 1.0],
                },
            ),
            (
                None,
                {
                    "region": ["North", "North", "South"],
                    cols.product_id: [501, 502, 502],
                    "avg_weekly_share_all_weeks": [0.1, 0.2, 0.8],
                    "distribution_weeks": [0.1, 0.2, 0.8],
                    "avg_weekly_pct_acv": [0.1, 0.2, 0.8],
                    "avg_weekly_share_all_weeks_cwd": [0.1, 0.2, 0.8],
                    "avg_weekly_cwd": [0.1, 0.2, 0.8],
                },
            ),
        ],
        ids=["within_region", "whole_input"],
    )
    def test_denominators_cover_the_geography(self, north_south_stores, geography_cols, expected):
        """North stores 101 and 102 weigh 100 each and South store 201 800; 501 sells only in 101."""
        df = north_south_stores.assign(**{CATEGORY_COL: "Sauces"})
        result = WeeklyDistributionMetrics(
            df,
            group_col=["region", cols.product_id, CATEGORY_COL],
            category_col=CATEGORY_COL,
            geography_cols=geography_cols,
        ).df
        expected = pd.DataFrame(expected)
        assert_frame_equal(_select(result, ["region", cols.product_id], list(expected.columns[2:])), expected)


class TestNullsOverlapsAndZeroDenominators:
    """NULL stores and dates, groups overlapping the category or store column, and zero denominators.

    A group whose only stores are NULL has a row with zero distribution and NaN for the averages over its weeks.
    """

    @pytest.mark.parametrize(
        ("group_col", "expected"),
        [
            # 503 sells only at a NULL store: no CWD, over the Snacks spend at known stores.
            (
                [cols.product_id, CATEGORY_COL],
                {
                    cols.product_id: [501, 502, 503, 504, 504],
                    CATEGORY_COL: ["Sauces", "Sauces", "Snacks", "Sauces", "Snacks"],
                    "weeks_in_dist": [2, 1, 0, 1, 1],
                    "avg_weekly_share_all_weeks": [30 / 90, 21 / 90, 0.0, 21 / 90, 9 / 90],
                    "distribution_weeks": [1.0, 21 / 30, 0.0, 21 / 30, 9 / 30],
                    "avg_weekly_pct_acv": [30 / 60, 21 / 30, NAN, 21 / 30, 9 / 30],
                    "avg_weekly_share_all_weeks_cwd": [1 / 3, 21 / 81, 0.0, 21 / 81, 1 / 3],
                    "distribution_weeks_cwd": [1.0, 21 / 27, 0.0, 21 / 27, 1.0],
                    "avg_weekly_cwd": [27 / 54, 21 / 27, NAN, 21 / 27, 1.0],
                },
            ),
            (
                CATEGORY_COL,
                {
                    CATEGORY_COL: ["Sauces", "Snacks"],
                    "weeks_in_dist": [3, 1],
                    "avg_weekly_share_all_weeks": [51 / 90, 9 / 90],
                    "distribution_weeks": [51 / 30, 9 / 30],
                    "avg_weekly_pct_acv": [51 / 90, 9 / 30],
                    "avg_weekly_share_all_weeks_cwd": [48 / 81, 1 / 3],
                    "distribution_weeks_cwd": [48 / 27, 1.0],
                    "avg_weekly_cwd": [48 / 81, 1.0],
                },
            ),
            (
                ["brand_name", CATEGORY_COL],
                {
                    "brand_name": ["Heinz", "Kraft", None, None],
                    CATEGORY_COL: ["Sauces", "Sauces", "Sauces", "Snacks"],
                    "weeks_in_dist": [2, 1, 1, 1],
                    "avg_weekly_share_all_weeks": [30 / 90, 21 / 90, 21 / 90, 9 / 90],
                    "distribution_weeks": [1.0, 21 / 30, 21 / 30, 9 / 30],
                    "avg_weekly_pct_acv": [30 / 60, 21 / 30, 21 / 30, 9 / 30],
                    "avg_weekly_share_all_weeks_cwd": [1 / 3, 21 / 81, 21 / 81, 1 / 3],
                    "distribution_weeks_cwd": [1.0, 21 / 27, 21 / 27, 1.0],
                    "avg_weekly_cwd": [27 / 54, 21 / 27, 21 / 27, 1.0],
                },
            ),
            (
                [cols.store_id, CATEGORY_COL],
                {
                    cols.store_id: [10.0, 20.0, 20.0, NAN, NAN],
                    CATEGORY_COL: ["Sauces", "Sauces", "Snacks", "Sauces", "Snacks"],
                    "weeks_in_dist": [2, 1, 1, 0, 0],
                    "avg_weekly_share_all_weeks": [42 / 90, 9 / 90, 9 / 90, 0.0, 0.0],
                    "distribution_weeks": [42 / 30, 9 / 30, 9 / 30, 0.0, 0.0],
                    "avg_weekly_pct_acv": [42 / 60, 9 / 30, 9 / 30, NAN, NAN],
                    "avg_weekly_share_all_weeks_cwd": [42 / 81, 6 / 81, 1 / 3, 0.0, 0.0],
                    "distribution_weeks_cwd": [42 / 27, 6 / 27, 1.0, 0.0, 0.0],
                    "avg_weekly_cwd": [42 / 54, 6 / 27, 1.0, NAN, NAN],
                },
            ),
        ],
        ids=["product", "category", "brand_and_category", "store"],
    )
    def test_null_stores_dates_and_overlapping_groups(self, null_store_rows, group_col, expected):
        """Undated rows are dropped (store 30 and the NULL category with them); NULL-store rows count in no weight."""
        group_cols = [group_col] if isinstance(group_col, str) else group_col
        result = WeeklyDistributionMetrics(null_store_rows, group_col=group_col, category_col=CATEGORY_COL).df
        assert_frame_equal(_select(result, group_cols, WEEKLY_COLS), pd.DataFrame(expected))

    def test_group_without_a_selling_store_has_zero_distribution(self):
        """502 has rows but no selling store: its weekly shares are 0.0 and its average over no weeks is NaN."""
        result = WeeklyDistributionMetrics(
            pd.DataFrame(UNSOLD_PRODUCT), group_col=[cols.product_id, CATEGORY_COL], category_col=CATEGORY_COL
        ).df
        expected = pd.DataFrame(
            {
                cols.product_id: [501, 502],
                "weeks_in_dist": [1, 0],
                "avg_weekly_share_all_weeks": [1.0, 0.0],
                "distribution_weeks": [1.0, 0.0],
                "avg_weekly_pct_acv": [1.0, NAN],
                "avg_weekly_share_all_weeks_cwd": [1.0, 0.0],
                "distribution_weeks_cwd": [1.0, 0.0],
                "avg_weekly_cwd": [1.0, NAN],
            },
        )
        assert_frame_equal(_select(result, [cols.product_id], WEEKLY_COLS), expected)

    def test_undated_rows_are_dropped(self):
        """An undated row adds to no week and no store weight: one dated sale in the only store is full distribution."""
        df = pd.DataFrame(
            {
                cols.store_id: [101, 101],
                cols.product_id: [501, 501],
                cols.transaction_date: pd.to_datetime(["2025-01-06", None]),
                cols.unit_spend: [5.0, 5.0],
            },
        )
        result = WeeklyDistributionMetrics(df, group_col=cols.product_id).df
        expected = pd.DataFrame(
            {cols.product_id: [501], "avg_weekly_share_all_weeks": [1.0], "avg_weekly_pct_acv": [1.0]}
        )
        assert_frame_equal(
            _select(result, [cols.product_id], ["avg_weekly_share_all_weeks", "avg_weekly_pct_acv"]), expected
        )

    def test_null_store_spend_leaves_every_weight(self):
        """Store 101 sells 501 for 100 and an unknown store 502 for 50, both Sauces: 501 is in full distribution."""
        df = pd.DataFrame(
            {
                cols.store_id: [101.0, None],
                cols.product_id: [501, 502],
                CATEGORY_COL: ["Sauces", "Sauces"],
                cols.transaction_date: pd.to_datetime(["2025-01-06", "2025-01-06"]),
                cols.unit_spend: [100.0, 50.0],
            },
        )
        result = WeeklyDistributionMetrics(df, group_col=[cols.product_id, CATEGORY_COL], category_col=CATEGORY_COL).df
        expected = pd.DataFrame(
            {
                cols.product_id: [501, 502],
                "avg_weekly_share_all_weeks": [1.0, 0.0],
                "avg_weekly_share_all_weeks_cwd": [1.0, 0.0],
            }
        )
        assert_frame_equal(
            _select(result, [cols.product_id], ["avg_weekly_share_all_weeks", "avg_weekly_share_all_weeks_cwd"]),
            expected,
        )

    @pytest.mark.parametrize(
        ("dates", "unit_spend", "expected_brands", "expected_weeks"),
        [
            (["2025-01-06", "2025-01-13", None], [0.0, 0.0, 0.0], ["Heinz", "Kraft"], [0, 0]),
            ([None, None, None], [5.0, 7.0, 3.0], [], []),
        ],
        ids=["zero_spend", "no_dates"],
    )
    def test_zero_and_null_denominators(self, dates, unit_spend, expected_brands, expected_weeks):
        """Zero ACV gives NaN rather than a division error; brands with only undated rows have no row."""
        df = pd.DataFrame(
            {
                cols.store_id: [10, 20, None],
                "brand_name": ["Heinz", "Kraft", "Branston"],
                CATEGORY_COL: ["Sauces", "Sauces", "Pickles"],
                cols.transaction_date: pd.to_datetime(dates),
                cols.unit_spend: unit_spend,
            },
        )
        result = WeeklyDistributionMetrics(df, group_col=["brand_name", CATEGORY_COL], category_col=CATEGORY_COL).df
        expected = pd.DataFrame(
            {
                "brand_name": pd.Series(expected_brands, dtype="object"),
                "weeks_in_dist": pd.Series(expected_weeks, dtype="int64"),
                **{col: pd.Series([NAN] * len(expected_brands), dtype="float64") for col in WEEKLY_COLS[1:]},
            },
        )
        assert_frame_equal(_select(result, ["brand_name"], WEEKLY_COLS), expected)

    def test_monthly_period(self, null_store_rows):
        """``period`` sets the bucket that every column counts in."""
        result = WeeklyDistributionMetrics(
            null_store_rows,
            group_col=["brand_name", CATEGORY_COL],
            category_col=CATEGORY_COL,
            period="M",
        ).df
        expected = pd.DataFrame(
            {
                "brand_name": ["Heinz", "Kraft", None, None],
                CATEGORY_COL: ["Sauces", "Sauces", "Sauces", "Snacks"],
                "weeks_in_dist": [1, 1, 1, 1],
                "avg_weekly_share_all_weeks": [1.0, 21 / 30, 21 / 30, 9 / 30],
                "distribution_weeks": [1.0, 21 / 30, 21 / 30, 9 / 30],
                "avg_weekly_pct_acv": [1.0, 21 / 30, 21 / 30, 9 / 30],
                "avg_weekly_share_all_weeks_cwd": [1.0, 21 / 27, 21 / 27, 1.0],
                "distribution_weeks_cwd": [1.0, 21 / 27, 21 / 27, 1.0],
                "avg_weekly_cwd": [1.0, 21 / 27, 21 / 27, 1.0],
            },
        )
        assert_frame_equal(_select(result, ["brand_name", CATEGORY_COL], WEEKLY_COLS), expected)


class TestShape:
    """Output columns, empty input and the one-read guarantee."""

    @pytest.mark.parametrize(
        ("kwargs", "expected_columns"),
        [
            (
                {"group_col": cols.product_id},
                [
                    cols.product_id,
                    "weeks_in_dist",
                    "avg_weekly_share_all_weeks",
                    "distribution_weeks",
                    "avg_weekly_pct_acv",
                ],
            ),
            (
                {"group_col": [cols.product_id, CATEGORY_COL], "category_col": CATEGORY_COL},
                [cols.product_id, CATEGORY_COL, *WEEKLY_COLS],
            ),
        ],
        ids=["minimum", "category"],
    )
    def test_columns_follow_arguments(self, null_store_rows, kwargs, expected_columns):
        """The CWD columns need a category column."""
        assert list(WeeklyDistributionMetrics(null_store_rows, **kwargs).table.columns) == expected_columns

    def test_empty_grouped_input_gives_no_rows(self):
        """An empty table gives an empty frame with an integer week count and float ratios."""
        df = pd.DataFrame(
            {
                cols.store_id: pd.Series([], dtype="int64"),
                cols.product_id: pd.Series([], dtype="int64"),
                cols.transaction_date: pd.Series([], dtype="datetime64[ns]"),
                cols.unit_spend: pd.Series([], dtype="float64"),
            },
        )
        result = WeeklyDistributionMetrics(df, group_col=cols.product_id).df
        expected = pd.DataFrame(
            {
                cols.product_id: pd.Series([], dtype="int64"),
                "weeks_in_dist": pd.Series([], dtype="int64"),
                "avg_weekly_share_all_weeks": pd.Series([], dtype="float64"),
                "distribution_weeks": pd.Series([], dtype="float64"),
                "avg_weekly_pct_acv": pd.Series([], dtype="float64"),
            },
        )
        assert_frame_equal(result, expected)

    def test_empty_ungrouped_input_gives_zero_weeks(self):
        """An empty table, ungrouped, gives one row: zero weeks in distribution and NaN ratios."""
        df = pd.DataFrame(
            {
                cols.store_id: pd.Series([], dtype="int64"),
                cols.transaction_date: pd.Series([], dtype="datetime64[ns]"),
                cols.unit_spend: pd.Series([], dtype="float64"),
            },
        )
        result = WeeklyDistributionMetrics(df).df
        expected = pd.DataFrame(
            {
                "weeks_in_dist": [0],
                "avg_weekly_share_all_weeks": [NAN],
                "distribution_weeks": [NAN],
                "avg_weekly_pct_acv": [NAN],
            }
        )
        assert_frame_equal(result, expected)

    @pytest.mark.parametrize("input_type", ["pandas", "ibis"])
    def test_accepts_pandas_and_ibis(self, four_week_product, input_type):
        """Pandas and ibis inputs give the same values."""
        df = ibis.memtable(four_week_product) if input_type == "ibis" else four_week_product
        result = WeeklyDistributionMetrics(df, group_col=cols.product_id).df
        expected = pd.DataFrame(
            {cols.product_id: [501], "weeks_in_dist": [4], "avg_weekly_share_all_weeks": [FOUR_WEEK_SHARE]}
        )
        assert_frame_equal(
            _select(result, [cols.product_id], ["weeks_in_dist", "avg_weekly_share_all_weeks"]), expected
        )

    def test_reads_the_table_once(self, null_store_rows, count_table_reads):
        """Every optional argument supplied, the query still reads the transactions once."""
        metric = WeeklyDistributionMetrics(
            null_store_rows,
            group_col=["brand_name", cols.product_id, CATEGORY_COL],
            category_col=CATEGORY_COL,
            period="W",
            geography_cols="brand_name",
            store_acv_col=cols.unit_spend,
        )
        assert count_table_reads(metric.table) == 1

    @pytest.mark.parametrize("period", WeeklyDistributionMetrics.VALID_PERIODS)
    @pytest.mark.parametrize(("dialect", "sqlglot_dialect"), WAREHOUSE_DIALECTS.items())
    def test_compiles_for_every_period(self, null_store_rows, dialect, sqlglot_dialect, period):
        """Every period compiles for each warehouse dialect and reads back with every output column.

        Oracle has a date difference in days only.
        """
        metric = WeeklyDistributionMetrics(null_store_rows, group_col=cols.product_id, period=period)
        tree = sqlglot.parse_one(ibis.to_sql(metric.table, dialect=dialect), read=sqlglot_dialect)
        assert tree.named_selects == list(metric.table.columns)

    def test_sql_server_select_has_no_boolean_columns(self, null_store_rows, distribution_boolean_select_aliases):
        """SQL Server has no boolean select-list values, so no flag may be a bare predicate."""
        metric = WeeklyDistributionMetrics(
            null_store_rows,
            group_col=["brand_name", cols.product_id, CATEGORY_COL],
            category_col=CATEGORY_COL,
            period="W",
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
                {cols.store_id: [10, 20], cols.product_id: [501, 501], cols.unit_spend: [40.0, 60.0]},
                {},
                ValueError,
                "Input data is missing required columns",
            ),
            (
                {
                    cols.store_id: [10, 20],
                    cols.transaction_date: pd.to_datetime(["2025-01-06", "2025-01-13"]),
                    cols.unit_spend: [40.0, 60.0],
                },
                {"category_col": CATEGORY_COL},
                ValueError,
                "category_col references columns not present in the data",
            ),
            (
                {
                    cols.store_id: [10, 20],
                    CATEGORY_COL: ["Sauces", "Snacks"],
                    "brand_name": ["Heinz", "Walkers"],
                    cols.transaction_date: pd.to_datetime(["2025-01-06", "2025-01-13"]),
                    cols.unit_spend: [40.0, 60.0],
                },
                {"group_col": "brand_name", "category_col": CATEGORY_COL},
                ValueError,
                f"category_col column '{CATEGORY_COL}' must also be in group_col",
            ),
            (
                {
                    cols.store_id: [10, 20],
                    cols.transaction_date: ["2025-01-06", "2025-01-13"],
                    cols.unit_spend: [40.0, 60.0],
                },
                {},
                TypeError,
                "must be a date or datetime type",
            ),
            (
                {
                    cols.store_id: [10, 20],
                    cols.transaction_date: pd.to_datetime(["2025-01-06", "2025-01-13"]).tz_localize("Europe/London"),
                    cols.unit_spend: [40.0, 60.0],
                },
                {},
                ValueError,
                "timezone-aware",
            ),
            (
                {
                    cols.store_id: [10, 20],
                    CATEGORY_COL: ["Sauces", "Snacks"],
                    "brand_name": ["Heinz", "Walkers"],
                    cols.transaction_date: pd.to_datetime(["2025-01-06", "2025-01-13"]),
                    cols.unit_spend: [40.0, 60.0],
                },
                {"category_col": [CATEGORY_COL, "brand_name"]},
                TypeError,
                "category_col must be a single column name",
            ),
            (
                {
                    cols.store_id: [10, 20],
                    cols.transaction_date: pd.to_datetime(["2025-01-06", "2025-01-13"]),
                    cols.unit_spend: [40.0, 60.0],
                },
                {"period": "X"},
                ValueError,
                "period must be one of",
            ),
            (
                {
                    cols.store_id: [10, 20],
                    cols.transaction_date: pd.to_datetime(["2025-01-06", "2025-01-13"]),
                    cols.unit_spend: [40.0, 60.0],
                },
                {"period": None},
                TypeError,
                "period must be a string",
            ),
            (
                {
                    cols.store_id: [10, 20],
                    "region": ["North", "South"],
                    cols.transaction_date: pd.to_datetime(["2025-01-06", "2025-01-13"]),
                    cols.unit_spend: [40.0, 60.0],
                },
                {"group_col": cols.store_id, "geography_cols": "region"},
                ValueError,
                "geography_cols column 'region' must also be in group_col",
            ),
            (
                {
                    cols.store_id: [10, 20],
                    cols.transaction_date: pd.to_datetime(["2025-01-06", "2025-01-13"]),
                    cols.unit_spend: [40.0, 60.0],
                },
                {"store_acv_col": [cols.unit_spend]},
                TypeError,
                "store_acv_col must be a single column name",
            ),
            (
                {
                    cols.store_id: [10, 20],
                    "store_size": ["Large", "Small"],
                    cols.transaction_date: pd.to_datetime(["2025-01-06", "2025-01-13"]),
                    cols.unit_spend: [40.0, 60.0],
                },
                {"store_acv_col": "store_size"},
                TypeError,
                "store_acv_col must be a numeric column",
            ),
        ],
        ids=[
            "missing_transaction_date",
            "missing_category_col",
            "category_outside_group",
            "string_dates",
            "timezone_aware_dates",
            "category_col_list",
            "unknown_period",
            "period_none",
            "geography_outside_group",
            "store_acv_col_list",
            "store_acv_col_text",
        ],
    )
    def test_invalid_input_raises(self, frame, kwargs, error, match):
        """Missing or mistyped columns and arguments raise."""
        with pytest.raises(error, match=match):
            WeeklyDistributionMetrics(pd.DataFrame(frame), **kwargs)
