"""Tests for openretailscience.experimental.metrics.promo_decomposition."""

import ibis
import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pandas.testing import assert_frame_equal

from openretailscience.experimental.metrics.promo_decomposition import MAX_PROMO_FLAGS, PromoDecomposition
from openretailscience.options import ColumnHelper
from strategies import BRAND_COL, long_histories

cols = ColumnHelper()

PROMO_FLAG_COLS = ["feature", "display"]
CONDITION = "promo_condition"
CATEGORY = "category_name"
SIZE = "product_name"
SEGMENT = "customer_segment"
WEEKS = 12
TEN_WEEKS = 10
FEATURE_WEEK = 5
SPEND_DTYPES = ["float64", "int64", "decimal(18, 2)"]
WAREHOUSE_DIALECTS = ["mssql", "databricks", "snowflake", "bigquery", "oracle"]
ADDITIVE_COLS = ["sales", "base_decomposed_sales", "incremental_decomposed_sales"]
ADDITIVITY_RTOL = 1e-9
# Incremental sales can net to zero, where a relative tolerance has nothing to scale by.
ADDITIVITY_ATOL = 1e-6
# A product or store attribute, a column that splits a store-item-week, and one that changes inside a series.
ADDITIVITY_GROUPINGS = [cols.product_id, cols.store_id, BRAND_COL, cols.customer_id, cols.transaction_date]
METRIC_COLS = [
    "sales",
    "base_decomposed_sales",
    "incremental_decomposed_sales",
    "share_of_decomposed_base",
    "pct_base_decomposed_sales_to_total_sales",
    "pct_incremental_decomposed_sales",
]


def _flags(feature_weeks=(), display_weeks=(), n_weeks=WEEKS):
    """Builds 0/1 feature and display columns from the weeks each flag is on."""
    return {
        "feature": [1 if week in feature_weeks else 0 for week in range(n_weeks)],
        "display": [1 if week in display_weeks else 0 for week in range(n_weeks)],
    }


def _spiked(spikes):
    """Returns 12 weeks at 500 with the given {week: spend} overrides."""
    return [spikes.get(week, 500.0) for week in range(WEEKS)]


def _expected(rows, group_cols=()):
    """Builds the expected frame from (condition, *group values, sales, base, group's total sales) rows.

    Incremental is sales - base; the two shares divide by the sum of base, or incremental, over the group's rows.
    """
    frame = pd.DataFrame(rows, columns=[CONDITION, *group_cols, "sales", "base_decomposed_sales", "total_sales"])
    frame = frame.astype({"sales": "float64", "base_decomposed_sales": "float64", "total_sales": "float64"})
    frame["incremental_decomposed_sales"] = frame["sales"] - frame["base_decomposed_sales"]
    groups = frame.groupby([frame[col].fillna("") for col in group_cols] or np.zeros(len(frame)))
    for column, share in [
        ("base_decomposed_sales", "share_of_decomposed_base"),
        ("incremental_decomposed_sales", "pct_incremental_decomposed_sales"),
    ]:
        frame[share] = frame[column] / groups[column].transform("sum")
    frame["pct_base_decomposed_sales_to_total_sales"] = frame["base_decomposed_sales"] / frame["total_sales"]
    return frame[[CONDITION, *group_cols, *METRIC_COLS]]


def _stores_with_feature(baseline_weeks, n_stores, feature_spend):
    """Builds stores selling 100 a week for 10 weeks, store 101 on feature in week 5 at ``feature_spend``."""
    featured = baseline_weeks(
        [feature_spend if week == FEATURE_WEEK else 100.0 for week in range(TEN_WEEKS)],
        store_id=101,
        flags={"feature": [1 if week == FEATURE_WEEK else 0 for week in range(TEN_WEEKS)]},
    )
    others = [
        baseline_weeks([100.0] * TEN_WEEKS, store_id=101 + store, flags={"feature": [0] * TEN_WEEKS})
        for store in range(1, n_stores)
    ]
    return pd.concat([featured, *others], ignore_index=True)


def _sorted(result, by=CONDITION):
    """Orders a result's rows by ``by``, NULL groups last, so it can be compared with an expected frame."""
    return result.sort_values(by).reset_index(drop=True)


@pytest.fixture
def two_promotions(baseline_weeks):
    """One product at 500/week with a feature week (900) and a display week (800)."""
    return baseline_weeks(_spiked({6: 900.0, 9: 800.0}), flags=_flags(feature_weeks={6}, display_weeks={9}))


@pytest.fixture
def two_lines_per_week(baseline_weeks):
    """Flat 500/week; week 5 sells 300 on feature and 400 on display, week 8 sells 350 on each."""
    df = baseline_weeks([500.0] * WEEKS, flags=_flags())
    second_lines = df.iloc[[5, 8]].copy()
    df.loc[5, [cols.unit_spend, "feature"]] = [300.0, 1]
    second_lines.loc[5, [cols.unit_spend, "display"]] = [400.0, 1]
    df.loc[8, [cols.unit_spend, "feature"]] = [350.0, 1]
    second_lines.loc[8, [cols.unit_spend, "display"]] = [350.0, 1]
    return pd.concat([df, second_lines], ignore_index=True)


class TestPromoDecomposition:
    """Sales, base and incremental sales by promotion condition, and their shares."""

    @pytest.mark.parametrize(
        ("spend", "flags", "rows"),
        [
            ([500.0] * WEEKS, _flags(), [("none", 6000.0, 6000.0, 6000.0)]),
            # Weeks 5 and 9 follow a promotion, so the level is 500 from the 8 other weeks; each promoted and
            # post-promotion week's base is 500.
            (
                _spiked({4: 1500.0, 8: 1400.0}),
                _flags(feature_weeks={4}, display_weeks={8}),
                [
                    ("display", 1400.0, 500.0, 7900.0),
                    ("feature", 1500.0, 500.0, 7900.0),
                    ("none", 5000.0, 5000.0, 7900.0),
                ],
            ),
            (
                _spiked({4: 1500.0, 8: 1400.0}),
                _flags(feature_weeks={4, 8}, display_weeks={4}),
                [
                    ("feature", 1400.0, 500.0, 7900.0),
                    ("feature_display", 1500.0, 500.0, 7900.0),
                    ("none", 5000.0, 5000.0, 7900.0),
                ],
            ),
            (
                _spiked({3: 800.0, 6: 900.0, 9: 950.0}),
                _flags(feature_weeks={6, 9}, display_weeks={3}),
                [
                    ("display", 800.0, 500.0, 7150.0),
                    ("feature", 1850.0, 1000.0, 7150.0),
                    ("none", 4500.0, 4500.0, 7150.0),
                ],
            ),
            ([500.0] * WEEKS, _flags(feature_weeks=set(range(WEEKS))), [("feature", 6000.0, np.nan, 6000.0)]),
        ],
        ids=["no_promotion", "feature_and_display", "co_occurring_flags", "week_count_shares", "every_week_promoted"],
    )
    def test_decomposition_by_condition(self, baseline_weeks, spend, flags, rows):
        """Promoted and post-promotion weeks take the level; with no other week the base is NaN, not 0."""
        result = PromoDecomposition(baseline_weeks(spend, flags=flags), promo_flag_cols=PROMO_FLAG_COLS).df
        assert_frame_equal(_sorted(result), _expected(rows))

    def test_lines_of_one_store_item_week_share_its_combined_condition(self, two_lines_per_week):
        """A week with a feature line and a display line is one feature_display cell; weeks 6 and 9 take the level."""
        result = PromoDecomposition(two_lines_per_week, promo_flag_cols=PROMO_FLAG_COLS).df
        expected = _expected([("feature_display", 1400.0, 1000.0, 6400.0), ("none", 5000.0, 5000.0, 6400.0)])
        assert_frame_equal(_sorted(result), expected)

    @pytest.mark.parametrize(
        ("n_stores", "feature_spend", "rows"),
        [
            # Store 101's week 6 follows its feature and takes its level of 100; store 102 keeps its actuals.
            (2, 300.0, [("feature", 300.0, 100.0, 2200.0), ("none", 1900.0, 1900.0, 2200.0)]),
            (3, 150.0, [("feature", 150.0, 100.0, 3050.0), ("none", 2900.0, 2900.0, 3050.0)]),
        ],
        ids=["two_stores", "three_stores"],
    )
    def test_condition_is_decided_per_store_item_week(self, baseline_weeks, n_stores, feature_spend, rows):
        """Only the featured store's week goes to feature; the other stores' same week stays none."""
        df = _stores_with_feature(baseline_weeks, n_stores, feature_spend)
        result = PromoDecomposition(df, promo_flag_cols="feature").df
        assert_frame_equal(_sorted(result), _expected(rows))

    def test_week_after_a_promotion_takes_the_level(self, baseline_weeks):
        """The week after the feature sells 70 but is left out of the level: its base is 100, its condition none.

        The feature's share of base is 100 / 300.
        """
        df = baseline_weeks([100.0, 200.0, 70.0], flags={"feature": [0, 1, 0]})
        result = PromoDecomposition(df, promo_flag_cols="feature").df
        expected = _expected([("feature", 200.0, 100.0, 370.0), ("none", 170.0, 200.0, 370.0)])
        assert_frame_equal(_sorted(result), expected)

    @pytest.mark.parametrize(
        ("spend", "feature_week", "dropped_weeks", "rows"),
        [
            # Week 6 has no row, so week 7 follows no promotion and week 6 is unknown: the level is 800 / 8.
            (
                [300.0 if week == FEATURE_WEEK else 100.0 for week in range(TEN_WEEKS)],
                FEATURE_WEEK,
                [FEATURE_WEEK + 1],
                [("feature", 300.0, 100.0, 1100.0), ("none", 800.0, 800.0, 1100.0)],
            ),
            (
                [100.0, 100.0, 300.0, 100.0, 100.0, 100.0],
                2,
                [3],
                [("feature", 300.0, 100.0, 700.0), ("none", 400.0, 400.0, 700.0)],
            ),
            # Week 4's only line has NULL spend, so week 4 is unknown; week 9 follows the feature and takes 500.
            (
                _spiked({4: np.nan}),
                8,
                [],
                [("feature", 500.0, 500.0, 5500.0), ("none", 5000.0, 5000.0, 5500.0)],
            ),
        ],
        ids=["week_after_has_no_row", "gap_after_the_feature", "null_spend_week"],
    )
    def test_week_without_a_row_is_unknown_when_nothing_else_sold(
        self, baseline_weeks, spend, feature_week, dropped_weeks, rows
    ):
        """A week with no row, in a store that sold nothing else that week, is out of the level's weeks."""
        df = baseline_weeks(
            spend, flags={"feature": [1 if week == feature_week else 0 for week in range(len(spend))]}
        ).drop(index=dropped_weeks)
        result = PromoDecomposition(df, promo_flag_cols="feature").df
        assert_frame_equal(_sorted(result), _expected(rows))

    def test_segments_of_one_store_item_week_share_its_condition(self, baseline_weeks):
        """Week 5 has a featured Loyalty line and a plain Walk-in line: both are in the feature condition.

        The store-item-week's level of 100 is shared 300 : 100 by spend.
        """
        weeks = baseline_weeks([100.0] * TEN_WEEKS, store_id=101, flags={"feature": [0] * TEN_WEEKS})
        weeks = weeks.assign(**{SEGMENT: "Loyalty"})
        week_five = weeks.iloc[[FEATURE_WEEK] * 2].assign(
            **{SEGMENT: ["Loyalty", "Walk-in"], cols.unit_spend: [300.0, 100.0], "feature": [1, 0]}
        )
        df = pd.concat([weeks.drop(index=FEATURE_WEEK), week_five], ignore_index=True)
        result = PromoDecomposition(df, promo_flag_cols="feature", group_col=SEGMENT).df
        expected = _expected(
            [
                ("feature", "Loyalty", 300.0, 75.0, 1200.0),
                ("none", "Loyalty", 900.0, 900.0, 1200.0),
                ("feature", "Walk-in", 100.0, 25.0, 100.0),
            ],
            group_cols=[SEGMENT],
        )
        assert_frame_equal(_sorted(result, [SEGMENT, CONDITION]), expected)

    @pytest.mark.parametrize("group_col", [SEGMENT, None], ids=["lines_in_two_groups", "lines_in_one_group"])
    def test_rows_without_a_store_share_the_condition_of_their_product_and_week(self, group_col):
        """Two NULL-store lines of one product and week are both ``feature`` when one is featured, however grouped."""
        df = pd.DataFrame(
            {
                cols.transaction_date: [pd.Timestamp("2025-01-06")] * 2,
                cols.store_id: [np.nan, np.nan],
                cols.product_id: [501, 501],
                SEGMENT: ["Loyalty", "Walk-in"],
                cols.unit_spend: [40.0, 60.0],
                "feature": [1, 0],
            },
        )
        result = PromoDecomposition(df, promo_flag_cols="feature", group_col=group_col).df
        expected = pd.DataFrame({CONDITION: ["feature"], "sales": [100.0]})
        assert_frame_equal(result.groupby(CONDITION, as_index=False)["sales"].sum(), expected)

    @given(
        df=st.one_of(long_histories(nulls=True), long_histories(returns=True)),
        group_col=st.sampled_from(ADDITIVITY_GROUPINGS),
        category_col=st.sampled_from([None, CATEGORY]),
    )
    def test_each_condition_adds_up_across_groups(self, df, group_col, category_col):
        """Each condition's sales, base and incremental sales equal their sums over any grouping, NaN only together."""
        flagged = df.assign(feature=(df[cols.unit_discount] > 0).astype(int), display=df[cols.customer_id] % 2)
        kwargs = {"promo_flag_cols": PROMO_FLAG_COLS, "category_col": category_col}
        total = PromoDecomposition(flagged, **kwargs).df.set_index(CONDITION)[ADDITIVE_COLS].sort_index()
        by_group = PromoDecomposition(flagged, group_col=group_col, **kwargs).df
        summed = by_group.groupby(CONDITION)[ADDITIVE_COLS].agg(lambda column: column.sum(skipna=False))
        assert_frame_equal(summed, total, rtol=ADDITIVITY_RTOL, atol=ADDITIVITY_ATOL)

    def test_rows_without_a_store_keep_their_sales_as_base(self, baseline_weeks):
        """A NULL store's featured week keeps its 150 as base and its next week is not held out."""
        featured = {"feature": [1 if week == FEATURE_WEEK else 0 for week in range(TEN_WEEKS)]}
        stored = baseline_weeks([100.0] * TEN_WEEKS, store_id=101, flags={"feature": [0] * TEN_WEEKS})
        no_store = baseline_weeks(
            [150.0 if week == FEATURE_WEEK else 50.0 for week in range(TEN_WEEKS)], flags=featured
        ).assign(**{cols.store_id: np.nan})
        result = PromoDecomposition(pd.concat([stored, no_store], ignore_index=True), promo_flag_cols="feature").df
        expected = _expected([("feature", 150.0, 150.0, 1600.0), ("none", 1450.0, 1450.0, 1600.0)])
        assert_frame_equal(_sorted(result), expected)

    @pytest.mark.parametrize(
        ("category_col", "milk_feature_base"),
        [
            # Within Dairy the index is 1 every week (butter is flat), so milk's feature week takes its level, 100.
            (CATEGORY, 100.0),
            # Across both categories bread's unpromoted spike enters: milk's weeks 5 and 6 are left out, the index is
            # 360 / 306 in week 5 and 400 / 406 in milk's other weeks, so its level is 100 x 406 / 400 = 101.5.
            (None, 101.5 * 360.0 / 306.0),
        ],
        ids=["within_category", "whole_input"],
    )
    def test_category_col_bounds_the_index(self, baseline_weeks, category_col, milk_feature_base):
        """With category_col, each category's weekly index comes from its own unpromoted items only."""
        feature = {"feature": [1 if week == FEATURE_WEEK else 0 for week in range(TEN_WEEKS)]}
        no_feature = {"feature": [0] * TEN_WEEKS}
        milk = baseline_weeks([150.0 if week == FEATURE_WEEK else 100.0 for week in range(TEN_WEEKS)], flags=feature)
        butter = baseline_weeks([100.0] * TEN_WEEKS, product_id=502, flags=no_feature)
        bread = baseline_weeks(
            [260.0 if week == FEATURE_WEEK else 200.0 for week in range(TEN_WEEKS)], product_id=503, flags=no_feature
        )
        df = pd.concat(
            [
                milk.assign(**{CATEGORY: "Dairy"}),
                butter.assign(**{CATEGORY: "Dairy"}),
                bread.assign(**{CATEGORY: "Bakery"}),
            ],
            ignore_index=True,
        )
        result = PromoDecomposition(df, promo_flag_cols="feature", category_col=category_col).df
        feature_base = result.loc[result[CONDITION] == "feature", "base_decomposed_sales"].iloc[0]
        assert feature_base == pytest.approx(milk_feature_base)

    @pytest.mark.parametrize("spend_dtype", SPEND_DTYPES)
    def test_grouped_denominators_are_per_group_and_null_group_is_kept(
        self, baseline_weeks, two_promotions, spend_dtype
    ):
        """Each category divides by its own base, sales and incremental; a product with no category is its own group.

        Spend stored as integers or decimals gives the same values as floats.
        """
        beverages = two_promotions.assign(**{CATEGORY: "Beverages"})
        snacks = baseline_weeks([700.0] * WEEKS, flags=_flags(), product_id=502).assign(**{CATEGORY: "Snacks"})
        uncategorised = baseline_weeks([300.0] * 11 + [600.0], flags=_flags(display_weeks={11}), product_id=503).assign(
            **{CATEGORY: None}
        )
        df = pd.concat([snacks, uncategorised, beverages], ignore_index=True)
        table = ibis.memtable(df).cast({cols.unit_spend: spend_dtype})
        result = PromoDecomposition(table, promo_flag_cols=PROMO_FLAG_COLS, group_col=CATEGORY).df
        expected = _expected(
            [
                ("display", "Beverages", 800.0, 500.0, 6700.0),
                ("feature", "Beverages", 900.0, 500.0, 6700.0),
                ("none", "Beverages", 5000.0, 5000.0, 6700.0),
                ("none", "Snacks", 8400.0, 8400.0, 8400.0),
                ("display", None, 600.0, 300.0, 3900.0),
                ("none", None, 3300.0, 3300.0, 3900.0),
            ],
            group_cols=[CATEGORY],
        )
        assert_frame_equal(_sorted(result, [CATEGORY, CONDITION]), expected)

    @pytest.mark.parametrize(
        ("extra_line", "spend"),
        [
            ({cols.unit_spend: np.nan, "feature": 1}, [500.0] * WEEKS),
            ({cols.transaction_date: pd.NaT, cols.unit_spend: 10.0, "feature": 1}, [500.0] * WEEKS),
        ],
        ids=["null_spend", "no_date"],
    )
    def test_lines_without_spend_or_date_are_dropped(self, baseline_weeks, extra_line, spend):
        """A featured line with no spend or no date adds no feature condition and nothing to sales."""
        df = baseline_weeks(spend, flags=_flags())
        line = df.iloc[[4]].assign(**extra_line)
        result = PromoDecomposition(pd.concat([df, line], ignore_index=True), promo_flag_cols=PROMO_FLAG_COLS).df
        assert_frame_equal(result, _expected([("none", 6000.0, 6000.0, 6000.0)]))

    def test_week_without_recorded_spend_is_dropped(self, baseline_weeks):
        """A featured week whose spend is NULL adds no feature condition and no week after a promotion."""
        result = PromoDecomposition(
            baseline_weeks(_spiked({4: np.nan}), flags=_flags(feature_weeks={4})), promo_flag_cols=PROMO_FLAG_COLS
        ).df
        assert_frame_equal(result, _expected([("none", 5500.0, 5500.0, 5500.0)]))

    def test_numeric_flags_with_missing_values(self, baseline_weeks):
        """Any non-zero flag value marks the flag on; zero and a missing value mark it off."""
        flags = {
            "feature": [0.0, np.nan, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0, np.nan, 0.0, 0.0],
            "display": [np.nan] * WEEKS,
        }
        result = PromoDecomposition(
            baseline_weeks(_spiked({4: 1500.0, 8: 1400.0}), flags=flags), promo_flag_cols=PROMO_FLAG_COLS
        ).df
        expected = _expected([("feature", 2900.0, 1000.0, 7900.0), ("none", 5000.0, 5000.0, 7900.0)])
        assert_frame_equal(_sorted(result), expected)

    def test_one_size_over_sales_of_every_size(self, baseline_weeks, two_promotions):
        """One size's base by condition over the sales of all sizes takes two calls: decompose the size, divide."""
        small = two_promotions.assign(**{SIZE: "Coca-Cola 500ml"})
        large = baseline_weeks([1000.0] * WEEKS, flags=_flags(display_weeks={2}), product_id=502).assign(
            **{SIZE: "Coca-Cola 1L"}
        )
        df = pd.concat([small, large], ignore_index=True)
        decomposed = _sorted(PromoDecomposition(df[df[SIZE] == "Coca-Cola 500ml"], promo_flag_cols=PROMO_FLAG_COLS).df)
        result = decomposed[[CONDITION]].assign(
            pct_of_all_sizes=decomposed["base_decomposed_sales"] / df[cols.unit_spend].sum()
        )
        expected = pd.DataFrame(
            {
                CONDITION: ["display", "feature", "none"],
                "pct_of_all_sizes": [500.0 / 18700.0, 500.0 / 18700.0, 5000.0 / 18700.0],
            }
        )
        assert_frame_equal(result, expected)

    @pytest.mark.parametrize(
        ("drop_col", "promo_flag_cols", "match"),
        [
            (None, ["feature", "tpr"], "promo_flag_cols references columns not present"),
            (cols.unit_spend, PROMO_FLAG_COLS, "Input data is missing required columns"),
            (cols.transaction_date, PROMO_FLAG_COLS, "Input data is missing required columns"),
            (cols.product_id, PROMO_FLAG_COLS, f"Input data is missing required columns: \\['{cols.product_id}'\\]"),
        ],
    )
    def test_missing_column_raises(self, two_promotions, drop_col, promo_flag_cols, match):
        """Spend, date, product and every promotion flag column are required."""
        df = two_promotions if drop_col is None else two_promotions.drop(columns=[drop_col])
        with pytest.raises(ValueError, match=match):
            PromoDecomposition(df, promo_flag_cols=promo_flag_cols)

    @pytest.mark.parametrize(
        ("category_col", "error", "match"),
        [
            ([SIZE], TypeError, "category_col must be a single column name"),
            ("aisle", ValueError, "category_col references columns not present"),
        ],
        ids=["list", "missing"],
    )
    def test_invalid_category_col_raises(self, two_promotions, category_col, error, match):
        """category_col names one existing column."""
        with pytest.raises(error, match=match):
            PromoDecomposition(two_promotions, promo_flag_cols=PROMO_FLAG_COLS, category_col=category_col)

    @pytest.mark.parametrize(
        ("promo_flag_cols", "match"),
        [
            (["feature", "display", "feature"], r"promo_flag_cols must not repeat a column: \['feature'\]"),
            (
                [f"promo_mechanic_{number}" for number in range(MAX_PROMO_FLAGS + 1)],
                rf"promo_flag_cols takes at most {MAX_PROMO_FLAGS} columns\. Got {MAX_PROMO_FLAGS + 1}\.",
            ),
        ],
        ids=["repeated_column", "one_over_the_limit"],
    )
    def test_invalid_flag_column_list_raises(self, two_promotions, promo_flag_cols, match):
        """A flag listed twice would form a condition with itself; each flag past the limit doubles the conditions."""
        df = two_promotions.assign(**dict.fromkeys(promo_flag_cols, 0))
        with pytest.raises(ValueError, match=match):
            PromoDecomposition(df, promo_flag_cols=promo_flag_cols)

    @pytest.mark.parametrize(
        "to_text",
        [lambda flag: flag.astype(str), lambda flag: flag.map({0: "N", 1: "Y"})],
        ids=["digit_strings", "yes_no"],
    )
    def test_text_flag_column_raises(self, two_promotions, to_text):
        """A flag held as text raises instead of marking every row, "0" and "N" included, as promoted."""
        df = two_promotions.assign(feature=to_text(two_promotions["feature"]))
        with pytest.raises(TypeError, match=r"promo_flag_cols must be boolean or numeric columns.*'feature': 'string'"):
            PromoDecomposition(df, promo_flag_cols=PROMO_FLAG_COLS)

    def test_boolean_flags_are_accepted(self, two_promotions):
        """True/False flags decompose the same way as 1/0 flags."""
        df = two_promotions.astype({"feature": bool, "display": bool})
        result = PromoDecomposition(df, promo_flag_cols=PROMO_FLAG_COLS).df
        expected = _expected(
            [("display", 800.0, 500.0, 6700.0), ("feature", 900.0, 500.0, 6700.0), ("none", 5000.0, 5000.0, 6700.0)]
        )
        assert_frame_equal(_sorted(result), expected)

    @pytest.mark.parametrize(
        ("to_bad_dates", "error"),
        [
            (lambda dates: dates.dt.strftime("%Y-%m-%d"), TypeError),
            (lambda dates: dates.dt.tz_localize("Europe/London"), ValueError),
        ],
        ids=["strings", "timezone_aware"],
    )
    def test_date_column_must_be_tz_naive_dates(self, two_promotions, to_bad_dates, error):
        """A date column held as strings, or with a timezone, raises an error naming the column."""
        df = two_promotions.assign(**{cols.transaction_date: to_bad_dates(two_promotions[cols.transaction_date])})
        with pytest.raises(error, match=cols.transaction_date):
            PromoDecomposition(df, promo_flag_cols=PROMO_FLAG_COLS)

    def test_empty_input_returns_empty_typed_frame(self, two_promotions):
        """No rows gives no conditions, with the condition column and float metric columns typed."""
        result = PromoDecomposition(
            two_promotions.assign(**{CATEGORY: "Beverages"}).iloc[:0],
            promo_flag_cols=PROMO_FLAG_COLS,
            group_col=CATEGORY,
        ).df
        expected = pd.DataFrame(
            {CONDITION: pd.Series([], dtype="object"), CATEGORY: pd.Series([], dtype="object")}
            | {col: pd.Series([], dtype="float64") for col in METRIC_COLS}
        )
        assert_frame_equal(result, expected)

    @pytest.mark.parametrize(
        ("store", "group_col", "category_col"),
        [(False, None, None), (True, None, None), (True, SIZE, CATEGORY), (True, cols.store_id, None)],
        ids=["product_only", "store_and_product", "size_across_categories", "by_store"],
    )
    def test_reads_table_once(self, two_promotions, count_table_reads, store, group_col, category_col):
        """The query behind every column reads the transactions table once."""
        df = two_promotions.assign(**{SIZE: "Coca-Cola 500ml", CATEGORY: "Beverages"})
        if store:
            df = df.assign(**{cols.store_id: 101})
        metrics = PromoDecomposition(
            ibis.memtable(df), promo_flag_cols=PROMO_FLAG_COLS, group_col=group_col, category_col=category_col
        )
        assert count_table_reads(metrics.table) == 1

    @pytest.mark.parametrize("dialect", WAREHOUSE_DIALECTS)
    def test_compiles_without_regex(self, two_promotions, dialect):
        """The query compiles for each warehouse dialect and builds the condition label without a regex."""
        df = two_promotions.assign(**{cols.store_id: 101, CATEGORY: "Beverages"})
        metrics = PromoDecomposition(ibis.memtable(df), promo_flag_cols=PROMO_FLAG_COLS, category_col=CATEGORY)
        assert "REGEXP" not in ibis.to_sql(metrics.table, dialect=dialect).upper()

    def test_condition_label_uses_no_empty_string(self, two_promotions):
        """Oracle reads an empty string as NULL, so a label built from one would be NULL on every row."""
        df = two_promotions.assign(**{cols.store_id: 101})
        metrics = PromoDecomposition(ibis.memtable(df), promo_flag_cols=PROMO_FLAG_COLS)
        assert "''" not in ibis.to_sql(metrics.table, dialect="oracle")

    def test_no_boolean_select_column_reaches_sql_server(self, two_promotions, distribution_boolean_select_aliases):
        """SQL Server cannot select a predicate as a column."""
        df = two_promotions.assign(**{cols.store_id: 101}).astype({"feature": bool})
        metrics = PromoDecomposition(ibis.memtable(df), promo_flag_cols=PROMO_FLAG_COLS)
        assert distribution_boolean_select_aliases(metrics.table) == []
