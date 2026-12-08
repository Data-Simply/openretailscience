"""Tests for openretailscience.experimental.metrics.promo_decomposition."""

import ibis
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from openretailscience.experimental.metrics.promo_decomposition import PromoDecomposition, _condition_weekly_spend
from openretailscience.options import ColumnHelper

cols = ColumnHelper()

PROMO_FLAG_COLS = ["feature", "display"]
CONDITION = "promo_condition"
CATEGORY = "category_name"
SIZE = "product_name"
WEEKS = 12
SPEND_DTYPES = ["float64", "int64", "decimal(18, 2)"]
WAREHOUSE_DIALECTS = ["mssql", "databricks", "snowflake", "bigquery"]
METRIC_COLS = ["base_decomposed_sales", "pct_base_decomposed_sales", "pct_base_decomposed_sales_to_total_sales"]


def _flags(feature_weeks=(), display_weeks=()):
    """Builds 0/1 feature and display columns for a 12-week frame from the weeks each flag is on."""
    return {
        "feature": [1 if week in feature_weeks else 0 for week in range(WEEKS)],
        "display": [1 if week in display_weeks else 0 for week in range(WEEKS)],
    }


def _spiked(spikes):
    """Returns 12 weeks at 500 with the given {week: spend} overrides."""
    return [spikes.get(week, 500.0) for week in range(WEEKS)]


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
    """Base sales by promotion condition and its two proportions."""

    @pytest.mark.parametrize(
        ("spend", "flags", "expected"),
        [
            (
                [500.0] * WEEKS,
                _flags(),
                {CONDITION: ["none"], "base": [6000.0], "pct_base": [1.0], "pct_total": [1.0]},
            ),
            (
                _spiked({4: 1500.0, 8: 1400.0}),
                _flags(feature_weeks={4}, display_weeks={8}),
                {
                    CONDITION: ["display", "feature", "none"],
                    "base": [500.0, 500.0, 5000.0],
                    "pct_base": [1 / 12, 1 / 12, 10 / 12],
                    "pct_total": [500.0 / 7900.0, 500.0 / 7900.0, 5000.0 / 7900.0],
                },
            ),
            (
                _spiked({4: 1500.0, 8: 1400.0}),
                _flags(feature_weeks={4, 8}, display_weeks={4}),
                {
                    CONDITION: ["feature", "feature_display", "none"],
                    "base": [500.0, 500.0, 5000.0],
                    "pct_base": [1 / 12, 1 / 12, 10 / 12],
                    "pct_total": [500.0 / 7900.0, 500.0 / 7900.0, 5000.0 / 7900.0],
                },
            ),
            (
                _spiked({3: 800.0, 6: 900.0, 9: 950.0}),
                _flags(feature_weeks={6, 9}, display_weeks={3}),
                {
                    CONDITION: ["display", "feature", "none"],
                    "base": [500.0, 1000.0, 4500.0],
                    "pct_base": [1 / 12, 2 / 12, 9 / 12],
                    "pct_total": [500.0 / 7150.0, 1000.0 / 7150.0, 4500.0 / 7150.0],
                },
            ),
            (
                [500.0] * WEEKS,
                _flags(feature_weeks=set(range(WEEKS))),
                {CONDITION: ["feature"], "base": [np.nan], "pct_base": [np.nan], "pct_total": [np.nan]},
            ),
        ],
        ids=["no_promotion", "feature_and_display", "co_occurring_flags", "week_count_shares", "every_week_promoted"],
    )
    def test_decomposition_by_condition(self, baseline_weeks, spend, flags, expected):
        """Promoted weeks take the fit on non-promoted weeks; with no non-promoted week the base is NaN."""
        result = PromoDecomposition(baseline_weeks(spend, flags=flags), promo_flag_cols=PROMO_FLAG_COLS).df
        expected_frame = pd.DataFrame(
            {
                CONDITION: expected[CONDITION],
                "base_decomposed_sales": expected["base"],
                "pct_base_decomposed_sales": expected["pct_base"],
                "pct_base_decomposed_sales_to_total_sales": expected["pct_total"],
            }
        )
        assert_frame_equal(result, expected_frame)

    def test_week_goes_to_condition_with_most_spend(self, two_lines_per_week):
        """Week 5 goes to display (400 over 300); the tie in week 8 goes to the later condition name."""
        result = PromoDecomposition(two_lines_per_week, promo_flag_cols=PROMO_FLAG_COLS).df
        expected = pd.DataFrame(
            {
                CONDITION: ["display", "feature", "none"],
                "base_decomposed_sales": [500.0, 500.0, 5000.0],
                "pct_base_decomposed_sales": [1 / 12, 1 / 12, 10 / 12],
                "pct_base_decomposed_sales_to_total_sales": [0.078125, 0.078125, 0.78125],
            }
        )
        assert_frame_equal(result, expected)

    @pytest.mark.parametrize("spend_dtype", SPEND_DTYPES)
    def test_grouped_denominators_are_per_group_and_null_group_is_kept(
        self, baseline_weeks, two_promotions, spend_dtype
    ):
        """Each category divides by its own base and sales; a product with no category is its own group.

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
        expected = pd.DataFrame(
            {
                CONDITION: ["display", "feature", "none", "none", "display", "none"],
                CATEGORY: ["Beverages", "Beverages", "Beverages", "Snacks", None, None],
                "base_decomposed_sales": [500.0, 500.0, 5000.0, 8400.0, 300.0, 3300.0],
                "pct_base_decomposed_sales": [1 / 12, 1 / 12, 10 / 12, 1.0, 1 / 12, 11 / 12],
                "pct_base_decomposed_sales_to_total_sales": [
                    500.0 / 6700.0,
                    500.0 / 6700.0,
                    5000.0 / 6700.0,
                    1.0,
                    300.0 / 3900.0,
                    3300.0 / 3900.0,
                ],
            }
        )
        assert_frame_equal(result, expected)

    def test_missing_weeks_keep_later_weeks_at_their_calendar_phase(self, baseline_weeks):
        """A 20-week gap leaves the featured week after it on the annual cycle it had without the gap."""
        spend = [1000 + 2 * w + 200 * np.sin(2 * np.pi * w / 52) for w in range(104)]
        expected_base = spend[70]
        spend[70] += 500
        feature = [0] * len(spend)
        feature[70] = 1
        df = baseline_weeks(spend, flags={"feature": feature})
        df = df[~df.index.isin(range(40, 60))]
        result = PromoDecomposition(df, promo_flag_cols="feature").df
        feature_base = result.loc[result[CONDITION] == "feature", "base_decomposed_sales"].iloc[0]
        assert feature_base == pytest.approx(expected_base, abs=0.01)

    def test_null_spend_line_does_not_take_the_week(self, baseline_weeks):
        """A promoted line with no recorded spend does not outweigh the week's real spend."""
        df = baseline_weeks([500.0] * WEEKS, flags=_flags())
        unpriced_feature_line = df.iloc[[4]].assign(**{cols.unit_spend: np.nan, "feature": 1})
        result = PromoDecomposition(
            pd.concat([df, unpriced_feature_line], ignore_index=True), promo_flag_cols=PROMO_FLAG_COLS
        ).df
        expected = pd.DataFrame(
            {
                CONDITION: ["none"],
                "base_decomposed_sales": [6000.0],
                "pct_base_decomposed_sales": [1.0],
                "pct_base_decomposed_sales_to_total_sales": [1.0],
            }
        )
        assert_frame_equal(result, expected)

    def test_week_without_recorded_spend_is_dropped(self, baseline_weeks):
        """A featured week whose spend is NULL adds no feature condition and is not fitted."""
        result = PromoDecomposition(
            baseline_weeks(_spiked({4: np.nan}), flags=_flags(feature_weeks={4})), promo_flag_cols=PROMO_FLAG_COLS
        ).df
        expected = pd.DataFrame(
            {
                CONDITION: ["none"],
                "base_decomposed_sales": [5500.0],
                "pct_base_decomposed_sales": [1.0],
                "pct_base_decomposed_sales_to_total_sales": [1.0],
            }
        )
        assert_frame_equal(result, expected)

    def test_undated_rows_are_excluded(self, baseline_weeks):
        """A featured line with no date adds no feature condition and nothing to the sales total."""
        df = baseline_weeks([500.0] * WEEKS, flags=_flags())
        undated_feature_line = df.iloc[[0]].assign(
            **{cols.transaction_date: pd.NaT, cols.unit_spend: 10.0, "feature": 1}
        )
        result = PromoDecomposition(
            pd.concat([df, undated_feature_line], ignore_index=True), promo_flag_cols=PROMO_FLAG_COLS
        ).df
        expected = pd.DataFrame(
            {
                CONDITION: ["none"],
                "base_decomposed_sales": [6000.0],
                "pct_base_decomposed_sales": [1.0],
                "pct_base_decomposed_sales_to_total_sales": [1.0],
            }
        )
        assert_frame_equal(result, expected)

    def test_numeric_flags_with_missing_values(self, baseline_weeks):
        """Any non-zero flag value marks the flag on; zero and a missing value mark it off."""
        flags = {
            "feature": [0.0, np.nan, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0, np.nan, 0.0, 0.0],
            "display": [np.nan] * WEEKS,
        }
        result = PromoDecomposition(
            baseline_weeks(_spiked({4: 1500.0, 8: 1400.0}), flags=flags), promo_flag_cols=PROMO_FLAG_COLS
        ).df
        expected = pd.DataFrame(
            {
                CONDITION: ["feature", "none"],
                "base_decomposed_sales": [1000.0, 5000.0],
                "pct_base_decomposed_sales": [2 / 12, 10 / 12],
                "pct_base_decomposed_sales_to_total_sales": [1000.0 / 7900.0, 5000.0 / 7900.0],
            }
        )
        assert_frame_equal(result, expected)

    def test_one_size_over_sales_of_every_size(self, baseline_weeks, two_promotions):
        """One size's base by condition over the sales of all sizes takes two calls: decompose the size, divide."""
        small = two_promotions.assign(**{SIZE: "Coca-Cola 500ml"})
        large = baseline_weeks([1000.0] * WEEKS, flags=_flags(display_weeks={2}), product_id=502).assign(
            **{SIZE: "Coca-Cola 1L"}
        )
        df = pd.concat([small, large], ignore_index=True)
        decomposed = PromoDecomposition(df[df[SIZE] == "Coca-Cola 500ml"], promo_flag_cols=PROMO_FLAG_COLS).df
        result = decomposed[[CONDITION]].assign(
            pct_of_all_sizes=decomposed["base_decomposed_sales"] / df[cols.unit_spend].sum()
        )
        expected = pd.DataFrame(
            {
                CONDITION: ["display", "feature", "none"],
                "pct_of_all_sizes": [0.026737967914439, 0.026737967914439, 0.267379679144385],
            }
        )
        assert_frame_equal(result, expected)

    @pytest.mark.parametrize(
        ("drop_col", "promo_flag_cols", "match"),
        [
            (None, ["feature", "tpr"], "promo_flag_cols references columns not present"),
            (cols.unit_spend, PROMO_FLAG_COLS, "Input data is missing required columns"),
            (cols.transaction_date, PROMO_FLAG_COLS, "Input data is missing required columns"),
        ],
    )
    def test_missing_column_raises(self, two_promotions, drop_col, promo_flag_cols, match):
        """Spend, date and every promotion flag column are required."""
        df = two_promotions if drop_col is None else two_promotions.drop(columns=[drop_col])
        with pytest.raises(ValueError, match=match):
            PromoDecomposition(df, promo_flag_cols=promo_flag_cols)

    def test_repeated_flag_column_raises(self, two_promotions):
        """A flag column listed twice raises instead of forming a condition from the flag with itself."""
        with pytest.raises(ValueError, match="promo_flag_cols must not repeat a column: \\['feature'\\]"):
            PromoDecomposition(two_promotions, promo_flag_cols=["feature", "display", "feature"])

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
        expected = pd.DataFrame(
            {
                CONDITION: ["display", "feature", "none"],
                "base_decomposed_sales": [500.0, 500.0, 5000.0],
                "pct_base_decomposed_sales": [1 / 12, 1 / 12, 10 / 12],
                "pct_base_decomposed_sales_to_total_sales": [500.0 / 6700.0, 500.0 / 6700.0, 5000.0 / 6700.0],
            }
        )
        assert_frame_equal(result, expected)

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
        result = PromoDecomposition(two_promotions.iloc[:0], promo_flag_cols=PROMO_FLAG_COLS).df
        expected = pd.DataFrame(
            {CONDITION: pd.Series([], dtype="object")} | {col: pd.Series([], dtype="float64") for col in METRIC_COLS}
        )
        assert_frame_equal(result, expected)

    def test_weekly_query_reads_table_once(self, two_promotions, count_table_reads):
        """The one query behind every column reads the transactions table once."""
        query = _condition_weekly_spend(ibis.memtable(two_promotions), [cols.product_id], PROMO_FLAG_COLS)
        assert count_table_reads(query) == 1

    @pytest.mark.parametrize("dialect", WAREHOUSE_DIALECTS)
    def test_weekly_query_compiles_without_regex(self, two_promotions, dialect):
        """The weekly query compiles for each warehouse dialect and leaves the condition label to pandas."""
        query = _condition_weekly_spend(ibis.memtable(two_promotions), [cols.product_id], PROMO_FLAG_COLS)
        assert "REGEXP" not in ibis.to_sql(query, dialect=dialect).upper()
