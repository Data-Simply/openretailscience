"""Tests for the Cohort Analysis module."""

import datetime as dt

import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

from openretailscience.analysis.cohort import CohortAnalysis, _periods_between
from openretailscience.options import option_context


class TestCohortAnalysis:
    """Tests for the Cohort Analysis module."""

    @pytest.fixture
    def transactions_df(self) -> pd.DataFrame:
        """Returns a sample DataFrame for testing."""
        return pd.DataFrame(
            {
                "transaction_id": list(range(12)),
                "customer_id": [1, 2, 3, 1, 2, 3, 1, 2, 3, 4, 5, 4],
                "unit_spend": [3.23, 3.35, 6.00, 4.50, 5.10, 7.20, 3.80, 4.90, 6.50, 2.10, 8.00, 3.50],
                "transaction_date": [
                    dt.date(2023, 1, 15),
                    dt.date(2023, 1, 20),
                    dt.date(2023, 2, 5),
                    dt.date(2023, 2, 10),
                    dt.date(2023, 3, 1),
                    dt.date(2023, 3, 15),
                    dt.date(2023, 3, 20),
                    dt.date(2023, 4, 10),
                    dt.date(2023, 4, 25),
                    dt.date(2023, 5, 5),
                    dt.date(2023, 5, 20),
                    dt.date(2023, 6, 10),
                ],
            },
        )

    @pytest.fixture
    def expected_results_df(self) -> pd.DataFrame:
        """Expected cohort result DataFrame for comparison."""
        # From dates, as CohortAnalysis does: pandas 3 gives a date_range a finer datetime unit.
        expected_df = pd.DataFrame(
            {
                "min_period_shopped": pd.to_datetime(pd.date_range("2023-01-01", periods=5, freq="MS").date),
                0: [2.0, 1.0, 0.0, 0.0, 2.0],
                1: [1.0, 1.0, 0.0, 0.0, 1.0],
                2: [2.0, 1.0, 0.0, 0.0, np.nan],
                3: [1.0, 0.0, 0.0, np.nan, np.nan],
                4: [0.0, 0.0, np.nan, np.nan, np.nan],
                5: [0.0, np.nan, np.nan, np.nan, np.nan],
            },
        )

        expected_df.columns.name = "period_since"

        return expected_df

    def test_cohort_computation(self, transactions_df, expected_results_df):
        """Tests cohort computation logic and compares output with expected DataFrame."""
        cohort = CohortAnalysis(
            data=transactions_df,
            aggregation_column="unit_spend",
            agg_func="nunique",
            period="month",
            percentage=False,
        )
        result = cohort.df
        pdt.assert_frame_equal(result, expected_results_df)

    def test_weekly_cohort_keeps_monday_anchored_rows(self):
        """Weekly cohorts truncate to Monday, so gap-filling must step weekly from that Monday.

        A Sunday-anchored range (freq="W") matches none of the Monday week-starts, which would
        reindex every real row away and zero the whole table.
        """
        transactions_df = pd.DataFrame(
            {
                "transaction_id": [0, 1, 2],
                "customer_id": [1, 1, 2],
                "unit_spend": [10.0, 12.0, 8.0],
                "transaction_date": [
                    dt.date(2023, 1, 2),  # Monday
                    dt.date(2023, 1, 9),  # Monday
                    dt.date(2023, 1, 9),  # Monday
                ],
            },
        )
        result = CohortAnalysis(
            data=transactions_df,
            aggregation_column="customer_id",
            agg_func="nunique",
            period="week",
        ).df

        expected_df = pd.DataFrame(
            {
                "min_period_shopped": pd.to_datetime(pd.date_range("2023-01-02", periods=2, freq="7D").date),
                0: [1.0, 1.0],
                1: [1.0, np.nan],
            },
        )
        expected_df.columns.name = "period_since"

        pdt.assert_frame_equal(result, expected_df)

    def test_missing_columns(self):
        """Test if missing columns raise an error."""
        df = pd.DataFrame({"customer_id": [1, 2, 3], "unit_spend": [10, 20, 30]})
        with pytest.raises(ValueError, match="Input data is missing required columns"):
            CohortAnalysis(
                data=df,
                aggregation_column="unit_spend",
            )

    @pytest.mark.parametrize(("aggregation_column", "agg_func"), [("customer_id", "nunique"), ("unit_spend", "sum")])
    def test_guests_are_left_out(self, guest_sales, aggregation_column, agg_func):
        """Guest sales aren't one customer in the first cohort, retained in every period."""
        with_guests, identified = guest_sales

        result, expected = (
            CohortAnalysis(df, aggregation_column=aggregation_column, agg_func=agg_func).df
            for df in (with_guests, identified)
        )

        pdt.assert_frame_equal(result, expected)

    def test_all_null_customer_ids_raise(self):
        """Anonymous sales alone leave nothing to build cohorts from."""
        df = pd.DataFrame(
            {
                "customer_id": pd.Series([None, None], dtype="Int64"),
                "transaction_date": [dt.date(2024, 1, 5), dt.date(2024, 2, 10)],
                "unit_spend": [12.50, 30.00],
            },
        )
        with pytest.raises(ValueError, match="data has no rows with an identified customer_id"):
            CohortAnalysis(data=df, aggregation_column="unit_spend")

    def test_invalid_period(self, transactions_df):
        """Test if an invalid period raises an error."""
        with pytest.raises(ValueError, match=r"period must be one of .*'fortnight'"):
            CohortAnalysis(
                data=transactions_df,
                aggregation_column="unit_spend",
                period="fortnight",
            )

    def test_period_spelling_is_normalized_before_use(self, transactions_df):
        """A non-canonical spelling is normalized (via ensure_period) before it drives truncate/_periods_between.

        The full alias/case matrix is owned by tests/core/test_validation.py::TestEnsurePeriod; this only
        checks CohortAnalysis threads the canonical word downstream rather than the raw input.
        """
        variant = CohortAnalysis(data=transactions_df, aggregation_column="unit_spend", period="MoNtH").df
        expected = CohortAnalysis(data=transactions_df, aggregation_column="unit_spend", period="month").df
        pdt.assert_frame_equal(variant, expected)

    def test_cohort_percentage_normalizes_each_cohort_to_own_period_zero(self, transactions_df):
        """percentage=True divides each cohort row by its own period-0 value.

        Rows for months with no first-time customers (2023-03, 2023-04) are 0 up to the end of the data.
        """
        cohort = CohortAnalysis(
            data=transactions_df,
            aggregation_column="unit_spend",
            agg_func="nunique",
            period="month",
            percentage=True,
        )
        result = cohort.df

        expected_df = pd.DataFrame(
            {
                "min_period_shopped": pd.to_datetime(pd.date_range("2023-01-01", periods=5, freq="MS").date),
                0: [1.0, 1.0, 0.0, 0.0, 1.0],
                1: [0.5, 1.0, 0.0, 0.0, 0.5],
                2: [1.0, 1.0, 0.0, 0.0, np.nan],
                3: [0.5, 0.0, 0.0, np.nan, np.nan],
                4: [0.0, 0.0, np.nan, np.nan, np.nan],
                5: [0.0, np.nan, np.nan, np.nan, np.nan],
            },
        )
        expected_df.columns.name = "period_since"

        pdt.assert_frame_equal(result, expected_df)

    def test_cohort_percentage_with_zero_period_zero_sum_produces_zeros(self):
        """With percentage=True, a cohort whose period-0 sum is 0 is 0 in every covered period, not inf."""
        df = pd.DataFrame(
            {
                "transaction_id": list(range(5)),
                "customer_id": [1, 2, 1, 3, 3],
                "unit_spend": [10.0, 20.0, 5.0, 0.0, 15.0],
                "transaction_date": [
                    dt.date(2023, 1, 15),  # Customer 1, cohort Jan
                    dt.date(2023, 1, 20),  # Customer 2, cohort Jan
                    dt.date(2023, 2, 10),  # Customer 1, period 1
                    dt.date(2023, 2, 5),  # Customer 3, cohort Feb (zero spend)
                    dt.date(2023, 3, 1),  # Customer 3, period 1
                ],
            },
        )

        cohort = CohortAnalysis(
            data=df,
            aggregation_column="unit_spend",
            agg_func="sum",
            period="month",
            percentage=True,
        )
        result = cohort.df

        expected_df = pd.DataFrame(
            {
                "min_period_shopped": pd.to_datetime(pd.date_range("2023-01-01", periods=2, freq="MS").date),
                0: [1.0, 0.0],
                1: [0.17, 0.0],
                2: [0.0, np.nan],
            },
        )
        expected_df.columns.name = "period_since"

        pdt.assert_frame_equal(result, expected_df)

    def test_with_custom_column_names(self, transactions_df, expected_results_df):
        """Overriding the customer_id/transaction_date option names yields the same cohort as the defaults."""
        custom_transactions_df = transactions_df.rename(
            columns={
                "customer_id": "cust_id",
                "transaction_date": "txn_date",
                "unit_spend": "spend_amount",
            },
        )

        with option_context("column.customer_id", "cust_id", "column.transaction_date", "txn_date"):
            result = CohortAnalysis(
                data=custom_transactions_df,
                aggregation_column="spend_amount",
                agg_func="nunique",
                period="month",
            ).df

        pdt.assert_frame_equal(result, expected_results_df)

    @pytest.mark.parametrize(
        ("agg_func", "percentage"), [("sum", False), ("mean", False), ("median", False), ("sum", True)]
    )
    def test_decimal_values_match_float(self, float_transactions, decimal_transactions, agg_func, percentage):
        """Decimal spend gives the same float64 values as float spend: averages unrounded, percentages rounded."""
        result, expected = (
            CohortAnalysis(transactions, aggregation_column="unit_spend", agg_func=agg_func, percentage=percentage).df
            for transactions in (decimal_transactions, float_transactions)
        )

        pdt.assert_frame_equal(result, expected, rtol=1e-9)


class TestPeriodsBetween:
    """Tests for _periods_between, which derives the cohort period_since column."""

    @pytest.mark.parametrize(
        ("period", "start", "end", "expected"),
        [
            ("day", "2023-03-01", "2023-03-08", 7),
            ("week", "2023-01-02", "2023-02-06", 5),  # Mondays, five weeks apart
            ("month", "2023-01-01", "2023-04-01", 3),
            ("month", "2022-11-01", "2023-02-01", 3),  # crosses the year boundary
            ("quarter", "2023-01-01", "2023-10-01", 3),
            ("quarter", "2022-10-01", "2023-04-01", 2),  # crosses the year boundary
            ("year", "2021-01-01", "2023-01-01", 2),
            ("month", "2023-06-01", "2023-06-01", 0),  # same period -> the cohort's own period 0
        ],
    )
    def test_counts_whole_periods_between_aligned_dates(self, period, start, end, expected):
        """Each period unit returns the count of whole periods elapsed, including across years."""
        result = _periods_between(pd.Series([pd.Timestamp(start)]), pd.Series([pd.Timestamp(end)]), period)
        assert result.tolist() == [expected]
        assert result.dtype == "int64"

    def test_operates_elementwise_over_a_column(self):
        """The helper computes period_since for every row of the cohort table at once."""
        starts = pd.Series([pd.Timestamp("2023-01-01"), pd.Timestamp("2023-01-01"), pd.Timestamp("2023-02-01")])
        ends = pd.Series([pd.Timestamp("2023-01-01"), pd.Timestamp("2023-03-01"), pd.Timestamp("2023-05-01")])
        result = _periods_between(starts, ends, "month")
        assert result.tolist() == [0, 2, 3]

    def test_unsupported_period_raises(self):
        """An unrecognized period unit raises rather than returning a wrong count."""
        with pytest.raises(ValueError, match="Unsupported period"):
            _periods_between(
                pd.Series([pd.Timestamp("2023-01-01")]),
                pd.Series([pd.Timestamp("2023-02-01")]),
                "fortnight",
            )
