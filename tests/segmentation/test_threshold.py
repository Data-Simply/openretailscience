"""Tests for the ThresholdSegmentation class."""

import ibis
import pandas as pd
import pytest

from openretailscience.options import ColumnHelper, get_option, option_context
from openretailscience.segmentation.threshold import ThresholdSegmentation

cols = ColumnHelper()


class TestThresholdSegmentation:
    """Tests for the ThresholdSegmentation class."""

    def test_correct_segmentation(self):
        """Test that the method correctly segments customers based on given thresholds and segments."""
        df = pd.DataFrame(
            {
                get_option("column.customer_id"): [1, 2, 3, 4],
                cols.unit_spend: [100, 200, 300, 400],
            },
        )
        thresholds = [0.5, 1]
        segments = ["Low", "High"]
        seg = ThresholdSegmentation(
            data=df,
            thresholds=thresholds,
            segments=segments,
            value_col=cols.unit_spend,
            zero_value_customers="exclude",
        )
        expected_df = df.assign(segment_name=["Low", "Low", "High", "High"])
        pd.testing.assert_frame_equal(seg.df.sort_values(cols.customer_id, ignore_index=True), expected_df)

    def test_correct_aggregation_function(self):
        """Test that the correct aggregation function is applied for product_id custom segmentation."""
        df = pd.DataFrame(
            {
                cols.customer_id: [1, 2, 2, 2, 2, 2, 3, 3, 3, 4, 4, 5, 5, 5],
                "product_id": [3, 4, 4, 6, 1, 5, 7, 2, 2, 3, 2, 3, 4, 1],
            },
        )
        value_col = "product_id"
        agg_func = "nunique"

        my_seg = ThresholdSegmentation(
            data=df,
            value_col=value_col,
            agg_func=agg_func,
            thresholds=[0.2, 0.8, 1],
            segments=["Low", "Medium", "High"],
            zero_value_customers="separate_segment",
        )

        expected_result = pd.DataFrame(
            {
                cols.customer_id: [1, 2, 3, 4, 5],
                "product_id": [1, 4, 2, 2, 3],
                "segment_name": ["Low", "High", "Medium", "Medium", "Medium"],
            },
        )
        pd.testing.assert_frame_equal(my_seg.df.sort_values(cols.customer_id, ignore_index=True), expected_result)

    @pytest.mark.parametrize(
        ("thresholds", "segments", "zero_value_customers", "match"),
        [
            ([0.5, 1.0], ["Low"], "separate_segment", "Got 2 thresholds for 1 segments"),
            (
                [0.5, 1.0],
                ["Low", "Medium", "High"],
                "separate_segment",
                r"Got 2 thresholds for 3 segments.*e\.g\. \[0\.5, 0\.8, 1\.0\]",
            ),
            ([1.0, 0.5], ["Low", "High"], "separate_segment", "thresholds must be strictly ascending"),
            ([0.9, 0.5, 1.0], ["Low", "Medium", "High"], "separate_segment", "thresholds must be strictly ascending"),
            ([0.5, 0.5, 1.0], ["Low", "Medium", "High"], "separate_segment", "thresholds must be strictly ascending"),
            ([0.5, 0.8], ["Low", "High"], "separate_segment", r"thresholds must lie in \(0, 1\] and end at 1.0"),
            ([0.5, 1.5], ["Low", "High"], "separate_segment", r"thresholds must lie in \(0, 1\] and end at 1.0"),
            ([-0.5, 1.0], ["Low", "High"], "separate_segment", r"thresholds must lie in \(0, 1\] and end at 1.0"),
            ([0.0, 1.0], ["Low", "High"], "separate_segment", r"thresholds must lie in \(0, 1\] and end at 1.0"),
            ([0.5, 1.0], ["Low", "High"], "include", "zero_value_customers must be one of"),
        ],
    )
    def test_invalid_arguments_raise(self, thresholds, segments, zero_value_customers, match):
        """Rejects inputs that would otherwise leave customers unsegmented or silently mis-segment them."""
        df = pd.DataFrame({cols.customer_id: [1001, 1002, 1003], cols.unit_spend: [25.0, 50.0, 75.0]})
        with pytest.raises(ValueError, match=match):
            ThresholdSegmentation(
                df,
                thresholds=thresholds,
                segments=segments,
                zero_value_customers=zero_value_customers,
            )

    def test_zero_value_customers_is_case_insensitive(self):
        """Mixed-case "Exclude" drops zero-spend customers rather than falling through to include_with_light."""
        df = pd.DataFrame(
            {
                cols.customer_id: [1001, 1002, 1003, 1004, 1005],
                cols.unit_spend: [0.0, 25.0, 50.0, 75.0, 100.0],
            },
        )
        seg = ThresholdSegmentation(
            df,
            thresholds=[0.5, 1.0],
            segments=["Light", "Heavy"],
            zero_value_customers="Exclude",
        )
        expected = pd.DataFrame(
            {
                cols.customer_id: [1002, 1003, 1004, 1005],
                cols.unit_spend: [25.0, 50.0, 75.0, 100.0],
                "segment_name": ["Light", "Light", "Heavy", "Heavy"],
            },
        )
        pd.testing.assert_frame_equal(seg.df.sort_values(cols.customer_id, ignore_index=True), expected)

    def test_with_custom_column_names(self):
        """Test ThresholdSegmentation with custom column names."""
        df = pd.DataFrame(
            {
                "buyer_id": [1, 2, 3, 4, 5, 1, 2, 3],
                "spend_amount": [100, 200, 50, 150, 75, 50, 100, 300],
                "purchase_date": pd.date_range("2023-01-01", periods=8),
            },
        )

        thresholds = [0.5, 1.0]
        segments = ["Low", "High"]

        with option_context("column.customer_id", "buyer_id", "column.unit_spend", "spend_amount"):
            seg = ThresholdSegmentation(
                data=df,
                thresholds=thresholds,
                segments=segments,
            )

            result_df = seg.df
            assert result_df.columns.tolist() == ["buyer_id", "spend_amount", "segment_name"]

    def test_segmentation_with_tied_spend_values(self):
        """Test customers with identical spend are segmented consistently using customer_id as tiebreaker."""
        # Create dataset with multiple customers having identical spend values
        df = pd.DataFrame(
            {
                cols.customer_id: [101, 102, 103, 104, 105, 106, 107, 108],
                cols.unit_spend: [100, 100, 100, 200, 200, 300, 300, 300],
            },
        )

        thresholds = [0.5, 1.0]
        segments = ["Low", "High"]

        seg = ThresholdSegmentation(
            data=df,
            thresholds=thresholds,
            segments=segments,
            zero_value_customers="exclude",
        )
        result = seg.df

        # Expected behavior: customers ordered by (spend, customer_id)
        # With 8 customers and threshold at 0.5:
        # - Percentile ranks: 0.0, 0.143, 0.286, 0.429, 0.571, 0.714, 0.857, 1.0
        # - First 4 customers (ranks ≤ 0.5) → "Low", last 4 (ranks > 0.5) → "High"
        # - Ordering: (100, 101), (100, 102), (100, 103), (200, 104), (200, 105), (300, 106), (300, 107), (300, 108)
        expected_df = pd.DataFrame(
            {
                cols.customer_id: [101, 102, 103, 104, 105, 106, 107, 108],
                cols.unit_spend: [100, 100, 100, 200, 200, 300, 300, 300],
                "segment_name": ["Low", "Low", "Low", "Low", "High", "High", "High", "High"],
            },
        )

        pd.testing.assert_frame_equal(result.sort_values(cols.customer_id, ignore_index=True), expected_df)

    @pytest.mark.parametrize("agg_func", ["sum", "mean"])
    def test_decimal_values_match_float(self, float_transactions, decimal_transactions, agg_func):
        """Decimal spend gives the same segments and float64 values as float spend."""
        result, expected = (
            ThresholdSegmentation(transactions, thresholds=[0.5, 1.0], segments=["Low", "High"], agg_func=agg_func)
            .df.sort_values(cols.customer_id)
            .reset_index(drop=True)
            for transactions in (decimal_transactions, float_transactions)
        )

        pd.testing.assert_frame_equal(result, expected, rtol=1e-9)

    def test_median_of_whole_number_decimals_keeps_the_half(self):
        """A customer whose median is 0.5 units isn't rounded down into the zero segment."""
        transactions = ibis.memtable(
            {cols.customer_id: [1, 1, 2, 2], cols.unit_qty: [0, 1, 4, 7]},
        ).cast({cols.unit_qty: "decimal(38, 0)"})

        result = (
            ThresholdSegmentation(
                transactions,
                thresholds=[0.5, 1.0],
                segments=["Low", "High"],
                value_col=cols.unit_qty,
                agg_func="median",
            )
            .df.sort_values(cols.customer_id)
            .reset_index(drop=True)
        )

        expected = pd.DataFrame(
            {cols.customer_id: [1, 2], cols.unit_qty: [0.5, 5.5], "segment_name": ["Low", "High"]},
        )
        pd.testing.assert_frame_equal(result, expected)

    @pytest.mark.parametrize("group_col", [None, cols.store_id])
    def test_guests_are_left_out(self, guest_sales, group_col):
        """Guest sales aren't one big spender, and don't move the cuts for identified customers."""
        with_guests, identified = guest_sales

        def segments(df: pd.DataFrame) -> pd.DataFrame:
            seg = ThresholdSegmentation(
                df, thresholds=[0.5, 0.8, 1.0], segments=["Light", "Medium", "Heavy"], group_col=group_col
            )
            return seg.df.sort_values(
                [cols.customer_id, *([] if group_col is None else [group_col])], ignore_index=True
            )

        pd.testing.assert_frame_equal(segments(with_guests), segments(identified))


class TestThresholdSegmentationGroupCol:
    """Tests for ThresholdSegmentation group_col functionality."""

    @pytest.fixture
    def store_transaction_df(self):
        """Return a DataFrame with customer transactions across multiple stores."""
        return pd.DataFrame(
            {
                cols.customer_id: [1001, 1002, 1003, 1001, 1002, 1003],
                cols.unit_spend: [500.00, 100.00, 200.00, 50.00, 400.00, 300.00],
                cols.store_id: [2001, 2001, 2001, 2002, 2002, 2002],
            },
        )

    def test_segments_calculated_within_each_group(self, store_transaction_df):
        """Test that segments are calculated independently within each store group."""
        seg = ThresholdSegmentation(
            data=store_transaction_df,
            value_col=cols.unit_spend,
            thresholds=[0.5, 1.0],
            segments=["Low", "High"],
            group_col=cols.store_id,
            zero_value_customers="exclude",
        )

        # With percent_rank and 3 customers per store: rank 0->0.0 (Low), rank 1->0.5 (Low), rank 2->1.0 (High)
        # Store 2001: 1002=100 (Low), 1003=200 (Low), 1001=500 (High)
        # Store 2002: 1001=50 (Low), 1003=300 (Low), 1002=400 (High)
        expected_df = pd.DataFrame(
            {
                cols.customer_id: [1001, 1002, 1003, 1001, 1002, 1003],
                cols.store_id: [2001, 2001, 2001, 2002, 2002, 2002],
                cols.unit_spend: [500.00, 100.00, 200.00, 50.00, 400.00, 300.00],
                "segment_name": ["High", "Low", "Low", "Low", "High", "Low"],
            },
        )

        pd.testing.assert_frame_equal(
            seg.df.sort_values([cols.store_id, cols.customer_id], ignore_index=True), expected_df
        )

    def test_group_col_as_list(self, store_transaction_df):
        """Test that group_col works when provided as a list of columns."""
        store_transaction_df["category_id"] = [301, 301, 301, 301, 301, 301]

        seg = ThresholdSegmentation(
            data=store_transaction_df,
            value_col=cols.unit_spend,
            thresholds=[0.5, 1.0],
            segments=["Low", "High"],
            group_col=[cols.store_id, "category_id"],
            zero_value_customers="exclude",
        )

        result_df = seg.df
        assert result_df.columns.tolist() == [
            cols.customer_id,
            cols.store_id,
            "category_id",
            cols.unit_spend,
            "segment_name",
        ]

    def test_zero_value_separate_segment_within_groups(self):
        """Test that zero-value customers are correctly segmented within each group."""
        df = pd.DataFrame(
            {
                cols.customer_id: [1001, 1002, 1003, 1001, 1002, 1003],
                cols.unit_spend: [500.00, 100.00, 0.00, 50.00, 400.00, 0.00],
                cols.store_id: [2001, 2001, 2001, 2002, 2002, 2002],
            },
        )

        seg = ThresholdSegmentation(
            data=df,
            value_col=cols.unit_spend,
            thresholds=[0.5, 1.0],
            segments=["Low", "High"],
            group_col=cols.store_id,
            zero_value_customers="separate_segment",
        )

        expected_df = pd.DataFrame(
            {
                cols.customer_id: [1001, 1002, 1003, 1001, 1002, 1003],
                cols.store_id: [2001, 2001, 2001, 2002, 2002, 2002],
                cols.unit_spend: [500.00, 100.00, 0.00, 50.00, 400.00, 0.00],
                "segment_name": ["High", "Low", "Zero", "Low", "High", "Zero"],
            },
        )

        pd.testing.assert_frame_equal(
            seg.df.sort_values([cols.store_id, cols.customer_id], ignore_index=True), expected_df
        )

    def test_missing_group_col_raises_error(self):
        """Test that missing group_col column raises ValueError."""
        df = pd.DataFrame(
            {
                cols.customer_id: [1001, 1002, 1003],
                cols.unit_spend: [100.00, 200.00, 300.00],
            },
        )

        with pytest.raises(ValueError, match="group_col references columns not present in the data"):
            ThresholdSegmentation(
                data=df,
                value_col=cols.unit_spend,
                thresholds=[0.5, 1.0],
                segments=["Low", "High"],
                group_col=cols.store_id,
            )
