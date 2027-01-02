"""Tests for the RevenueTree class."""

from __future__ import annotations

import datetime as dt
import math
from typing import TYPE_CHECKING

import ibis
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from matplotlib.axes import Axes

from openretailscience.analysis.revenue_tree import RevenueTree, calc_tree_kpis
from openretailscience.options import ColumnHelper, get_option, option_context
from strategies import FIRST_CUSTOMER, REGION_COL, transactions

if TYPE_CHECKING:
    from collections.abc import Callable

# (customers, transactions, spend, units) per period, chosen so every factor moves: customers 4->5,
# visits/customer 2->3, spend/visit 50->60, units/visit 5->8, price/unit 10->7.5
ALL_FACTORS_MOVE_TOTALS = ((4, 8, 400.0, 40), (5, 15, 900.0, 120))


def _period_totals(
    p1_totals: tuple[int, int, float, int], p2_totals: tuple[int, int, float, int]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the one-row, ungrouped period frames ``calc_tree_kpis`` takes from per-period totals."""
    cols = ColumnHelper()
    columns = [cols.agg.customer_id, cols.agg.transaction_id, cols.agg.unit_spend, cols.agg.unit_qty]
    return pd.DataFrame([p1_totals], columns=columns), pd.DataFrame([p2_totals], columns=columns)


def _ungrouped_periods(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a two-row ``[p1, p2]`` aggregate into one-row period frames that share the label 0."""
    return df.iloc[[0]].reset_index(drop=True), df.iloc[[1]].reset_index(drop=True)


Q1, Q2 = "2025Q1", "2025Q2"
# Customer 1's lines stand in for guest checkouts when the unknown-customer option is set
UNKNOWN_CUSTOMER_VALUES = [None, FIRST_CUSTOMER]
# Lines in the quarter drawn long: a store usually trades in both quarters with ratios that move, while the short
# quarter can be one line, so a store trading in only one quarter still comes up
LONG_QUARTER_LINES = 10
GROUP_COLS = [None, ColumnHelper().store_id, [REGION_COL, ColumnHelper().store_id]]
CUSTOMER_SPLIT_COLS = [
    "customers_new",
    "customers_repeating",
    "customers_lapsed",
    "spend_new_p2",
    "spend_repeating_p1",
    "spend_repeating_p2",
    "spend_lapsed_p1",
    "customers_new_contrib",
    "customers_lapsed_contrib",
]
PRICE_SPLIT_COLS = [
    "price_paid_diff",
    "price_paid_pct_diff",
    "price_paid_contrib",
    "product_mix_diff",
    "product_mix_contrib",
    "product_new_dropped_diff",
    "product_new_dropped_contrib",
    "matched_spend_pct_p1",
    "matched_spend_pct_p2",
]


def _two_quarters(q1: pd.DataFrame, q2: pd.DataFrame, include_quantity: bool) -> pd.DataFrame:
    """Label two drawn frames as consecutive quarters, with one transaction per customer, store and day.

    Args:
        q1 (pd.DataFrame): Lines drawn by ``transactions`` for the first quarter.
        q2 (pd.DataFrame): Lines drawn by ``transactions`` for the second quarter.
        include_quantity (bool): Whether to keep the unit quantity column.

    Returns:
        pd.DataFrame: Both quarters' lines with a ``period`` label and a transaction ID.
    """
    cols = ColumnHelper()
    df = pd.concat([q1.assign(period=Q1), q2.assign(period=Q2)], ignore_index=True)
    df[cols.transaction_id] = df.groupby(["period", cols.customer_id, cols.store_id, cols.transaction_date]).ngroup()
    return df if include_quantity else df.drop(columns=cols.unit_qty)


def _basket_sales(lines: list[tuple[str, int | None, float, float]]) -> pd.DataFrame:
    """Build sales from (period, product, units, spend) lines, each period one basket by the same customer."""
    cols = ColumnHelper()
    df = pd.DataFrame(lines, columns=["period", cols.product_id, cols.unit_qty, cols.unit_spend])
    df[cols.product_id] = df[cols.product_id].astype("Int64")
    return df.assign(**{cols.customer_id: 61627, cols.transaction_id: df["period"].map({Q1: 120001, Q2: 120002})})


@pytest.fixture(autouse=True)
def cleanup_figures():
    """Clean up matplotlib figures after each test."""
    yield
    plt.close("all")


class TestRevenueTree:
    """Test the RevenueTree class."""

    @pytest.fixture
    def cols(self):
        """Return a ColumnHelper instance."""
        return ColumnHelper()

    @pytest.fixture
    def contrib_cols(self, cols: ColumnHelper) -> list[str]:
        """Every contribution column, top of the tree first."""
        return [
            cols.agg.customer_id_contrib,
            cols.calc.spend_per_cust_contrib,
            cols.calc.trans_per_cust_contrib,
            cols.calc.spend_per_trans_contrib,
            cols.calc.units_per_trans_contrib,
            cols.calc.price_per_unit_contrib,
        ]

    @pytest.mark.parametrize("dropped_col", ["unit_spend", "period"])
    def test_dataframe_missing_required_columns(self, cols: ColumnHelper, dropped_col: str):
        """Missing spend or period columns are rejected before any aggregation runs."""
        df = pd.DataFrame(
            {
                cols.customer_id: [1, 2, 3],
                cols.transaction_id: [9001, 9002, 9003],
                cols.unit_spend: [20.0, 35.5, 12.0],
                "period": ["P1", "P2", "P1"],
            },
        ).drop(columns=getattr(cols, dropped_col, dropped_col))
        with pytest.raises(ValueError, match="Input data is missing required columns"):
            RevenueTree(data=df, period_col="period", p1_value="P1", p2_value="P2")

    def test_dataframe_missing_group_col(self, cols: ColumnHelper):
        """Test that an error naming group_col is raised when a single group_col is missing."""
        data = {
            cols.customer_id: [1, 2, 3],
            cols.unit_spend: [100, 200, 300],
            cols.transaction_date: ["2023-01-01", "2023-06-02", "2023-01-03"],
            "period": ["P1", "P2", "P1"],
        }
        df = pd.DataFrame(data)

        with pytest.raises(ValueError) as excinfo:
            RevenueTree(data=df, period_col="period", p1_value="P1", p2_value="P2", group_col="group_id")
        assert "group_col references columns not present in the data" in str(excinfo.value)
        assert "group_id" in str(excinfo.value)

    def test_dataframe_missing_group_cols_list(self, cols: ColumnHelper):
        """Test that an error is raised when the DataFrame is missing group_col columns from a list."""
        data = {
            cols.customer_id: [1, 2, 3],
            cols.transaction_id: [1, 2, 3],
            cols.unit_spend: [100, 200, 300],
            cols.transaction_date: ["2023-01-01", "2023-06-02", "2023-01-03"],
            "period": ["P1", "P2", "P1"],
            "region": ["North", "South", "North"],
        }
        df = pd.DataFrame(data)

        with pytest.raises(ValueError) as excinfo:
            RevenueTree(data=df, period_col="period", p1_value="P1", p2_value="P2", group_col=["region", "store"])
        assert "group_col references columns not present in the data" in str(excinfo.value)
        assert "store" in str(excinfo.value)

    @pytest.mark.parametrize("include_quantity", [True, False])
    def test_agg_data_no_group(self, cols: ColumnHelper, include_quantity: bool):
        """Test the _agg_data method with no group_col."""
        df = pd.DataFrame(
            {
                cols.customer_id: [1, 2, 3, 4, 5, 6],
                cols.transaction_id: [1, 2, 3, 4, 5, 6],
                cols.unit_spend: [100.0, 200.0, 300.0, 400.0, 500.0, 600.0],
                cols.transaction_date: [
                    "2023-01-01",
                    "2023-01-05",
                    "2023-01-03",
                    "2023-01-06",
                    "2023-01-02",
                    "2023-01-04",
                ],
                "period": ["P1", "P2", "P1", "P2", "P1", "P2"],
            },
        )

        expected_p1 = pd.DataFrame(
            {cols.agg.customer_id: [3], cols.agg.transaction_id: [3], cols.agg.unit_spend: [900.0]}
        )
        expected_p2 = pd.DataFrame(
            {cols.agg.customer_id: [3], cols.agg.transaction_id: [3], cols.agg.unit_spend: [1200.0]}
        )

        if include_quantity:
            df[cols.unit_qty] = [1, 2, 3, 4, 5, 6]
            expected_p1[cols.agg.unit_qty] = [9]
            expected_p2[cols.agg.unit_qty] = [12]

        p1_df, p2_df = RevenueTree._agg_data(data=df, period_col="period", p1_value="P1", p2_value="P2")

        pd.testing.assert_frame_equal(p1_df, expected_p1)
        pd.testing.assert_frame_equal(p2_df, expected_p2)

    @pytest.mark.parametrize("include_quantity", [True, False])
    @pytest.mark.parametrize(
        ("store_ids", "spends", "units", "expected_p1", "expected_p2"),
        [
            # Both stores trade in both periods
            (
                [101, 101, 101, 102, 102, 102],
                [100.0, 200.0, 300.0, 400.0, 500.0, 600.0],
                [1, 2, 3, 4, 5, 6],
                {101: (2, 400.0, 4), 102: (1, 500.0, 5)},
                {101: (1, 200.0, 2), 102: (2, 1000.0, 10)},
            ),
            # Store 103 trades only in P1, so it is absent from the P2 frame
            (
                [101, 101, 101, 102, 102, 102, 103],
                [100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0],
                [1, 2, 3, 4, 5, 6, 7],
                {101: (2, 400.0, 4), 102: (1, 500.0, 5), 103: (1, 700.0, 7)},
                {101: (1, 200.0, 2), 102: (2, 1000.0, 10)},
            ),
        ],
    )
    def test_agg_data_with_group(
        self,
        cols: ColumnHelper,
        include_quantity: bool,
        store_ids: list[int],
        spends: list[float],
        units: list[int],
        expected_p1: dict[int, tuple[int, float, int]],
        expected_p2: dict[int, tuple[int, float, int]],
    ) -> None:
        """Each period frame has one row per store present in it, as a Categorical column shared by both periods."""
        df = pd.DataFrame(
            {
                cols.store_id: store_ids,
                cols.customer_id: list(range(1, len(store_ids) + 1)),
                cols.transaction_id: list(range(1, len(store_ids) + 1)),
                cols.unit_spend: spends,
                "period": ["P1", "P2"] * (len(store_ids) // 2) + ["P1"] * (len(store_ids) % 2),
            },
        )
        if include_quantity:
            df[cols.unit_qty] = units
        categories = sorted(set(store_ids))

        p1_df, p2_df = RevenueTree._agg_data(
            df, period_col="period", p1_value="P1", p2_value="P2", group_col=[cols.store_id]
        )

        for result, expected in ((p1_df, expected_p1), (p2_df, expected_p2)):
            expected_df = pd.DataFrame(
                {
                    cols.store_id: pd.Categorical(list(expected), categories=categories),
                    cols.agg.customer_id: [n for n, _, _ in expected.values()],
                    cols.agg.transaction_id: [n for n, _, _ in expected.values()],
                    cols.agg.unit_spend: [spend for _, spend, _ in expected.values()],
                },
            )
            if include_quantity:
                expected_df[cols.agg.unit_qty] = [qty for _, _, qty in expected.values()]
            pd.testing.assert_frame_equal(result.sort_values(cols.store_id, ignore_index=True), expected_df)

    @given(
        long_quarter=transactions(min_lines=LONG_QUARTER_LINES),
        short_quarter=transactions(),
        # Q2 drawn long gives stores that opened in Q2, Q1 drawn long stores that closed after Q1
        q2_long=st.booleans(),
        include_quantity=st.booleans(),
        group_col=st.sampled_from([*GROUP_COLS, ColumnHelper().product_id]),
        unknown_customer_value=st.sampled_from(UNKNOWN_CUSTOMER_VALUES),
    )
    def test_contribs_sum_to_parent(
        self,
        long_quarter: pd.DataFrame,
        short_quarter: pd.DataFrame,
        q2_long: bool,
        include_quantity: bool,
        group_col: str | list[str] | None,
        unknown_customer_value: int | None,
    ) -> None:
        """Sibling contributions sum to their parent, and a store in only one quarter puts its change on its count.

        This holds in the identified tree and, with the unknown-customer option set, in the unknown and total trees.
        Every contribution is finite, and the top pair sums to the tree's spend diff.
        """
        cols = ColumnHelper()
        q1, q2 = (short_quarter, long_quarter) if q2_long else (long_quarter, short_quarter)
        df = _two_quarters(q1, q2, include_quantity)

        with option_context("data.unknown_customer_value", unknown_customer_value):
            tree = RevenueTree(data=df, period_col="period", p1_value=Q1, p2_value=Q2, group_col=group_col).df

        p1, p2, diff, contrib = (
            get_option(f"column.suffix.{s}") for s in ("period_1", "period_2", "difference", "contribution")
        )
        quantity_cols = {cols.calc.units_per_trans_contrib, cols.calc.price_per_unit_contrib, *PRICE_SPLIT_COLS}
        assert quantity_cols & set(tree.columns) == (quantity_cols if include_quantity else set())
        # Per tree: its transactions column and its (*sibling contributions, parent) levels, top first
        identified = [
            (cols.agg.customer_id_contrib, cols.calc.spend_per_cust_contrib, cols.agg.unit_spend_diff),
            (cols.calc.trans_per_cust_contrib, cols.calc.spend_per_trans_contrib, cols.calc.spend_per_cust_contrib),
        ]
        if include_quantity:
            price_parts = ("price_paid", "product_mix", "product_new_dropped")
            identified += [
                (
                    cols.calc.units_per_trans_contrib,
                    cols.calc.price_per_unit_contrib,
                    cols.calc.spend_per_trans_contrib,
                ),
                (*(f"{part}_{contrib}" for part in price_parts), cols.calc.price_per_unit_contrib),
            ]
            np.testing.assert_allclose(
                tree[[f"{part}_{diff}" for part in price_parts]].sum(axis=1, skipna=False),
                tree[cols.calc.price_per_unit_diff],
                atol=1e-6,
            )
        trees = [(cols.agg.transaction_id, identified)]
        if unknown_customer_value is not None:
            for variant in (get_option("column.suffix.unknown_customer"), get_option("column.suffix.total")):
                trans = f"{cols.agg.transaction_id}_{variant}"
                spend_per_trans = f"{cols.calc.spend_per_trans}_{variant}"
                levels = [
                    (f"{trans}_{contrib}", f"{spend_per_trans}_{contrib}", f"{cols.agg.unit_spend}_{variant}_{diff}")
                ]
                if include_quantity:
                    units, price = f"{cols.calc.units_per_trans}_{variant}", f"{cols.calc.price_per_unit}_{variant}"
                    levels.append((f"{units}_{contrib}", f"{price}_{contrib}", f"{spend_per_trans}_{contrib}"))
                trees.append((trans, levels))

        for trans, levels in trees:
            contribs = [col for *siblings, _ in levels for col in siblings]
            assert np.isfinite(tree[contribs]).all().all(), tree[contribs]
            for *siblings, parent in levels:
                np.testing.assert_allclose(
                    tree[siblings].sum(axis=1),
                    tree[parent],
                    rtol=1e-9,
                    atol=1e-6,
                    err_msg=f"{siblings} != {parent}",
                )
            # A group with no transactions in one period puts its whole spend change on the top count factor
            single_period = (tree[f"{trans}_{p1}"] == 0) | (tree[f"{trans}_{p2}"] == 0)
            below_top = tree.loc[single_period, contribs[1:]]
            assert (below_top == 0).all().all(), below_top
        np.testing.assert_allclose(
            tree["customers_new_contrib"] + tree["customers_lapsed_contrib"],
            tree[cols.agg.customer_id_contrib],
            atol=1e-6,
        )

    @given(
        q1=transactions(min_lines=LONG_QUARTER_LINES),
        q2=transactions(),
        group_col=st.sampled_from(GROUP_COLS),
        unknown_customer_value=st.sampled_from(UNKNOWN_CUSTOMER_VALUES),
    )
    def test_period_totals_add_up_to_input(
        self,
        q1: pd.DataFrame,
        q2: pd.DataFrame,
        group_col: str | list[str] | None,
        unknown_customer_value: int | None,
    ) -> None:
        """Each quarter's spend summed over groups is the input's, and identified plus unknown sales are the total.

        New, repeating and lapsed customers and their spend add up to the identified customers and spend.
        """
        cols = ColumnHelper()
        df = _two_quarters(q1, q2, include_quantity=True)

        with option_context("data.unknown_customer_value", unknown_customer_value):
            rt = RevenueTree(data=df, period_col="period", p1_value=Q1, p2_value=Q2, group_col=group_col)

        unknown, total = get_option("column.suffix.unknown_customer"), get_option("column.suffix.total")
        spend = cols.agg.unit_spend if unknown_customer_value is None else f"{cols.agg.unit_spend}_{total}"
        for period, label in ((get_option("column.suffix.period_1"), Q1), (get_option("column.suffix.period_2"), Q2)):
            assert math.isclose(
                rt.df[f"{spend}_{period}"].sum(), df.loc[df["period"] == label, cols.unit_spend].sum(), rel_tol=1e-9
            )
            if unknown_customer_value is not None:
                for measure in (cols.agg.unit_spend, cols.agg.unit_qty):
                    np.testing.assert_allclose(
                        rt.df[f"{measure}_{period}"] + rt.df[f"{measure}_{unknown}_{period}"],
                        rt.df[f"{measure}_{total}_{period}"],
                    )
        for repeating, other, parent in (
            ("customers_repeating", "customers_lapsed", cols.agg.customer_id_p1),
            ("customers_repeating", "customers_new", cols.agg.customer_id_p2),
            ("spend_repeating_p1", "spend_lapsed_p1", cols.agg.unit_spend_p1),
            ("spend_repeating_p2", "spend_new_p2", cols.agg.unit_spend_p2),
        ):
            np.testing.assert_allclose(rt.df[repeating] + rt.df[other], rt.df[parent], atol=1e-6, err_msg=parent)

    @given(
        q1=transactions(),
        # Q2 is the long quarter, so a store that opened in Q2 gives p1 = 0
        q2=transactions(min_lines=LONG_QUARTER_LINES),
        include_quantity=st.booleans(),
        group_col=st.sampled_from(GROUP_COLS),
        unknown_customer_value=st.sampled_from(UNKNOWN_CUSTOMER_VALUES),
    )
    def test_diffs_follow_period_values(
        self,
        q1: pd.DataFrame,
        q2: pd.DataFrame,
        include_quantity: bool,
        group_col: str | list[str] | None,
        unknown_customer_value: int | None,
    ) -> None:
        """Every ``_diff`` is p2 - p1, every ``_pct_diff`` is diff / p1 or NaN when p1 is 0, and nothing is inf."""
        df = _two_quarters(q1, q2, include_quantity)

        with option_context("data.unknown_customer_value", unknown_customer_value):
            rt = RevenueTree(data=df, period_col="period", p1_value=Q1, p2_value=Q2, group_col=group_col)

        p1, p2, diff, pct_diff = (
            get_option(f"column.suffix.{s}") for s in ("period_1", "period_2", "difference", "percent_difference")
        )
        # The customer and price splits report period values without a diff
        split_cols = {*CUSTOMER_SPLIT_COLS, *PRICE_SPLIT_COLS}
        for metric in [
            col.removesuffix(f"_{p1}") for col in rt.df.columns if col.endswith(f"_{p1}") and col not in split_cols
        ]:
            p1_values = rt.df[f"{metric}_{p1}"]
            pd.testing.assert_series_equal(
                rt.df[f"{metric}_{diff}"], rt.df[f"{metric}_{p2}"] - p1_values, check_names=False
            )
            pd.testing.assert_series_equal(
                rt.df[f"{metric}_{pct_diff}"],
                rt.df[f"{metric}_{diff}"] / p1_values.where(p1_values != 0),
                check_names=False,
            )
        assert not np.isinf(rt.df.select_dtypes("number")).any().any()

    @given(
        q1=transactions(min_lines=LONG_QUARTER_LINES),
        q2=transactions(),
        include_quantity=st.booleans(),
        group_col=st.sampled_from(GROUP_COLS),
        unknown_customer_value=st.sampled_from(UNKNOWN_CUSTOMER_VALUES),
    )
    def test_swapping_periods_negates_contribs(
        self,
        q1: pd.DataFrame,
        q2: pd.DataFrame,
        include_quantity: bool,
        group_col: str | list[str] | None,
        unknown_customer_value: int | None,
    ) -> None:
        """The midpoint weights are symmetric, so comparing Q2 with Q1 reverses every contribution."""
        df = _two_quarters(q1, q2, include_quantity)

        with option_context("data.unknown_customer_value", unknown_customer_value):
            forward = RevenueTree(data=df, period_col="period", p1_value=Q1, p2_value=Q2, group_col=group_col).df
            swapped = RevenueTree(data=df, period_col="period", p1_value=Q2, p2_value=Q1, group_col=group_col).df

        contrib_cols = [col for col in forward.columns if col.endswith(f"_{get_option('column.suffix.contribution')}")]
        # The other way round, a new customer is a lapsed one
        new, lapsed = "customers_new_contrib", "customers_lapsed_contrib"
        expected = -forward[contrib_cols].rename(columns={new: lapsed, lapsed: new})[contrib_cols]
        pd.testing.assert_frame_equal(swapped[contrib_cols], expected)

    @pytest.mark.parametrize("include_unknown", [False, True])
    @pytest.mark.parametrize("include_quantity", [True, False])
    def test_calc_tree_kpis_columns(self, cols: ColumnHelper, include_quantity: bool, include_unknown: bool):
        """The output has p1, p2, diff and pct_diff per metric, plus contrib for each tree factor, in tree order."""
        df = pd.DataFrame(
            {
                cols.agg.customer_id: [3, 3],
                cols.agg.transaction_id: [3, 3],
                cols.agg.unit_spend: [900.0, 1100.0],
            },
            index=["p1", "p2"],
        )
        metrics = [
            (cols.agg.customer_id, True),
            (cols.agg.transaction_id, False),
            (cols.agg.unit_spend, False),
            (cols.calc.spend_per_cust, True),
            (cols.calc.trans_per_cust, True),
            (cols.calc.spend_per_trans, True),
        ]
        if include_quantity:
            df[cols.agg.unit_qty] = [10, 12]
            metrics += [(cols.agg.unit_qty, False), (cols.calc.units_per_trans, True), (cols.calc.price_per_unit, True)]
        if include_unknown:
            df[cols.agg.transaction_id_unknown] = [2, 1]
            df[cols.agg.unit_spend_unknown] = [80.0, 45.0]
            df[cols.agg.transaction_id_total] = [5, 4]
            df[cols.agg.unit_spend_total] = [980.0, 1145.0]
            if include_quantity:
                df[cols.agg.unit_qty_unknown] = [3, 2]
                df[cols.agg.unit_qty_total] = [13, 14]
            for variant in (get_option("column.suffix.unknown_customer"), get_option("column.suffix.total")):
                metrics += [
                    (f"{cols.agg.transaction_id}_{variant}", True),
                    (f"{cols.agg.unit_spend}_{variant}", False),
                    (f"{cols.calc.spend_per_trans}_{variant}", True),
                ]
                if include_quantity:
                    metrics += [
                        (f"{cols.agg.unit_qty}_{variant}", False),
                        (f"{cols.calc.units_per_trans}_{variant}", True),
                        (f"{cols.calc.price_per_unit}_{variant}", True),
                    ]

        result = calc_tree_kpis(*_ungrouped_periods(df))

        suffixes = [
            get_option(f"column.suffix.{s}") for s in ("period_1", "period_2", "difference", "percent_difference")
        ]
        contrib = get_option("column.suffix.contribution")
        expected_columns = [
            f"{metric}_{suffix}"
            for metric, has_contrib in metrics
            for suffix in (*suffixes, *([contrib] if has_contrib else []))
        ]
        assert list(result.columns) == expected_columns

    def test_calc_tree_kpis_pairs_periods_by_group_col(self, cols: ColumnHelper) -> None:
        """Rows are paired by group_col, so a store that closed and one that opened stay separate."""
        totals = {cols.agg.customer_id: [2], cols.agg.transaction_id: [2]}
        p1_df = pd.DataFrame({cols.store_id: ["Store_101"], **totals, cols.agg.unit_spend: [100.0]})
        p2_df = pd.DataFrame({cols.store_id: ["Store_102"], **totals, cols.agg.unit_spend: [300.0]})

        result = calc_tree_kpis(p1_df, p2_df, group_col=cols.store_id)

        expected = pd.DataFrame(
            {
                cols.store_id: ["Store_101", "Store_102"],
                cols.agg.unit_spend_p1: [100.0, 0.0],
                cols.agg.unit_spend_p2: [0.0, 300.0],
            },
        )
        pd.testing.assert_frame_equal(result[[cols.store_id, cols.agg.unit_spend_p1, cols.agg.unit_spend_p2]], expected)

    @pytest.mark.parametrize(
        ("make_p2_df", "group_by_store", "error", "match"),
        [
            (lambda _cols: [False, True], True, TypeError, "p2_df must be a pandas DataFrame"),
            (
                lambda cols: pd.DataFrame(
                    {
                        cols.store_id: ["Store_101", "Store_101"],
                        cols.agg.customer_id: [1, 2],
                        cols.agg.transaction_id: [1, 2],
                        cols.agg.unit_spend: [50.0, 80.0],
                    },
                ),
                True,
                ValueError,
                "p2_df repeats a group_col value",
            ),
            (
                lambda cols: pd.DataFrame(
                    {cols.agg.customer_id: [1], cols.agg.transaction_id: [1], cols.agg.unit_spend: [80.0]},
                ),
                True,
                ValueError,
                "group_col references columns not present in the data",
            ),
            # Two stores and no group_col: there is nothing to pair the rows by
            (
                lambda cols: pd.DataFrame(
                    {
                        cols.store_id: ["Store_101", "Store_102"],
                        cols.agg.customer_id: [1, 2],
                        cols.agg.transaction_id: [1, 2],
                        cols.agg.unit_spend: [50.0, 80.0],
                    },
                ),
                False,
                ValueError,
                "p2_df has 2 rows; pass group_col",
            ),
            # Unknown-customer sales in P2 only: dropping them silently would hide the split
            (
                lambda cols: pd.DataFrame(
                    {
                        cols.store_id: ["Store_101"],
                        cols.agg.customer_id: [1],
                        cols.agg.transaction_id: [1],
                        cols.agg.unit_spend: [80.0],
                        cols.agg.transaction_id_unknown: [2],
                        cols.agg.unit_spend_unknown: [35.0],
                    },
                ),
                True,
                ValueError,
                "both have .* or neither",
            ),
            # Units in P2 only: dropping them silently would hide the units and price nodes
            (
                lambda cols: pd.DataFrame(
                    {
                        cols.store_id: ["Store_101"],
                        cols.agg.customer_id: [1],
                        cols.agg.transaction_id: [1],
                        cols.agg.unit_spend: [80.0],
                        cols.agg.unit_qty: [4],
                    },
                ),
                True,
                ValueError,
                "both have .* or neither",
            ),
        ],
    )
    def test_calc_tree_kpis_rejects_unpairable_input(
        self,
        cols: ColumnHelper,
        make_p2_df: Callable[[ColumnHelper], list[bool] | pd.DataFrame],
        group_by_store: bool,
        error: type[Exception],
        match: str,
    ) -> None:
        """Raises for a non-DataFrame, a repeated or missing group, extra ungrouped rows or one-sided units."""
        p1_df = pd.DataFrame(
            {
                cols.store_id: ["Store_101"],
                cols.agg.customer_id: [1],
                cols.agg.transaction_id: [1],
                cols.agg.unit_spend: [50.0],
            },
        )

        with pytest.raises(error, match=match):
            calc_tree_kpis(p1_df, make_p2_df(cols), group_col=cols.store_id if group_by_store else None)

    @pytest.mark.parametrize(
        ("p1_totals", "p2_totals", "expected_contribs"),
        [
            (*ALL_FACTORS_MOVE_TOTALS, (140.0, 360.0, 247.5, 112.5, 295.3125, -182.8125)),
            # Visits per customer (T=1) and units per basket (U=2) are flat, so both contribute nothing
            ((2, 2, 20.0, 4), (4, 4, 60.0, 8), (25.0, 15.0, 0.0, 15.0, 0.0, 15.0)),
            # Nothing in either period (e.g. a store with only guest checkouts): every factor contributes 0
            ((0, 0, 0.0, 0), (0, 0, 0.0, 0), (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
            # P1 spend recorded against zero units can't be split into units x price, so both are NaN
            (
                (*ALL_FACTORS_MOVE_TOTALS[0][:3], 0),
                ALL_FACTORS_MOVE_TOTALS[1],
                (140.0, 360.0, 247.5, 112.5, np.nan, np.nan),
            ),
        ],
    )
    def test_contribs_use_midpoint_weights(
        self,
        contrib_cols: list[str],
        p1_totals: tuple[int, int, float, int],
        p2_totals: tuple[int, int, float, int],
        expected_contribs: tuple[float, ...],
    ) -> None:
        """Each contribution is the factor's change times the midpoints of its sibling and its ancestors' siblings."""
        result = calc_tree_kpis(*_period_totals(p1_totals, p2_totals))

        expected = pd.DataFrame([expected_contribs], columns=contrib_cols)
        pd.testing.assert_frame_equal(result[contrib_cols], expected)

    @pytest.mark.parametrize(
        ("customer_ids", "unknown_customer_value"),
        [
            pytest.param(
                [1001, 1001, 1002, None, None, None, None, 1001, 1002, 1003, None, None], ibis.null(), id="null_ids"
            ),
            # A null ID is unknown even when a sentinel marks guest checkouts
            pytest.param(
                [1001, 1001, 1002, -1, -1, None, -1, 1001, 1002, 1003, -1, None], -1, id="sentinel_and_null_ids"
            ),
        ],
    )
    def test_unknown_customer_value_splits_identified_and_unknown_sales(
        self, cols: ColumnHelper, customer_ids: list[int | None], unknown_customer_value: int | ibis.Value
    ) -> None:
        """With the option set, the plain metrics cover identified customers; unknown and total sales get columns."""
        df = pd.DataFrame(
            {
                cols.customer_id: customer_ids,
                # Transaction 3 also has a guest line, so the total counts it once
                cols.transaction_id: [1, 2, 3, 4, 5, 6, 3, 7, 8, 9, 10, 11],
                cols.unit_spend: [20.0, 10.0, 15.0, 12.0, 8.0, 10.0, 5.0, 25.0, 15.0, 20.0, 12.0, 9.0],
                cols.unit_qty: [4, 2, 3, 3, 2, 2, 1, 5, 3, 4, 3, 2],
                "period": ["2025Q1"] * 7 + ["2025Q2"] * 5,
            },
        )

        with option_context("data.unknown_customer_value", unknown_customer_value):
            rt = RevenueTree(data=df, period_col="period", p1_value="2025Q1", p2_value="2025Q2")

        p1, p2 = get_option("column.suffix.period_1"), get_option("column.suffix.period_2")
        expected = pd.DataFrame(
            {
                cols.agg.customer_id_p1: [2],
                cols.agg.customer_id_p2: [3],
                cols.agg.unit_spend_p1: [45.0],
                cols.agg.unit_spend_p2: [60.0],
                cols.calc.spend_per_cust_p1: [22.5],
                cols.calc.spend_per_cust_p2: [20.0],
                cols.calc.trans_per_cust_p1: [1.5],
                cols.calc.trans_per_cust_p2: [1.0],
                f"{cols.agg.transaction_id_unknown}_{p1}": [4],
                f"{cols.agg.transaction_id_unknown}_{p2}": [2],
                f"{cols.agg.unit_spend_unknown}_{p1}": [35.0],
                f"{cols.agg.unit_spend_unknown}_{p2}": [21.0],
                f"{cols.agg.unit_qty_unknown}_{p1}": [8],
                f"{cols.agg.unit_qty_unknown}_{p2}": [5],
                f"{cols.agg.transaction_id_total}_{p1}": [6],
                f"{cols.agg.transaction_id_total}_{p2}": [5],
                f"{cols.agg.unit_spend_total}_{p1}": [80.0],
                f"{cols.agg.unit_spend_total}_{p2}": [81.0],
            },
        )
        pd.testing.assert_frame_equal(rt.df[expected.columns], expected)

    def test_store_missing_from_a_period_credits_its_change_to_customers(
        self, cols: ColumnHelper, contrib_cols: list[str]
    ) -> None:
        """A store that opened or closed changed only its customer count, so Customers takes its whole spend change."""
        df = pd.DataFrame(
            {
                cols.store_id: ["Store_101", "Store_101", "Store_102", "Store_103"],
                cols.customer_id: [1, 2, 3, 4],
                cols.transaction_id: [1, 2, 3, 4],
                cols.unit_spend: [100.0, 150.0, 300.0, 80.0],
                cols.unit_qty: [2, 3, 6, 4],
                "period": ["P1", "P2", "P2", "P1"],
            },
        )

        rt = RevenueTree(data=df, period_col="period", p1_value="P1", p2_value="P2", group_col=cols.store_id)

        # Store_102 opened in P2 ($300); Store_103 closed after P1 ($80)
        expected = pd.DataFrame(
            [(300.0, 0.0, 0.0, 0.0, 0.0, 0.0), (-80.0, 0.0, 0.0, 0.0, 0.0, 0.0)], columns=contrib_cols
        )
        pd.testing.assert_frame_equal(
            rt.df.loc[rt.df[cols.store_id].isin(["Store_102", "Store_103"]), contrib_cols].reset_index(drop=True),
            expected,
        )

    @pytest.mark.parametrize("group_by_store", [False, True])
    @pytest.mark.parametrize(
        ("p1_value", "p2_value", "match"),
        [
            ("2023-Q1", "2023-q2", r"p2_value '2023-q2' .*\['2023-Q1', '2023-Q2'\]"),
            ("2022-Q4", "2023-Q2", r"p1_value '2022-Q4' .*\['2023-Q1', '2023-Q2'\]"),
            ("2023-Q1", "2023-Q1", "must be different"),
        ],
    )
    def test_unusable_period_values_raise(
        self, cols: ColumnHelper, group_by_store: bool, p1_value: str, p2_value: str, match: str
    ) -> None:
        """A period value with no rows (e.g. a typo) or two equal values raise instead of a misleading tree."""
        df = pd.DataFrame(
            {
                cols.store_id: ["Store_101", "Store_101"],
                cols.customer_id: [1, 2],
                cols.transaction_id: [1, 2],
                cols.unit_spend: [100.0, 150.0],
                "period": ["2023-Q1", "2023-Q2"],
            },
        )

        with pytest.raises(ValueError, match=match):
            RevenueTree(
                data=df,
                period_col="period",
                p1_value=p1_value,
                p2_value=p2_value,
                group_col=cols.store_id if group_by_store else None,
            )

    def test_date_period_labels_match_date_values(self, cols: ColumnHelper) -> None:
        """Date period values match a date column, though the backend returns the column as Timestamps."""
        df = pd.DataFrame(
            {
                cols.customer_id: [1, 2, 3],
                cols.transaction_id: [1, 2, 3],
                cols.unit_spend: [100.0, 150.0, 200.0],
                "month": [dt.date(2023, 1, 1), dt.date(2023, 1, 1), dt.date(2023, 2, 1)],
            },
        )

        rt = RevenueTree(data=df, period_col="month", p1_value=dt.date(2023, 1, 1), p2_value=dt.date(2023, 2, 1))

        expected = pd.DataFrame({cols.agg.unit_spend_p1: [250.0], cols.agg.unit_spend_p2: [200.0]})
        pd.testing.assert_frame_equal(rt.df[[cols.agg.unit_spend_p1, cols.agg.unit_spend_p2]], expected)

    def test_with_custom_column_names(self, cols: ColumnHelper):
        """Input columns named through the column options give the same tree as the default names."""
        df = pd.DataFrame(
            {
                cols.customer_id: [1, 2, 3, 4],
                cols.transaction_id: [101, 102, 103, 104],
                cols.unit_spend: [100.0, 200.0, 150.0, 300.0],
                cols.unit_qty: [2, 3, 1, 4],
                cols.product_id: [3101, 3102, 3101, 3104],
                "period": ["P1", "P1", "P2", "P2"],
            },
        )
        custom_names = {
            cols.customer_id: "cust_id",
            cols.transaction_id: "txn_id",
            cols.unit_spend: "spend_amt",
            cols.unit_qty: "qty",
            cols.product_id: "sku",
        }
        expected = RevenueTree(data=df, period_col="period", p1_value="P1", p2_value="P2").df

        with option_context(
            "column.customer_id",
            "cust_id",
            "column.transaction_id",
            "txn_id",
            "column.unit_spend",
            "spend_amt",
            "column.unit_quantity",
            "qty",
            "column.product_id",
            "sku",
        ):
            result = RevenueTree(
                data=df.rename(columns=custom_names),
                period_col="period",
                p1_value="P1",
                p2_value="P2",
            ).df

        pd.testing.assert_frame_equal(result, expected)

    @pytest.mark.parametrize("include_quantity", [True, False])
    def test_agg_data_with_multi_group_cols(self, cols: ColumnHelper, include_quantity: bool):
        """Test the _agg_data method with multiple group columns."""
        df = pd.DataFrame(
            {
                "region": ["North", "North", "North", "South", "South", "South"],
                "store": ["Store_101", "Store_101", "Store_101", "Store_102", "Store_102", "Store_102"],
                cols.customer_id: [1, 2, 3, 4, 5, 6],
                cols.transaction_id: [1, 2, 3, 4, 5, 6],
                cols.unit_spend: [100.0, 200.0, 300.0, 400.0, 500.0, 600.0],
                cols.transaction_date: [
                    "2023-01-01",
                    "2023-01-05",
                    "2023-01-03",
                    "2023-01-06",
                    "2023-01-02",
                    "2023-01-04",
                ],
                "period": ["P1", "P2", "P1", "P2", "P1", "P2"],
            },
        )

        if include_quantity:
            df[cols.unit_qty] = [1, 2, 3, 4, 5, 6]

        p1_df, p2_df = RevenueTree._agg_data(
            df, period_col="period", p1_value="P1", p2_value="P2", group_col=["region", "store"]
        )

        groups = {"region": ["North", "South"], "store": ["Store_101", "Store_102"]}
        expected_p1 = pd.DataFrame(
            {
                **groups,
                cols.agg.customer_id: [2, 1],
                cols.agg.transaction_id: [2, 1],
                cols.agg.unit_spend: [400.0, 500.0],
            },
        )
        expected_p2 = pd.DataFrame(
            {
                **groups,
                cols.agg.customer_id: [1, 2],
                cols.agg.transaction_id: [1, 2],
                cols.agg.unit_spend: [200.0, 1000.0],
            },
        )
        if include_quantity:
            expected_p1[cols.agg.unit_qty] = [4, 5]
            expected_p2[cols.agg.unit_qty] = [2, 10]

        pd.testing.assert_frame_equal(p1_df.sort_values(list(groups), ignore_index=True), expected_p1)
        pd.testing.assert_frame_equal(p2_df.sort_values(list(groups), ignore_index=True), expected_p2)

    def test_revenue_tree_with_multi_group_cols(self, cols: ColumnHelper):
        """Test RevenueTree end-to-end with multiple group columns."""
        df = pd.DataFrame(
            {
                "region": ["North", "North", "South", "South"],
                "store": ["Store_101", "Store_101", "Store_102", "Store_102"],
                cols.customer_id: [1, 2, 3, 4],
                cols.transaction_id: [1, 2, 3, 4],
                cols.unit_spend: [100.0, 200.0, 300.0, 400.0],
                "period": ["P1", "P2", "P1", "P2"],
            },
        )

        rt = RevenueTree(
            data=df,
            period_col="period",
            p1_value="P1",
            p2_value="P2",
            group_col=["region", "store"],
        )

        expected = pd.DataFrame(
            {
                "region": ["North", "South"],
                "store": ["Store_101", "Store_102"],
                cols.agg.unit_spend_p1: [100.0, 300.0],
                cols.agg.unit_spend_p2: [200.0, 400.0],
            },
        )
        pd.testing.assert_frame_equal(
            rt.df[["region", "store", cols.agg.unit_spend_p1, cols.agg.unit_spend_p2]], expected
        )

    @pytest.mark.parametrize("group_by_region", [False, True])
    @pytest.mark.parametrize(
        ("stores", "spends", "expected_stores", "expected_spend_p1", "expected_spend_p2"),
        [
            # Store_101 closed after P1 and Store_102 opened in P2: two rows, not one store compared to the other
            (["Store_101", "Store_102"], [100.0, 300.0], ["Store_101", "Store_102"], [100.0, 0.0], [0.0, 300.0]),
            # Store_101 opened in P2 still sorts ahead of Store_102, which closed after P1
            (["Store_102", "Store_101"], [100.0, 300.0], ["Store_101", "Store_102"], [0.0, 100.0], [300.0, 0.0]),
            # A single store trading in both periods keeps its label
            (["Store_101", "Store_101"], [100.0, 300.0], ["Store_101"], [100.0], [300.0]),
        ],
    )
    def test_two_row_grouped_aggregate_pairs_rows_by_group(
        self,
        cols: ColumnHelper,
        group_by_region: bool,
        stores: list[str],
        spends: list[float],
        expected_stores: list[str],
        expected_spend_p1: list[float],
        expected_spend_p2: list[float],
    ) -> None:
        """Rows are paired across periods by group and sorted by group, even when the aggregate has two rows."""
        df = pd.DataFrame(
            {
                "region": ["North", "North"],
                cols.store_id: stores,
                cols.customer_id: [1, 2],
                cols.transaction_id: [1, 2],
                cols.unit_spend: spends,
                "period": ["P1", "P2"],
            },
        )
        group_col = ["region", cols.store_id] if group_by_region else cols.store_id

        rt = RevenueTree(data=df, period_col="period", p1_value="P1", p2_value="P2", group_col=group_col)

        groups = (
            {"region": ["North"] * len(expected_stores), cols.store_id: expected_stores}
            if group_by_region
            else {cols.store_id: pd.Categorical(expected_stores)}
        )
        expected = pd.DataFrame(
            {**groups, cols.agg.unit_spend_p1: expected_spend_p1, cols.agg.unit_spend_p2: expected_spend_p2},
        )
        pd.testing.assert_frame_equal(rt.df[[*groups, cols.agg.unit_spend_p1, cols.agg.unit_spend_p2]], expected)

    def test_missing_group_value_gets_its_own_row(self, cols: ColumnHelper) -> None:
        """Transactions with no store recorded form a row of their own, after the named stores."""
        df = pd.DataFrame(
            {
                cols.store_id: ["Store_101", "Store_101", None, None],
                cols.customer_id: [1, 2, 3, 4],
                cols.transaction_id: [1, 2, 3, 4],
                cols.unit_spend: [100.0, 150.0, 40.0, 60.0],
                "period": ["P1", "P2", "P1", "P2"],
            },
        )

        rt = RevenueTree(data=df, period_col="period", p1_value="P1", p2_value="P2", group_col=cols.store_id)

        expected = pd.DataFrame(
            {
                cols.store_id: pd.Categorical(["Store_101", None]),
                cols.agg.unit_spend_p1: [100.0, 40.0],
                cols.agg.unit_spend_p2: [150.0, 60.0],
            },
        )
        pd.testing.assert_frame_equal(rt.df[[cols.store_id, cols.agg.unit_spend_p1, cols.agg.unit_spend_p2]], expected)

    @pytest.mark.parametrize("include_qty", [True, False])
    @pytest.mark.parametrize("unknown_customer_value", [None, -1])
    def test_draw_tree_matplotlib(self, cols: ColumnHelper, include_qty: bool, unknown_customer_value: int | None):
        """Test that draw_tree() returns a matplotlib Axes and renders correctly.

        The identified and unidentified revenue nodes appear only when the unknown-customer option was set, and the
        price split only with product IDs, which this data lacks.
        """
        data = {
            # -1 marks a guest checkout
            cols.customer_id: [1, -1, 3, 1, 2, -1],
            cols.transaction_id: [1, 2, 3, 4, 5, 6],
            cols.unit_spend: [100.0, 150.0, 200.0, 120.0, 180.0, 240.0],
            "period": ["P1", "P1", "P1", "P2", "P2", "P2"],
        }

        if include_qty:
            data[cols.unit_qty] = [10, 15, 20, 12, 18, 24]

        df = pd.DataFrame(data)

        with option_context("data.unknown_customer_value", unknown_customer_value):
            rt = RevenueTree(data=df, period_col="period", p1_value="P1", p2_value="P2")

        # Test with default parameters
        ax = rt.draw_tree()
        assert isinstance(ax, Axes)
        assert ax.get_title() == ""  # TreeGrid doesn't set a title by default

        # Test with custom value labels
        ax = rt.draw_tree(value_labels=("Current", "Previous"))
        rendered = " ".join(t.get_text() for t in ax.texts)
        assert "Current" in rendered
        assert "Previous" in rendered

        # Test with custom node labels
        custom_node_labels = [
            "Sales",
            "Shoppers",
            "Sales / Shopper",
            "Trips / Shopper",
            "Sales / Trip",
        ]
        ax = rt.draw_tree(
            unit_spend_label=custom_node_labels[0],
            customer_id_label=custom_node_labels[1],
            spend_per_customer_label=custom_node_labels[2],
            transactions_per_customer_label=custom_node_labels[3],
            spend_per_transaction_label=custom_node_labels[4],
            units_per_transaction_label="Items / Trip",
            price_per_unit_label="Price / Item",
            identified_spend_label="Member Sales",
            unknown_spend_label="Guest Sales",
        )
        rendered_labels = {t.get_text() for t in ax.texts}
        assert set(custom_node_labels).issubset(rendered_labels)
        split_labels = {"Member Sales", "Guest Sales"}
        if unknown_customer_value is None:
            assert split_labels.isdisjoint(rendered_labels)
        else:
            assert split_labels.issubset(rendered_labels)
        assert {"New", "Repeating", "Lapsed"}.issubset(rendered_labels)
        assert {"Price Paid", "Mix of Products", "New/Dropped Products"}.isdisjoint(rendered_labels)
        assert set(PRICE_SPLIT_COLS).isdisjoint(rt.df.columns)

    def test_draw_tree_with_row_index(self, cols: ColumnHelper):
        """Test that draw_tree() can visualize a specific row from a multi-group RevenueTree."""
        data = {
            "region": ["North", "North", "North", "South", "South", "South"],
            cols.customer_id: [1, 2, 1, 3, 4, 3],
            cols.transaction_id: [1, 2, 3, 4, 5, 6],
            cols.unit_spend: [100.0, 150.0, 120.0, 200.0, 250.0, 220.0],
            cols.unit_qty: [10, 15, 12, 20, 25, 22],
            "period": ["P1", "P1", "P2", "P1", "P1", "P2"],
        }

        df = pd.DataFrame(data)

        rt = RevenueTree(
            data=df,
            period_col="period",
            p1_value="P1",
            p2_value="P2",
            group_col="region",
        )

        # Should have 2 rows (North and South)
        expected_regions = ["North", "South"]
        assert len(rt.df) == len(expected_regions)
        assert rt.df["region"].tolist() == expected_regions

        # Draw first row (North region)
        ax = rt.draw_tree(row_index=0)
        assert isinstance(ax, Axes)
        # Check that the North region's revenue value appears in the plot
        text_strings = [t.get_text() for t in ax.texts]
        # North P2 revenue is 120, P1 revenue is 250 (100 + 150)
        # The formatted values should appear in the text
        assert "120" in text_strings, f"North region P2 revenue '120' should appear in {text_strings}"

        # Draw second row (South region)
        ax = rt.draw_tree(row_index=1)
        assert isinstance(ax, Axes)
        text_strings = [t.get_text() for t in ax.texts]
        # South P2 revenue is 220, P1 revenue is 450 (200 + 250)
        assert "220" in text_strings, f"South region P2 revenue '220' should appear in {text_strings}"

        # Test that out of bounds raises IndexError
        with pytest.raises(IndexError):
            rt.draw_tree(row_index=2)

    @pytest.mark.parametrize("group_col", [None, "category_name"])
    @pytest.mark.parametrize("unknown_customer_value", [None, 1])
    def test_decimal_columns_match_float(
        self, float_transactions, decimal_transactions, group_col, unknown_customer_value
    ):
        """Decimal spend and quantity give the same float64 KPIs as float ones."""
        with option_context("data.unknown_customer_value", unknown_customer_value):
            result, expected = (
                RevenueTree(
                    transactions, period_col="quarter", p1_value="2025Q1", p2_value="2025Q2", group_col=group_col
                ).df
                for transactions in (decimal_transactions, float_transactions)
            )

        pd.testing.assert_frame_equal(result, expected, rtol=1e-9)

    @pytest.fixture
    def coffee_sales(self) -> pd.DataFrame:
        """Two quarters at two stores: 61584 moves from store 101 to 102, 61627 stays, 61348 lapses, 61350 is new.

        Customer 0 and the missing ID are guest checkouts.
        """
        cols = ColumnHelper()
        return pd.DataFrame(
            [
                (Q1, 101, 61627, 1, 20.0),
                (Q1, 101, 61627, 2, 5.0),
                (Q1, 101, 61584, 3, 12.0),
                (Q1, 102, 61348, 4, 30.0),
                (Q1, 101, 0, 5, 7.0),
                (Q2, 101, 61627, 6, 28.0),
                (Q2, 102, 61584, 7, 14.0),
                (Q2, 102, 61350, 8, 9.0),
                (Q2, 102, 0, 9, 6.0),
                (Q2, 102, None, 10, 4.0),
            ],
            columns=["period", cols.store_id, cols.customer_id, cols.transaction_id, cols.unit_spend],
        ).astype({cols.customer_id: "Int64"})

    @pytest.mark.parametrize(
        ("group_col", "unknown_customer_value", "expected"),
        [
            # The guest ID counts as a customer like any other until the option marks it as unknown
            (None, None, [(1, 3, 1, 9.0, 44.0, 48.0, 30.0, 16.875, -16.875)]),
            (None, 0, [(1, 2, 1, 9.0, 37.0, 42.0, 30.0, 59 / 3, -59 / 3)]),
            # Moving store makes 61584 lapsed in the first and new in the second
            (
                "store_id",
                0,
                [(0, 1, 1, 0.0, 25.0, 28.0, 12.0, 0.0, -23.25), (2, 0, 1, 23.0, 0.0, 0.0, 30.0, 41.5, -20.75)],
            ),
        ],
    )
    def test_customers_and_spend_by_period_bought_in(
        self,
        coffee_sales: pd.DataFrame,
        group_col: str | None,
        unknown_customer_value: int | None,
        expected: list[tuple[float, ...]],
    ) -> None:
        """Each customer counts once, by which periods they bought in; rows with no customer count in none."""
        with option_context("data.unknown_customer_value", unknown_customer_value):
            tree = RevenueTree(coffee_sales, period_col="period", p1_value=Q1, p2_value=Q2, group_col=group_col).df

        pd.testing.assert_frame_equal(tree[CUSTOMER_SPLIT_COLS], pd.DataFrame(expected, columns=CUSTOMER_SPLIT_COLS))

    @pytest.mark.parametrize(
        ("lines", "expected"),
        [
            pytest.param(
                # Dearer instant and ground, a shift to the 14.00 beans and new 11.50 pods each raise the average price
                [
                    (Q1, 3101, 1224, 1224 * 4.00),  # Instant coffee 200g
                    (Q1, 3102, 834, 834 * 5.00),  # Ground coffee 227g
                    (Q1, 3103, 476, 476 * 14.00),  # Coffee beans 1kg
                    (Q1, 3104, 358, 358 * 3.20),  # Decaf instant 100g
                    (Q2, 3101, 1076, 1076 * 4.20),
                    (Q2, 3102, 765, 765 * 5.20),
                    (Q2, 3103, 550, 550 * 14.00),
                    (Q2, 3104, 291, 291 * 3.20),
                    (Q2, 3105, 139, 139 * 11.50),  # Espresso pods x40
                ],
                {
                    "price_paid_diff": 0.1364223716318484,
                    "price_paid_pct_diff": 0.023168584106138864,
                    "price_paid_contrib": 389.69050456637495,
                    "product_mix_diff": 0.40736477611122685,
                    "product_mix_contrib": 1163.6374829617196,
                    "product_new_dropped_diff": 0.2593337843298046,
                    "product_new_dropped_contrib": 740.7869549380868,
                    "matched_spend_pct_p1": 1.0,
                    "matched_spend_pct_p2": 1 - 139 * 11.50 / 18726.9,
                },
                id="every_part_moves",
            ),
            pytest.param(
                # Shares move from a quarter to a half, yet every price rose 5%
                [(Q1, 3101, 30, 120.0), (Q1, 3103, 10, 140.0), (Q2, 3101, 20, 84.0), (Q2, 3103, 20, 294.0)],
                {"price_paid_pct_diff": 0.05, "product_new_dropped_diff": 0.0, "matched_spend_pct_p2": 1.0},
                id="same_rise_on_every_product",
            ),
            pytest.param(
                [(Q1, 3101, 10, 40.0), (Q2, 3105, 10, 115.0)],
                {
                    "price_paid_diff": 0.0,
                    "price_paid_pct_diff": np.nan,
                    "product_mix_diff": 0.0,
                    "product_new_dropped_diff": 7.5,
                    "matched_spend_pct_p1": 0.0,
                },
                id="no_product_in_both_periods",
            ),
            pytest.param(
                # 3101 is only refunded in Q2, so only 3102's rise of 1.00 counts, on half then 10/8 of the net units
                [(Q1, 3101, 10, 40.0), (Q1, 3102, 10, 50.0), (Q2, 3102, 10, 60.0), (Q2, 3101, -2, -8.0)],
                {"price_paid_diff": 0.875, "matched_spend_pct_p1": 50 / 90, "matched_spend_pct_p2": 60 / 52},
                id="only_refunds_in_one_period",
            ),
            pytest.param(
                # 3102 is refunded in Q2 but for a 1.00 restocking fee, and 0.1 + 0.2 - 0.3 leaves a trace of units
                [
                    *[(Q1, 3101, 5, 20.0), (Q1, 3102, 5, 25.0), (Q2, 3101, 5, 20.0)],
                    *[(Q2, 3102, 0.1, 0.5), (Q2, 3102, 0.2, 1.0), (Q2, 3102, -0.3, -0.5)],
                ],
                {"price_paid_diff": 0.0, "product_mix_diff": -0.175, "product_new_dropped_diff": -0.125},
                id="weighed_units_net_to_zero",
            ),
            pytest.param(
                # Q1 is fully refunded by weight, leaving a trace of units that no share can be taken of
                [
                    *[(Q1, 3101, 0.1, 1.0), (Q1, 3102, 0.2, 2.0), (Q1, 3101, -0.3, -3.0)],
                    *[(Q2, 3101, 1, 10.0), (Q2, 3102, 1, 10.0)],
                ],
                {"price_paid_diff": np.nan, "product_mix_contrib": np.nan, "product_new_dropped_contrib": np.nan},
                id="weighed_period_nets_to_zero",
            ),
            pytest.param(
                # Q1 is fully refunded and Q2 is a fee without units, so price_per_unit_contrib is NaN too
                [(Q1, 3101, 1, 4.0), (Q1, 3101, -1, -4.0), (Q2, 3105, 0, 5.0)],
                {"price_paid_contrib": np.nan, "product_mix_contrib": np.nan, "product_new_dropped_contrib": np.nan},
                id="spend_without_units_after_an_empty_period",
            ),
            pytest.param(
                [(Q1, 3101, 10, 40.0), (Q1, None, 10, 50.0), (Q2, 3101, 10, 40.0), (Q2, None, 10, 90.0)],
                {"price_paid_diff": 0.0, "product_mix_diff": 0.0, "product_new_dropped_diff": 2.0},
                id="missing_product_ids",
            ),
        ],
    )
    def test_price_split_by_product(
        self, lines: list[tuple[str, int | None, float, float]], expected: dict[str, float]
    ) -> None:
        """Products with net units sold in both periods move price paid and mix; the rest count as new or dropped."""
        tree = RevenueTree(_basket_sales(lines), period_col="period", p1_value=Q1, p2_value=Q2).df

        pd.testing.assert_frame_equal(tree[list(expected)], pd.DataFrame([expected]))

    def test_draw_tree_shows_both_splits(self) -> None:
        """The Diff, Pct Diff and Contribution of the boxes below Customers and Price / Unit add up to theirs."""
        cols = ColumnHelper()
        sales = pd.DataFrame(
            [
                (Q1, 61627, 120001, 3101, 10, 40.0),
                (Q1, 61348, 120002, 3102, 10, 60.0),
                (Q2, 61627, 120003, 3101, 10, 50.0),
                (Q2, 61350, 120004, 3105, 10, 110.0),
            ],
            columns=["period", cols.customer_id, cols.transaction_id, cols.product_id, cols.unit_qty, cols.unit_spend],
        )

        tree = RevenueTree(sales, period_col="period", p1_value=Q1, p2_value=Q2)
        texts = [t.get_text() for t in tree.draw_tree(value_labels=("Q2", "Q1"), customer_id_label="Shoppers").texts]

        # Average price 5 to 8: 3101's rise of 1 on half the units adds 0.5, and 3102 and 3105 the other 2.5
        expected_boxes = [
            ["Shoppers", "Q2", "2", "Q1", "2", "Diff", "0", "Pct Diff", "0.0%", "Contribution", "0"],
            # A customer is worth 65, the average of 50 in Q1 and 80 in Q2
            ["New", "Q2", "1", "Q1", "0", "Diff", "1", "Pct Diff", "50.0%", "Contribution", "65"],
            ["Repeating", "Q2", "1", "Q1", "1", "Diff", "0", "Pct Diff", "0.0%", "Contribution", "0"],
            ["Lapsed", "Q2", "0", "Q1", "1", "Diff", "-1", "Pct Diff", "-50.0%", "Contribution", "-65"],
            ["Price / Unit", "Q2", "8", "Q1", "5", "Diff", "3", "Pct Diff", "60.0%", "Contribution", "60"],
            ["Price Paid", "Q2", "5.5", "Q1", "5", "Diff", "0.5", "Pct Diff", "10.0%", "Contribution", "10"],
            ["Mix of Products", "Q2", "5", "Q1", "5", "Diff", "0", "Pct Diff", "0.0%", "Contribution", "0"],
            ["New/Dropped Products", "Q2", "7.5", "Q1", "5", "Diff", "2.5", "Pct Diff", "50.0%", "Contribution", "50"],
        ]
        for box in expected_boxes:
            start = texts.index(box[0])
            assert texts[start : start + len(box)] == box

    @pytest.mark.parametrize(
        ("hidden_breakdown", "hidden_boxes"),
        [
            ("show_customer_breakdown", {"New", "Repeating", "Lapsed"}),
            ("show_price_per_unit_breakdown", {"Price Paid", "Mix of Products", "New/Dropped Products"}),
            (
                "show_spend_per_transaction_breakdown",
                {"Units / Visit", "Price / Unit", "Price Paid", "Mix of Products", "New/Dropped Products"},
            ),
        ],
    )
    def test_draw_tree_hides_a_breakdown(self, hidden_breakdown: str, hidden_boxes: set[str]) -> None:
        """Hiding a breakdown removes every box below it and no other, and the tree still starts at the left edge."""
        sales = _basket_sales([(Q1, 3101, 10, 40.0), (Q2, 3101, 12, 60.0)])
        tree = RevenueTree(sales, period_col="period", p1_value=Q1, p2_value=Q2)

        full, partial = tree.draw_tree(), tree.draw_tree(**{hidden_breakdown: False})

        full_headers, partial_headers = (
            {t.get_text() for t in ax.texts if t.get_color() == "white"} for ax in (full, partial)
        )
        assert hidden_boxes < full_headers
        assert partial_headers == full_headers - hidden_boxes
        full_left, partial_left = (min(t.get_position()[0] for t in ax.texts) for ax in (full, partial))
        assert partial_left == full_left
