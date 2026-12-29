"""Tests for the Cross Shop module."""

import ibis
import numpy as np
import pandas as pd
import pytest

from openretailscience.analysis.cross_shop import CrossShop
from openretailscience.options import ColumnHelper, option_context

GREENVALE = "Greenvale"
HILLCREST = "Hillcrest"
MEADOW_FARM = "Meadow Farm"
OAKRIDGE = "Oakridge"
BRANDS = [GREENVALE, HILLCREST, MEADOW_FARM]

cols = ColumnHelper()


@pytest.fixture
def brand_lines() -> pd.DataFrame:
    """Transaction lines of eight customers, one with no branded line, and a line with no customer ID."""
    lines = [
        # customer, transaction, brand, spend, units
        (101, 1001, GREENVALE, 8.5, 1),
        (102, 1002, HILLCREST, 12.0, 2),
        (103, 1003, MEADOW_FARM, 5.0, 1),
        (103, 1004, MEADOW_FARM, 3.0, 1),
        (104, 1005, MEADOW_FARM, 4.0, 2),
        (105, 1006, GREENVALE, 9.0, 1),
        (105, 1007, HILLCREST, 14.0, 2),
        (106, 1008, GREENVALE, 7.0, 2),
        (106, 1008, MEADOW_FARM, 6.0, 2),
        (106, 1009, MEADOW_FARM, 6.0, 2),
        (107, 1010, GREENVALE, 4.5, 1),
        (107, 1010, HILLCREST, 6.0, 1),
        (107, 1011, MEADOW_FARM, 6.0, 1),
        (108, 1012, None, 3.0, 1),
        (None, 1013, GREENVALE, 2.0, 1),
    ]
    df = pd.DataFrame(
        lines,
        columns=[cols.customer_id, cols.transaction_id, "brand", cols.unit_spend, cols.unit_qty],
    )
    return df.astype({cols.customer_id: "Int64"})


def _flags(regions: list[tuple[int, ...]]) -> dict[str, pd.Series]:
    """Build the group_1 ... group_n flag columns from one tuple of flags per region."""
    return {f"group_{i + 1}": pd.Series(flags, dtype="int32") for i, flags in enumerate(zip(*regions, strict=True))}


def _with_shares(measures: dict[str, list[float]]) -> dict[str, list[float]]:
    """Follow each measure with its share of the measure's total, in the order the result has them."""
    columns = {}
    for name, values in measures.items():
        columns[name] = values
        columns[f"{name}_share"] = [value / sum(values) for value in values]
    return columns


class TestCrossShop:
    """Tests for the CrossShop class."""

    def test_df_has_one_row_per_region_with_measures_and_shares(self, brand_lines):
        """Each region holds its members, spend, transactions and units, with shares, sorted singles first."""
        cs = CrossShop(brand_lines, label_col="brand")

        expected = pd.DataFrame(
            {
                **_flags([(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1)]),
                "group_labels": [
                    GREENVALE,
                    HILLCREST,
                    MEADOW_FARM,
                    f"{GREENVALE}, {HILLCREST}",
                    f"{GREENVALE}, {MEADOW_FARM}",
                    f"{HILLCREST}, {MEADOW_FARM}",
                    f"{GREENVALE}, {HILLCREST}, {MEADOW_FARM}",
                ],
                **_with_shares(
                    {
                        "members": [1, 1, 2, 1, 1, 0, 1],
                        cols.agg.unit_spend: [8.5, 12.0, 12.0, 23.0, 19.0, 0.0, 16.5],
                        cols.agg.transaction_id: [1, 1, 3, 2, 2, 0, 2],
                        cols.agg.unit_qty: [1, 2, 4, 3, 6, 0, 3],
                    },
                ),
            },
        )
        assert cs.labels == BRANDS
        pd.testing.assert_frame_equal(cs.df, expected)

    def test_table_has_only_regions_with_members(self, brand_lines):
        """The lazy table leaves out the empty region that df fills with zeros."""
        cs = CrossShop(brand_lines, label_col="brand")

        regions = cs.table.execute()

        assert sorted(regions["group_labels"]) == sorted(
            set(cs.df["group_labels"]) - {f"{HILLCREST}, {MEADOW_FARM}"},
        )

    def test_member_table_flags_each_customer_with_a_labelled_row(self, brand_lines):
        """Customers with no labelled row, and the line with no customer ID, have no member row."""
        cs = CrossShop(brand_lines, label_col="brand")

        expected = pd.DataFrame(
            {
                cols.customer_id: [101, 102, 103, 104, 105, 106, 107],
                **_flags([(1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, 1), (1, 1, 0), (1, 0, 1), (1, 1, 1)]),
                "group_labels": [
                    GREENVALE,
                    HILLCREST,
                    MEADOW_FARM,
                    MEADOW_FARM,
                    f"{GREENVALE}, {HILLCREST}",
                    f"{GREENVALE}, {MEADOW_FARM}",
                    f"{GREENVALE}, {HILLCREST}, {MEADOW_FARM}",
                ],
            },
        )
        members = cs.member_table.order_by(cols.customer_id).execute()
        pd.testing.assert_frame_equal(members, expected)

    def test_more_than_three_groups_returns_only_regions_with_members(self, brand_lines):
        """With four groups, the regions nobody is in are left out rather than filled with zeros."""
        lines = brand_lines.fillna({"brand": OAKRIDGE})
        cs = CrossShop(lines, label_col="brand")

        expected = pd.DataFrame(
            {
                "group_labels": [
                    GREENVALE,
                    HILLCREST,
                    MEADOW_FARM,
                    OAKRIDGE,
                    f"{GREENVALE}, {HILLCREST}",
                    f"{GREENVALE}, {MEADOW_FARM}",
                    f"{GREENVALE}, {HILLCREST}, {MEADOW_FARM}",
                ],
                "members": [1, 1, 2, 1, 1, 1, 1],
            },
        )
        assert cs.labels == [*BRANDS, OAKRIDGE]
        pd.testing.assert_frame_equal(cs.df[["group_labels", "members"]], expected)

    def test_numeric_labels_sort_by_value_and_join_as_text(self, brand_lines):
        """Integer labels are numbered in numeric order, and group_labels joins them as text."""
        store_by_brand = {GREENVALE: 12, HILLCREST: 3, MEADOW_FARM: 7}
        lines = brand_lines.dropna(subset="brand").assign(**{cols.store_id: lambda d: d["brand"].map(store_by_brand)})
        cs = CrossShop(lines, label_col=cols.store_id)

        assert cs.labels == [3, 7, 12]
        assert cs.df["group_labels"].tolist() == ["3", "7", "12", "3, 7", "3, 12", "7, 12", "3, 7, 12"]

    def test_units_are_left_out_when_the_data_has_no_unit_quantity(self, brand_lines):
        """Without unit_quantity, the result has members, spend and transactions only."""
        cs = CrossShop(brand_lines.drop(columns=cols.unit_qty), label_col="brand")

        assert cs.df.columns.tolist() == [
            "group_1",
            "group_2",
            "group_3",
            "group_labels",
            "members",
            "members_share",
            cols.agg.unit_spend,
            f"{cols.agg.unit_spend}_share",
            cols.agg.transaction_id,
            f"{cols.agg.transaction_id}_share",
        ]

    def test_unknown_units_stay_null_while_empty_regions_get_zero(self, brand_lines):
        """A region whose unit quantities are all null keeps null units; only regions with no members are zeroed."""
        units = brand_lines[cols.unit_qty].where(brand_lines["brand"] != HILLCREST)
        lines = brand_lines.assign(**{cols.unit_qty: units})
        cs = CrossShop(lines, label_col="brand")

        expected = pd.Series([1, None, 4, 1, 6, 0, 2], dtype="float64", name=cols.agg.unit_qty)
        pd.testing.assert_series_equal(cs.df[cols.agg.unit_qty], expected)

    def test_measure_names_follow_the_agg_options(self, brand_lines):
        """Spend is named from the column.agg.unit_spend option."""
        with option_context("column.agg.unit_spend", "sales"):
            cs = CrossShop(brand_lines, label_col="brand")
            spend = cs.df[["sales", "sales_share"]]

        assert spend["sales"].sum() == pytest.approx(91.0)
        assert spend["sales_share"].sum() == pytest.approx(1.0)

    @pytest.mark.parametrize(
        ("group_col", "unknown_customer_value", "expected_members"),
        [
            pytest.param(None, None, [1, 2, 2, 1, 1, 0, 1], id="unknown_value_off_counts_minus_one"),
            pytest.param(None, -1, [1, 1, 2, 1, 1, 0, 1], id="unknown_value_customer_left_out"),
            pytest.param(cols.transaction_id, -1, [3, 3, 5, 1, 1, 0, 0], id="baskets_keep_guest_baskets"),
        ],
    )
    def test_members_leave_out_unknown_customers_only_when_overlapping_customers(
        self,
        brand_lines,
        group_col,
        unknown_customer_value,
        expected_members,
    ):
        """Null and unknown-customer rows are left out of customer overlap, but their baskets still count."""
        guest = pd.DataFrame(
            {
                cols.customer_id: pd.array([-1], dtype="Int64"),
                cols.transaction_id: [1014],
                "brand": [HILLCREST],
                cols.unit_spend: [5.0],
                cols.unit_qty: [1],
            },
        )
        lines = pd.concat([brand_lines, guest], ignore_index=True)

        with option_context("data.unknown_customer_value", unknown_customer_value):
            cs = CrossShop(lines, label_col="brand", group_col=group_col)
            members = cs.df["members"].tolist()

        assert members == expected_members

    @pytest.mark.parametrize(
        ("brands", "max_groups", "match"),
        [
            pytest.param([GREENVALE], 25, "at least two groups", id="one_group"),
            pytest.param(BRANDS, 2, "more than max_groups=2 groups", id="over_max_groups"),
        ],
    )
    def test_group_count_is_checked_on_first_use(self, brand_lines, brands, max_groups, match):
        """Construction runs no query; the number of groups is checked when the result is first read."""
        cs = CrossShop(brand_lines[brand_lines["brand"].isin(brands)], label_col="brand", max_groups=max_groups)

        with pytest.raises(ValueError, match=match):
            _ = cs.df

    @pytest.mark.parametrize(
        ("brands", "max_groups", "expected_group_labels"),
        [
            pytest.param(
                [GREENVALE, HILLCREST],
                2,
                [GREENVALE, HILLCREST, f"{GREENVALE}, {HILLCREST}"],
                id="two_groups_at_max_groups",
            ),
            pytest.param(
                BRANDS,
                10**12,
                [
                    GREENVALE,
                    HILLCREST,
                    MEADOW_FARM,
                    f"{GREENVALE}, {HILLCREST}",
                    f"{GREENVALE}, {MEADOW_FARM}",
                    f"{HILLCREST}, {MEADOW_FARM}",
                    f"{GREENVALE}, {HILLCREST}, {MEADOW_FARM}",
                ],
                id="max_groups_far_above_label_count",
            ),
        ],
    )
    def test_group_count_within_limits_is_allowed(self, brand_lines, brands, max_groups, expected_group_labels):
        """Two groups, a label count equal to max_groups, and a very large max_groups all give every region."""
        cs = CrossShop(brand_lines[brand_lines["brand"].isin(brands)], label_col="brand", max_groups=max_groups)

        assert cs.labels == brands
        assert cs.df["group_labels"].tolist() == expected_group_labels

    @pytest.mark.parametrize(
        ("kwargs", "drop", "error", "match"),
        [
            pytest.param({"label_col": "category"}, [], ValueError, "label_col references columns", id="missing_label"),
            pytest.param({"label_col": ["brand"]}, [], TypeError, "label_col must be a string", id="label_col_list"),
            pytest.param(
                {"label_col": "brand", "group_col": [cols.customer_id]},
                [],
                TypeError,
                "group_col must be a string",
                id="group_col_list",
            ),
            pytest.param(
                {"label_col": "brand"},
                [cols.transaction_id],
                ValueError,
                cols.transaction_id,
                id="missing_transaction_id",
            ),
            pytest.param(
                {"label_col": "brand", "group_col": cols.store_id},
                [],
                ValueError,
                "group_col references columns",
                id="missing_group_col",
            ),
            pytest.param(
                {"label_col": "brand", "group_col": "brand"},
                [],
                ValueError,
                "label_col and group_col must be different",
                id="label_is_group",
            ),
            pytest.param(
                {"label_col": "brand", "max_groups": 1},
                [],
                ValueError,
                "max_groups must be at least 2",
                id="max_groups_one",
            ),
            pytest.param({"label_col": "brand", "max_groups": 2.5}, [], TypeError, "max_groups", id="max_groups_float"),
        ],
    )
    def test_invalid_arguments_raise(self, brand_lines, kwargs, drop, error, match):
        """A missing or non-string column, a label column that is also the group column, or a bad max_groups raises."""
        with pytest.raises(error, match=match):
            CrossShop(brand_lines.drop(columns=drop), **kwargs)

    @pytest.mark.parametrize("name", ["group_2", "group_labels", cols.agg.unit_spend])
    def test_group_col_named_like_a_member_table_column_raises(self, brand_lines, name):
        """A group_col that shares a name with a flag, group_labels or a measure raises."""
        lines = brand_lines.rename(columns={cols.customer_id: name})

        with pytest.raises(ValueError, match=f"group_col '{name}' clashes"):
            CrossShop(lines, label_col="brand", group_col=name)

    def test_decimal_spend_matches_float(self, float_transactions, decimal_transactions):
        """Decimal spend and quantity give the same float64 totals and shares as float ones."""
        result, expected = (
            CrossShop(transactions, label_col="category_name").df
            for transactions in (decimal_transactions, float_transactions)
        )

        pd.testing.assert_frame_equal(result, expected, rtol=1e-9)

    def test_decimal_total_that_cancels_gives_nan_shares(self):
        """Regions whose decimal spend nets to 0 have no spend share: as floats, 0.10 + 0.20 - 0.30 is not 0."""
        lines = ibis.memtable(
            {
                cols.customer_id: [101, 102, 103, 103],
                cols.transaction_id: [1001, 1002, 1003, 1003],
                "brand": [GREENVALE, HILLCREST, GREENVALE, HILLCREST],
                cols.unit_spend: [0.10, 0.20, -0.30, 0.00],
            },
        ).cast({cols.unit_spend: "decimal(18, 2)"})

        result = CrossShop(lines, label_col="brand").df[[cols.agg.unit_spend, f"{cols.agg.unit_spend}_share"]]

        expected = pd.DataFrame({cols.agg.unit_spend: [0.10, 0.20, -0.30], f"{cols.agg.unit_spend}_share": np.nan})
        pd.testing.assert_frame_equal(result, expected)
