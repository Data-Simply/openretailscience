"""Tests for the ProductAssociation module."""

import uuid

import ibis
import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from openretailscience.analysis.product_association import ProductAssociation
from openretailscience.options import ColumnHelper, option_context
from strategies import FIRST_PRODUCT, transactions

cols = ColumnHelper()

PRODUCTS = 5
BASKETS = {"min_lines": 10, "max_customers": 6, "max_products": PRODUCTS}
# The rule columns each minimum filters on.
MINIMUM_COLUMNS = {
    "min_occurrences": ["occurrences_1", "occurrences_2"],
    "min_cooccurrences": ["cooccurrences"],
    "min_support": ["support"],
    "min_confidence": ["confidence"],
    "min_uplift": ["uplift"],
}
FLOAT_LITERAL_DECIMALS = 12
NO_MINIMUM = {
    "min_occurrences": 1,
    "min_cooccurrences": 1,
    "min_support": 0.0,
    "min_confidence": 0.0,
    "min_uplift": 0.0,
}


class TestProductAssociations:
    """Tests for the ProductAssociations class."""

    @pytest.fixture
    def transactions_df(self) -> pd.DataFrame:
        """Return a sample DataFrame for testing."""
        # fmt: off
        return pd.DataFrame({
            cols.transaction_id: [1, 1, 1, 2, 2, 2, 3, 3, 4, 4, 4, 4, 4, 5],
            "product": ["milk", "bread", "fruit", "butter", "eggs", "fruit", "beer", "diapers",
                        "milk", "bread", "butter", "eggs", "fruit", "bread"],
        })
        # fmt: on

    @pytest.fixture
    def expected_results_single_items_df(self) -> pd.DataFrame:
        """Return the expected results for the single items association analysis."""
        # fmt: off
        return pd.DataFrame(
                {
                    "product_1": [
                        "beer", "bread", "bread", "bread", "bread", "butter", "butter", "butter", "butter", "diapers",
                        "eggs", "eggs", "eggs", "eggs", "fruit", "fruit", "fruit", "fruit", "milk", "milk", "milk",
                        "milk",
                    ],
                    "product_2": [
                        "diapers", "butter", "eggs", "fruit", "milk", "bread", "eggs", "fruit", "milk", "beer", "bread",
                        "butter", "fruit", "milk", "bread", "butter", "eggs", "milk", "bread", "butter", "eggs",
                        "fruit",
                    ],
                    "occurrences_1": [1, 3, 3, 3, 3, 2, 2, 2, 2, 1, 2, 2, 2, 2, 3, 3, 3, 3, 2, 2, 2, 2],
                    "occurrences_2": [1, 2, 2, 3, 2, 3, 2, 3, 2, 1, 3, 2, 3, 2, 3, 2, 2, 2, 3, 2, 2, 3],
                    "cooccurrences": [1, 1, 1, 2, 2, 1, 2, 2, 1, 1, 1, 2, 2, 1, 2, 2, 2, 2, 2, 1, 1, 2],
                    "support": [
                        0.2, 0.2, 0.2, 0.4, 0.4, 0.2, 0.4, 0.4, 0.2, 0.2, 0.2, 0.4, 0.4, 0.2, 0.4, 0.4, 0.4, 0.4, 0.4,
                        0.2, 0.2, 0.4,
                    ],
                    "confidence": [
                        1.0, 0.333333, 0.333333, 0.666667, 0.666667, 0.5, 1.0, 1.0, 0.5, 1.0, 0.5, 1.0, 1.0, 0.5,
                        0.666667, 0.666667, 0.666667, 0.666667, 1.0, 0.5, 0.5, 1.0,
                    ],
                    "uplift": [
                        5.0, 0.833333, 0.833333, 1.111111, 1.666667, 0.833333, 2.5, 1.666667, 1.25, 5.0, 0.833333, 2.5,
                        1.666667, 1.25, 1.111111, 1.666667, 1.666667, 1.666667, 1.666667, 1.25, 1.25, 1.666667,
                    ],
                },
        )
        # fmt: on

    def test_calc_association_all_single_items(self, transactions_df, expected_results_single_items_df):
        """Test calculating association rules for a single item versus another of item for all items."""
        associations_df = ProductAssociation(
            data=transactions_df,
            value_col="product",
            group_col=cols.transaction_id,
        )
        result = associations_df.df
        pd.testing.assert_frame_equal(result, expected_results_single_items_df)

    @given(lines=transactions(**BASKETS))
    def test_rules_match_counts_over_customer_baskets(self, lines):
        """Every ordered product pair a customer bought gets counts, support, confidence and uplift from the baskets."""
        product_1, product_2 = f"{cols.product_id}_1", f"{cols.product_id}_2"
        baskets = lines[[cols.customer_id, cols.product_id]].drop_duplicates()
        total = baskets[cols.customer_id].nunique()
        occurrences = baskets[cols.product_id].value_counts()
        pairs = baskets.merge(baskets, on=cols.customer_id, suffixes=("_1", "_2"))
        pairs = pairs[pairs[product_1] != pairs[product_2]]
        counts = pairs.groupby([product_1, product_2], as_index=False).size()
        occurrences_1 = counts[product_1].map(occurrences)
        occurrences_2 = counts[product_2].map(occurrences)
        support = counts["size"] / total
        expected = pd.DataFrame(
            {
                product_1: counts[product_1],
                product_2: counts[product_2],
                "occurrences_1": occurrences_1,
                "occurrences_2": occurrences_2,
                "cooccurrences": counts["size"],
                "support": support,
                "confidence": counts["size"] / occurrences_1,
                "uplift": support / (occurrences_1 / total * occurrences_2 / total),
            },
        )

        result = ProductAssociation(data=lines, value_col=cols.product_id).df

        pd.testing.assert_frame_equal(result, expected)

    @pytest.mark.parametrize("param", MINIMUM_COLUMNS)
    @given(lines=transactions(**BASKETS), data=st.data())
    def test_target_item_and_minimum_match_filtering_all_rules(self, param, lines, data):
        """A target item and a minimum keep exactly the unfiltered rules that pass, including those at the minimum."""
        all_rules = ProductAssociation(data=lines, value_col=cols.product_id).df
        product = st.integers(FIRST_PRODUCT, FIRST_PRODUCT + PRODUCTS - 1)
        target_item = data.draw(st.none() | product | st.lists(product, min_size=1, max_size=3))
        # Drawn from the rules' own values, so a rule whose value ends within 12 decimals (0.2, 0.5, 1.0) sits exactly
        # at the minimum. Rounded because DuckDB reads a 16-digit literal through a decimal and can land one ulp from
        # the double it came from, while a 12-decimal literal converts exactly.
        values = all_rules[MINIMUM_COLUMNS[param][0]].round(FLOAT_LITERAL_DECIMALS)
        minimum = data.draw(st.sampled_from([NO_MINIMUM[param], *values.tolist()]))
        keep = pd.Series(True, index=all_rules.index)
        if target_item is not None:
            targets = target_item if isinstance(target_item, list) else [target_item]
            keep &= all_rules[f"{cols.product_id}_1"].isin(targets)
        for column in MINIMUM_COLUMNS[param]:
            keep &= all_rules[column] >= minimum

        result = ProductAssociation(
            data=lines, value_col=cols.product_id, target_item=target_item, **{param: minimum}
        ).df

        pd.testing.assert_frame_equal(result, all_rules[keep].reset_index(drop=True))

    @pytest.mark.parametrize(
        ("param", "value", "match"),
        [
            ("min_occurrences", 0, "min_occurrences must be at least 1. Got 0."),
            ("min_cooccurrences", 0, "min_cooccurrences must be at least 1. Got 0."),
            ("min_support", -0.1, r"min_support must be between 0 and 1 \(inclusive\). Got -0.1."),
            ("min_support", 1.1, r"min_support must be between 0 and 1 \(inclusive\). Got 1.1."),
            ("min_confidence", -0.1, r"min_confidence must be between 0 and 1 \(inclusive\). Got -0.1."),
            ("min_confidence", 1.1, r"min_confidence must be between 0 and 1 \(inclusive\). Got 1.1."),
            ("min_uplift", -0.1, "min_uplift must be greater than or equal to 0. Got -0.1."),
        ],
    )
    def test_out_of_range_minimum_names_param_and_value(self, transactions_df, param, value, match):
        """Each out-of-range min_* threshold is rejected naming the parameter and the value passed."""
        with pytest.raises(ValueError, match=match):
            ProductAssociation(
                data=transactions_df, value_col="product", group_col=cols.transaction_id, **{param: value}
            )

    @pytest.mark.parametrize(
        ("param", "value", "match"),
        [
            ("min_occurrences", "5", "min_occurrences must be an integer. Got str."),
            ("min_cooccurrences", 1.5, "min_cooccurrences must be an integer. Got float."),
            ("min_uplift", "1.2", "min_uplift must be a number. Got str."),
        ],
    )
    def test_wrong_type_minimum_names_param(self, transactions_df, param, value, match):
        """A min_* threshold of the wrong type is rejected naming the parameter, not with a bare comparison error."""
        with pytest.raises(TypeError, match=match):
            ProductAssociation(
                data=transactions_df, value_col="product", group_col=cols.transaction_id, **{param: value}
            )

    def test_numpy_minimums_match_python_numbers(self, transactions_df):
        """Thresholds read from a DataFrame as numpy scalars filter the same as their Python equivalents."""
        numpy_result = ProductAssociation(
            data=transactions_df,
            value_col="product",
            group_col=cols.transaction_id,
            min_occurrences=np.int64(2),
            min_support=np.float32(0.25),
            min_uplift=np.float64(1.0),
        ).df
        python_result = ProductAssociation(
            data=transactions_df,
            value_col="product",
            group_col=cols.transaction_id,
            min_occurrences=2,
            min_support=0.25,
            min_uplift=1.0,
        ).df
        pd.testing.assert_frame_equal(numpy_result, python_result)

    def test_calc_association_target_item_empty_list(self, transactions_df):
        """Test that empty target item list raises ValueError."""
        with pytest.raises(ValueError, match="target_item cannot be an empty list"):
            ProductAssociation(
                data=transactions_df,
                value_col="product",
                group_col=cols.transaction_id,
                target_item=[],
            )

    @pytest.mark.parametrize("target_item", [1001, [1001], np.int64(1001)])
    def test_integer_product_ids_accepted_as_target_item(self, transactions_df, target_item):
        """Integer SKUs work as target_item and give the same rules as the matching product names."""
        skus = {"milk": 1001, "bread": 1002, "fruit": 1003, "butter": 1004, "eggs": 1005, "beer": 1006, "diapers": 1007}
        by_name = ProductAssociation(
            data=transactions_df, value_col="product", group_col=cols.transaction_id, target_item="milk"
        ).df
        by_sku = ProductAssociation(
            data=transactions_df.assign(product=transactions_df["product"].map(skus)),
            value_col="product",
            group_col=cols.transaction_id,
            target_item=target_item,
        ).df

        expected = by_name.assign(product_1=by_name["product_1"].map(skus), product_2=by_name["product_2"].map(skus))
        pd.testing.assert_frame_equal(
            by_sku.sort_values("product_2", ignore_index=True), expected.sort_values("product_2", ignore_index=True)
        )

    def test_string_target_item_accepted_for_uuid_product_ids(self, transactions_df):
        """A warehouse uuid SKU column takes its IDs as strings and gives the same rules as the product names."""
        skus = {name: str(uuid.uuid5(uuid.NAMESPACE_URL, name)) for name in transactions_df["product"].unique()}
        by_name = ProductAssociation(
            data=transactions_df, value_col="product", group_col=cols.transaction_id, target_item="milk"
        ).df
        uuid_table = ibis.memtable(transactions_df.assign(product=transactions_df["product"].map(skus)))
        by_sku = ProductAssociation(
            data=uuid_table.mutate(product=uuid_table["product"].cast("uuid")),
            value_col="product",
            group_col=cols.transaction_id,
            target_item=skus["milk"],
        ).df

        by_sku = by_sku.assign(product_1=by_sku["product_1"].astype(str), product_2=by_sku["product_2"].astype(str))
        expected = by_name.assign(product_1=by_name["product_1"].map(skus), product_2=by_name["product_2"].map(skus))
        pd.testing.assert_frame_equal(
            by_sku.sort_values("product_2", ignore_index=True), expected.sort_values("product_2", ignore_index=True)
        )

    @pytest.mark.parametrize(
        ("value_col", "target_item", "match"),
        [
            ("sku", "La Roche-Posay", "target_item 'La Roche-Posay' doesn't match value_col 'sku' \\(int64\\)"),
            ("product", 1001, "target_item 1001 doesn't match value_col 'product' \\(string\\)"),
        ],
        ids=["name_for_integer_sku", "integer_for_product_name"],
    )
    def test_target_item_of_wrong_type_for_value_col_raises(self, transactions_df, value_col, target_item, match):
        """A product name looked up in an integer SKU column (or the reverse) is reported, not sent to the backend."""
        df = transactions_df.assign(sku=transactions_df["product"].factorize()[0] + 1001)
        with pytest.raises(ValueError, match=match):
            ProductAssociation(data=df, value_col=value_col, group_col=cols.transaction_id, target_item=target_item)

    @pytest.mark.parametrize(
        "target_item",
        [["milk", {"invalid": "dict"}], 1001.0, [np.float32(1001)], True],
    )
    def test_calc_association_target_item_invalid_type(self, transactions_df, target_item):
        """Non-str, non-integer target items raise; floats are rejected because float IDs compare inexactly."""
        with pytest.raises(TypeError, match="target_item must contain only str or integer values"):
            ProductAssociation(
                data=transactions_df,
                value_col="product",
                group_col=cols.transaction_id,
                target_item=target_item,
            )

    def test_default_group_col_follows_customer_id_option(self, transactions_df, expected_results_single_items_df):
        """With no group_col, baskets are the column the customer_id option names."""
        custom_df = transactions_df.rename(columns={cols.transaction_id: "basket_id"})

        with option_context("column.customer_id", "basket_id"):
            result = ProductAssociation(data=custom_df, value_col="product").df

        pd.testing.assert_frame_equal(result, expected_results_single_items_df)

    def test_guests_are_left_out_of_customer_baskets(self, guest_sales):
        """Guest sales aren't one customer who bought everything, which would pair every product."""
        with_guests, identified = guest_sales

        result, expected = (
            ProductAssociation(df, value_col="product_name").df.sort_values(
                ["product_name_1", "product_name_2"], ignore_index=True
            )
            for df in (with_guests, identified)
        )

        pd.testing.assert_frame_equal(result, expected)

    def test_guest_transactions_count_as_baskets(self, guest_sales):
        """A guest's basket is a real basket when group_col is the transaction."""
        with_guests, _ = guest_sales
        baskets = with_guests.assign(**{cols.transaction_id: with_guests[cols.transaction_id] // 3})

        result, expected = (
            ProductAssociation(df, value_col="product_name", group_col=cols.transaction_id).df.sort_values(
                ["product_name_1", "product_name_2"], ignore_index=True
            )
            for df in (baskets, baskets.assign(**{cols.customer_id: 1}))
        )

        pd.testing.assert_frame_equal(result, expected)
