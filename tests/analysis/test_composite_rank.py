"""Tests for the CompositeRank class."""

import ibis
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from openretailscience.analysis.composite_rank import VALID_AGG_FUNCS, CompositeRank
from openretailscience.core.validation import VALID_SORT_ORDERS
from openretailscience.options import ColumnHelper
from strategies import CATEGORY_COL, REGION_COL, transactions

cols = ColumnHelper()

LINE_COL = "line"
METRIC_COLS = [cols.unit_spend, cols.unit_qty, cols.unit_discount]
GROUP_COLS = [None, cols.store_id, [REGION_COL, CATEGORY_COL]]
# Enough lines that most groups have several rows to rank.
LINES = transactions(min_lines=10, nulls=True)
RANK_COLS = st.lists(
    st.tuples(st.sampled_from(METRIC_COLS), st.sampled_from(VALID_SORT_ORDERS)),
    min_size=1,
    unique_by=lambda spec: spec[0],
)


class TestCompositeRank:
    """Tests for the CompositeRank class."""

    @pytest.fixture
    def simple_df(self):
        """Create a simple DataFrame fixture for basic tests."""
        return pd.DataFrame(
            {
                "product_id": [1, 2, 3],
                "spend": [100, 150, 75],
                "customers": [20, 30, 15],
            },
        )

    def test_basic_functionality(self):
        """Test the basic functionality of the CompositeRank class."""
        # Create test data
        df = pd.DataFrame(
            {
                "product_id": [1, 2, 3, 4, 5],
                "spend": [100, 150, 75, 200, 125],
                "customers": [20, 30, 15, 40, 25],
                "spend_per_customer": [5.0, 5.0, 5.0, 5.0, 5.0],
            },
        )

        # Test with ascending and descending columns
        rank_cols = [
            ("spend", "desc"),  # Higher spend is better
            ("customers", "desc"),  # Higher customer count is better
            ("spend_per_customer", "desc"),  # Higher spend per customer is better
        ]

        # Create expected dataframe with ranks
        expected_df = pd.DataFrame(
            {
                "product_id": [1, 2, 3, 4, 5],
                "spend": [100, 150, 75, 200, 125],
                "customers": [20, 30, 15, 40, 25],
                "spend_per_customer": [5.0, 5.0, 5.0, 5.0, 5.0],
                "spend_rank": [4, 2, 5, 1, 3],
                "customers_rank": [4, 2, 5, 1, 3],
                "spend_per_customer_rank": [1, 1, 1, 1, 1],
                "composite_rank": [3.0, 1.6666667, 3.6666667, 1.0, 2.3333333],
            },
        )

        # Create instance with mean aggregation
        cr = CompositeRank(data=df, rank_cols=rank_cols, agg_func="mean", ignore_ties=False)

        # Extract only the relevant columns for comparison
        result_subset = cr.df.sort_values("product_id").reset_index(drop=True)

        pd.testing.assert_frame_equal(result_subset, expected_df)

    def test_string_column_specs(self, simple_df):
        """Test that the class accepts string column specifications."""
        # Test with just column names (should default to ascending)
        cr = CompositeRank(data=simple_df, rank_cols=["spend", "customers"], agg_func="mean", ignore_ties=False)

        result = cr.df.sort_values("product_id").reset_index(drop=True)

        expected = pd.DataFrame(
            {
                "product_id": [1, 2, 3],
                "spend": [100, 150, 75],
                "customers": [20, 30, 15],
                "spend_rank": [2, 3, 1],  # Ascending: lowest values (75) get rank 1
                "customers_rank": [2, 3, 1],  # Ascending: lowest values (15) get rank 1
                "composite_rank": [2.0, 3.0, 1.0],
            },
        )

        pd.testing.assert_frame_equal(result, expected)

    def test_tied_values_share_the_lowest_rank(self):
        """Tied values share the best rank of their block, and the next value skips the ranks they fill."""
        df = pd.DataFrame(
            {
                "product_id": [1, 2, 3, 4],
                "spend": [100, 100, 150, 150],
            },
        )

        cr_with_ties = CompositeRank(data=df, rank_cols=[("spend", "desc")], agg_func="mean", ignore_ties=False)

        result_with_ties = cr_with_ties.df.sort_values("product_id").reset_index(drop=True)

        expected_df = pd.DataFrame(
            {
                "product_id": [1, 2, 3, 4],
                "spend": [100, 100, 150, 150],
                "spend_rank": [3, 3, 1, 1],  # Descending: [100, 100] gets rank 3, [150, 150] gets rank 1
                "composite_rank": [3.0, 3.0, 1.0, 1.0],
            },
        )

        pd.testing.assert_frame_equal(result_with_ties, expected_df)

    @given(
        lines=LINES,
        rank_cols=RANK_COLS,
        agg_func=st.sampled_from(VALID_AGG_FUNCS),
        group_col=st.sampled_from(GROUP_COLS),
    )
    def test_ranks_count_the_rows_ranked_ahead(self, lines, rank_cols, agg_func, group_col):
        """A rank is 1 plus the rows ahead of it in its group, nulls last, and composite_rank aggregates the ranks."""
        lines = lines.rename_axis(LINE_COL).reset_index()
        rank_names = [f"{col}_rank" for col, _ in rank_cols]
        expected = lines[[LINE_COL]].copy()
        for col, sort_order in rank_cols:
            values = lines[col] if group_col is None else lines.groupby(group_col, dropna=False)[col]
            ascending = sort_order.startswith("asc")
            expected[f"{col}_rank"] = values.rank(method="min", ascending=ascending, na_option="bottom").astype("int64")
        expected["composite_rank"] = expected[rank_names].agg(agg_func, axis=1)

        result = CompositeRank(data=lines, rank_cols=rank_cols, agg_func=agg_func, group_col=group_col).df

        pd.testing.assert_frame_equal(
            result[[LINE_COL, *rank_names, "composite_rank"]].sort_values(LINE_COL, ignore_index=True),
            expected,
        )

    @given(lines=LINES, rank_cols=RANK_COLS, group_col=st.sampled_from(GROUP_COLS))
    def test_ignore_ties_numbers_each_row_within_its_tied_block(self, lines, rank_cols, group_col):
        """With ignore_ties, ranks are unique within a group, stay in their tied block, and composite_rank uses them."""
        group_cols = [] if group_col is None else [group_col] if isinstance(group_col, str) else group_col
        rank_names = [f"{col}_rank" for col, _ in rank_cols]

        result = CompositeRank(
            data=lines, rank_cols=rank_cols, agg_func="mean", ignore_ties=True, group_col=group_col
        ).df

        for col, sort_order in rank_cols:
            values = result[col] if group_col is None else result.groupby(group_col, dropna=False)[col]
            ascending = sort_order.startswith("asc")
            first = values.rank(method="min", ascending=ascending, na_option="bottom")
            last = values.rank(method="max", ascending=ascending, na_option="bottom")
            assert result[f"{col}_rank"].between(first, last).all()
            assert not result.duplicated([*group_cols, f"{col}_rank"]).any()
        pd.testing.assert_series_equal(result["composite_rank"], result[rank_names].mean(axis=1), check_names=False)

    @pytest.mark.parametrize(
        ("agg_func", "expected_composite_ranks"),
        [
            ("mean", [3.0, 3.6667, 3.3333, 2.3333, 2.6667]),
            ("sum", [9, 11, 10, 7, 8]),
            ("min", [2, 2, 1, 1, 2]),
            ("max", [4, 5, 5, 5, 3]),
        ],
    )
    def test_different_agg_functions(self, agg_func, expected_composite_ranks):
        """Test different aggregation functions using parametrization."""
        df = pd.DataFrame(
            {
                "product_id": [1, 2, 3, 4, 5],
                "spend": [100, 150, 75, 200, 125],  # Ranks descending: 4, 2, 5, 1, 3
                "customers": [30, 10, 20, 40, 25],  # Ranks descending: 2, 5, 4, 1, 3
                "profit": [50, 30, 70, 10, 60],  # Ranks descending: 3, 4, 1, 5, 2
            },
        )
        rank_cols = [("spend", "desc"), ("customers", "desc"), ("profit", "desc")]

        # Create instance with specified aggregation function
        cr = CompositeRank(data=df, rank_cols=rank_cols, agg_func=agg_func, ignore_ties=False)
        result = cr.df.sort_values("product_id").reset_index(drop=True)

        # Create expected results DataFrame
        expected = pd.DataFrame(
            {
                "product_id": [1, 2, 3, 4, 5],
                "spend": [100, 150, 75, 200, 125],
                "customers": [30, 10, 20, 40, 25],
                "profit": [50, 30, 70, 10, 60],
                "spend_rank": [4, 2, 5, 1, 3],
                "customers_rank": [2, 5, 4, 1, 3],
                "profit_rank": [3, 4, 1, 5, 2],
                "composite_rank": expected_composite_ranks,
            },
        )

        pd.testing.assert_frame_equal(
            result,
            expected.sort_values("product_id").reset_index(drop=True),
            rtol=1e-3,
        )

    @pytest.mark.parametrize(
        ("rank_cols", "agg_func", "expected_error_pattern"),
        [
            (
                [],
                "mean",
                "rank_cols must contain at least one column specification",
            ),
            (
                [("spend", "desc"), ("non_existent_column", "asc")],
                "mean",
                r"\['non_existent_column'\]",
            ),
            (
                [("spend", "invalid_sort_order")],
                "mean",
                "sort_order must be one of",
            ),
            (
                [("spend", "desc", "extra_value")],
                "mean",
                "Column specification must be a string or a tuple of",
            ),
            (
                [("spend", "desc")],
                "invalid_func",
                "agg_func must be one of",
            ),
        ],
    )
    def test_invalid_inputs(self, simple_df, rank_cols, agg_func, expected_error_pattern):
        """Test behavior with various invalid inputs."""
        with pytest.raises(ValueError, match=expected_error_pattern):
            CompositeRank(data=simple_df, rank_cols=rank_cols, agg_func=agg_func, ignore_ties=False)

    @pytest.mark.parametrize("sort_order", ["ASC", "Asc", "ASCENDING"])
    def test_sort_order_case_insensitive_ascending(self, simple_df, sort_order):
        """Uppercase ascending sort_order values produce true ascending ranks (regression for #429 bug)."""
        cr = CompositeRank(data=simple_df, rank_cols=[("spend", sort_order)], agg_func="mean")
        result = cr.df.sort_values("product_id").reset_index(drop=True)
        # spend = [100, 150, 75] → ascending ranks are [2, 3, 1]
        assert result["spend_rank"].tolist() == [2, 3, 1]

    @pytest.mark.parametrize("agg_func", ["MEAN", "Mean", "SUM", "Min", "MAX"])
    def test_agg_func_case_insensitive(self, simple_df, agg_func):
        """Mixed-case agg_func produces identical output to the lowercase form (regression for #429 bug)."""
        rank_cols = [("spend", "desc"), ("customers", "desc")]
        upper = CompositeRank(data=simple_df, rank_cols=rank_cols, agg_func=agg_func).df
        lower = CompositeRank(data=simple_df, rank_cols=rank_cols, agg_func=agg_func.lower()).df
        pd.testing.assert_frame_equal(upper, lower)

    def test_ibis_table_input(self, simple_df):
        """Test that the class works with Ibis table input."""
        # Convert to Ibis table
        ibis_table = ibis.memtable(simple_df)

        # Create CompositeRank instance
        cr = CompositeRank(
            data=ibis_table,
            rank_cols=[("spend", "desc"), ("customers", "desc")],
            agg_func="mean",
            ignore_ties=False,
        )

        assert all(col in cr.df.columns for col in ["spend_rank", "customers_rank", "composite_rank"])

    def test_group_vs_global_ranking_difference(self):
        """Test that group-based ranking produces different results than global ranking."""
        df = pd.DataFrame(
            {
                "product_id": [1, 2, 3, 4],
                "category": ["Electronics", "Electronics", "Apparel", "Apparel"],
                "sales": [100, 80, 90, 70],  # Global ranks: 1, 3, 2, 4
            },
        )

        # Global ranking
        global_ranker = CompositeRank(
            data=df,
            rank_cols=[("sales", "desc")],
            agg_func="mean",
            group_col=None,
        )
        global_result = global_ranker.df.sort_values("product_id").reset_index(drop=True)

        # Group-based ranking
        group_ranker = CompositeRank(
            data=df,
            rank_cols=[("sales", "desc")],
            agg_func="mean",
            group_col="category",
        )
        group_result = group_ranker.df.sort_values("product_id").reset_index(drop=True)

        # Expected global rankings (across all products)
        expected_global = pd.DataFrame(
            {
                "product_id": [1, 2, 3, 4],
                "category": ["Electronics", "Electronics", "Apparel", "Apparel"],
                "sales": [100, 80, 90, 70],
                "sales_rank": [1, 3, 2, 4],  # Global ranks based on sales values
                "composite_rank": [1.0, 3.0, 2.0, 4.0],
            },
        )

        # Expected group rankings (within each category)
        expected_group = pd.DataFrame(
            {
                "product_id": [1, 2, 3, 4],
                "category": ["Electronics", "Electronics", "Apparel", "Apparel"],
                "sales": [100, 80, 90, 70],
                "sales_rank": [1, 2, 1, 2],  # Within-group ranks
                "composite_rank": [1.0, 2.0, 1.0, 2.0],
            },
        )

        # Compare global results
        pd.testing.assert_frame_equal(
            global_result,
            expected_global.sort_values("product_id").reset_index(drop=True),
        )

        # Compare group results
        pd.testing.assert_frame_equal(
            group_result,
            expected_group.sort_values("product_id").reset_index(drop=True),
        )

    def test_invalid_group_col(self, simple_df):
        """Test behavior with an invalid group column."""
        with pytest.raises(ValueError, match=r"\['non_existent_group'\]"):
            CompositeRank(
                data=simple_df,
                rank_cols=[("spend", "desc")],
                agg_func="mean",
                group_col="non_existent_group",
            )

    @pytest.mark.parametrize(
        "invalid_group_col",
        [123, 12.5, {"key": "value"}],
    )
    def test_invalid_group_col_type(self, simple_df, invalid_group_col):
        """Test behavior with invalid group_col type."""
        with pytest.raises(TypeError, match="group_col must be a string or list of strings"):
            CompositeRank(
                data=simple_df,
                rank_cols=[("spend", "desc")],
                agg_func="mean",
                group_col=invalid_group_col,
            )

    @pytest.mark.parametrize(
        ("invalid_group_col", "expected_error_message"),
        [
            ([], "group_col must not be an empty list"),
            (["invalid"], r"\['invalid'\]"),
        ],
    )
    def test_invalid_group_col_value(self, simple_df, invalid_group_col, expected_error_message):
        """Test behavior with invalid group_col values."""
        with pytest.raises(ValueError, match=expected_error_message):
            CompositeRank(
                data=simple_df,
                rank_cols=[("spend", "desc")],
                agg_func="mean",
                group_col=invalid_group_col,
            )

    def test_group_col_with_null_values(self):
        """Test behavior when group column contains NULL values."""
        # Test data with None values in group column (common in retail data)
        df = pd.DataFrame(
            {
                "product_id": [1, 2, 3, 4, 5],
                "category": ["Electronics", None, "Apparel", None, "Electronics"],
                "sales": [100, 80, 90, 70, 60],
                "margin": [20, 15, 25, 10, 18],
            },
        )

        ranker = CompositeRank(
            data=df,
            rank_cols=[("sales", "desc"), ("margin", "desc")],
            agg_func="mean",
            group_col="category",
        )

        result = ranker.df.sort_values("product_id").reset_index(drop=True)

        # Create expected results DataFrame
        expected = pd.DataFrame(
            {
                "product_id": [1, 2, 3, 4, 5],
                "category": ["Electronics", None, "Apparel", None, "Electronics"],
                "sales": [100, 80, 90, 70, 60],
                "margin": [20, 15, 25, 10, 18],
                "sales_rank": [1, 1, 1, 2, 2],  # Within-group ranks: Electronics [1,2], NULL [1,2], Apparel [1]
                "margin_rank": [1, 1, 1, 2, 2],  # Within-group ranks: Electronics [1,2], NULL [1,2], Apparel [1]
                "composite_rank": [1.0, 1.0, 1.0, 2.0, 2.0],  # Mean of sales_rank and margin_rank
            },
        )

        pd.testing.assert_frame_equal(
            result,
            expected.sort_values("product_id").reset_index(drop=True),
        )

    @pytest.mark.parametrize(
        ("agg_func", "expected_composite_ranks"),
        [
            ("mean", [1.5, 1.5, 3.0, 1.5, 1.5, 3.0]),
            ("sum", [3, 3, 6, 3, 3, 6]),
            ("min", [1, 1, 3, 1, 1, 3]),
            ("max", [2, 2, 3, 2, 2, 3]),
        ],
    )
    def test_group_agg_functions(self, agg_func, expected_composite_ranks):
        """Test different aggregation functions with group-based ranking."""
        df = pd.DataFrame(
            {
                "product_id": [1, 2, 3, 4, 5, 6],
                "category": ["Electronics", "Electronics", "Electronics", "Apparel", "Apparel", "Apparel"],
                "sales": [1000, 800, 600, 500, 400, 300],  # Within group ranks: E=[1,2,3], A=[1,2,3]
                "margin": [20, 25, 15, 30, 35, 25],  # Within group ranks: E=[2,1,3], A=[2,1,3]
            },
        )

        ranker = CompositeRank(
            data=df,
            rank_cols=[("sales", "desc"), ("margin", "desc")],
            agg_func=agg_func,
            group_col="category",
        )

        result = ranker.df.sort_values("product_id").reset_index(drop=True)

        # Create expected results DataFrame
        expected = pd.DataFrame(
            {
                "product_id": [1, 2, 3, 4, 5, 6],
                "category": ["Electronics", "Electronics", "Electronics", "Apparel", "Apparel", "Apparel"],
                "sales": [1000, 800, 600, 500, 400, 300],
                "margin": [20, 25, 15, 30, 35, 25],
                "sales_rank": [1, 2, 3, 1, 2, 3],  # Within-group ranks for sales
                "margin_rank": [2, 1, 3, 2, 1, 3],  # Within-group ranks for margin
                "composite_rank": expected_composite_ranks,
            },
        )

        pd.testing.assert_frame_equal(
            result,
            expected.sort_values("product_id").reset_index(drop=True),
            rtol=1e-3,
        )

    def test_single_group(self):
        """Test behavior when all data belongs to a single group."""
        df = pd.DataFrame(
            {
                "product_id": [1, 2, 3],
                "category": ["Electronics", "Electronics", "Electronics"],  # All same group
                "sales": [100, 200, 150],
            },
        )

        ranker = CompositeRank(
            data=df,
            rank_cols=[("sales", "desc")],
            agg_func="mean",
            group_col="category",
        )

        result = ranker.df.sort_values("product_id").reset_index(drop=True)

        expected = pd.DataFrame(
            {
                "product_id": [1, 2, 3],
                "category": ["Electronics", "Electronics", "Electronics"],
                "sales": [100, 200, 150],
                "sales_rank": [3, 1, 2],  # Values [100, 200, 150] descending = ranks [3, 1, 2]
                "composite_rank": [3.0, 1.0, 2.0],
            },
        )

        pd.testing.assert_frame_equal(
            result,
            expected.sort_values("product_id").reset_index(drop=True),
        )

    def test_group_with_ibis_table(self):
        """Test that group-based ranking works with Ibis table input."""
        df = pd.DataFrame(
            {
                "product_id": [1, 2, 3, 4],
                "category": ["Electronics", "Electronics", "Apparel", "Apparel"],
                "sales": [100, 80, 90, 70],
            },
        )

        ibis_table = ibis.memtable(df)

        ranker = CompositeRank(
            data=ibis_table,
            rank_cols=[("sales", "desc")],
            agg_func="mean",
            group_col="category",
        )

        result = ranker.df.sort_values("product_id").reset_index(drop=True)

        expected = pd.DataFrame(
            {
                "product_id": [1, 2, 3, 4],
                "category": ["Electronics", "Electronics", "Apparel", "Apparel"],
                "sales": [100, 80, 90, 70],
                "sales_rank": [1, 2, 1, 2],  # Within-group ranks: Electronics [1,2], Apparel [1,2]
                "composite_rank": [1.0, 2.0, 1.0, 2.0],
            },
        )

        pd.testing.assert_frame_equal(
            result,
            expected.sort_values("product_id").reset_index(drop=True),
        )

    def test_group_col_with_list(self):
        """Test group-based ranking with list of group columns."""
        df = pd.DataFrame(
            {
                "product_id": [1, 2, 3, 4, 5, 6, 7, 8],
                "region": ["North", "North", "South", "South", "North", "North", "South", "South"],
                "category": [
                    "Electronics",
                    "Apparel",
                    "Electronics",
                    "Apparel",
                    "Electronics",
                    "Apparel",
                    "Electronics",
                    "Apparel",
                ],
                "sales": [100, 80, 90, 70, 95, 85, 88, 75],
            },
        )

        ranker = CompositeRank(
            data=df,
            rank_cols=[("sales", "desc")],
            agg_func="mean",
            group_col=["region", "category"],  # Group by both region and category
        )

        result = ranker.df.sort_values("product_id").reset_index(drop=True)

        expected = pd.DataFrame(
            {
                "product_id": [1, 2, 3, 4, 5, 6, 7, 8],
                "region": ["North", "North", "South", "South", "North", "North", "South", "South"],
                "category": [
                    "Electronics",
                    "Apparel",
                    "Electronics",
                    "Apparel",
                    "Electronics",
                    "Apparel",
                    "Electronics",
                    "Apparel",
                ],
                "sales": [100, 80, 90, 70, 95, 85, 88, 75],
                "sales_rank": [1, 2, 1, 2, 2, 1, 2, 1],
                "composite_rank": [1.0, 2.0, 1.0, 2.0, 2.0, 1.0, 2.0, 1.0],
            },
        )

        pd.testing.assert_frame_equal(
            result,
            expected.sort_values("product_id").reset_index(drop=True),
        )
