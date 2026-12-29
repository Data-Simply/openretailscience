"""Properties that tie the experimental metric classes to each other, on generated transactions."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pandas.testing import assert_frame_equal, assert_series_equal

from openretailscience.experimental.metrics._distribution import POINTS_SCALE
from openretailscience.experimental.metrics.baseline_metrics import BaselineMetrics
from openretailscience.experimental.metrics.item_distribution import ItemDistributionMetrics
from openretailscience.experimental.metrics.promo_decomposition import PromoDecomposition
from openretailscience.experimental.metrics.sales_metrics import SalesMetrics
from openretailscience.experimental.metrics.store_distribution import StoreDistributionMetrics
from openretailscience.experimental.metrics.weekly_distribution import WeeklyDistributionMetrics
from openretailscience.options import ColumnHelper, get_option
from strategies import BRAND_COL, CATEGORY_COL, REGION_COL, transactions

if TYPE_CHECKING:
    import pandas as pd

cols = ColumnHelper()

FEATURE = "feature"
RTOL = 1e-9
STORES_COL = get_option("column.agg.store_id")
STORES_PCT_COL = ColumnHelper.join_options("column.agg.store_id", "column.suffix.percent")
# Lines with returns, and lines with a NULL date, store, spend, quantity or discount.
LINES = st.one_of(transactions(returns=True), transactions(nulls=True))


def _by(result: pd.DataFrame, key: str, column: str) -> pd.Series:
    """Returns ``column`` indexed and sorted by ``key``, unnamed so two classes' columns compare."""
    return result.set_index(key)[column].sort_index().rename(None)


def _baseline_sales(df: pd.DataFrame) -> pd.DataFrame:
    return BaselineMetrics(df, group_col=BRAND_COL).df


def _store_distribution_sales(df: pd.DataFrame) -> pd.DataFrame:
    return StoreDistributionMetrics(df, group_col=BRAND_COL).df


def _promotion_sales(df: pd.DataFrame) -> pd.DataFrame:
    flagged = df.assign(**{FEATURE: (df[cols.unit_discount] > 0).astype(int)})
    by_condition = PromoDecomposition(flagged, promo_flag_cols=FEATURE, group_col=BRAND_COL).df
    return by_condition.groupby(BRAND_COL, as_index=False)["sales"].sum()


class TestSalesAgree:
    """Every class that reports sales reports the same sales."""

    @pytest.mark.parametrize(
        "other_sales",
        [_baseline_sales, _store_distribution_sales, _promotion_sales],
        ids=["baseline", "store_distribution", "promotion_conditions_summed"],
    )
    @given(df=transactions(returns=True))
    def test_sales_by_brand_match_sales_metrics(self, other_sales, df):
        """Sales by brand from each class equal ``SalesMetrics.sales``."""
        expected = _by(SalesMetrics(df, group_col=BRAND_COL).df, BRAND_COL, "sales")
        assert_series_equal(_by(other_sales(df), BRAND_COL, "sales"), expected, rtol=RTOL)


class TestDistributionAgrees:
    """The three distribution classes give the same distribution where their measures coincide."""

    @given(df=LINES)
    def test_tdp_of_one_product_is_its_pct_acv_in_points(self, df):
        """Grouped by product, each group holds one item, so its TDP is that product's % ACV in points."""
        tdp = _by(ItemDistributionMetrics(df, group_col=cols.product_id).df, cols.product_id, "tdp")
        pct_acv = _by(StoreDistributionMetrics(df, group_col=cols.product_id).df, cols.product_id, "pct_acv")
        assert_series_equal(tdp, pct_acv * POINTS_SCALE, rtol=RTOL)

    @given(df=transactions(max_weeks=1, returns=True))
    def test_distribution_weeks_of_one_week_is_pct_acv(self, df):
        """With every line in one week, a brand's summed weekly % ACV is its % ACV over the period."""
        weekly = _by(WeeklyDistributionMetrics(df, group_col=BRAND_COL).df, BRAND_COL, "distribution_weeks")
        pct_acv = _by(StoreDistributionMetrics(df, group_col=BRAND_COL).df, BRAND_COL, "pct_acv")
        assert_series_equal(weekly, pct_acv, rtol=RTOL)


class TestScopeMatchesFiltering:
    """A row scoped by a category or geography column equals the same measure on the input filtered to that value."""

    @given(df=LINES)
    def test_pct_cwd_is_pct_acv_within_the_category(self, df):
        """Inside one category a store's weight is its category spend, so % CWD is % ACV of the filtered input."""
        category = df[CATEGORY_COL].iloc[0]
        scoped = StoreDistributionMetrics(df, group_col=[CATEGORY_COL, BRAND_COL], category_col=CATEGORY_COL).df
        scoped = scoped[scoped[CATEGORY_COL] == category]
        filtered = StoreDistributionMetrics(df[df[CATEGORY_COL] == category], group_col=BRAND_COL).df
        assert_series_equal(_by(scoped, BRAND_COL, "pct_cwd"), _by(filtered, BRAND_COL, "pct_acv"), rtol=RTOL)

    @given(df=LINES)
    def test_geography_cols_match_filtering_to_the_region(self, df):
        """With the region as geography, a region's rows equal the class run on that region's lines alone."""
        region = df[REGION_COL].iloc[0]
        scoped = StoreDistributionMetrics(df, group_col=[REGION_COL, BRAND_COL], geography_cols=REGION_COL).df
        scoped = scoped[scoped[REGION_COL] == region].drop(columns=REGION_COL)
        filtered = StoreDistributionMetrics(df[df[REGION_COL] == region], group_col=BRAND_COL).df
        assert_frame_equal(
            scoped.sort_values(BRAND_COL).reset_index(drop=True),
            filtered.sort_values(BRAND_COL).reset_index(drop=True),
            rtol=RTOL,
        )

    @given(df=LINES)
    def test_share_of_category_within_a_region_matches_filtering(self, df):
        """With the region as geography, a brand's share of category is its share of that region's sales."""
        region = df[REGION_COL].iloc[0]
        scoped = SalesMetrics(df, group_col=[REGION_COL, BRAND_COL], geography_cols=REGION_COL).df
        scoped = scoped[scoped[REGION_COL] == region]
        filtered = SalesMetrics(df[df[REGION_COL] == region], group_col=BRAND_COL).df
        assert_series_equal(
            _by(scoped, BRAND_COL, "sales_share_of_category"),
            _by(filtered, BRAND_COL, "sales_share_of_category"),
            rtol=RTOL,
        )
