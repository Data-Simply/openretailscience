"""Tests for openretailscience.experimental.metrics.baseline_metrics."""

from functools import partial

import ibis
import numpy as np
import pandas as pd
import pytest
import sqlglot
from hypothesis import given
from hypothesis import strategies as st
from pandas.testing import assert_frame_equal

from openretailscience.experimental.metrics.baseline_metrics import BaselineMetrics
from openretailscience.options import ColumnHelper
from strategies import BRAND_COL, long_histories

cols = ColumnHelper()

BRAND = "brand_name"
CATEGORY = "category_name"
REGION = "region"
SEGMENT = "customer_segment"
YEAR = "year"
STORE_ACV = "store_acv"
PROMO_COLS = [
    "base_sales",
    "incremental_sales",
    "baseline_sales",
    "normal_sales",
    "bump_sales",
    "pct_baseline_sales_to_total_sales",
    "pct_incremental_sales_to_total_sales",
    "pct_increase_in_sales",
    "pct_promoted_sales_incremental",
    "incremental_sales_per_markdown_spend",
    "base_sales_share_of_category_base",
    "incremental_sales_share_of_category_incremental",
    "base_sales_share_of_total_category",
    "incremental_sales_share_of_category_volume",
]
VOLUME_COLS = ["avg_weekly_base_volume"]
STORE_COLS = ["avg_weekly_sales_per_mm_acv"]
STORE_PROMO_COLS = [
    "base_sales_per_mm_acv",
    "avg_weekly_base_sales_per_mm_acv",
    "avg_weekly_incremental_sales_per_mm_acv",
]
PER_MM_COLS = ["base_sales_per_mm_acv", *STORE_COLS, *STORE_PROMO_COLS[1:]]
FLAT_WEEKS = 12
PROMO_WEEK = 6
TEN_WEEKS = 10
SPIKE_WEEK = 5
PRICING_BASE_WEEKS = 13
PRICING_PROMO_WEEKS = 3
PRICING_DISCOUNT = 30.0
# At least 5% of the undiscounted price of every promoted week in this module, so each counts as a price cut.
PROMO_DISCOUNT = 200.0
SPEND_DTYPES = ["float64", "int64", "decimal(18, 2)"]
# ibis dialect name to the sqlglot dialect that reads it back.
WAREHOUSE_DIALECTS = {
    "mssql": "tsql",
    "databricks": "databricks",
    "snowflake": "snowflake",
    "bigquery": "bigquery",
    "oracle": "oracle",
}
ADDITIVITY_RTOL = 1e-9
# Incremental sales can net to zero, where a relative tolerance has nothing to scale by.
ADDITIVITY_ATOL = 1e-6
ADDITIVE_COLS = ["base_sales", "incremental_sales", "baseline_sales"]
# A product or store attribute, a column that splits a store-item-week, and one that changes inside a series.
ADDITIVITY_GROUPINGS = [cols.product_id, cols.store_id, BRAND_COL, cols.customer_id, cols.transaction_date]
# Nine in ten of these frames have incremental sales to add up, against one in six of the default frames.
LONG_HISTORIES = st.one_of(long_histories(nulls=True), long_histories(returns=True))
GAP_WEEKS = range(10, 30)
GAP_SERIES_WEEKS = 40
GAP_PROMO_WEEK = 35


@pytest.fixture
def baseline_weeks(baseline_weeks):
    """Overrides the shared builder so its promoted weeks carry a qualifying ``PROMO_DISCOUNT``."""
    return partial(baseline_weeks, discount=PROMO_DISCOUNT)


@pytest.fixture
def two_brands(baseline_weeks):
    """Two brands with one promoted week each: Coca-Cola 500/week (900 on promo), Pepsi 300/week (500 on promo)."""
    coke = baseline_weeks(
        [500.0] * PROMO_WEEK + [900.0] + [500.0] * 5, promo_weeks={PROMO_WEEK}, product_id=501, brand="Coca-Cola"
    )
    pepsi = baseline_weeks(
        [300.0] * PROMO_WEEK + [500.0] + [300.0] * 5, promo_weeks={PROMO_WEEK}, product_id=502, brand="Pepsi"
    )
    return pd.concat([coke, pepsi], ignore_index=True)


@pytest.fixture
def milk_butter_bread(baseline_weeks):
    """Ten weeks of Dairy (milk 100/week, 150 on promo in week 5; butter 100/week) and Bakery (bread 200/week).

    Bread sells 260 in week 5 without a promotion. Milk and bread are Meadow Farm, butter is Greenvale.
    """
    milk = baseline_weeks(
        [150.0 if week == SPIKE_WEEK else 100.0 for week in range(TEN_WEEKS)],
        promo_weeks={SPIKE_WEEK},
        product_id=501,
        brand="Meadow Farm",
    )
    butter = baseline_weeks([100.0] * TEN_WEEKS, promo_weeks=set(), product_id=502, brand="Greenvale")
    bread = baseline_weeks(
        [260.0 if week == SPIKE_WEEK else 200.0 for week in range(TEN_WEEKS)],
        promo_weeks=set(),
        product_id=503,
        brand="Meadow Farm",
    )
    return pd.concat(
        [
            milk.assign(**{CATEGORY: "Dairy"}),
            butter.assign(**{CATEGORY: "Dairy"}),
            bread.assign(**{CATEGORY: "Bakery"}),
        ],
        ignore_index=True,
    )


@pytest.fixture
def full_input(baseline_weeks):
    """Stores 101 (1 MM) and 102 (2 MM) each sell Meadow Farm milk (Dairy) and bread (Bakery) at 100 a week.

    Twelve weeks, 10 units a week, each line promoted in week 6 without a lift.
    """
    frames = [
        baseline_weeks(
            [100.0] * FLAT_WEEKS,
            store_id=store,
            product_id=product,
            brand="Meadow Farm",
            promo_weeks={PROMO_WEEK},
            quantity=[10.0] * FLAT_WEEKS,
        ).assign(**{CATEGORY: category, STORE_ACV: acv})
        for store, acv in [(101, 1_000_000.0), (102, 2_000_000.0)]
        for product, category in [(501, "Dairy"), (503, "Bakery")]
    ]
    return pd.concat(frames, ignore_index=True)


def _sorted(result, by):
    """Orders a result's rows by ``by``, NULL groups last, so it can be compared with an expected frame."""
    return result.sort_values(by).reset_index(drop=True)


def _pricing_weeks(
    baseline_weeks,
    promo_spend,
    *,
    n_promo=PRICING_PROMO_WEEKS,
    discount=PRICING_DISCOUNT,
    product_id=501,
    brand="Coca-Cola",
):
    """Builds 13 flat weeks at 100, then ``n_promo`` weeks at ``promo_spend`` each discounted by ``discount``."""
    return baseline_weeks(
        [100.0] * PRICING_BASE_WEEKS + [promo_spend] * n_promo,
        promo_weeks=set(range(PRICING_BASE_WEEKS, PRICING_BASE_WEEKS + n_promo)),
        discount=discount,
        product_id=product_id,
        brand=brand,
    )


def _week_of_lines(baseline_weeks, weekly_spend, lines):
    """Builds 12 unpromoted weeks at ``weekly_spend`` whose week 6 is instead the given (spend, discount) lines."""
    weeks = baseline_weeks([weekly_spend] * FLAT_WEEKS, promo_weeks=set())
    promo_lines = weeks.iloc[[PROMO_WEEK] * len(lines)].assign(
        **{cols.unit_spend: [spend for spend, _ in lines], cols.unit_discount: [discount for _, discount in lines]}
    )
    return pd.concat([weeks.drop(index=PROMO_WEEK), promo_lines], ignore_index=True)


def _split_week(baseline_weeks, lines):
    """Builds store 101 selling 100 (10 units) a week to Loyalty for 12 weeks, week 6 replaced by ``lines``.

    Each line is (segment, spend, discount, units).
    """
    weeks = baseline_weeks([100.0] * FLAT_WEEKS, store_id=101, promo_weeks=set(), quantity=[10.0] * FLAT_WEEKS).assign(
        **{SEGMENT: "Loyalty"}
    )
    week_six = weeks.iloc[[PROMO_WEEK] * len(lines)].assign(
        **{
            SEGMENT: [segment for segment, *_ in lines],
            cols.unit_spend: [spend for _, spend, _, _ in lines],
            cols.unit_discount: [discount for _, _, discount, _ in lines],
            cols.unit_qty: [units for *_, units in lines],
        }
    )
    return pd.concat([weeks.drop(index=PROMO_WEEK), week_six], ignore_index=True)


class TestBaselineMetricsEstimate:
    """Base sales as a store-item level times a weekly index, on inputs worked out by hand."""

    @pytest.mark.parametrize(
        ("spend", "promo_weeks", "base", "incremental", "pct_increase"),
        [
            ([500.0] * 12, set(), 6000.0, 0.0, np.nan),
            # Level 500, index 1: each promoted week's base is 500; (2,900 - 1,000) / 1,000.
            ([500.0] * 5 + [1500.0] + [500.0] * 2 + [1400.0] + [500.0] * 3, {5, 8}, 6000.0, 1900.0, 1.9),
            ([500.0] * 5 + [100.0] + [500.0] * 6, {5}, 6000.0, -400.0, -0.8),
            ([500.0, 900.0, 900.0], {1, 2}, 1500.0, 800.0, 0.8),
            # One series: each unpromoted week deflates to the unpromoted mean, so the level is 100.75, and the
            # promoted weeks have index 1. Base 403 + 2 x 100.75 = 604.5 against sales 718.
            ([100.0, 104.0, 97.0, 102.0, 160.0, 155.0], {4, 5}, 604.5, 113.5, 113.5 / 201.5),
            ([500.0] * 12, set(range(12)), np.nan, np.nan, np.nan),
        ],
        ids=["no_promo", "two_promos", "below_baseline", "one_unpromoted_week", "short_history", "all_promoted"],
    )
    def test_promoted_weeks_take_the_level(self, baseline_weeks, spend, promo_weeks, base, incremental, pct_increase):
        """Promoted weeks take level x index; % increase compares sales with base on promoted weeks only."""
        df = baseline_weeks(spend, promo_weeks=promo_weeks)
        result = BaselineMetrics(df).df[["base_sales", "incremental_sales", "pct_increase_in_sales"]]
        expected = pd.DataFrame(
            {"base_sales": [base], "incremental_sales": [incremental], "pct_increase_in_sales": [pct_increase]}
        )
        assert_frame_equal(result, expected)

    @pytest.mark.parametrize(
        ("spend", "promo_weeks", "baseline", "bump"),
        [
            # Level 100 and index 1 in all 52 weeks: expected 5,200 against sales 6,500.
            ([100.0, 150.0] * 26, set(range(1, 52, 2)), 5200.0, 1300.0),
            # With no promotion every week is unpromoted, so index_w = spend_w / mean and expected equals actual.
            ([500.0] * 7 + [2000.0] + [500.0] * 8, set(), 9500.0, 0.0),
            ([500.0] * 4 + [50.0] + [500.0] * 7, set(), 5550.0, 0.0),
        ],
        ids=["every_other_week_promoted", "spike", "dip"],
    )
    def test_baseline_is_expected_sales_in_every_week(self, baseline_weeks, spend, promo_weeks, baseline, bump):
        """Baseline sums level x index over every week; normal and bump follow base and incremental."""
        df = baseline_weeks(spend, promo_weeks=promo_weeks)
        result = BaselineMetrics(df).df[
            ["sales", "baseline_sales", "normal_sales", "bump_sales", "pct_baseline_sales_to_total_sales"]
        ]
        sales = sum(spend)
        expected = pd.DataFrame(
            {
                "sales": [sales],
                "baseline_sales": [baseline],
                "normal_sales": [sales - bump],
                "bump_sales": [bump],
                "pct_baseline_sales_to_total_sales": [baseline / sales],
            }
        )
        assert_frame_equal(result, expected)

    @pytest.mark.parametrize(
        ("group_col", "expected"),
        [
            # m_A = 100, m_B = (9 x 200 + 260) / 10 = 206. Index 300 / 306 in the other weeks and 260 / 206 in week
            # 5, where B is the only kept cell. Level_A = 9 x 100 x 306 / 300 / 9 = 102, so A's promoted week 5 (150)
            # takes 102 x 260 / 206; B is never promoted.
            (None, pd.DataFrame({"incremental_sales": [150.0 - 102.0 * 260.0 / 206.0]})),
            (
                cols.product_id,
                pd.DataFrame({cols.product_id: [501, 502], "incremental_sales": [150.0 - 102.0 * 260.0 / 206.0, 0.0]}),
            ),
        ],
        ids=["ungrouped", "by_item"],
    )
    def test_unpromoted_spike_of_another_item_raises_the_index(self, baseline_weeks, group_col, expected):
        """Item A's promoted week is indexed by item B's unpromoted spike; the ungrouped figure is their sum."""
        item_a = baseline_weeks(
            [150.0 if week == SPIKE_WEEK else 100.0 for week in range(TEN_WEEKS)],
            promo_weeks={SPIKE_WEEK},
            product_id=501,
        )
        item_b = baseline_weeks(
            [260.0 if week == SPIKE_WEEK else 200.0 for week in range(TEN_WEEKS)], promo_weeks=set(), product_id=502
        )
        result = BaselineMetrics(pd.concat([item_a, item_b], ignore_index=True), group_col=group_col).df
        keys = [] if group_col is None else [group_col]
        assert_frame_equal(_sorted(result[[*keys, "incremental_sales"]], keys or "incremental_sales"), expected)

    @pytest.mark.parametrize(
        ("group_col", "expected"),
        [
            (None, pd.DataFrame({"base_sales": [2000.0], "incremental_sales": [200.0]})),
            (
                cols.store_id,
                pd.DataFrame(
                    {cols.store_id: [101, 102], "base_sales": [1000.0, 1000.0], "incremental_sales": [200.0, 0.0]}
                ),
            ),
        ],
        ids=["ungrouped", "by_store"],
    )
    def test_promotion_is_decided_per_store_item_week(self, baseline_weeks, group_col, expected):
        """Store 101's price cut in week 5 (300 against 100) leaves store 102's unpromoted week at its actual."""
        promoted = baseline_weeks(
            [300.0 if week == SPIKE_WEEK else 100.0 for week in range(TEN_WEEKS)],
            store_id=101,
            promo_weeks={SPIKE_WEEK},
        )
        unpromoted = baseline_weeks([100.0] * TEN_WEEKS, store_id=102, promo_weeks=set())
        result = BaselineMetrics(pd.concat([promoted, unpromoted], ignore_index=True), group_col=group_col).df
        keys = [] if group_col is None else [group_col]
        assert_frame_equal(_sorted(result[[*keys, "base_sales", "incremental_sales"]], keys or "base_sales"), expected)

    @pytest.mark.parametrize(
        ("butter_category", "milk_base"),
        [("Bakery", 2000.0), ("Dairy", 1900.0 + 1900.0 / 39)],
        ids=["store_sold_nothing_else_in_the_category", "category_kept_selling"],
    )
    def test_week_without_a_row_is_zero_only_when_the_store_sold_the_category(
        self, baseline_weeks, butter_category, milk_base
    ):
        """Milk sells 100 a week with no row in weeks 10 to 29 and a price cut in week 35; butter sells every week.

        The 20 gap weeks are unknown unless butter sold in milk's category, when they are open at zero sales: the
        level is 1,900 over 19 open weeks or over 39, and week 35 takes it.
        """
        milk = baseline_weeks(
            [300.0 if week == GAP_PROMO_WEEK else 100.0 for week in range(GAP_SERIES_WEEKS)],
            store_id=101,
            promo_weeks={GAP_PROMO_WEEK},
        ).drop(index=GAP_WEEKS)
        butter = baseline_weeks([100.0] * GAP_SERIES_WEEKS, store_id=101, product_id=502, promo_weeks=set())
        df = pd.concat(
            [milk.assign(**{CATEGORY: "Dairy"}), butter.assign(**{CATEGORY: butter_category})], ignore_index=True
        )
        result = BaselineMetrics(df, group_col=cols.product_id, category_col=CATEGORY).df
        expected = pd.DataFrame({cols.product_id: [501, 502], "base_sales": [milk_base, 4000.0]})
        assert_frame_equal(_sorted(result[[cols.product_id, "base_sales"]], cols.product_id), expected)

    def test_baseline_covers_the_weeks_without_a_row(self, baseline_weeks):
        """An item selling 100 every other week has level 500 / 9, expected in all 9 weeks of its span, gaps included.

        The second item sells every week, so the gaps are known weeks with zero sales; its promoted last week leaves
        the first item's baseline at its own unpromoted sales.
        """
        sparse = baseline_weeks([100.0] * 9, promo_weeks=set()).iloc[::2]
        promoted = baseline_weeks([200.0] * 8 + [500.0], product_id=502, promo_weeks={8}, discount=PROMO_DISCOUNT)
        df = pd.concat([sparse, promoted], ignore_index=True)
        result = _sorted(BaselineMetrics(df, group_col=cols.product_id).df, cols.product_id)
        assert result["sales"].tolist() == [500.0, 2100.0]
        assert result["baseline_sales"].tolist() == pytest.approx([500.0, 1800.0])

    @pytest.mark.parametrize(
        ("promo_weeks", "store_sells_butter", "milk_base"),
        [([4, 5], False, 1200.0), ([4, 5], True, 1200.0), ([4, 6], False, 1200.0), ([4, 6], True, 1000.0)],
        ids=["consecutive", "consecutive_butter_sold", "week_between", "week_between_butter_sold"],
    )
    def test_store_item_sold_only_on_promotion(self, baseline_weeks, promo_weeks, store_sells_butter, milk_base):
        """Store 102 sells milk only in two promoted weeks, so its level is pooled over milk's stores: 1,000 / 10.

        Week 5, between weeks 4 and 6, is unknown when store 102 sold nothing else. When the store sold butter it is
        an open week at zero sales, so the store's own level is 0.
        """
        regular = baseline_weeks([100.0] * TEN_WEEKS, store_id=101, promo_weeks=set())
        promo_only = baseline_weeks([300.0] * TEN_WEEKS, store_id=102, promo_weeks=set(promo_weeks)).iloc[promo_weeks]
        frames = [regular, promo_only]
        if store_sells_butter:
            frames.append(baseline_weeks([50.0] * TEN_WEEKS, store_id=102, product_id=502, promo_weeks=set()))
        result = BaselineMetrics(pd.concat(frames, ignore_index=True), group_col=cols.product_id).df
        milk = _sorted(result, cols.product_id).iloc[[0]][["base_sales", "incremental_sales"]]
        assert_frame_equal(milk, pd.DataFrame({"base_sales": [milk_base], "incremental_sales": [1600.0 - milk_base]}))

    def test_week_of_only_returns_in_the_store_is_unknown(self, baseline_weeks):
        """Milk has no row in week 2, when the store's only line is a butter return, so that week is not a zero.

        Milk's level is 400 over the 4 open weeks either side, and its price cut in week 4 takes it.
        """
        milk = baseline_weeks([100.0, 100.0, 0.0, 100.0, 300.0, 100.0], store_id=101, promo_weeks={4}).drop(index=2)
        butter = baseline_weeks([50.0, 50.0, -20.0, 50.0, 50.0, 50.0], store_id=101, product_id=502, promo_weeks=set())
        result = BaselineMetrics(pd.concat([milk, butter], ignore_index=True), group_col=cols.product_id).df
        expected = pd.DataFrame({cols.product_id: [501, 502], "base_sales": [500.0, 230.0]})
        assert_frame_equal(_sorted(result[[cols.product_id, "base_sales"]], cols.product_id), expected)

    @pytest.mark.parametrize(
        ("milk_spend", "promo_week", "return_week"),
        [([100.0, 0.0, 0.0, 100.0, 0.0, 300.0], 5, 0), ([300.0, 0.0, 100.0, 0.0, 0.0, 100.0], 0, 5)],
        ids=["first_week_unknown", "last_week_unknown"],
    )
    def test_span_runs_between_the_known_weeks(self, baseline_weeks, milk_spend, promo_week, return_week):
        """A butter return makes milk's first or last week unknown, so its span starts or ends at its next known week.

        Milk's level is its one kept 100 over the 2 unpromoted weeks of that span, and its price cut takes 50.
        """
        sold = [week for week, spend in enumerate(milk_spend) if spend != 0.0]
        milk = baseline_weeks(milk_spend, store_id=101, promo_weeks={promo_week}).iloc[sold]
        butter_spend = [-200.0 if week == return_week else 50.0 for week in range(len(milk_spend))]
        butter = baseline_weeks(butter_spend, store_id=101, product_id=502, promo_weeks=set())
        result = BaselineMetrics(pd.concat([milk, butter], ignore_index=True), group_col=cols.product_id).df
        expected = pd.DataFrame({cols.product_id: [501, 502], "base_sales": [250.0, 50.0]})
        assert_frame_equal(_sorted(result[[cols.product_id, "base_sales"]], cols.product_id), expected)

    def test_week_whose_unpromoted_sales_net_negative_has_no_index(self, baseline_weeks):
        """Butter's return outweighs every unpromoted sale in week 3, so that week's index is 1, not negative.

        Milk's other weeks have an index of 150 / 125, so its level is 100 / 1.2 and its price cut in week 3 takes it.
        """
        milk = baseline_weeks([100.0, 100.0, 100.0, 150.0], store_id=101, promo_weeks={3})
        butter = baseline_weeks([50.0, 50.0, 50.0, -50.0], store_id=101, product_id=502, promo_weeks=set())
        result = BaselineMetrics(pd.concat([milk, butter], ignore_index=True), group_col=cols.product_id).df
        expected = pd.DataFrame({cols.product_id: [501, 502], "base_sales": [300.0 + 100.0 / 1.2, 100.0]})
        assert_frame_equal(_sorted(result[[cols.product_id, "base_sales"]], cols.product_id), expected)

    def test_week_whose_unpromoted_sales_cancel_to_a_float_residue_has_no_index(self, baseline_weeks):
        """Butter's week 3 lines sum to 5.6e-17, not zero, so that week's index is 1, not 1e-18.

        Milk's other weeks have an index of 150 / (100 + 250 / 6), so its price cut in week 3 takes 100 over that.
        """
        milk = baseline_weeks([100.0, 100.0, 100.0, 150.0, 100.0, 100.0], store_id=101, promo_weeks={3})
        butter = baseline_weeks([50.0] * 6, store_id=101, product_id=502, promo_weeks=set())
        cancelling = butter.iloc[[3] * 3].assign(**{cols.unit_spend: [0.1, 0.2, -0.3]})
        df = pd.concat([milk, butter.drop(index=3), cancelling], ignore_index=True)
        result = BaselineMetrics(df, group_col=cols.product_id).df
        milk_base = _sorted(result, cols.product_id)["base_sales"].iloc[0]
        assert milk_base == pytest.approx(500.0 + (100.0 + 250.0 / 6) / 1.5)

    def test_week_whose_usual_sales_cancel_to_a_float_residue_has_no_index(self, baseline_weeks):
        """Yoghurt's usual 0.3 and a discontinued cream's returns of 0.3 sum to 5.6e-17, so week 1's index is 1.

        Milk's other weeks have an index of (100 + yoghurt - 0.3) / 100, so its price cut in week 1 takes its level.
        """
        yoghurt_spend = [0.1, 0.5, 0.2, 0.4]
        milk = baseline_weeks([100.0] * 4, store_id=101, promo_weeks={1})
        yoghurt = baseline_weeks(yoghurt_spend, store_id=101, product_id=502, promo_weeks=set())
        cream = baseline_weeks([-0.3] * 4, store_id=101, product_id=503, promo_weeks=set())
        result = BaselineMetrics(pd.concat([milk, yoghurt, cream], ignore_index=True), group_col=cols.product_id).df
        unpromoted = [0, 2, 3]
        level = np.mean([100.0 * 100.0 / (100.0 + yoghurt_spend[week] - 0.3) for week in unpromoted])
        milk_base = _sorted(result[[cols.product_id, "base_sales"]], cols.product_id).iloc[[0]]
        assert_frame_equal(milk_base, pd.DataFrame({cols.product_id: [501], "base_sales": [300.0 + level]}))

    def test_price_cut_in_a_week_of_net_returns_takes_the_level_in_the_baseline(self, baseline_weeks):
        """Butter's 400 return makes week 4 unknown, yet milk's price cut there (300) still takes its level of 100."""
        milk = baseline_weeks([100.0] * 4 + [300.0] + [100.0] * 5, store_id=101, promo_weeks={4})
        butter = baseline_weeks([50.0] * 4 + [-400.0] + [50.0] * 5, store_id=101, product_id=502, promo_weeks=set())
        result = BaselineMetrics(pd.concat([milk, butter], ignore_index=True), group_col=cols.product_id).df
        expected = pd.DataFrame({cols.product_id: [501], "base_sales": [1000.0], "baseline_sales": [1000.0]})
        milk_result = _sorted(result, cols.product_id).iloc[[0]][[cols.product_id, "base_sales", "baseline_sales"]]
        assert_frame_equal(milk_result, expected)

    @pytest.mark.parametrize(
        ("group_col", "expected"),
        [
            (None, pd.DataFrame({"incremental_sales": [400.0]})),
            (REGION, pd.DataFrame({REGION: ["North", "South"], "incremental_sales": [400.0, 0.0]})),
        ],
        ids=["ungrouped", "by_region"],
    )
    def test_borrowed_level_pools_every_store_whatever_the_group(self, baseline_weeks, group_col, expected):
        """Store 103 sells only in promoted weeks 4 and 5, at 400, so it borrows the product's level over all stores.

        North store 101 sells 100 a week and South store 102 300 a week: the level is 4,000 / 20 = 200 in either
        grouping, so store 103's incremental sales are 800 - 400.
        """
        north = baseline_weeks([100.0] * TEN_WEEKS, store_id=101, promo_weeks=set()).assign(**{REGION: "North"})
        promo_only = baseline_weeks([400.0] * TEN_WEEKS, store_id=103, promo_weeks={4, 5}).iloc[[4, 5]]
        south = baseline_weeks([300.0] * TEN_WEEKS, store_id=102, promo_weeks=set()).assign(**{REGION: "South"})
        df = pd.concat([north, promo_only.assign(**{REGION: "North"}), south], ignore_index=True)
        result = BaselineMetrics(df, group_col=group_col).df
        keys = [] if group_col is None else [group_col]
        assert_frame_equal(_sorted(result[[*keys, "incremental_sales"]], keys or "incremental_sales"), expected)

    @pytest.mark.parametrize(
        ("group_col", "expected"),
        [
            (None, pd.DataFrame({"incremental_sales": [300.0 - 2800.0 / 19]})),
            (YEAR, pd.DataFrame({YEAR: [2025, 2026], "incremental_sales": [0.0, 300.0 - 2800.0 / 19]})),
        ],
        ids=["ungrouped", "by_year"],
    )
    def test_group_column_changing_inside_a_series_does_not_split_it(self, baseline_weeks, group_col, expected):
        """The year changes at the week 10 price cut, but the store-item stays one series.

        Weeks 0 to 9 sell 100 and weeks 11 to 19 sell 200, so the level is their mean, 2,800 / 19; week 10 (300)
        takes it.
        """
        df = baseline_weeks([100.0] * 10 + [300.0] + [200.0] * 9, store_id=101, promo_weeks={10}).assign(
            **{YEAR: [2025] * 10 + [2026] * 10}
        )
        result = BaselineMetrics(df, group_col=group_col).df
        keys = [] if group_col is None else [group_col]
        assert_frame_equal(_sorted(result[[*keys, "incremental_sales"]], keys or "incremental_sales"), expected)

    def test_only_the_promoted_week_has_incremental_sales(self, baseline_weeks):
        """Week 2 follows the price cut and sells 70: it keeps its sales as base and counts toward the level of 90."""
        df = baseline_weeks([100.0, 200.0, 70.0, 100.0], promo_weeks={1})
        result = BaselineMetrics(df, group_col=cols.transaction_date).df
        expected = pd.DataFrame({"base_sales": [100.0, 90.0, 70.0, 100.0], "incremental_sales": [0.0, 110.0, 0.0, 0.0]})
        assert_frame_equal(_sorted(result, cols.transaction_date)[["base_sales", "incremental_sales"]], expected)

    @pytest.mark.parametrize(
        ("lines", "expected"),
        [
            # The level of 100 is shared 300 : 100 by spend, and the 10 base units 30 : 10 by units.
            (
                [("Loyalty", 300.0, 200.0, 30.0), ("Walk-in", 100.0, 0.0, 10.0)],
                {"sales": [1400.0, 100.0], "base_sales": [1175.0, 25.0], "avg_weekly_base_volume": [117.5, 2.5]},
            ),
            # Spend and units net to zero, so the base is shared equally and the base units are capped at 0.
            (
                [("Loyalty", 50.0, 20.0, 1.0), ("Walk-in", -50.0, 0.0, -1.0)],
                {"sales": [1150.0, -50.0], "base_sales": [1150.0, 50.0], "avg_weekly_base_volume": [110.0, 0.0]},
            ),
            # 0.1 + 0.2 - 0.3 is 5.6e-17 in floats, not zero: still an equal share, not one of 5e15.
            (
                [("Loyalty", 0.1, 0.05, 1.0), ("Loyalty", 0.2, 0.0, 1.0), ("Walk-in", -0.3, 0.0, -2.0)],
                {"sales": [1100.3, -0.3], "base_sales": [1150.0, 50.0], "avg_weekly_base_volume": [110.0, 0.0]},
            ),
        ],
        ids=["by_spend", "zero_spend", "spend_cancelling_to_a_float_residue"],
    )
    def test_store_item_week_split_by_a_group_shares_its_estimate(self, baseline_weeks, lines, expected):
        """Week 6 has a price-cut line in two segments: one store-item-week, its estimate shared between them."""
        result = BaselineMetrics(_split_week(baseline_weeks, lines), group_col=SEGMENT).df
        expected = pd.DataFrame({SEGMENT: ["Loyalty", "Walk-in"]} | expected)
        expected["avg_weekly_base_volume"] /= FLAT_WEEKS
        assert_frame_equal(_sorted(result[list(expected)], SEGMENT), expected)

    def test_unestimable_promoted_week_makes_the_total_nan(self, baseline_weeks):
        """One item promoted every week has no level, so the total base is NaN rather than the other item's 6,000."""
        coke = baseline_weeks([500.0] * PROMO_WEEK + [900.0] + [500.0] * 5, promo_weeks={PROMO_WEEK}, product_id=501)
        pepsi = baseline_weeks([300.0] * FLAT_WEEKS, promo_weeks=set(range(FLAT_WEEKS)), product_id=502)
        result = BaselineMetrics(pd.concat([coke, pepsi], ignore_index=True)).df[
            ["sales", "base_sales", "incremental_sales", "baseline_sales"]
        ]
        expected = pd.DataFrame(
            {"sales": [10000.0], "base_sales": [np.nan], "incremental_sales": [np.nan], "baseline_sales": [np.nan]}
        )
        assert_frame_equal(result, expected)

    @given(
        df=LONG_HISTORIES,
        group_col=st.sampled_from(ADDITIVITY_GROUPINGS),
        category_col=st.sampled_from([None, CATEGORY]),
    )
    def test_base_incremental_and_baseline_sales_add_up_across_groups(self, df, group_col, category_col):
        """Ungrouped base, incremental and baseline sales equal their sums over any grouping, NaN only together."""
        total = BaselineMetrics(df, category_col=category_col).df[ADDITIVE_COLS].iloc[0]
        by_group = BaselineMetrics(df, group_col=group_col, category_col=category_col).df[ADDITIVE_COLS]
        np.testing.assert_allclose(
            by_group.sum(skipna=False), total, rtol=ADDITIVITY_RTOL, atol=ADDITIVITY_ATOL, equal_nan=True
        )


class TestBaselineMetricsVolume:
    """Base units: actual on unpromoted weeks, level x index capped at actual on promoted ones."""

    @pytest.mark.parametrize(
        ("quantity", "promo_weeks", "expected_volume"),
        [
            ([20.0] * 12, set(), 20.0),
            ([20.0] * 5 + [80.0] + [20.0] * 6, {5}, 20.0),
            # Unit level 10, capped at the 8 units sold: (110 + 8) / 12.
            ([10.0] * 5 + [8.0] + [10.0] * 6, {5}, 118.0 / 12),
            ([20.0] * 12, set(range(12)), np.nan),
            ([20.0] * 3 + [np.nan] + [20.0] * 8, {5}, np.nan),
        ],
        ids=[
            "no_promo",
            "promoted_week_uses_level",
            "promoted_week_capped_at_actual",
            "all_promoted",
            "week_without_units",
        ],
    )
    def test_avg_weekly_base_volume(self, baseline_weeks, quantity, promo_weeks, expected_volume):
        """Base units per calendar week of the input."""
        df = baseline_weeks([100.0] * 12, quantity=quantity, promo_weeks=promo_weeks)
        result = BaselineMetrics(df).df[VOLUME_COLS]
        assert_frame_equal(result, pd.DataFrame({"avg_weekly_base_volume": [expected_volume]}))

    def test_line_without_units_leaves_base_volume_unknown(self, baseline_weeks):
        """Week 6 has a 5-unit line and a line with no quantity: its units are unknown, not 5, in any grouping."""
        df = _split_week(baseline_weeks, [("Loyalty", 50.0, 0.0, 5.0), ("Walk-in", 50.0, 0.0, np.nan)])
        result = BaselineMetrics(df).df[VOLUME_COLS]
        assert_frame_equal(result, pd.DataFrame({"avg_weekly_base_volume": [np.nan]}))

    @pytest.mark.parametrize(
        "group_col",
        [cols.transaction_date, [cols.transaction_date, SEGMENT]],
        ids=["unknown_week_in_one_group", "unknown_week_split_by_segment"],
    )
    def test_unit_level_skips_a_week_of_unknown_units_however_grouped(self, baseline_weeks, group_col):
        """Week 6 has a 5-unit line and a line with no quantity, so the level leaves the week out.

        The last week is a price cut and takes the level: the 100 units of the other ten weeks over those ten weeks.
        """
        df = _split_week(baseline_weeks, [("Loyalty", 50.0, 0.0, 5.0), ("Walk-in", 50.0, 0.0, np.nan)])
        price_cut_week = df[cols.transaction_date].max()
        df.loc[df[cols.transaction_date] == price_cut_week, cols.unit_discount] = PROMO_DISCOUNT
        result = BaselineMetrics(df, group_col=group_col).df
        result = result[result[cols.transaction_date] == price_cut_week].reset_index(drop=True)[VOLUME_COLS]
        assert_frame_equal(result, pd.DataFrame({"avg_weekly_base_volume": [100.0 / 10 / FLAT_WEEKS]}))

    def test_avg_weekly_base_volume_counts_weeks_without_sales(self, baseline_weeks):
        """A 12-week input with three weeks of no sales divides the 180 base units by all 12 calendar weeks."""
        df = baseline_weeks([100.0] * FLAT_WEEKS, quantity=[20.0] * FLAT_WEEKS, promo_weeks=set())
        result = BaselineMetrics(df.drop(index=[3, 4, 5])).df[VOLUME_COLS]
        assert_frame_equal(result, pd.DataFrame({"avg_weekly_base_volume": [180.0 / FLAT_WEEKS]}))

    def test_row_without_recorded_spend_is_dropped(self, baseline_weeks):
        """A row whose spend is NULL is dropped, units included, but its week stays in the period's weeks.

        Week 3 then has no row and nothing else sold, so it is unknown: the level is 5,500 / 11, and expected sales
        are that level in each of the 11 known weeks.
        """
        spend = [500.0] * FLAT_WEEKS
        spend[3] = np.nan
        df = baseline_weeks(spend, promo_weeks=set(), quantity=[20.0] * FLAT_WEEKS)
        result = BaselineMetrics(df).df[["sales", "baseline_sales", "base_sales", "avg_weekly_base_volume"]]
        expected = pd.DataFrame(
            {
                "sales": [5500.0],
                "baseline_sales": [5500.0],
                "base_sales": [5500.0],
                "avg_weekly_base_volume": [220.0 / FLAT_WEEKS],
            }
        )
        assert_frame_equal(result, expected)


class TestBaselineMetricsDenominators:
    """Shares and percentages, and the group or category totals they divide by."""

    @pytest.mark.parametrize("spend_dtype", SPEND_DTYPES)
    def test_percentages_divide_by_own_sales_and_shares_by_category(self, two_brands, spend_dtype):
        """% to total divides by the brand's sales, share of total category by all sales.

        Share of category base and incremental divide by that column's sum across brands. Spend and discount stored
        as integers or decimals give the same values as floats.
        """
        table = ibis.memtable(two_brands).cast({cols.unit_spend: spend_dtype, cols.unit_discount: spend_dtype})
        result = BaselineMetrics(table, group_col=BRAND).df[
            [
                BRAND,
                "sales",
                "pct_baseline_sales_to_total_sales",
                "pct_incremental_sales_to_total_sales",
                "base_sales_share_of_category_base",
                "base_sales_share_of_total_category",
                "incremental_sales_share_of_category_incremental",
                "incremental_sales_share_of_category_volume",
            ]
        ]
        category_total = 10200.0
        expected = pd.DataFrame(
            {
                BRAND: ["Coca-Cola", "Pepsi"],
                "sales": [6400.0, 3800.0],
                "pct_baseline_sales_to_total_sales": [6000.0 / 6400.0, 3600.0 / 3800.0],
                "pct_incremental_sales_to_total_sales": [400.0 / 6400.0, 200.0 / 3800.0],
                "base_sales_share_of_category_base": [0.625, 0.375],
                "base_sales_share_of_total_category": [6000.0 / category_total, 3600.0 / category_total],
                "incremental_sales_share_of_category_incremental": [400.0 / 600.0, 200.0 / 600.0],
                "incremental_sales_share_of_category_volume": [400.0 / category_total, 200.0 / category_total],
            }
        )
        assert_frame_equal(_sorted(result, BRAND), expected)

    def test_incremental_shares_without_promotions(self, baseline_weeks):
        """With no promoted week the incremental share of incremental is 0/0 (NaN) and its share of volume is 0."""
        df = pd.concat(
            [
                baseline_weeks([500.0] * FLAT_WEEKS, promo_weeks=set(), product_id=501, brand="Coca-Cola"),
                baseline_weeks([300.0] * FLAT_WEEKS, promo_weeks=set(), product_id=502, brand="Pepsi"),
            ],
            ignore_index=True,
        )
        result = BaselineMetrics(df, group_col=BRAND).df[
            [
                BRAND,
                "base_sales_share_of_category_base",
                "incremental_sales_share_of_category_incremental",
                "incremental_sales_share_of_category_volume",
            ]
        ]
        expected = pd.DataFrame(
            {
                BRAND: ["Coca-Cola", "Pepsi"],
                "base_sales_share_of_category_base": [0.625, 0.375],
                "incremental_sales_share_of_category_incremental": [np.nan, np.nan],
                "incremental_sales_share_of_category_volume": [0.0, 0.0],
            }
        )
        assert_frame_equal(_sorted(result, BRAND), expected)

    def test_nan_group_makes_shares_of_the_category_sum_nan(self, baseline_weeks):
        """A brand promoted every week has no base, so no brand's share of the base or incremental sum is known."""
        coke = baseline_weeks(
            [500.0] * PROMO_WEEK + [900.0] + [500.0] * 5, promo_weeks={PROMO_WEEK}, product_id=501, brand="Coca-Cola"
        )
        pepsi = baseline_weeks([300.0] * FLAT_WEEKS, promo_weeks=set(range(FLAT_WEEKS)), product_id=502, brand="Pepsi")
        df = pd.concat([coke, pepsi], ignore_index=True)
        result = BaselineMetrics(df, group_col=BRAND).df[
            [
                BRAND,
                "base_sales",
                "base_sales_share_of_category_base",
                "incremental_sales_share_of_category_incremental",
                "base_sales_share_of_total_category",
                "pct_incremental_sales_to_total_sales",
            ]
        ]
        expected = pd.DataFrame(
            {
                BRAND: ["Coca-Cola", "Pepsi"],
                "base_sales": [6000.0, np.nan],
                "base_sales_share_of_category_base": [np.nan, np.nan],
                "incremental_sales_share_of_category_incremental": [np.nan, np.nan],
                "base_sales_share_of_total_category": [0.6, np.nan],
                "pct_incremental_sales_to_total_sales": [0.0625, np.nan],
            }
        )
        assert_frame_equal(_sorted(result, BRAND), expected)

    @pytest.mark.parametrize(
        ("category_col", "milk_incremental"),
        [
            # Dairy's index is 1 in every week (butter is flat), so milk's promoted base is its level of 100.
            (CATEGORY, 50.0),
            # Across both categories bread's spike enters: index 360 / 306 in week 5 and 400 / 406 elsewhere, so
            # milk's level is 100 x 406 / 400 = 101.5 and its promoted week 5 (150) takes 101.5 x 360 / 306.
            (None, 150.0 - 101.5 * 360.0 / 306.0),
        ],
        ids=["within_category", "whole_input"],
    )
    def test_category_col_bounds_the_index(self, milk_butter_bread, category_col, milk_incremental):
        """With category_col, each category's weekly index comes from its own unpromoted items only."""
        result = BaselineMetrics(milk_butter_bread, group_col=cols.product_id, category_col=category_col).df
        expected = pd.DataFrame({cols.product_id: [501, 502, 503], "incremental_sales": [milk_incremental, 0.0, 0.0]})
        assert_frame_equal(_sorted(result[[cols.product_id, "incremental_sales"]], cols.product_id), expected)

    @pytest.mark.parametrize(
        ("group_col", "expected"),
        [
            # Dairy: milk base 1,000, butter 1,000, sales 2,050, incremental 50. Bakery: bread 2,060, no incremental.
            (
                cols.product_id,
                {
                    cols.product_id: [501, 502, 503],
                    "base_sales_share_of_category_base": [0.5, 0.5, 1.0],
                    "incremental_sales_share_of_category_incremental": [1.0, 0.0, np.nan],
                    "base_sales_share_of_total_category": [1000.0 / 2050.0, 1000.0 / 2050.0, 1.0],
                    "incremental_sales_share_of_category_volume": [50.0 / 2050.0, 0.0, 0.0],
                },
            ),
            # Meadow Farm sells in both categories, so it divides by the sum of the two categories' totals.
            (
                BRAND,
                {
                    BRAND: ["Greenvale", "Meadow Farm"],
                    "base_sales_share_of_category_base": [1000.0 / 2000.0, 3060.0 / 4060.0],
                    "incremental_sales_share_of_category_incremental": [0.0, 1.0],
                    "base_sales_share_of_total_category": [1000.0 / 2050.0, 3060.0 / 4110.0],
                    "incremental_sales_share_of_category_volume": [0.0, 50.0 / 4110.0],
                },
            ),
        ],
        ids=["by_item", "brand_in_two_categories"],
    )
    def test_category_shares_divide_within_the_category(self, milk_butter_bread, group_col, expected):
        """Category shares divide by the totals of the categories the group sells in."""
        result = BaselineMetrics(milk_butter_bread, group_col=group_col, category_col=CATEGORY).df
        assert_frame_equal(_sorted(result[list(expected)], group_col), pd.DataFrame(expected))

    @pytest.mark.parametrize(
        ("geography_cols", "shares"),
        [
            (REGION, [0.625, 0.375, 0.5, 0.5]),
            (None, [6000.0 / 14400.0, 3600.0 / 14400.0, 2400.0 / 14400.0, 2400.0 / 14400.0]),
        ],
        ids=["within_region", "across_regions"],
    )
    def test_geography_cols_bound_the_category_totals(self, baseline_weeks, geography_cols, shares):
        """North sells Coca-Cola 500 and Pepsi 300 a week, South 200 each: each region's brands share its totals."""
        frames = [
            baseline_weeks(
                [spend] * FLAT_WEEKS, store_id=store, product_id=product, promo_weeks=set(), brand=brand
            ).assign(**{REGION: region})
            for store, region, spends in [(101, "North", [500.0, 300.0]), (201, "South", [200.0, 200.0])]
            for (product, brand), spend in zip([(501, "Coca-Cola"), (502, "Pepsi")], spends, strict=True)
        ]
        result = BaselineMetrics(
            pd.concat(frames, ignore_index=True), group_col=[REGION, BRAND], geography_cols=geography_cols
        ).df
        expected = pd.DataFrame(
            {
                REGION: ["North", "North", "South", "South"],
                BRAND: ["Coca-Cola", "Pepsi"] * 2,
                "base_sales_share_of_category_base": shares,
                "base_sales_share_of_total_category": shares,
            }
        )
        assert_frame_equal(_sorted(result[list(expected)], [REGION, BRAND]), expected)

    def test_undated_rows_are_excluded(self, baseline_weeks):
        """A row with no date adds nothing to any column; base volume divides by the 12 weeks of the whole input."""
        coke = baseline_weeks(
            [500.0] * PROMO_WEEK + [900.0] + [500.0] * 5,
            promo_weeks={PROMO_WEEK},
            quantity=[20.0] * FLAT_WEEKS,
            product_id=501,
            brand="Coca-Cola",
        )
        undated = coke.iloc[[0]].assign(
            **{cols.transaction_date: pd.NaT, cols.unit_spend: 200.0, cols.unit_discount: 50.0, cols.unit_qty: 8.0}
        )
        pepsi = baseline_weeks([300.0] * 6, promo_weeks=set(), quantity=[30.0] * 6, product_id=502, brand="Pepsi")
        df = pd.concat([coke, undated, pepsi], ignore_index=True)
        result = BaselineMetrics(df, group_col=BRAND).df[
            [BRAND, "sales", "baseline_sales", "base_sales", "incremental_sales_per_markdown_spend", *VOLUME_COLS]
        ]
        expected = pd.DataFrame(
            {
                BRAND: ["Coca-Cola", "Pepsi"],
                "sales": [6400.0, 1800.0],
                "baseline_sales": [6000.0, 1800.0],
                "base_sales": [6000.0, 1800.0],
                "incremental_sales_per_markdown_spend": [400.0 / PROMO_DISCOUNT, np.nan],
                "avg_weekly_base_volume": [240.0 / FLAT_WEEKS, 180.0 / FLAT_WEEKS],
            }
        )
        assert_frame_equal(_sorted(result, BRAND), expected)


class TestBaselineMetricsPerMMACV:
    """Per-million store-weight columns: the weight of the stores selling the group, per period or per week."""

    @pytest.mark.parametrize("n_weeks", [4, 52])
    def test_weekly_velocity_does_not_depend_on_period_length(self, baseline_weeks, n_weeks):
        """One store weighing 520,000 sells 100 a week: 100 / 0.52 a week for a 4-week and a 52-week input."""
        df = baseline_weeks([100.0] * n_weeks, store_id=101, promo_weeks=set()).assign(**{STORE_ACV: 520_000.0})
        result = BaselineMetrics(df, store_acv_col=STORE_ACV).df[PER_MM_COLS]
        expected = pd.DataFrame(
            {
                "base_sales_per_mm_acv": [100.0 * n_weeks / 0.52],
                "avg_weekly_sales_per_mm_acv": [100.0 / 0.52],
                "avg_weekly_base_sales_per_mm_acv": [100.0 / 0.52],
                "avg_weekly_incremental_sales_per_mm_acv": [0.0],
            }
        )
        assert_frame_equal(result, expected)

    def test_store_weight_is_store_spend_and_only_selling_stores_count(self, baseline_weeks):
        """Without store_acv_col a store weighs its spend; a store whose only line of an item is a return skips it.

        Store 101 sells cola and lemonade at 100 a week (weight 800); store 102 sells lemonade at 200 a week and
        returns one cola for 10 (weight 790). Cola is sold by store 101 only, lemonade by both, in all 4 weeks.
        """
        weeks = 4
        cola_101 = baseline_weeks(
            [100.0] * weeks, store_id=101, product_id=501, promo_weeks=set(), quantity=[1] * weeks
        )
        lemonade_101 = baseline_weeks(
            [100.0] * weeks, store_id=101, product_id=502, promo_weeks=set(), quantity=[1] * weeks
        )
        lemonade_102 = baseline_weeks(
            [200.0] * weeks, store_id=102, product_id=502, promo_weeks=set(), quantity=[2] * weeks
        )
        cola_return_102 = baseline_weeks([-10.0], store_id=102, product_id=501, promo_weeks=set(), quantity=[-1])
        df = pd.concat([cola_101, lemonade_101, lemonade_102, cola_return_102], ignore_index=True)
        result = BaselineMetrics(df, group_col=cols.product_id).df[[cols.product_id, *PER_MM_COLS]]
        expected = pd.DataFrame(
            {
                cols.product_id: [501, 502],
                "base_sales_per_mm_acv": [390.0 / 800e-6, 1200.0 / 1590e-6],
                "avg_weekly_sales_per_mm_acv": [390.0 / (weeks * 800e-6), 1200.0 / (weeks * 1590e-6)],
                "avg_weekly_base_sales_per_mm_acv": [390.0 / (weeks * 800e-6), 1200.0 / (weeks * 1590e-6)],
                "avg_weekly_incremental_sales_per_mm_acv": [0.0, 0.0],
            }
        )
        assert_frame_equal(_sorted(result, cols.product_id), expected)

    def test_store_with_negative_spend_carries_no_weight(self, baseline_weeks):
        """Store 102's lemonade return outweighs its cola sales, so only store 101's 400 weighs: 440 over 4 x 400."""
        weeks = 4
        cola_101 = baseline_weeks([100.0] * weeks, store_id=101, product_id=501, promo_weeks=set())
        cola_102 = baseline_weeks([10.0] * weeks, store_id=102, product_id=501, promo_weeks=set())
        lemonade_return_102 = baseline_weeks([-100.0], store_id=102, product_id=502, promo_weeks=set())
        df = pd.concat([cola_101, cola_102, lemonade_return_102], ignore_index=True)
        result = BaselineMetrics(df, group_col=cols.product_id).df[[cols.product_id, *STORE_COLS]]
        expected = pd.DataFrame(
            {cols.product_id: [501, 502], "avg_weekly_sales_per_mm_acv": [440.0 / (weeks * 400e-6), np.nan]}
        )
        assert_frame_equal(_sorted(result, cols.product_id), expected)

    def test_line_without_units_does_not_hide_the_units_of_its_other_lines(self, baseline_weeks):
        """Store 101 sells 5 colas, a cola line with no quantity and takes back 1 lemonade: 4 net units, so it sells.

        Its weight is its spend of 19, and that week's sales of 19 are measured against it.
        """
        colas = baseline_weeks([10.0], store_id=101, product_id=501, quantity=[5])
        cola_without_units = baseline_weeks([10.0], store_id=101, product_id=501, quantity=[np.nan])
        lemonade_return = baseline_weeks([-1.0], store_id=101, product_id=502, quantity=[-1])
        df = pd.concat([colas, cola_without_units, lemonade_return], ignore_index=True)
        result = BaselineMetrics(df).df[STORE_COLS]
        assert_frame_equal(result, pd.DataFrame({"avg_weekly_sales_per_mm_acv": [19.0 / 19e-6]}))

    def test_weekly_weight_counts_the_weeks_a_store_sells(self, baseline_weeks):
        """Store 101 (1 MM) sells every week of 4 and store 102 (3 MM) in 2: 600 over 4 + 2 x 3 = 10 MM-weeks."""
        every_week = baseline_weeks([100.0] * 4, store_id=101, promo_weeks=set()).assign(**{STORE_ACV: 1_000_000.0})
        two_weeks = baseline_weeks([100.0] * 2, store_id=102, promo_weeks=set()).assign(**{STORE_ACV: 3_000_000.0})
        df = pd.concat([every_week, two_weeks], ignore_index=True)
        result = BaselineMetrics(df, store_acv_col=STORE_ACV).df[["base_sales_per_mm_acv", *STORE_COLS]]
        expected = pd.DataFrame({"base_sales_per_mm_acv": [600.0 / 4.0], "avg_weekly_sales_per_mm_acv": [600.0 / 10.0]})
        assert_frame_equal(result, expected)

    def test_store_weight_recorded_on_some_lines_weighs_the_whole_store(self, baseline_weeks):
        """Store 101's 1 MM is recorded on its lemonade lines only, and still weighs its cola: 100 a week per MM."""
        cola = baseline_weeks([100.0] * 4, store_id=101, product_id=501, promo_weeks=set()).assign(
            **{STORE_ACV: np.nan}
        )
        lemonade = baseline_weeks([50.0] * 4, store_id=101, product_id=502, promo_weeks=set()).assign(
            **{STORE_ACV: 1_000_000.0}
        )
        df = pd.concat([cola, lemonade], ignore_index=True)
        result = BaselineMetrics(df, group_col=cols.product_id, store_acv_col=STORE_ACV).df
        expected = pd.DataFrame({cols.product_id: [501, 502], "avg_weekly_sales_per_mm_acv": [100.0, 50.0]})
        assert_frame_equal(_sorted(result, cols.product_id)[[cols.product_id, *STORE_COLS]], expected)

    def test_store_selling_a_brand_in_two_categories_counts_once(self, full_input):
        """Both stores sell Meadow Farm in two categories for 12 weeks; each store's weight counts once a week.

        Sales 4 lines x 12 weeks x 100 = 4,800, all of it base, over 12 x 3 MM-weeks and 3 MM.
        """
        result = BaselineMetrics(full_input, group_col=BRAND, category_col=CATEGORY, store_acv_col=STORE_ACV).df[
            PER_MM_COLS
        ]
        expected = pd.DataFrame(
            {
                "base_sales_per_mm_acv": [4800.0 / 3.0],
                "avg_weekly_sales_per_mm_acv": [4800.0 / 36.0],
                "avg_weekly_base_sales_per_mm_acv": [4800.0 / 36.0],
                "avg_weekly_incremental_sales_per_mm_acv": [0.0],
            }
        )
        assert_frame_equal(result, expected)

    def test_rows_without_a_store_count_toward_sales_only(self, baseline_weeks):
        """A NULL store selling 50 a week, with a price cut in week 2, adds sales but no incremental or per-million.

        Store 101 weighs 1,000,000 and sells 100 a week for 4 weeks.
        """
        stored = baseline_weeks([100.0] * 4, store_id=101, promo_weeks=set()).assign(**{STORE_ACV: 1_000_000.0})
        no_store = baseline_weeks([50.0] * 4, promo_weeks={2}).assign(**{cols.store_id: np.nan, STORE_ACV: np.nan})
        df = pd.concat([stored, no_store], ignore_index=True)
        result = BaselineMetrics(df, store_acv_col=STORE_ACV).df[
            ["sales", "base_sales", "incremental_sales", "baseline_sales", *PER_MM_COLS]
        ]
        expected = pd.DataFrame(
            {
                "sales": [600.0],
                "base_sales": [600.0],
                "incremental_sales": [0.0],
                "baseline_sales": [600.0],
                "base_sales_per_mm_acv": [400.0],
                "avg_weekly_sales_per_mm_acv": [100.0],
                "avg_weekly_base_sales_per_mm_acv": [100.0],
                "avg_weekly_incremental_sales_per_mm_acv": [0.0],
            }
        )
        assert_frame_equal(result, expected)


class TestBaselineMetricsPromotedSpend:
    """Ratios of incremental sales to promoted-week sales and to markdown."""

    def test_ratios_per_brand(self, baseline_weeks):
        """Lift over promoted-week sales and over summed discount, per brand."""
        df = pd.concat(
            [
                _pricing_weeks(baseline_weeks, 120.0),
                _pricing_weeks(baseline_weeks, 150.0, product_id=601, brand="Pepsi"),
            ],
            ignore_index=True,
        )
        result = BaselineMetrics(df, group_col=BRAND).df[
            [BRAND, "pct_promoted_sales_incremental", "incremental_sales_per_markdown_spend"]
        ]
        expected = pd.DataFrame(
            {
                BRAND: ["Coca-Cola", "Pepsi"],
                "pct_promoted_sales_incremental": [60.0 / 360.0, 150.0 / 450.0],
                "incremental_sales_per_markdown_spend": [60.0 / 90.0, 150.0 / 90.0],
            }
        )
        assert_frame_equal(_sorted(result, BRAND), expected)

    @pytest.mark.parametrize(
        ("weekly_spend", "lines", "expected"),
        [
            (100.0, [(90.0, 30.0), (60.0, 0.0)], 50.0 / 150.0),
            (900.0, [(5.0, 1.0), (995.0, 0.0)], 100.0 / 1000.0),
        ],
        ids=["most_of_the_week_discounted", "one_small_discounted_line"],
    )
    def test_pct_promoted_sales_incremental_divides_by_promoted_week_sales(
        self, baseline_weeks, weekly_spend, lines, expected
    ):
        """Incremental sales over all sales of the promoted week, full-price lines included."""
        result = BaselineMetrics(_week_of_lines(baseline_weeks, weekly_spend, lines)).df[
            ["pct_promoted_sales_incremental"]
        ]
        assert_frame_equal(result, pd.DataFrame({"pct_promoted_sales_incremental": [expected]}))

    @pytest.mark.parametrize(
        ("lines", "base", "incremental", "per_markdown"),
        [
            ([(95.0, 5.0)], 1200.0, -5.0, -5.0 / 5.0),
            ([(95.0, 4.9)], 1195.0, 0.0, np.nan),
            ([(90.0, 30.0), (60.0, 1.0)], 1200.0, 50.0, 50.0 / 30.0),
            # The return nets its discount off the markdown: 30 + 30 - 30.
            ([(90.0, 30.0), (90.0, 30.0), (-90.0, -30.0)], 1200.0, -10.0, -10.0 / 30.0),
            # A returned price cut alone is no promotion, but its discount still enters the markdown.
            ([(100.0, 0.0), (-90.0, -30.0)], 1110.0, 0.0, 0.0),
        ],
        ids=["five_percent_cut", "below_five_percent", "one_qualifying_line", "return_nets_off", "return_only"],
    )
    def test_promotion_needs_a_five_percent_price_cut(self, baseline_weeks, lines, base, incremental, per_markdown):
        """A week is promoted when a line's positive discount is at least 5% of its undiscounted price.

        The markdown sums the discount of every price-cut line, returns of one included.
        """
        result = BaselineMetrics(_week_of_lines(baseline_weeks, 100.0, lines)).df[
            ["base_sales", "incremental_sales", "incremental_sales_per_markdown_spend"]
        ]
        expected = pd.DataFrame(
            {
                "base_sales": [base],
                "incremental_sales": [incremental],
                "incremental_sales_per_markdown_spend": [per_markdown],
            }
        )
        assert_frame_equal(result, expected)

    @pytest.mark.parametrize(
        "pricing_kwargs",
        [{"discount": 0.0}, {"n_promo": 0}],
        ids=["zero_discount", "no_promoted_weeks"],
    )
    def test_ratios_without_promoted_spend_are_nan(self, baseline_weeks, pricing_kwargs):
        """No price-cut line means no promoted week and no markdown, so both ratios are NaN."""
        result = BaselineMetrics(_pricing_weeks(baseline_weeks, 120.0, **pricing_kwargs)).df[
            ["pct_promoted_sales_incremental", "incremental_sales_per_markdown_spend"]
        ]
        expected = pd.DataFrame(
            {"pct_promoted_sales_incremental": [np.nan], "incremental_sales_per_markdown_spend": [np.nan]}
        )
        assert_frame_equal(result, expected)


class TestBaselineMetricsShape:
    """Optional inputs, grouping, validation and the one-read guard."""

    @pytest.mark.parametrize(
        ("extra_cols", "expected_cols"),
        [
            ([cols.product_id], ["sales"]),
            ([cols.product_id, cols.unit_qty], ["sales"]),
            ([cols.unit_discount, cols.unit_qty], ["sales"]),
            ([cols.product_id, cols.unit_discount], ["sales", *PROMO_COLS]),
            ([cols.product_id, cols.unit_discount, cols.unit_qty], ["sales", *PROMO_COLS, *VOLUME_COLS]),
            ([cols.store_id], ["sales", *STORE_COLS]),
            ([cols.store_id, cols.unit_discount, cols.unit_qty], ["sales", *STORE_COLS]),
            (
                [cols.store_id, cols.product_id, cols.unit_discount, cols.unit_qty],
                ["sales", *PROMO_COLS, *VOLUME_COLS, *STORE_COLS, *STORE_PROMO_COLS],
            ),
        ],
        ids=[
            "spend_only",
            "quantity",
            "discount_without_product",
            "discount",
            "discount_and_quantity",
            "store",
            "store_discount_without_product",
            "everything",
        ],
    )
    def test_output_columns_follow_optional_inputs(self, full_input, extra_cols, expected_cols):
        """Discount and product add the base columns, with quantity base volume, store the per-million columns."""
        df = full_input[[cols.transaction_date, cols.unit_spend, BRAND, *extra_cols]]
        result = BaselineMetrics(df, group_col=BRAND).df
        assert list(result.columns) == [BRAND, *expected_cols]

    def test_items_without_product_id_get_no_base(self, baseline_weeks):
        """Two items held in an ordinary column, one with a price cut, give sales only: no series to estimate."""
        cola = baseline_weeks([100.0] * 4 + [150.0] + [100.0] * 5, promo_weeks={4}, product_name="Cola 2L")
        water = baseline_weeks([200.0] * 4 + [260.0] + [200.0] * 5, promo_weeks=set(), product_name="Water 1L")
        df = pd.concat([cola, water], ignore_index=True).drop(columns=[cols.product_id])
        result = BaselineMetrics(df, group_col="product_name").df
        expected = pd.DataFrame({"product_name": ["Cola 2L", "Water 1L"], "sales": [1050.0, 2060.0]})
        assert_frame_equal(_sorted(result, "product_name"), expected)

    @pytest.mark.parametrize("missing_col", [cols.unit_spend, cols.transaction_date])
    def test_missing_required_column_raises(self, baseline_weeks, missing_col):
        """Spend and date are required."""
        df = baseline_weeks([500.0] * FLAT_WEEKS).drop(columns=[missing_col])
        with pytest.raises(ValueError, match="Input data is missing required columns"):
            BaselineMetrics(df)

    @pytest.mark.parametrize(
        ("drop_cols", "kwargs", "error", "match"),
        [
            ([], {"category_col": [CATEGORY]}, TypeError, "category_col must be a single column name"),
            ([], {"category_col": "aisle"}, ValueError, "category_col references columns not present"),
            ([], {"store_acv_col": [STORE_ACV]}, TypeError, "store_acv_col must be a single column name"),
            ([], {"store_acv_col": "store_size"}, ValueError, "store_acv_col references columns not present"),
            ([], {"store_acv_col": BRAND}, TypeError, "store_acv_col must be a numeric column"),
            ([cols.store_id], {"store_acv_col": STORE_ACV}, ValueError, "store_acv_col needs a store_id column"),
            ([], {"geography_cols": "region"}, ValueError, "geography_cols references columns not present"),
            (
                [],
                {"group_col": BRAND, "geography_cols": CATEGORY},
                ValueError,
                "geography_cols column 'category_name' must also be in group_col",
            ),
        ],
        ids=[
            "category_list",
            "category_missing",
            "store_acv_list",
            "store_acv_missing",
            "store_acv_text",
            "store_acv_without_store",
            "geography_missing",
            "geography_outside_group",
        ],
    )
    def test_invalid_column_arguments_raise(self, full_input, drop_cols, kwargs, error, match):
        """category_col and store_acv_col name one existing column; store weights need a store column.

        geography_cols name existing group_col columns.
        """
        with pytest.raises(error, match=match):
            BaselineMetrics(full_input.drop(columns=drop_cols), **kwargs)

    @pytest.mark.parametrize(
        ("to_bad_dates", "error"),
        [
            (lambda dates: dates.dt.strftime("%Y-%m-%d"), TypeError),
            (lambda dates: dates.dt.tz_localize("Europe/London"), ValueError),
        ],
        ids=["strings", "timezone_aware"],
    )
    def test_date_column_must_be_tz_naive_dates(self, baseline_weeks, to_bad_dates, error):
        """A date column held as strings, or with a timezone, raises an error naming the column."""
        df = baseline_weeks([500.0] * FLAT_WEEKS)
        df[cols.transaction_date] = to_bad_dates(df[cols.transaction_date])
        with pytest.raises(error, match=cols.transaction_date):
            BaselineMetrics(df)

    def test_multi_column_group_keeps_null_group(self, baseline_weeks):
        """Each brand x product is a group and a product with no brand stays a group."""
        coke_small = baseline_weeks(
            [500.0] * PROMO_WEEK + [900.0] + [500.0] * 5, promo_weeks={PROMO_WEEK}, product_id=501, brand="Coca-Cola"
        )
        coke_large = baseline_weeks([300.0] * FLAT_WEEKS, promo_weeks=set(), product_id=502, brand="Coca-Cola")
        unbranded = baseline_weeks([200.0] * FLAT_WEEKS, promo_weeks=set(), product_id=503).assign(**{BRAND: None})
        df = pd.concat([coke_large, unbranded, coke_small], ignore_index=True)
        result = BaselineMetrics(df, group_col=[BRAND, cols.product_id]).df[
            [BRAND, cols.product_id, "sales", "base_sales"]
        ]
        expected = pd.DataFrame(
            {
                BRAND: ["Coca-Cola", "Coca-Cola", None],
                cols.product_id: [501, 502, 503],
                "sales": [6400.0, 3600.0, 2400.0],
                "base_sales": [6000.0, 3600.0, 2400.0],
            }
        )
        assert_frame_equal(_sorted(result, [BRAND, cols.product_id]), expected)

    def test_group_without_recorded_spend_has_no_row(self, baseline_weeks):
        """A brand whose every row has NULL spend has no row to measure."""
        coke = baseline_weeks([500.0] * FLAT_WEEKS, promo_weeks=set(), product_id=501, brand="Coca-Cola")
        pepsi = baseline_weeks([np.nan] * 3, promo_weeks=set(), product_id=502, brand="Pepsi")
        result = BaselineMetrics(pd.concat([coke, pepsi], ignore_index=True), group_col=BRAND).df[
            [BRAND, "sales", "base_sales"]
        ]
        assert_frame_equal(result, pd.DataFrame({BRAND: ["Coca-Cola"], "sales": [6000.0], "base_sales": [6000.0]}))

    def test_empty_input_returns_empty_typed_frame(self, baseline_weeks):
        """No rows gives no groups, with the group column and float metric columns typed."""
        df = baseline_weeks([500.0], promo_weeks=set(), brand="Coca-Cola").iloc[:0]
        result = BaselineMetrics(df, group_col=BRAND).df
        expected = pd.DataFrame(
            {BRAND: pd.Series([], dtype="object")} | {c: pd.Series([], dtype="float64") for c in ["sales", *PROMO_COLS]}
        )
        assert_frame_equal(result, expected)

    def test_accepts_ibis_table(self, two_brands):
        """An ibis Table gives the same result as the pandas frame it was built from."""
        result = BaselineMetrics(ibis.memtable(two_brands), group_col=BRAND).df
        expected = BaselineMetrics(two_brands, group_col=BRAND).df
        assert_frame_equal(_sorted(result, BRAND), _sorted(expected, BRAND))

    @pytest.mark.parametrize(
        ("drop_cols", "kwargs"),
        [
            ([cols.store_id, cols.unit_qty, cols.unit_discount, cols.product_id], {}),
            ([cols.store_id, cols.unit_qty], {}),
            ([cols.store_id], {"group_col": BRAND}),
            ([cols.unit_qty], {"group_col": cols.product_id}),
            ([cols.product_id], {"store_acv_col": STORE_ACV}),
            ([], {"group_col": BRAND, "category_col": CATEGORY}),
            ([], {"group_col": BRAND, "category_col": CATEGORY, "store_acv_col": STORE_ACV}),
            ([], {"group_col": [CATEGORY, BRAND], "geography_cols": CATEGORY, "store_acv_col": STORE_ACV}),
        ],
        ids=[
            "spend_only",
            "discount",
            "discount_quantity",
            "store_discount",
            "store_without_product",
            "brand_across_categories",
            "everything",
            "geography",
        ],
    )
    def test_reads_table_once(self, full_input, count_table_reads, drop_cols, kwargs):
        """The query behind every column reads the transactions table once."""
        metrics = BaselineMetrics(ibis.memtable(full_input.drop(columns=drop_cols)), **kwargs)
        assert count_table_reads(metrics.table) == 1

    @pytest.mark.parametrize(("dialect", "sqlglot_dialect"), WAREHOUSE_DIALECTS.items())
    def test_compiles_for_warehouse_dialects(self, full_input, dialect, sqlglot_dialect):
        """The query compiles for each warehouse dialect and reads back with every output column."""
        metrics = BaselineMetrics(
            ibis.memtable(full_input), group_col=BRAND, category_col=CATEGORY, store_acv_col=STORE_ACV
        )
        tree = sqlglot.parse_one(ibis.to_sql(metrics.table, dialect=dialect), read=sqlglot_dialect)
        assert tree.named_selects == list(metrics.table.columns)

    @pytest.mark.parametrize(
        ("drop_cols", "dialect", "literal"),
        [([], "mssql", "(1 = 0)"), ([cols.store_id], "oracle", "TRUE")],
        ids=["sql_server_filled_comparison", "oracle_without_a_store"],
    )
    def test_no_boolean_literal_reaches_the_warehouse(self, full_input, drop_cols, dialect, literal):
        """SQL Server has no boolean values and Oracle before 23c no TRUE, so neither parses a boolean literal."""
        metrics = BaselineMetrics(ibis.memtable(full_input.drop(columns=drop_cols)), group_col=BRAND)
        assert literal not in ibis.to_sql(metrics.table, dialect=dialect)

    def test_no_boolean_select_column_reaches_sql_server(self, full_input, distribution_boolean_select_aliases):
        """SQL Server cannot select a predicate as a column."""
        metrics = BaselineMetrics(
            ibis.memtable(full_input), group_col=BRAND, category_col=CATEGORY, store_acv_col=STORE_ACV
        )
        assert distribution_boolean_select_aliases(metrics.table) == []
