"""Tests for openretailscience.experimental.metrics.baseline_metrics."""

from functools import partial

import ibis
import numpy as np
import pandas as pd
import pytest
import sqlglot
from pandas.testing import assert_frame_equal

from openretailscience.experimental.metrics.baseline_metrics import BaselineMetrics
from openretailscience.options import ColumnHelper

cols = ColumnHelper()

BRAND = "brand_name"
CATEGORY = "category_name"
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
WAREHOUSE_DIALECTS = {"mssql": "tsql", "databricks": "databricks", "snowflake": "snowflake", "bigquery": "bigquery"}
RANDOM_SEEDS = range(5)
RANDOM_STORES = [101, 102, 103]
RANDOM_PRODUCTS = [501, 502, 503, 504]
RANDOM_WEEKS = 20
RANDOM_PROMO_WEEKS = 4
RANDOM_GAP_RATE = 0.15
RANDOM_PROMO_TAKE_UP = 0.8
RANDOM_DISCOUNT_SHARE = 0.25
RANDOM_NULL_ROWS = 3
ADDITIVITY_RTOL = 1e-9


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


def _random_transactions(seed):
    """Builds three stores x four products x 20 weeks with gaps, clustered price cuts, and NULL dates and spend.

    Week 0 is never promoted, so every store-product has an unpromoted week and no group's base is NaN.
    """
    rng = np.random.default_rng(seed)
    weeks = pd.date_range("2025-01-06", periods=RANDOM_WEEKS, freq="W-MON")
    promo_weeks = {
        product: set(rng.choice(range(1, RANDOM_WEEKS), RANDOM_PROMO_WEEKS, replace=False))
        for product in RANDOM_PRODUCTS
    }
    rows = []
    for store in RANDOM_STORES:
        for product in RANDOM_PRODUCTS:
            level = rng.uniform(50, 300)
            for week_number, week in enumerate(weeks):
                if week_number > 0 and rng.random() < RANDOM_GAP_RATE:
                    continue
                promoted = week_number in promo_weeks[product] and rng.random() < RANDOM_PROMO_TAKE_UP
                spend = level * rng.uniform(0.8, 1.2) * (rng.uniform(1.5, 3.0) if promoted else 1.0)
                rows.append(
                    {
                        cols.store_id: store,
                        cols.product_id: product,
                        cols.transaction_date: week + pd.Timedelta(days=int(rng.integers(0, 7))),
                        cols.unit_spend: spend,
                        cols.unit_discount: RANDOM_DISCOUNT_SHARE * spend if promoted else 0.0,
                    }
                )
    df = pd.DataFrame(rows)
    df.loc[df.sample(RANDOM_NULL_ROWS, random_state=seed).index, cols.transaction_date] = pd.NaT
    df.loc[df.sample(RANDOM_NULL_ROWS, random_state=seed + 1).index, cols.unit_spend] = np.nan
    return df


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
            # m_A = 100, m_B = (9 x 200 + 260) / 10 = 206. Index 300 / 306 in the other weeks and 260 / 206 in
            # week 5, where B is the only unpromoted cell. Level_A = 9 x 100 x 306 / 300 / 9 = 102, so A's
            # promoted base is 102 x 260 / 206 and its incremental 150 minus that; B is never promoted.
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

    def test_week_without_a_row_counts_as_unpromoted_zero(self, baseline_weeks):
        """Weeks 3 and 4 have no row: the level is 700 over the 9 unpromoted weeks of the 10-week span."""
        df = baseline_weeks([100.0] * 9 + [300.0], promo_weeks={9}).drop(index=[3, 4])
        result = BaselineMetrics(df).df[["base_sales", "incremental_sales"]]
        expected = pd.DataFrame({"base_sales": [700.0 + 700.0 / 9], "incremental_sales": [300.0 - 700.0 / 9]})
        assert_frame_equal(result, expected)

    def test_baseline_covers_the_weeks_without_a_row(self, baseline_weeks):
        """An item selling 100 every other week has level 500 / 9, expected in all 9 weeks of its span, gaps included.

        The promoted last week of a second item leaves the first item's baseline at its own unpromoted sales.
        """
        sparse = baseline_weeks([100.0] * 9, promo_weeks=set()).iloc[::2]
        promoted = baseline_weeks([200.0] * 8 + [500.0], product_id=502, promo_weeks={8}, discount=PROMO_DISCOUNT)
        df = pd.concat([sparse, promoted], ignore_index=True)
        result = _sorted(BaselineMetrics(df, group_col=cols.product_id).df, cols.product_id)
        assert result["sales"].tolist() == [500.0, 2100.0]
        assert result["baseline_sales"].tolist() == pytest.approx([500.0, 1800.0])

    @pytest.mark.parametrize(
        ("drop_product", "base", "incremental"),
        [(False, 1200.0, 400.0), (True, np.nan, np.nan)],
        ids=["pooled_over_the_product", "no_product_column"],
    )
    def test_store_item_sold_only_on_promotion(self, baseline_weeks, drop_product, base, incremental):
        """Store 102 sells only in two promoted weeks, so its level is pooled over the product's stores: 1,000 / 10.

        Without a product column there is nothing to pool over and the base is NaN, not a partial sum.
        """
        regular = baseline_weeks([100.0] * TEN_WEEKS, store_id=101, promo_weeks=set())
        promo_only = baseline_weeks([300.0] * TEN_WEEKS, store_id=102, promo_weeks={4, 5}).iloc[[4, 5]]
        df = pd.concat([regular, promo_only], ignore_index=True)
        if drop_product:
            df = df.drop(columns=[cols.product_id])
        result = BaselineMetrics(df).df[["base_sales", "incremental_sales"]]
        assert_frame_equal(result, pd.DataFrame({"base_sales": [base], "incremental_sales": [incremental]}))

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

    @pytest.mark.parametrize("seed", RANDOM_SEEDS)
    @pytest.mark.parametrize("group_col", [cols.product_id, cols.store_id])
    def test_incremental_sales_add_up_across_groups(self, seed, group_col):
        """Ungrouped incremental sales equal the sum of the per-item, or per-store, incremental sales."""
        df = _random_transactions(seed)
        total = BaselineMetrics(df).df["incremental_sales"].iloc[0]
        by_group = BaselineMetrics(df, group_col=group_col).df["incremental_sales"]
        assert by_group.notna().all()
        assert by_group.sum() == pytest.approx(total, rel=ADDITIVITY_RTOL)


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

    def test_avg_weekly_base_volume_counts_weeks_without_sales(self, baseline_weeks):
        """A 12-week input with three weeks of no sales divides the 180 base units by all 12 calendar weeks."""
        df = baseline_weeks([100.0] * FLAT_WEEKS, quantity=[20.0] * FLAT_WEEKS, promo_weeks=set())
        result = BaselineMetrics(df.drop(index=[3, 4, 5])).df[VOLUME_COLS]
        assert_frame_equal(result, pd.DataFrame({"avg_weekly_base_volume": [180.0 / FLAT_WEEKS]}))

    def test_row_without_recorded_spend_is_dropped(self, baseline_weeks):
        """A row whose spend is NULL is dropped, units included, but its week stays in the period's weeks.

        Week 3 then has no row, so it counts as an unpromoted week with zero sales: the level is 5,500 / 12, and
        expected sales are that level in each of the 12 weeks of the span.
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
            # milk's level is 100 x 406 / 400 = 101.5 and its promoted base 101.5 x 360 / 306.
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

    def test_weekly_weight_counts_the_weeks_a_store_sells(self, baseline_weeks):
        """Store 101 (1 MM) sells every week of 4 and store 102 (3 MM) in 2: 600 over 4 + 2 x 3 = 10 MM-weeks."""
        every_week = baseline_weeks([100.0] * 4, store_id=101, promo_weeks=set()).assign(**{STORE_ACV: 1_000_000.0})
        two_weeks = baseline_weeks([100.0] * 2, store_id=102, promo_weeks=set()).assign(**{STORE_ACV: 3_000_000.0})
        df = pd.concat([every_week, two_weeks], ignore_index=True)
        result = BaselineMetrics(df, store_acv_col=STORE_ACV).df[["base_sales_per_mm_acv", *STORE_COLS]]
        expected = pd.DataFrame({"base_sales_per_mm_acv": [600.0 / 4.0], "avg_weekly_sales_per_mm_acv": [600.0 / 10.0]})
        assert_frame_equal(result, expected)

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
        ],
        ids=["five_percent_cut", "below_five_percent", "one_qualifying_line"],
    )
    def test_promotion_needs_a_five_percent_price_cut(self, baseline_weeks, lines, base, incremental, per_markdown):
        """A week is promoted when a line's discount is at least 5% of its undiscounted price; markdown sums those."""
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
            ([], ["sales"]),
            ([cols.unit_qty], ["sales"]),
            ([cols.unit_discount], ["sales", *PROMO_COLS]),
            ([cols.unit_discount, cols.unit_qty], ["sales", *PROMO_COLS, *VOLUME_COLS]),
            ([cols.store_id], ["sales", *STORE_COLS]),
            (
                [cols.store_id, cols.unit_discount, cols.unit_qty],
                ["sales", *PROMO_COLS, *VOLUME_COLS, *STORE_COLS, *STORE_PROMO_COLS],
            ),
        ],
        ids=["spend_only", "quantity", "discount", "discount_and_quantity", "store", "everything"],
    )
    def test_output_columns_follow_optional_inputs(self, full_input, extra_cols, expected_cols):
        """Discount adds the base columns, quantity base volume, store the per-million columns."""
        df = full_input[[cols.transaction_date, cols.unit_spend, cols.product_id, *extra_cols]]
        result = BaselineMetrics(df, group_col=cols.product_id).df
        assert list(result.columns) == [cols.product_id, *expected_cols]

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
        ],
        ids=[
            "category_list",
            "category_missing",
            "store_acv_list",
            "store_acv_missing",
            "store_acv_text",
            "store_acv_without_store",
        ],
    )
    def test_invalid_column_arguments_raise(self, full_input, drop_cols, kwargs, error, match):
        """category_col and store_acv_col name one existing column; store weights need a store column."""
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
        ],
        ids=[
            "spend_only",
            "discount",
            "discount_quantity",
            "store_discount",
            "store_without_product",
            "brand_across_categories",
            "everything",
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

    def test_no_boolean_select_column_reaches_sql_server(self, full_input, distribution_boolean_select_aliases):
        """SQL Server cannot select a predicate as a column."""
        metrics = BaselineMetrics(
            ibis.memtable(full_input), group_col=BRAND, category_col=CATEGORY, store_acv_col=STORE_ACV
        )
        assert distribution_boolean_select_aliases(metrics.table) == []
