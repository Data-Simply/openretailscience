"""Tests for openretailscience.experimental.metrics.baseline_metrics."""

from functools import partial

import ibis
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from openretailscience.experimental.metrics._seasonal_fit import predict_baseline
from openretailscience.experimental.metrics.baseline_metrics import BaselineMetrics, _weekly_totals
from openretailscience.options import ColumnHelper

cols = ColumnHelper()

BRAND = "brand_name"
SIZE = "product_name"
ALL_WEEKS_COLS = [
    "sales",
    "baseline_sales",
    "normal_sales",
    "bump_sales",
    "pct_baseline_sales_to_total_sales",
    "avg_weekly_sales_per_mm_acv",
]
PROMO_COLS = [
    "base_sales",
    "incremental_sales",
    "pct_incremental_sales_to_total_sales",
    "pct_increase_in_sales",
    "pct_promoted_sales_incremental",
    "incremental_sales_per_markdown_spend",
    "base_sales_share_of_category_base",
    "base_sales_share_of_total_category",
    "incremental_sales_share_of_category_incremental",
    "incremental_sales_share_of_category_volume",
    "base_sales_per_mm_acv",
    "avg_weekly_base_sales_per_mm_acv",
    "avg_weekly_incremental_sales_per_mm_acv",
]
VOLUME_COLS = ["avg_weekly_base_volume"]
FLAT_WEEKS = 12
PROMO_WEEK = 6
PRICING_BASE_WEEKS = 13
PRICING_PROMO_WEEKS = 3
PRICING_DISCOUNT = 30.0
# At least 5% of the undiscounted price of every promoted week in this module, so each counts as a price cut.
PROMO_DISCOUNT = 200.0
# Bump is actual minus a fit that matches it, so a near-zero bump is optimiser noise and is checked to this tolerance.
BUMP_NOISE = 0.01
# The spec's bound on a promoted week's base after four non-promoted weeks averaging 100.75.
SHORT_HISTORY_TOLERANCE = 5.0
SPEND_DTYPES = ["float64", "int64", "decimal(18, 2)"]
TWO_YEARS_OF_WEEKS = 104
NATIONAL_CHAIN_SCALE = 1_000_000.0
SCALE_RTOL = 1e-6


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


class TestBaselineMetricsFits:
    """The per-group seasonal fits and the totals built from them."""

    @pytest.mark.parametrize(
        ("spend", "baseline", "bump"),
        [
            ([500.0 + 10 * i for i in range(16)], 9200.000081051077, 0.0),
            ([500.0] * 7 + [2000.0] + [500.0] * 8, 8000.000883044848, 1499.9991169551522),
            ([1000.0, 0.0] * 4, 4001.139590139403, -1.139590139403),
            ([500.0] * 4 + [50.0] + [500.0] * 7, 5999.9850760117515, -449.9850760117515),
            ([500.0], np.nan, np.nan),
        ],
        ids=["smooth_trend", "spike", "alternating", "dip", "single_week"],
    )
    def test_all_weeks_fit(self, baseline_weeks, spend, baseline, bump):
        """Baseline and normal sales sum the all-weeks fit; bump is actual minus it; one week cannot be fitted."""
        result = BaselineMetrics(baseline_weeks(spend)).df[["baseline_sales", "normal_sales", "bump_sales"]]
        expected = pd.DataFrame({"baseline_sales": [baseline], "normal_sales": [baseline], "bump_sales": [bump]})
        assert_frame_equal(result, expected, atol=BUMP_NOISE)

    @pytest.mark.parametrize(
        ("spend", "promo_weeks", "base", "incremental", "pct_increase"),
        [
            ([500.0] * 12, set(), 6000.0, 0.0, np.nan),
            ([500.0] * 5 + [1500.0] + [500.0] * 2 + [1400.0] + [500.0] * 3, {5, 8}, 6000.0, 1900.0, 1.9),
            ([500.0] * 5 + [100.0] + [500.0] * 6, {5}, 6000.0, -400.0, -0.8),
            ([500.0, 900.0, 900.0], {1, 2}, 1500.0, 800.0, 0.8),
            ([500.0] * 12, set(range(12)), np.nan, np.nan, np.nan),
        ],
        ids=["no_promo", "two_promos", "below_baseline", "one_non_promoted_week_mean", "all_promoted"],
    )
    def test_non_promoted_fit(self, baseline_weeks, spend, promo_weeks, base, incremental, pct_increase):
        """Promoted weeks take the fit on non-promoted weeks; a single fit week falls back to its mean.

        % increase compares sales with base on promoted weeks only, so it is NaN without a promoted week.
        """
        df = baseline_weeks(spend, promo_weeks=promo_weeks)
        result = BaselineMetrics(df).df[["base_sales", "incremental_sales", "pct_increase_in_sales"]]
        expected = pd.DataFrame(
            {"base_sales": [base], "incremental_sales": [incremental], "pct_increase_in_sales": [pct_increase]}
        )
        assert_frame_equal(result, expected)

    @pytest.mark.parametrize(
        ("quantity", "promo_weeks", "expected_volume"),
        [
            ([20.0] * 12, set(), 20.0),
            ([20.0] * 5 + [80.0] + [20.0] * 6, {5}, 20.0),
            ([10.0] * 5 + [8.0] + [10.0] * 6, {5}, 118.0 / 12),
            ([20.0] * 12, set(range(12)), np.nan),
            ([20.0] * 3 + [np.nan] + [20.0] * 8, {5}, np.nan),
        ],
        ids=[
            "no_promo",
            "promoted_week_uses_baseline",
            "promoted_week_below_baseline",
            "all_promoted",
            "week_without_units",
        ],
    )
    def test_avg_weekly_base_volume(self, baseline_weeks, quantity, promo_weeks, expected_volume):
        """Base units per week: actual units on non-promoted weeks, fitted units capped at actual on promoted ones."""
        df = baseline_weeks([100.0] * 12, quantity=quantity, promo_weeks=promo_weeks)
        result = BaselineMetrics(df).df[VOLUME_COLS]
        assert_frame_equal(result, pd.DataFrame({"avg_weekly_base_volume": [expected_volume]}))

    def test_avg_weekly_base_volume_counts_weeks_without_sales(self, baseline_weeks):
        """A 12-week input with three weeks of no sales divides the 180 base units by all 12 calendar weeks."""
        df = baseline_weeks([100.0] * FLAT_WEEKS, quantity=[20.0] * FLAT_WEEKS, promo_weeks=set())
        result = BaselineMetrics(df.drop(index=[3, 4, 5])).df[VOLUME_COLS]
        assert_frame_equal(result, pd.DataFrame({"avg_weekly_base_volume": [180.0 / FLAT_WEEKS]}))

    def test_n_harmonics_sets_the_all_weeks_fit_only(self, baseline_weeks):
        """n_harmonics changes baseline, normal, bump and % baseline; the non-promoted fit stays at 3."""
        spend = [500 + 200 * np.sin(2 * np.pi * 2 * w / 52) + 3 * w for w in range(30)]
        spend[10] += 400
        spend[20] += 300
        df = baseline_weeks(spend, promo_weeks={10, 20})
        result = BaselineMetrics(df, n_harmonics=1).df[
            ["baseline_sales", "normal_sales", "bump_sales", "pct_baseline_sales_to_total_sales", "base_sales"]
        ]
        expected = pd.DataFrame(
            {
                "baseline_sales": [16717.915467863597],
                "normal_sales": [16717.915467863597],
                "bump_sales": [560.516831050827],
                "pct_baseline_sales_to_total_sales": [0.9675597402962279],
                "base_sales": [16578.4322989131],
            }
        )
        assert_frame_equal(result, expected)

    def test_missing_weeks_keep_later_weeks_at_their_calendar_phase(self, baseline_weeks):
        """A 20-week gap leaves the promoted week after it on the annual cycle it had without the gap."""
        spend = [1000 + 2 * w + 200 * np.sin(2 * np.pi * w / 52) for w in range(104)]
        spend[70] += 500
        df = baseline_weeks(spend, promo_weeks={70})
        df = df[~df.index.isin(range(40, 60))]
        result = BaselineMetrics(df).df
        assert result["incremental_sales"].iloc[0] == pytest.approx(500, abs=0.01)

    def test_week_without_recorded_spend_is_dropped(self, baseline_weeks):
        """A week whose spend is NULL is left out of the fits and the base units, but stays in the period's weeks."""
        spend = [500.0] * FLAT_WEEKS
        spend[3] = np.nan
        df = baseline_weeks(spend, promo_weeks=set(), quantity=[20.0] * FLAT_WEEKS)
        result = BaselineMetrics(df).df[
            ["sales", "baseline_sales", "normal_sales", "bump_sales", "base_sales", "avg_weekly_base_volume"]
        ]
        expected = pd.DataFrame(
            {
                "sales": [5500.0],
                "baseline_sales": [5500.0],
                "normal_sales": [5500.0],
                "bump_sales": [0.0],
                "base_sales": [5500.0],
                "avg_weekly_base_volume": [220.0 / FLAT_WEEKS],
            }
        )
        assert_frame_equal(result, expected)

    def test_group_without_recorded_spend_is_nan(self, baseline_weeks):
        """A brand whose every week has NULL spend keeps its row, with NaN totals rather than zero."""
        coke = baseline_weeks([500.0] * FLAT_WEEKS, promo_weeks=set(), product_id=501, brand="Coca-Cola")
        pepsi = baseline_weeks([np.nan] * 3, promo_weeks=set(), product_id=502, brand="Pepsi")
        result = BaselineMetrics(pd.concat([coke, pepsi], ignore_index=True), group_col=BRAND).df[
            [BRAND, "sales", "baseline_sales", "bump_sales", "base_sales", "incremental_sales"]
        ]
        expected = pd.DataFrame(
            {
                BRAND: ["Coca-Cola", "Pepsi"],
                "sales": [6000.0, np.nan],
                "baseline_sales": [6000.0, np.nan],
                "bump_sales": [0.0, np.nan],
                "base_sales": [6000.0, np.nan],
                "incremental_sales": [0.0, np.nan],
            }
        )
        assert_frame_equal(result, expected)


class TestPredictBaseline:
    """The robust trend + seasonality fit and its fallbacks."""

    @pytest.mark.parametrize(
        ("actual", "fit_mask", "fallback_to_mean", "expected"),
        [
            ([500.0, 900.0, 900.0], [True, False, False], True, [500.0, 500.0, 500.0]),
            ([500.0, 900.0, 900.0], [True, False, False], False, [np.nan, np.nan, np.nan]),
            ([500.0, 900.0, 900.0], [False, False, False], True, [np.nan, np.nan, np.nan]),
            ([500.0, 500.0, 500.0, 900.0], [True, True, True, False], False, [500.0, 500.0, 500.0, 500.0]),
            ([500.0, 510.0, 520.0, 900.0], [True, True, True, False], False, [510.0, 510.0, 510.0, 510.0]),
        ],
        ids=[
            "one_week_mean",
            "one_week_nan",
            "no_fit_weeks",
            "flat_fit_weeks_mean",
            "three_weeks_mean",
        ],
    )
    def test_fallbacks(self, actual, fit_mask, fallback_to_mean, expected):
        """No fit weeks give NaN; one gives its value or NaN; up to three, or flat ones, give their mean."""
        result = predict_baseline(
            np.arange(len(actual)), np.array(actual), 3, np.array(fit_mask), fallback_to_mean=fallback_to_mean
        )
        np.testing.assert_array_equal(result, np.array(expected))

    def test_four_fit_weeks_fit_no_seasonality(self):
        """With four non-promoted weeks the promoted weeks get a trend-only fit, held at the last non-promoted week."""
        actual = np.array([100.0, 104.0, 97.0, 102.0, 160.0, 155.0])
        fit_mask = np.array([True, True, True, True, False, False])
        result = predict_baseline(np.arange(len(actual)), actual, 3, fit_mask, fallback_to_mean=True)
        np.testing.assert_allclose(result[~fit_mask], [100.75, 100.75], atol=SHORT_HISTORY_TOLERANCE)

    @pytest.mark.parametrize(
        ("fit_weeks", "n_weeks", "seasonal_swing"),
        [
            (range(5), 7, 0.0),
            (range(2, 7), 7, 0.0),
            (range(100), TWO_YEARS_OF_WEEKS, 80.0),
            (range(4, TWO_YEARS_OF_WEEKS), TWO_YEARS_OF_WEEKS, 80.0),
        ],
        ids=["trend_only_after", "trend_only_before", "with_harmonics_after", "with_harmonics_before"],
    )
    def test_trend_is_held_beyond_the_fit_weeks(self, fit_weeks, n_weeks, seasonal_swing):
        """Weeks outside the fit weeks take the trend at the nearest fit week and the seasonality of their own week."""
        weeks = np.arange(n_weeks)
        seasonality = seasonal_swing * np.sin(2 * np.pi * weeks / 52)
        actual = 500.0 + 2.0 * weeks + seasonality
        fit_mask = np.isin(weeks, fit_weeks)
        result = predict_baseline(weeks, actual, 3, fit_mask, fallback_to_mean=False)
        expected = 500.0 + 2.0 * np.clip(weeks, min(fit_weeks), max(fit_weeks)) + seasonality
        np.testing.assert_allclose(result, expected, atol=BUMP_NOISE)

    def test_baseline_scales_with_sales(self):
        """A chain selling a million times more each week gets a million times the baseline, not a flatter one."""
        weeks = np.arange(TWO_YEARS_OF_WEEKS)
        weekly_sales = 500.0 + 2.0 * weeks + 80.0 * np.sin(2 * np.pi * weeks / 52)
        all_weeks = np.ones(TWO_YEARS_OF_WEEKS, dtype=bool)
        baseline = predict_baseline(weeks, weekly_sales, 3, all_weeks, fallback_to_mean=False)
        scaled = predict_baseline(weeks, weekly_sales * NATIONAL_CHAIN_SCALE, 3, all_weeks, fallback_to_mean=False)
        np.testing.assert_allclose(scaled, baseline * NATIONAL_CHAIN_SCALE, rtol=SCALE_RTOL)


class TestBaselineMetricsDenominators:
    """Shares, percentages and per-MM ACV columns, and the group or whole-table totals they divide by."""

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
                "pct_baseline_sales_to_total_sales": [6000.001674074671 / 6400.0, 3600.001105385107 / 3800.0],
                "pct_incremental_sales_to_total_sales": [400.0 / 6400.0, 200.0 / 3800.0],
                "base_sales_share_of_category_base": [0.625, 0.375],
                "base_sales_share_of_total_category": [6000.0 / category_total, 3600.0 / category_total],
                "incremental_sales_share_of_category_incremental": [400.0 / 600.0, 200.0 / 600.0],
                "incremental_sales_share_of_category_volume": [400.0 / category_total, 200.0 / category_total],
            }
        )
        assert_frame_equal(result, expected)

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
        assert_frame_equal(result, expected)

    def test_per_mm_acv_uses_whole_table_spend(self, two_brands):
        """ACV is the spend of the whole table; the weekly columns divide by each group's distinct weeks."""
        result = BaselineMetrics(two_brands, group_col=BRAND).df[
            [
                BRAND,
                "avg_weekly_sales_per_mm_acv",
                "base_sales_per_mm_acv",
                "avg_weekly_base_sales_per_mm_acv",
                "avg_weekly_incremental_sales_per_mm_acv",
            ]
        ]
        acv_mm = 10200.0 / 1_000_000
        expected = pd.DataFrame(
            {
                BRAND: ["Coca-Cola", "Pepsi"],
                "avg_weekly_sales_per_mm_acv": [6400.0 / FLAT_WEEKS / acv_mm, 3800.0 / FLAT_WEEKS / acv_mm],
                "base_sales_per_mm_acv": [6000.0 / acv_mm, 3600.0 / acv_mm],
                "avg_weekly_base_sales_per_mm_acv": [6000.0 / FLAT_WEEKS / acv_mm, 3600.0 / FLAT_WEEKS / acv_mm],
                "avg_weekly_incremental_sales_per_mm_acv": [400.0 / FLAT_WEEKS / acv_mm, 200.0 / FLAT_WEEKS / acv_mm],
            }
        )
        assert_frame_equal(result, expected)

    def test_group_without_fit_is_skipped_in_cross_group_sums(self, baseline_weeks):
        """A brand promoted every week has no base; the other brand's shares of the base/incremental sums are 1."""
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
                "base_sales_share_of_category_base": [1.0, np.nan],
                "incremental_sales_share_of_category_incremental": [1.0, np.nan],
                "base_sales_share_of_total_category": [0.6, np.nan],
                "pct_incremental_sales_to_total_sales": [0.0625, np.nan],
            }
        )
        assert_frame_equal(result, expected)

    def test_undated_rows_are_excluded(self, baseline_weeks):
        """A row with no date adds nothing to any column, ACV included.

        The per-MM weekly columns divide by the brand's weeks; base volume by the 12 weeks of the whole input.
        """
        coke = baseline_weeks(
            [500.0] * PROMO_WEEK + [900.0] + [500.0] * 5,
            promo_weeks={PROMO_WEEK},
            quantity=[20.0] * FLAT_WEEKS,
            product_id=501,
            brand="Coca-Cola",
        )
        undated = coke.iloc[[0]].assign(
            **{cols.transaction_date: pd.NaT, cols.unit_spend: 200.0, cols.unit_discount: 0.0, cols.unit_qty: 8.0}
        )
        pepsi = baseline_weeks([300.0] * 6, promo_weeks=set(), quantity=[30.0] * 6, product_id=502, brand="Pepsi")
        df = pd.concat([coke, undated, pepsi], ignore_index=True)
        result = BaselineMetrics(df, group_col=BRAND).df[
            [
                BRAND,
                "sales",
                "baseline_sales",
                "base_sales",
                "avg_weekly_sales_per_mm_acv",
                "avg_weekly_base_sales_per_mm_acv",
                "avg_weekly_incremental_sales_per_mm_acv",
                "avg_weekly_base_volume",
            ]
        ]
        acv_mm = 8200.0 / 1_000_000
        expected = pd.DataFrame(
            {
                BRAND: ["Coca-Cola", "Pepsi"],
                "sales": [6400.0, 1800.0],
                "baseline_sales": [6000.001674074671, 1800.0],
                "base_sales": [6000.0, 1800.0],
                "avg_weekly_sales_per_mm_acv": [6400.0 / FLAT_WEEKS / acv_mm, 1800.0 / 6 / acv_mm],
                "avg_weekly_base_sales_per_mm_acv": [6000.0 / FLAT_WEEKS / acv_mm, 1800.0 / 6 / acv_mm],
                "avg_weekly_incremental_sales_per_mm_acv": [400.0 / FLAT_WEEKS / acv_mm, 0.0],
                "avg_weekly_base_volume": [240.0 / FLAT_WEEKS, 180.0 / FLAT_WEEKS],
            }
        )
        assert_frame_equal(result, expected)

    def test_size_in_group_col_keeps_whole_table_acv(self, baseline_weeks):
        """With size in group_col, a size's per-MM values use the ACV of every size in the table."""
        small = baseline_weeks(
            [500.0] * PROMO_WEEK + [1000.0] + [500.0] * 5,
            promo_weeks={PROMO_WEEK},
            product_id=501,
            product_name="Coca-Cola 500ml",
        )
        large = baseline_weeks(
            [500.0] * PROMO_WEEK + [520.0] + [500.0] * 5,
            promo_weeks={PROMO_WEEK},
            product_id=502,
            product_name="Coca-Cola 1L",
        )
        df = pd.concat([small, large], ignore_index=True)
        result = BaselineMetrics(df, group_col=SIZE).df
        per_mm_cols = [
            "avg_weekly_sales_per_mm_acv",
            "base_sales_per_mm_acv",
            "avg_weekly_base_sales_per_mm_acv",
            "avg_weekly_incremental_sales_per_mm_acv",
        ]
        small_row = result.loc[result[SIZE] == "Coca-Cola 500ml", per_mm_cols].reset_index(drop=True)
        expected = pd.DataFrame(
            {
                "avg_weekly_sales_per_mm_acv": [43264.11075612353],
                "base_sales_per_mm_acv": [479233.2268370607],
                "avg_weekly_base_sales_per_mm_acv": [39936.10223642172],
                "avg_weekly_incremental_sales_per_mm_acv": [3328.00851970181],
            }
        )
        assert_frame_equal(small_row, expected)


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
        assert_frame_equal(result, expected)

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
            ([], ALL_WEEKS_COLS),
            ([cols.unit_qty], ALL_WEEKS_COLS),
            ([cols.unit_discount], ALL_WEEKS_COLS + PROMO_COLS),
            ([cols.unit_discount, cols.unit_qty], ALL_WEEKS_COLS + PROMO_COLS + VOLUME_COLS),
        ],
        ids=["spend_only", "quantity_without_discount", "discount", "discount_and_quantity"],
    )
    def test_output_columns_follow_optional_inputs(self, baseline_weeks, extra_cols, expected_cols):
        """Discount adds the promotion columns; quantity adds base volume only alongside discount."""
        full = baseline_weeks([500.0] * FLAT_WEEKS, promo_weeks={PROMO_WEEK}, quantity=[20.0] * FLAT_WEEKS)
        df = full[[cols.transaction_date, cols.unit_spend, cols.product_id, *extra_cols]]
        result = BaselineMetrics(df, group_col=cols.product_id).df
        assert list(result.columns) == [cols.product_id, *expected_cols]

    @pytest.mark.parametrize("missing_col", [cols.unit_spend, cols.transaction_date])
    def test_missing_required_column_raises(self, baseline_weeks, missing_col):
        """Spend and date are required."""
        df = baseline_weeks([500.0] * FLAT_WEEKS).drop(columns=[missing_col])
        with pytest.raises(ValueError, match="Input data is missing required columns"):
            BaselineMetrics(df)

    @pytest.mark.parametrize(
        ("n_harmonics", "error"),
        [(0, ValueError), (-1, ValueError), (2.5, TypeError), (True, TypeError)],
    )
    def test_invalid_n_harmonics_raises(self, baseline_weeks, n_harmonics, error):
        """n_harmonics must be an integer of at least 1."""
        with pytest.raises(error, match="n_harmonics"):
            BaselineMetrics(baseline_weeks([500.0] * FLAT_WEEKS), n_harmonics=n_harmonics)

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
        """Each brand x product is its own fit, a product with no brand stays a group, and rows sort by group."""
        coke_small = baseline_weeks([500.0 + 5 * i for i in range(10)], product_id=501, brand="Coca-Cola")
        coke_large = baseline_weeks([300.0 + 20 * (i % 3) for i in range(10)], product_id=502, brand="Coca-Cola")
        unbranded = baseline_weeks([200.0 - 4 * i for i in range(10)], product_id=503).assign(**{BRAND: None})
        df = pd.concat([coke_large, unbranded, coke_small], ignore_index=True)
        result = BaselineMetrics(df, group_col=[BRAND, cols.product_id]).df[
            [BRAND, cols.product_id, "baseline_sales", "pct_baseline_sales_to_total_sales"]
        ]
        expected = pd.DataFrame(
            {
                BRAND: ["Coca-Cola", "Coca-Cola", None],
                cols.product_id: [501, 502, 503],
                "baseline_sales": [5224.999783693154, 3181.2145742662105, 1820.000163295988],
                "pct_baseline_sales_to_total_sales": [
                    5224.999783693154 / 5225.0,
                    3181.2145742662105 / 3180.0,
                    1820.000163295988 / 1820.0,
                ],
            }
        )
        assert_frame_equal(result, expected)

    def test_empty_input_returns_empty_typed_frame(self, baseline_weeks):
        """No rows gives no groups, with the group column and float metric columns typed."""
        df = baseline_weeks([500.0], promo_weeks=set(), brand="Coca-Cola").iloc[:0]
        result = BaselineMetrics(df, group_col=BRAND).df
        expected = pd.DataFrame(
            {BRAND: pd.Series([], dtype="object")}
            | {c: pd.Series([], dtype="float64") for c in ALL_WEEKS_COLS + PROMO_COLS}
        )
        assert_frame_equal(result, expected)

    def test_accepts_ibis_table(self, two_brands):
        """An ibis Table gives the same result as the pandas frame it was built from."""
        result = BaselineMetrics(ibis.memtable(two_brands), group_col=BRAND).df
        expected = BaselineMetrics(two_brands, group_col=BRAND).df
        assert_frame_equal(result, expected)

    def test_weekly_query_reads_table_once(self, baseline_weeks, count_table_reads):
        """The one query behind every column reads the transactions table once."""
        df = baseline_weeks([500.0] * FLAT_WEEKS, promo_weeks={PROMO_WEEK}, quantity=[20.0] * FLAT_WEEKS, brand="Pepsi")
        assert count_table_reads(_weekly_totals(ibis.memtable(df), [BRAND])) == 1
