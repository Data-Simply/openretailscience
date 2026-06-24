"""Seasonal-baseline sales metrics: every column comes from one weekly query and per-group fits on it."""

from __future__ import annotations

import ibis
import numpy as np
import pandas as pd
from ibis import _

from openretailscience.core.validation import (
    ensure_columns,
    ensure_data_has_columns,
    ensure_ibis_table,
    ensure_integer,
    ensure_tznaive_datetime,
)
from openretailscience.experimental.metrics._seasonal_fit import (
    DEFAULT_HARMONICS,
    SPEND_COL,
    WEEK_COL,
    WEEK_UNIT,
    group_frames,
    nullif_zero,
    predict_baseline,
)
from openretailscience.experimental.metrics.base import ACV_PER_MM
from openretailscience.options import get_option

_QUANTITY = "__orsm_quantity__"
_PROMOTED = "__orsm_promoted__"
_PROMOTED_SPEND = "__orsm_promoted_spend__"
_DISCOUNT = "__orsm_discount__"
_WEEKS = "__orsm_weeks__"
_FIXED_BASELINE = "__orsm_fixed_harmonics_baseline__"
_BASE_UNITS = "__orsm_base_units__"

_ALL_WEEKS_COLS = [
    "sales",
    "baseline_sales",
    "normal_sales",
    "bump_sales",
    "pct_baseline_sales_to_total_sales",
    "avg_weekly_sales_per_mm_acv",
]
_PROMO_COLS = [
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
_VOLUME_COLS = ["avg_weekly_base_volume"]


def _weekly_totals(table: ibis.Table, group_cols: list[str]) -> ibis.Table:
    """Aggregates the transactions to one row per (group, week), the only read of the table; NULL dates form a week.

    The promotion and discount totals need ``unit_discount``; the quantity total needs it and ``unit_quantity``.
    """
    spend_col = get_option("column.unit_spend")
    discount_col = get_option("column.unit_discount")
    quantity_col = get_option("column.unit_quantity")
    aggregations = {SPEND_COL: _[spend_col].sum().cast("float64")}
    if discount_col in table.columns:
        promoted_line = _[discount_col].coalesce(0) > 0
        aggregations[_PROMOTED] = promoted_line.any()
        aggregations[_PROMOTED_SPEND] = _[spend_col].sum(where=promoted_line).cast("float64")
        aggregations[_DISCOUNT] = _[discount_col].coalesce(0).sum().cast("float64")
        if quantity_col in table.columns:
            aggregations[_QUANTITY] = _[quantity_col].sum().cast("float64")
    weekly = table.mutate(**{WEEK_COL: table[get_option("column.transaction_date")].truncate(WEEK_UNIT)})
    return weekly.group_by([*group_cols, WEEK_COL]).aggregate(**aggregations)


def _non_promoted_base(week_index: np.ndarray, actual: np.ndarray, promoted: np.ndarray) -> np.ndarray:
    """Keeps actuals on non-promoted weeks and fills promoted weeks from a fit on the non-promoted ones."""
    baseline = predict_baseline(week_index, actual, DEFAULT_HARMONICS, ~promoted, fallback_to_mean=True)
    return np.where(promoted, baseline, actual)


def _group_values(ordered: pd.DataFrame, n_harmonics: int) -> dict[str, float]:
    """Runs each distinct fit once on one group's weeks and returns the group's totals.

    Args:
        ordered (pd.DataFrame): The group's weekly rows sorted by week.
        n_harmonics (int): Harmonics of the all-weeks fit behind baseline, normal and bump sales.

    Returns:
        dict[str, float]: The group's totals, keyed by output or internal column name.
    """
    week_index = np.arange(len(ordered))
    all_weeks = np.ones(len(ordered), dtype=bool)
    spend = ordered[SPEND_COL].to_numpy(dtype="float64")
    normal = predict_baseline(week_index, spend, n_harmonics, all_weeks, fallback_to_mean=False)
    fixed = (
        normal
        if n_harmonics == DEFAULT_HARMONICS
        else predict_baseline(week_index, spend, DEFAULT_HARMONICS, all_weeks, fallback_to_mean=False)
    )
    values = {
        "sales": ordered[SPEND_COL].sum(min_count=1),
        "baseline_sales": normal.sum(),
        "bump_sales": spend.sum() - normal.sum(),
        _FIXED_BASELINE: fixed.sum(),
        _WEEKS: ordered[WEEK_COL].notna().sum(),
    }
    if _PROMOTED in ordered.columns:
        promoted = ordered[_PROMOTED].to_numpy(dtype=bool)
        base = _non_promoted_base(week_index, spend, promoted)
        values["base_sales"] = base.sum()
        values["incremental_sales"] = spend.sum() - base.sum()
        values[_PROMOTED_SPEND] = ordered[_PROMOTED_SPEND].sum(min_count=1)
        values[_DISCOUNT] = ordered[_DISCOUNT].sum()
        if _QUANTITY in ordered.columns:
            units = ordered[_QUANTITY].to_numpy(dtype="float64")
            values[_BASE_UNITS] = _non_promoted_base(week_index, units, promoted).sum()
    return values


class BaselineMetrics:
    """Calculates the seasonal-baseline sales metrics per group from one weekly query.

    Each group's weekly ``unit_spend`` series (``transaction_date`` truncated to the week) is fitted with a robust
    (Huber) linear trend plus Fourier annual seasonality (a fixed 52-week cycle), clipped at zero. Each fit runs once
    per group:

    - All weeks, ``n_harmonics`` harmonics: ``baseline_sales`` and ``normal_sales`` are the summed fit, and
      ``bump_sales`` is actual minus it. Fewer than 2 weeks gives NaN.
    - Non-promoted weeks, 3 harmonics: ``base_sales`` keeps actual sales on non-promoted weeks and the fit on
      promoted weeks; ``incremental_sales`` is actual minus base. A week is promoted when any line has a positive
      ``unit_discount``. One non-promoted week falls back to its value; none gives NaN.
    - The same non-promoted fit on ``unit_quantity`` for ``avg_weekly_base_volume``.

    The week index is each week's position within the group, so missing weeks shift the seasonal phase. Rows with no
    date form one extra week at the end of the series and are not counted in the weekly divisors. A week whose
    ``unit_spend`` is all NULL leaves every spend-based fitted column NaN for its group, except ``base_sales`` when
    that week is promoted. Holidays are not modelled: their lift stays in the residual (``bump_sales``, or
    ``incremental_sales`` on promoted weeks).

    Output columns and the input columns they need beyond ``unit_spend`` and ``transaction_date``:

    - ``sales``, ``baseline_sales``, ``normal_sales``, ``bump_sales``: nothing more. ``normal_sales`` is currently
      computed the same way as ``baseline_sales``.
    - ``pct_baseline_sales_to_total_sales``: a 3-harmonic all-weeks baseline over total sales of the whole table,
      so with another ``n_harmonics`` it is not ``baseline_sales`` over total sales.
    - ``avg_weekly_sales_per_mm_acv``: sales over the group's distinct weeks, per 1,000,000 of ACV.
    - ``unit_discount`` adds ``base_sales``, ``incremental_sales`` and:

      - ``pct_incremental_sales_to_total_sales``: incremental sales over total sales of the whole table.
        ``incremental_sales_share_of_category_volume`` is currently computed the same way.
      - ``base_sales_share_of_total_category``: base sales over total sales of the whole table.
      - ``base_sales_share_of_category_base``, ``incremental_sales_share_of_category_incremental``: over the sum of
        the same column across groups, skipping groups without a fit.
      - ``pct_increase_in_sales``: (sales - base sales) / base sales.
      - ``pct_promoted_sales_incremental``: incremental sales over the spend of discounted lines.
      - ``incremental_sales_per_markdown_spend``: incremental sales over summed ``unit_discount``.
      - ``base_sales_per_mm_acv``, and ``avg_weekly_base_sales_per_mm_acv`` and
        ``avg_weekly_incremental_sales_per_mm_acv`` over the group's distinct weeks.

    - ``unit_discount`` and ``unit_quantity`` add ``avg_weekly_base_volume``: base units over the group's distinct
      weeks.

    ACV and total sales are the spend of the whole table passed in, so filtering the table shrinks them. To restrict a
    per-MM or share column to one pack size while keeping every size in the denominator, add the size column to
    ``group_col`` and read that size's rows instead of filtering. To restrict every column to a subset (a category,
    a pack size), filter the table first. Ratios with a zero denominator are NaN. Rows are sorted by group, NULL
    groups last.

    The query and fits run when the object is created; ``df`` is the result and ``table`` is a local in-memory ibis
    table of it, not an expression on the caller's backend, so it cannot be joined to a warehouse table.

    Args:
        df (pd.DataFrame | ibis.Table): Transaction data.
        group_col (str | list[str] | None, optional): Column(s) to group by. Defaults to None for one total row.
        n_harmonics (int, optional): Harmonics of the all-weeks fit behind ``baseline_sales``, ``normal_sales`` and
            ``bump_sales``. Defaults to 3.

    Raises:
        TypeError: If df is not a pandas DataFrame or an Ibis Table, ``n_harmonics`` is not an integer, or
            ``transaction_date`` is not a date or datetime column.
        ValueError: If a required column is missing, ``n_harmonics`` is below 1, or ``transaction_date`` is
            timezone-aware.

    Examples:
        >>> from openretailscience.experimental.metrics.baseline_metrics import BaselineMetrics
        >>> metrics = BaselineMetrics(transactions, group_col="brand")
        >>> biggest_bumps = metrics.df.nlargest(5, "bump_sales")
    """

    def __init__(
        self,
        df: pd.DataFrame | ibis.Table,
        *,
        group_col: str | list[str] | None = None,
        n_harmonics: int = DEFAULT_HARMONICS,
    ) -> None:
        """Initializes the baseline metrics calculation."""
        df = ensure_ibis_table(df)

        ensure_integer(n_harmonics, "n_harmonics")
        if n_harmonics < 1:
            raise ValueError("n_harmonics must be at least 1.")

        spend_col = get_option("column.unit_spend")
        date_col = get_option("column.transaction_date")
        group_cols = ensure_columns(df, group_col, "group_col") if group_col is not None else []
        ensure_data_has_columns(df, [spend_col, date_col])
        ensure_tznaive_datetime(df, date_col)

        frame = _weekly_totals(df, group_cols).execute()
        has_promo = _PROMOTED in frame.columns
        has_quantity = _QUANTITY in frame.columns
        metric_cols = [
            *_ALL_WEEKS_COLS,
            *(_PROMO_COLS if has_promo else []),
            *(_VOLUME_COLS if has_quantity else []),
        ]
        subs = [sub.sort_values(WEEK_COL) for sub in group_frames(frame, group_cols)]
        if len(subs) == 0:
            self._df = frame[group_cols].assign(**{col: pd.Series(dtype="float64") for col in metric_cols})
            self.table = ibis.memtable(self._df)
            return

        keys = frame.loc[[sub.index[0] for sub in subs], group_cols].reset_index(drop=True)
        result = pd.concat([keys, pd.DataFrame([_group_values(sub, n_harmonics) for sub in subs])], axis=1)

        acv = nullif_zero(result["sales"].sum(min_count=1))
        weeks = nullif_zero(result[_WEEKS])
        result["normal_sales"] = result["baseline_sales"]
        result["pct_baseline_sales_to_total_sales"] = result[_FIXED_BASELINE] / acv
        result["avg_weekly_sales_per_mm_acv"] = result["sales"] / weeks / acv * ACV_PER_MM

        if has_promo:
            base = result["base_sales"]
            incremental = result["incremental_sales"]
            incremental_share = incremental / acv
            result["pct_incremental_sales_to_total_sales"] = incremental_share
            result["incremental_sales_share_of_category_volume"] = incremental_share
            result["pct_increase_in_sales"] = (result["sales"] - base) / nullif_zero(base)
            result["pct_promoted_sales_incremental"] = incremental / nullif_zero(result[_PROMOTED_SPEND])
            result["incremental_sales_per_markdown_spend"] = incremental / nullif_zero(result[_DISCOUNT])
            result["base_sales_share_of_category_base"] = base / nullif_zero(base.sum(min_count=1))
            result["base_sales_share_of_total_category"] = base / acv
            result["incremental_sales_share_of_category_incremental"] = incremental / nullif_zero(
                incremental.sum(min_count=1),
            )
            result["base_sales_per_mm_acv"] = base / acv * ACV_PER_MM
            result["avg_weekly_base_sales_per_mm_acv"] = base / weeks / acv * ACV_PER_MM
            result["avg_weekly_incremental_sales_per_mm_acv"] = incremental / weeks / acv * ACV_PER_MM

        if has_quantity:
            result["avg_weekly_base_volume"] = result[_BASE_UNITS] / weeks

        self._df = result[[*group_cols, *metric_cols]]
        self.table = ibis.memtable(self._df)

    @property
    def df(self) -> pd.DataFrame:
        """Returns the baseline metrics.

        Returns:
            pd.DataFrame: One row per group with the group columns and the metric columns.
        """
        return self._df
