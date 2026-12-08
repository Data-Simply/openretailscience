"""Week-by-week distribution metrics from one read of the transactions table."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, ClassVar

import ibis
from ibis import _

from openretailscience.core.validation import (
    ensure_columns,
    ensure_columns_within,
    ensure_data_has_columns,
    ensure_ibis_table,
    ensure_period,
    ensure_single_column,
    ensure_tznaive_datetime,
)
from openretailscience.experimental.metrics._distribution import (
    CATEGORY_STORE,
    SPEND,
    STORE_ACV,
    WEEK,
    WEEK_COL,
    first_in,
    selling,
    unique,
    weighted_cells,
)
from openretailscience.options import get_option

if TYPE_CHECKING:
    import pandas as pd

_SELLS = "__orsm_sells__"
_GROUP_STORE_WEEK_FIRST = "__orsm_group_store_week_first__"
_STORE_FIRST = "__orsm_store_first__"
_STORE_WEIGHTS = "__orsm_store_weights__"
_GROUP_CATEGORY_FIRST = "__orsm_group_category_first__"
_CATEGORY_TOTAL = "__orsm_category_total__"
_KNOWN_SALES = "__orsm_known_sales__"
_KNOWN_STORES = "__orsm_known_stores__"
_ACV_NUM = "__orsm_acv_num__"
_CWD_NUM = "__orsm_cwd_num__"
_CWD_DEN = "__orsm_cwd_den__"
_WEEKS = "__orsm_weeks__"
_CWD_WEEKS = "__orsm_cwd_weeks__"
_ALL_WEEKS = "__orsm_all_weeks__"
_FIRST_WEEK = "__orsm_first_week__"
_LAST_WEEK = "__orsm_last_week__"
_TOTAL_ACV = "__orsm_total_acv__"


def _per_group_week(
    table: ibis.Table,
    group_cols: list[str],
    category_cols: list[str],
    geography_cols: list[str],
    store_acv_col: str | None,
) -> ibis.Table:
    """Sums group x category x store x week cells to one row per group and week with distribution numerators."""
    store_col = get_option("column.store_id")
    cell_keys = unique([*group_cols, *category_cols, store_col, WEEK_COL])
    cells = weighted_cells(table, cell_keys, store_col, get_option("column.unit_spend"), category_cols, store_acv_col)
    group_store_week = unique([*group_cols, store_col, WEEK_COL])
    cells = cells.mutate(**{_SELLS: selling(cells, cell_keys, group_store_week, store_col)})
    has_store = cells[store_col].notnull()  # noqa: PD004 (ibis API)
    cells = cells.mutate(
        **{
            _GROUP_STORE_WEEK_FIRST: first_in(cell_keys, group_store_week, cells[_SELLS] == 1),
            _STORE_FIRST: first_in(cell_keys, unique([*geography_cols, store_col]), has_store),
        },
    )

    # Mid rows are one per (group, category, week); each category total enters a group once, and only through the
    # group's rows at known stores.
    mid_keys = unique([*group_cols, *category_cols, WEEK_COL])
    mid_aggs = {
        _STORE_WEIGHTS: _[STORE_ACV].sum(where=_[_STORE_FIRST] == 1),
        _ACV_NUM: _[STORE_ACV].sum(where=_[_GROUP_STORE_WEEK_FIRST] == 1),
    }
    if len(category_cols) > 0:
        mid_aggs[_CWD_NUM] = _[CATEGORY_STORE].sum(where=_[_SELLS] == 1)
    week_aggs = {name: _[name].sum() for name in mid_aggs}
    if len(category_cols) > 0:
        mid_aggs[_KNOWN_SALES] = _[SPEND].sum(where=_[store_col].notnull())  # noqa: PD004 (ibis API)
        mid_aggs[_KNOWN_STORES] = _[store_col].count()
    mid = cells.group_by(mid_keys).aggregate(**mid_aggs)

    if len(category_cols) > 0:
        group_category = unique([*group_cols, *category_cols])
        mid = mid.mutate(
            **{
                _CATEGORY_TOTAL: mid[_KNOWN_SALES].sum().over(group_by=[*geography_cols, *category_cols]),
                _GROUP_CATEGORY_FIRST: first_in(
                    mid_keys, group_category, mid[_KNOWN_STORES].sum().over(group_by=group_category) > 0
                ),
            },
        )
        week_aggs[_CWD_DEN] = _[_CATEGORY_TOTAL].sum(where=_[_GROUP_CATEGORY_FIRST] == 1)
    return mid.group_by(unique([*group_cols, WEEK_COL])).aggregate(**week_aggs)


class WeeklyDistributionMetrics:
    """Weeks in distribution and week-averaged weighted distribution per group.

    One query reads the transactions once; a week is ``transaction_date`` truncated to ``period``, and rows with a NULL
    ``transaction_date`` are dropped first. ``table`` (ibis, lazy) and ``df`` (pandas) have the ``group_col`` columns
    as ordinary columns, in no particular order. NULL group values form their own group.

    A store sells a group in a week when the group's net ``unit_quantity`` in that store that week is above zero, or
    its net spend when the table has no ``unit_quantity`` column, so returns and zero-value lines sell nothing and
    adding ``unit_quantity`` can change every column. A store's weight is its ``store_acv_col`` value, or without one
    its spend across the whole input. Store weights and category totals cover every store in the input, or with
    ``geography_cols`` every store in the group's geography, so only the set of selling stores varies by week. Shares
    are 0-1 proportions. The weeks in the period run from the input's first week to its last, inclusive, so a week
    without any rows still counts.

    Output columns, with the inputs each needs beyond the required ``unit_spend``, ``store_id`` and
    ``transaction_date``:

    - ``weeks_in_dist``: weeks in which the group's weekly % ACV is above zero.
    - ``avg_weekly_share_all_weeks``: ``distribution_weeks`` divided by the weeks in the period, so weeks without a
      sale count as zero.
    - ``distribution_weeks``: the weekly % ACV summed over the weeks.
    - ``avg_weekly_pct_acv``: ``distribution_weeks`` divided by ``weeks_in_dist``.
    - ``avg_weekly_share_all_weeks_cwd`` and ``distribution_weeks_cwd`` (need ``category_col``): the same with the
      weekly % CWD: each selling store weighted by its spend in the categories where it has a row of the group that
      week, over the total spend of the group's categories.
    - ``avg_weekly_cwd`` (needs ``category_col``): ``distribution_weeks_cwd`` divided by the number of weeks in which
      the weekly % CWD is above zero.

    Rows with a NULL ``store_id`` add to no store weight, category total or selling store, so a group sold only at
    NULL stores has 0 ``weeks_in_dist``. A group no store sells has zero distribution. A zero or NULL denominator
    gives NaN.

    Args:
        df (pd.DataFrame | ibis.Table): Transaction data.
        group_col (str | list[str] | None, optional): Column(s) defining the group measured, e.g.
            ``"product_id"`` or ``["brand_name", "product_id"]``. May include the store or category column.
            Defaults to None for one total row.
        category_col (str | None, optional): Category column for the CWD columns. Defaults to None.
        period (str, optional): The bucket every column counts in: ``"day"``, ``"week"``, ``"month"``,
            ``"quarter"`` or ``"year"`` (or an alias such as ``"W"``). Defaults to ``"week"``.
        geography_cols (str | list[str] | None, optional): ``group_col`` column(s) holding the group's geography,
            e.g. ``"region"``. Defaults to None for the whole input.
        store_acv_col (str | None, optional): Column holding each store's yearly ACV, the same on every row of a
            store. Defaults to None.

    Raises:
        TypeError: If ``df`` is not a pandas DataFrame or an ibis Table, ``category_col``, ``store_acv_col`` or
            ``period`` is not a string, or ``transaction_date`` is not a date or datetime.
        ValueError: If a required column or a named column is missing, a ``geography_cols`` column is not in
            ``group_col``, ``period`` is not one of the periods above, or ``transaction_date`` is timezone-aware.

    Examples:
        >>> from openretailscience.experimental.metrics.weekly_distribution import WeeklyDistributionMetrics
        >>> metrics = WeeklyDistributionMetrics(transactions, group_col="product", category_col="category")
        >>> patchy = metrics.df.query("weeks_in_dist < 26")
    """

    VALID_PERIODS: ClassVar[tuple[str, ...]] = ("day", WEEK, "month", "quarter", "year")

    def __init__(
        self,
        df: pd.DataFrame | ibis.Table,
        *,
        group_col: str | list[str] | None = None,
        category_col: str | None = None,
        period: str = WEEK,
        geography_cols: str | list[str] | None = None,
        store_acv_col: str | None = None,
    ) -> None:
        """Builds the lazy metric query."""
        self.table: ibis.Table
        df = ensure_ibis_table(df)

        group_cols = ensure_columns(df, group_col, "group_col") if group_col is not None else []
        geo_cols = ensure_columns(df, geography_cols, "geography_cols") if geography_cols is not None else []
        ensure_columns_within(geo_cols, group_cols, "geography_cols", "group_col")
        if category_col is not None:
            ensure_single_column(df, category_col, "category_col")
        category_cols = [category_col] if category_col is not None else []
        if store_acv_col is not None:
            ensure_single_column(df, store_acv_col, "store_acv_col")
        period = ensure_period(period, self.VALID_PERIODS)
        date_col = get_option("column.transaction_date")
        ensure_data_has_columns(df, [get_option("column.unit_spend"), get_option("column.store_id"), date_col])
        ensure_tznaive_datetime(df, date_col)

        dated = df.filter(df[date_col].notnull())  # noqa: PD004 (ibis API)
        per_week = _per_group_week(
            dated.mutate(**{WEEK_COL: dated[date_col].truncate(period)}),
            group_cols,
            category_cols,
            geo_cols,
            store_acv_col,
        )

        # With no store selling, the summed weekly share is 0, not NULL.
        group_aggs = {_STORE_WEIGHTS: _[_STORE_WEIGHTS].sum(), _ACV_NUM: _[_ACV_NUM].sum().fill_null(0)}
        group_aggs.update({_FIRST_WEEK: _[WEEK_COL].min(), _LAST_WEEK: _[WEEK_COL].max()})
        # An empty ungrouped input has no rows to sum; it is in distribution in 0 weeks, not NULL.
        group_aggs[_WEEKS] = (_[_ACV_NUM] > 0).ifelse(1, 0).sum().fill_null(0)
        if len(category_cols) > 0:
            group_aggs.update({_CWD_NUM: _[_CWD_NUM].sum().fill_null(0), _CWD_DEN: _[_CWD_DEN].sum()})
            group_aggs[_CWD_WEEKS] = (_[_CWD_NUM] > 0).ifelse(1, 0).sum()
        per_group = (per_week.group_by(group_cols) if len(group_cols) > 0 else per_week).aggregate(**group_aggs)
        # Weeks in the period: the calendar span of the input, so a week without any rows still counts.
        span = per_group[_LAST_WEEK].max().over().delta(per_group[_FIRST_WEEK].min().over(), unit=period)
        total_acv = per_group[_STORE_WEIGHTS].sum().over(group_by=geo_cols)
        per_group = per_group.mutate(**{_TOTAL_ACV: total_acv, _ALL_WEEKS: span + 1})

        outputs = {
            "weeks_in_dist": _[_WEEKS],
            "avg_weekly_share_all_weeks": _[_ACV_NUM] / (_[_TOTAL_ACV] * _[_ALL_WEEKS]).nullif(0),
            "distribution_weeks": _[_ACV_NUM] / _[_TOTAL_ACV].nullif(0),
            "avg_weekly_pct_acv": _[_ACV_NUM] / (_[_TOTAL_ACV] * _[_WEEKS]).nullif(0),
        }
        if len(category_cols) > 0:
            outputs.update(
                {
                    "avg_weekly_share_all_weeks_cwd": _[_CWD_NUM] / (_[_CWD_DEN] * _[_ALL_WEEKS]).nullif(0),
                    "distribution_weeks_cwd": _[_CWD_NUM] / _[_CWD_DEN].nullif(0),
                    "avg_weekly_cwd": _[_CWD_NUM] / (_[_CWD_DEN] * _[_CWD_WEEKS]).nullif(0),
                },
            )
        self.table = per_group.select(*group_cols, **outputs)

    @functools.cached_property
    def df(self) -> pd.DataFrame:
        """Returns the materialized metrics.

        Returns:
            pd.DataFrame: One row per group with the group columns and the metric columns.
        """
        return self.table.execute()
