"""Week-by-week distribution metrics from one read of the transactions table."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, ClassVar

import ibis
from ibis import _

from openretailscience.core.validation import (
    ensure_columns,
    ensure_data_has_columns,
    ensure_ibis_table,
    ensure_period,
    ensure_tznaive_datetime,
)
from openretailscience.experimental.metrics._distribution import (
    CATEGORY_STORE,
    SPEND,
    STORE_ACV,
    WEEK,
    WEEK_COL,
    first_in,
    unique,
    weighted_cells,
)
from openretailscience.options import get_option

if TYPE_CHECKING:
    import pandas as pd

_GROUP_STORE_WEEK_FIRST = "__orsm_group_store_week_first__"
_GROUP_CATEGORY_FIRST = "__orsm_group_category_first__"
_WEEK_FIRST = "__orsm_week_first__"
_CATEGORY_TOTAL = "__orsm_category_total__"
_SALES = "__orsm_sales__"
_ACV_NUM = "__orsm_acv_num__"
_CWD_NUM = "__orsm_cwd_num__"
_CWD_DEN = "__orsm_cwd_den__"
_WEEKS = "__orsm_weeks__"
_ALL_WEEKS = "__orsm_all_weeks__"
_TOTAL_ACV = "__orsm_total_acv__"


def _per_group_week(table: ibis.Table, group_cols: list[str], category_cols: list[str]) -> ibis.Table:
    """Sums group x category x store x week cells to one row per group and week with distribution numerators."""
    store_col = get_option("column.store_id")
    cell_keys = unique([*group_cols, *category_cols, store_col, WEEK_COL])
    cells = weighted_cells(table, cell_keys, store_col, get_option("column.unit_spend"), category_cols)
    has_store = cells[store_col].notnull()  # noqa: PD004 (ibis API)
    cells = cells.mutate(
        **{_GROUP_STORE_WEEK_FIRST: first_in(cell_keys, unique([*group_cols, store_col, WEEK_COL]), has_store)},
    )

    # Mid rows are one per (group, category, week); each category total enters a group once.
    mid_keys = unique([*group_cols, *category_cols, WEEK_COL])
    mid_aggs = {_SALES: _[SPEND].sum(), _ACV_NUM: _[STORE_ACV].sum(where=_[_GROUP_STORE_WEEK_FIRST] == 1)}
    if len(category_cols) > 0:
        mid_aggs[_CWD_NUM] = _[CATEGORY_STORE].sum()
    mid = cells.group_by(mid_keys).aggregate(**mid_aggs)

    week_aggs = {name: _[name].sum() for name in mid_aggs}
    if len(category_cols) > 0:
        mid = mid.mutate(
            **{
                _CATEGORY_TOTAL: mid[_SALES].sum().over(group_by=category_cols),
                _GROUP_CATEGORY_FIRST: first_in(mid_keys, unique([*group_cols, *category_cols]), ibis.literal(True)),
            },
        )
        week_aggs[_CWD_DEN] = _[_CATEGORY_TOTAL].sum(where=_[_GROUP_CATEGORY_FIRST] == 1)
    return mid.group_by(unique([*group_cols, WEEK_COL])).aggregate(**week_aggs)


class WeeklyDistributionMetrics:
    """Weeks in distribution and week-averaged weighted distribution per group.

    One query reads the transactions once; a week is ``transaction_date`` truncated to ``period``. ``table`` (ibis,
    lazy) and ``df`` (pandas) have the ``group_col`` columns as ordinary columns, in no particular order. NULL group
    values form their own group.

    A store sells a group in a week when it has any row for the group that week. Store weights (ACV, a store's
    spend) and the denominators cover the whole input, so only the set of selling stores varies by week. Shares are
    0-1 proportions.

    Output columns, with the inputs each needs beyond the required ``unit_spend``, ``store_id`` and
    ``transaction_date``:

    - ``weeks_in_dist``: distinct weeks in which the group sold.
    - ``aww`` and ``avg_weekly_pct_acv``: the weekly % ACV, summed over the weeks and divided by the number of
      distinct weeks in the whole input, so weeks without a sale count as zero. ``avg_weekly_pct_acv`` is
      currently computed the same way as ``aww``.
    - ``cww``: ``aww`` times the number of distinct weeks in the input.
    - ``aww_cwd`` and ``avg_weekly_cwd`` (need ``category_col``): the same with % CWD, each store weighted by its
      spend in the group's categories over those categories' total spend. ``avg_weekly_cwd`` is currently computed
      the same way as ``aww_cwd``.
    - ``cww_cwd`` (needs ``category_col``): ``aww_cwd`` times the number of distinct weeks in the input.

    Rows with a NULL ``store_id`` count as a selling store for the CWD columns only. A NULL ``transaction_date``
    makes the row's store count as selling in a week of its own, but that week is not in any week count. A zero or
    NULL denominator gives NaN.

    Args:
        df (pd.DataFrame | ibis.Table): Transaction data.
        group_col (str | list[str] | None, optional): Column(s) defining the group measured, e.g.
            ``"product_id"`` or ``["brand_name", "product_id"]``. May include the store or category column.
            Defaults to None for one total row.
        category_col (str | None, optional): Category column for the CWD columns. Defaults to None.
        period (str, optional): The bucket every column counts in: ``"day"``, ``"week"``, ``"month"``,
            ``"quarter"`` or ``"year"`` (or an alias such as ``"W"``). Defaults to ``"week"``.

    Raises:
        TypeError: If ``df`` is not a pandas DataFrame or an ibis Table, ``category_col`` or ``period`` is not a
            string, or ``transaction_date`` is not a date or datetime.
        ValueError: If a required column or a named column is missing, ``period`` is not one of the periods above,
            or ``transaction_date`` is timezone-aware.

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
    ) -> None:
        """Builds the lazy metric query."""
        self.table: ibis.Table
        df = ensure_ibis_table(df)

        group_cols = ensure_columns(df, group_col, "group_col") if group_col is not None else []
        if category_col is not None and not isinstance(category_col, str):
            msg = f"category_col must be a single column name. Got {type(category_col).__name__}."
            raise TypeError(msg)
        category_cols = ensure_columns(df, category_col, "category_col") if category_col is not None else []
        period = ensure_period(period, self.VALID_PERIODS)
        date_col = get_option("column.transaction_date")
        ensure_data_has_columns(df, [get_option("column.unit_spend"), get_option("column.store_id"), date_col])
        ensure_tznaive_datetime(df, date_col)

        per_week = _per_group_week(
            df.mutate(**{WEEK_COL: df[date_col].truncate(period)}),
            group_cols,
            category_cols,
        )
        has_week = per_week[WEEK_COL].notnull()  # noqa: PD004 (ibis API)
        per_week = per_week.mutate(
            **{
                _WEEKS: has_week.ifelse(1, 0),
                _ALL_WEEKS: first_in(unique([*group_cols, WEEK_COL]), [WEEK_COL], has_week),
            }
        )

        group_aggs = {name: _[name].sum() for name in [_SALES, _ACV_NUM, _ALL_WEEKS]}
        # An empty ungrouped input has no rows to sum; it sold in 0 weeks, not NULL.
        group_aggs[_WEEKS] = _[_WEEKS].sum().fill_null(0)
        if len(category_cols) > 0:
            group_aggs.update({name: _[name].sum() for name in [_CWD_NUM, _CWD_DEN]})
        per_group = (per_week.group_by(group_cols) if len(group_cols) > 0 else per_week).aggregate(**group_aggs)
        per_group = per_group.mutate(
            **{_TOTAL_ACV: per_group[_SALES].sum().over(), _ALL_WEEKS: per_group[_ALL_WEEKS].sum().over()},
        )

        all_weeks = _[_ALL_WEEKS]
        aww = _[_ACV_NUM] / (_[_TOTAL_ACV] * all_weeks).nullif(0)
        outputs = {"weeks_in_dist": _[_WEEKS], "aww": aww, "cww": aww * all_weeks, "avg_weekly_pct_acv": aww}
        if len(category_cols) > 0:
            aww_cwd = _[_CWD_NUM] / (_[_CWD_DEN] * all_weeks).nullif(0)
            outputs.update({"aww_cwd": aww_cwd, "cww_cwd": aww_cwd * all_weeks, "avg_weekly_cwd": aww_cwd})
        self.table = per_group.select(*group_cols, **outputs)

    @functools.cached_property
    def df(self) -> pd.DataFrame:
        """Returns the materialized metrics.

        Returns:
            pd.DataFrame: One row per group with the group columns and the metric columns.
        """
        return self.table.execute()
