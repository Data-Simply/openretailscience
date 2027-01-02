"""Item-level distribution metrics (TDP and items per store) from one read of the transactions table."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import ibis
from ibis import _

from openretailscience.core.validation import (
    ensure_columns,
    ensure_columns_within,
    ensure_data_has_columns,
    ensure_ibis_table,
    ensure_numeric_column,
    ensure_period,
    ensure_single_column,
    ensure_tznaive_datetime,
)
from openretailscience.experimental.metrics._distribution import (
    CATEGORY_STORE,
    POINTS_SCALE,
    SPEND,
    STORE_ACV,
    WEEK,
    WEEK_COL,
    first_in,
    selling,
    unique,
    weighted_cells,
)
from openretailscience.experimental.metrics.base import periods_between
from openretailscience.options import get_option

if TYPE_CHECKING:
    import pandas as pd

_ITEM_SELLS = "__orsm_item_sells__"
_GROUP_SELLS = "__orsm_group_sells__"
_GROUP_STORE_FIRST = "__orsm_group_store_first__"
_STORE_FIRST = "__orsm_store_first__"
_STORE_WEIGHTS = "__orsm_store_weights__"
_SALES = "__orsm_sales__"
_CATEGORY_STORE_FIRST = "__orsm_category_store_first__"
_CATEGORY_WEIGHTS = "__orsm_category_weights__"
_ITEM_ACV = "__orsm_item_acv__"
_GROUP_ACV = "__orsm_group_acv__"
_ITEM_CWD_NUM = "__orsm_item_cwd_num__"
_ITEM_CWD = "__orsm_item_cwd__"
_GROUP_CWD_NUM = "__orsm_group_cwd_num__"
_TOTAL_ACV = "__orsm_total_acv__"
_ACV_ITEMS = "__orsm_acv_items__"
_CWD_ITEMS = "__orsm_cwd_items__"
_ALL_WEEKS = "__orsm_all_weeks__"


def _flagged_cells(
    data: ibis.Table,
    group_cols: list[str],
    item_keys: list[str],
    category_cols: list[str],
    geography_cols: list[str],
    store_acv_col: str | None,
) -> ibis.Table:
    """Aggregates to item x store cells with weights and the first-of flags the group sums need."""
    store_col = get_option("column.store_id")
    cell_keys = unique([*item_keys, store_col])
    group_store = unique([*group_cols, store_col])
    cells = weighted_cells(data, cell_keys, store_col, get_option("column.unit_spend"), category_cols, store_acv_col)
    cells = cells.mutate(**{_ITEM_SELLS: selling(cells, cell_keys, cell_keys, store_col)})
    # A store sells the group when it sells any of the group's items.
    cells = cells.mutate(**{_GROUP_SELLS: cells[_ITEM_SELLS].max().over(group_by=group_store)})
    has_store = cells[store_col].notnull()  # noqa: PD004 (ibis API)
    flags = {
        _GROUP_STORE_FIRST: first_in(cell_keys, group_store, cells[_GROUP_SELLS] == 1),
        _STORE_FIRST: first_in(cell_keys, unique([*geography_cols, store_col]), has_store),
    }
    if len(category_cols) > 0:
        flags[_CATEGORY_STORE_FIRST] = first_in(
            cell_keys, unique([*geography_cols, *category_cols, store_col]), has_store
        )
    return cells.mutate(**flags)


def _per_group(
    cells: ibis.Table, group_cols: list[str], category_cols: list[str], geography_cols: list[str]
) -> ibis.Table:
    """Sums the cells to one row per group with the geography's store weight, category total and the ratios."""
    # A group no store sells has 0 distribution, not NULL.
    group_aggs = {
        _SALES: _[SPEND].sum(),
        _STORE_WEIGHTS: _[STORE_ACV].sum(where=_[_STORE_FIRST] == 1),
        _ITEM_ACV: _[STORE_ACV].sum(where=_[_ITEM_SELLS] == 1).fill_null(0),
        _GROUP_ACV: _[STORE_ACV].sum(where=_[_GROUP_STORE_FIRST] == 1),
    }
    if len(category_cols) > 0:
        group_aggs[_ITEM_CWD_NUM] = _[CATEGORY_STORE].sum(where=_[_ITEM_SELLS] == 1).fill_null(0)
        group_aggs[_GROUP_CWD_NUM] = _[CATEGORY_STORE].sum(where=_[_GROUP_STORE_FIRST] == 1)
        group_aggs[_CATEGORY_WEIGHTS] = _[CATEGORY_STORE].sum(where=_[_CATEGORY_STORE_FIRST] == 1)
    per_group = (cells.group_by(group_cols) if len(group_cols) > 0 else cells).aggregate(**group_aggs)
    parts = {
        _TOTAL_ACV: per_group[_STORE_WEIGHTS].sum().over(group_by=geography_cols).nullif(0),
        _ACV_ITEMS: per_group[_ITEM_ACV] / per_group[_GROUP_ACV].nullif(0),
    }
    if len(category_cols) > 0:
        # The category weights of the geography's known stores, summed over every group of that category.
        category_total = per_group[_CATEGORY_WEIGHTS].sum().over(group_by=unique([*geography_cols, *category_cols]))
        category_total = category_total.nullif(0)
        parts[_ITEM_CWD] = per_group[_ITEM_CWD_NUM] / category_total
        group_cwd = per_group[_GROUP_CWD_NUM] / category_total
        parts[_CWD_ITEMS] = parts[_ITEM_CWD] / group_cwd.nullif(0)
    return per_group.mutate(**parts)


def _full_period_columns(per_group: ibis.Table, group_cols: list[str], category_cols: list[str]) -> ibis.Table:
    """Selects the group columns and the full-period metric columns, in order."""
    tdp_share = _[_ITEM_ACV] / _[_TOTAL_ACV]
    outputs = {"tdp": tdp_share * POINTS_SCALE}
    if len(category_cols) > 0:
        outputs["tdp_cwd"] = _[_ITEM_CWD] * POINTS_SCALE
    outputs["avg_items_per_store"] = _[_ACV_ITEMS]
    if len(category_cols) > 0:
        outputs["avg_items_per_store_cwd"] = _[_CWD_ITEMS]
    outputs["sales_per_tdp"] = _[_SALES] / (tdp_share * POINTS_SCALE).nullif(0)
    if len(category_cols) > 0:
        outputs["sales_per_tdp_cwd"] = _[_SALES] / (_[_ITEM_CWD] * POINTS_SCALE).nullif(0)
    return per_group.select(*group_cols, **outputs)


def _weekly_columns(per_week: ibis.Table, group_cols: list[str], category_cols: list[str]) -> ibis.Table:
    """Averages the per-group-and-week rows to one row per group with the weekly metric columns."""
    # Weeks in the period: the calendar span of the input, so a week without any rows still counts.
    span = periods_between(per_week[WEEK_COL].min().over(), per_week[WEEK_COL].max().over(), WEEK)
    per_week = per_week.mutate(**{_ALL_WEEKS: span + 1})
    weekly = {"avg_weekly_items": _[_ACV_ITEMS].mean()}
    if len(category_cols) > 0:
        weekly["avg_weekly_items_cwd"] = _[_CWD_ITEMS].mean()
    weekly["items_moved"] = (_[_ITEM_ACV] / _[_TOTAL_ACV]).sum() / _[_ALL_WEEKS].max()
    return (per_week.group_by(group_cols) if len(group_cols) > 0 else per_week).aggregate(**weekly)


class ItemDistributionMetrics:
    """Total points of distribution and items per store, summing each item's distribution over a group.

    One query reads the transactions once. ``table`` (ibis, lazy) and ``df`` (pandas) have the ``group_col`` columns
    as ordinary columns, in no particular order. NULL group values form their own group.

    A store sells an item when the item's net ``unit_quantity`` in that store is above zero, or its net spend when
    no quantity is recorded for the item there, and sells the group when it sells any of the group's items. Lines
    with no spend sell nothing. Returns and zero-value lines therefore sell nothing, and adding ``unit_quantity``
    can change every column. A store's weight is its ``store_acv_col`` value, or without one its spend across the
    whole input. Store weights and category totals cover every store in the input, or with ``geography_cols`` every
    store in the group's geography, so filtering the table first changes them.

    Output columns, with the inputs each needs beyond the required ``unit_spend``, ``store_id`` and item column:

    - ``tdp``: the sum over the group's items of each item's % ACV, in points (0-100 per item).
    - ``tdp_cwd`` (needs ``category_col``): the same with each item's % CWD: its selling stores weighted by their
      spend in the group's category, over the category's total spend.
    - ``avg_items_per_store``: ``tdp`` over the group's own % ACV in points.
    - ``avg_items_per_store_cwd`` (needs ``category_col``): ``tdp_cwd`` over the group's own % CWD in points.
    - ``sales_per_tdp``: the group's sales per ``tdp`` point.
    - ``sales_per_tdp_cwd`` (needs ``category_col``): the group's sales per ``tdp_cwd`` point.
    - ``avg_weekly_items`` (needs ``period`` and ``transaction_date``): items per store formed each week, with
      full-period store weights, then averaged over the weeks the group sold in.
    - ``avg_weekly_items_cwd`` (needs ``period``, ``transaction_date`` and ``category_col``): the CWD equivalent.
    - ``items_moved`` (needs ``period`` and ``transaction_date``): each week's ``tdp`` as a 0-1 sum, with full-period
      store weights, averaged over every week from the input's first week to its last, so a week without a sale
      counts as zero.

    With ``period`` set the result holds only the weekly columns; call again without it for the others, and rows with
    a NULL ``transaction_date`` are dropped before anything is counted.

    Rows with a NULL ``store_id`` add to the sales in the per-point columns only: no store weight, category total or
    selling store includes them. A group no store sells has zero distribution. A zero or NULL denominator gives NaN,
    and a week with one is left out of the weekly averages.

    Args:
        data (pd.DataFrame | ibis.Table): Transaction data.
        group_col (str | list[str] | None, optional): Column(s) the item distributions are summed over, e.g.
            ``"brand_name"``. May include the store column. Defaults to None for one total row.
        product_col (str | list[str] | None, optional): Column(s) identifying an item. Defaults to
            ``get_option("column.product_id")``.
        category_col (str | None, optional): Category column for the CWD columns; must be one of the ``group_col``
            columns, so each row sits in one category. Defaults to None.
        period (str | None, optional): ``"W"`` (or ``"week"``) for the weekly columns. Defaults to None.
        geography_cols (str | list[str] | None, optional): ``group_col`` column(s) holding the group's geography,
            e.g. ``"region"``. Defaults to None for the whole input.
        store_acv_col (str | None, optional): Column holding each store's yearly ACV, the same on every row of a
            store. Defaults to None.

    Raises:
        TypeError: If ``data`` is not a pandas DataFrame or an ibis Table, ``category_col``, ``store_acv_col`` or
            ``period`` is not a string, ``store_acv_col`` is not numeric, or ``period`` is set and
            ``transaction_date`` is not a date or datetime.
        ValueError: If a required column or a named column is missing, ``category_col`` or a ``geography_cols``
            column is not in ``group_col``, ``period`` is not weekly, or ``period`` is set and ``transaction_date`` is
            timezone-aware.

    Examples:
        >>> from openretailscience.experimental.metrics.item_distribution import ItemDistributionMetrics
        >>> metrics = ItemDistributionMetrics(
        ...     transactions, group_col=["category", "brand"], product_col="product", category_col="category"
        ... )
        >>> deepest_ranges = metrics.df.sort_values("avg_items_per_store", ascending=False).head(5)
    """

    def __init__(
        self,
        data: pd.DataFrame | ibis.Table,
        *,
        group_col: str | list[str] | None = None,
        product_col: str | list[str] | None = None,
        category_col: str | None = None,
        period: str | None = None,
        geography_cols: str | list[str] | None = None,
        store_acv_col: str | None = None,
    ) -> None:
        """Builds the lazy metric query."""
        self.table: ibis.Table
        data = ensure_ibis_table(data)

        group_cols = ensure_columns(data, group_col, "group_col") if group_col is not None else []
        geo_cols = ensure_columns(data, geography_cols, "geography_cols") if geography_cols is not None else []
        ensure_columns_within(geo_cols, group_cols, "geography_cols", "group_col")
        product_cols = (
            ensure_columns(data, product_col, "product_col")
            if product_col is not None
            else [get_option("column.product_id")]
        )
        if category_col is not None:
            ensure_single_column(data, category_col, "category_col")
            ensure_columns_within([category_col], group_cols, "category_col", "group_col")
        category_cols = [category_col] if category_col is not None else []
        if store_acv_col is not None:
            ensure_single_column(data, store_acv_col, "store_acv_col")
            ensure_numeric_column(data, store_acv_col, "store_acv_col")
        required = [get_option("column.unit_spend"), get_option("column.store_id"), *product_cols]
        if period is not None:
            ensure_period(period, [WEEK])
            required.append(get_option("column.transaction_date"))
        ensure_data_has_columns(data, required)

        if period is not None:
            date_col = get_option("column.transaction_date")
            ensure_tznaive_datetime(data, date_col)
            data = data.filter(data[date_col].notnull())  # noqa: PD004 (ibis API)
            data = data.mutate(**{WEEK_COL: data[date_col].truncate(WEEK)})
            group_cols = [*group_cols, WEEK_COL]
        item_keys = unique([*group_cols, *product_cols])

        cells = _flagged_cells(data, group_cols, item_keys, category_cols, geo_cols, store_acv_col)
        per_group = _per_group(cells, group_cols, category_cols, geo_cols)

        if period is not None:
            self.table = _weekly_columns(per_group, group_cols[:-1], category_cols)
        else:
            self.table = _full_period_columns(per_group, group_cols, category_cols)

    @functools.cached_property
    def df(self) -> pd.DataFrame:
        """Returns the materialized metrics.

        Returns:
            pd.DataFrame: One row per group with the group columns and the metric columns.
        """
        return self.table.execute()
