"""Item-level distribution metrics (TDP and items per store) from one read of the transactions table."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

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
from openretailscience.options import get_option

if TYPE_CHECKING:
    import pandas as pd

_ITEM_SELLS = "__orsm_item_sells__"
_GROUP_SELLS = "__orsm_group_sells__"
_ITEM_STORE_FIRST = "__orsm_item_store_first__"
_GROUP_STORE_FIRST = "__orsm_group_store_first__"
_GROUP_CATEGORY_STORE_FIRST = "__orsm_group_category_store_first__"
_GROUP_CATEGORY_FIRST = "__orsm_group_category_first__"
_CATEGORY_TOTAL = "__orsm_category_total__"
_SALES = "__orsm_sales__"
_KNOWN_SALES = "__orsm_known_sales__"
_KNOWN_STORES = "__orsm_known_stores__"
_ITEM_ACV = "__orsm_item_acv__"
_GROUP_ACV = "__orsm_group_acv__"
_ITEM_CWD_NUM = "__orsm_item_cwd_num__"
_ITEM_CWD_DEN = "__orsm_item_cwd_den__"
_ITEM_CWD = "__orsm_item_cwd__"
_GROUP_CWD_NUM = "__orsm_group_cwd_num__"
_GROUP_CWD_DEN = "__orsm_group_cwd_den__"
_TOTAL_ACV = "__orsm_total_acv__"
_ACV_ITEMS = "__orsm_acv_items__"
_CWD_ITEMS = "__orsm_cwd_items__"


def _flagged_cells(
    table: ibis.Table, group_cols: list[str], item_keys: list[str], category_cols: list[str]
) -> ibis.Table:
    """Aggregates to group x item x category x store cells with weights and the first-of flags the sums need."""
    store_col = get_option("column.store_id")
    cell_keys = unique([*item_keys, *category_cols, store_col])
    item_store = unique([*item_keys, store_col])
    group_store = unique([*group_cols, store_col])
    cells = weighted_cells(table, cell_keys, store_col, get_option("column.unit_spend"), category_cols)
    cells = cells.mutate(**{_ITEM_SELLS: selling(cells, cell_keys, item_store, store_col)})
    # A store sells the group when it sells any of the group's items.
    cells = cells.mutate(**{_GROUP_SELLS: cells[_ITEM_SELLS].max().over(group_by=group_store)})
    group_sells = cells[_GROUP_SELLS] == 1
    flags = {
        _ITEM_STORE_FIRST: first_in(cell_keys, item_store, cells[_ITEM_SELLS] == 1),
        _GROUP_STORE_FIRST: first_in(cell_keys, group_store, group_sells),
    }
    if len(category_cols) > 0:
        flags[_GROUP_CATEGORY_STORE_FIRST] = first_in(
            cell_keys, unique([*group_cols, *category_cols, store_col]), group_sells
        )
    return cells.mutate(**flags)


def _per_item(cells: ibis.Table, group_cols: list[str], item_keys: list[str], category_cols: list[str]) -> ibis.Table:
    """Sums the cells to one row per item with its own and its group's distribution numerators and denominators."""
    store_col = get_option("column.store_id")
    has_store = _[store_col].notnull()  # noqa: PD004 (ibis API)
    mid_keys = unique([*item_keys, *category_cols])
    mid_aggs = {
        _SALES: _[SPEND].sum(),
        _KNOWN_SALES: _[SPEND].sum(where=has_store),
        _ITEM_ACV: _[STORE_ACV].sum(where=_[_ITEM_STORE_FIRST] == 1),
        _GROUP_ACV: _[STORE_ACV].sum(where=_[_GROUP_STORE_FIRST] == 1),
    }
    if len(category_cols) > 0:
        mid_aggs[_ITEM_CWD_NUM] = _[CATEGORY_STORE].sum(where=_[_ITEM_SELLS] == 1)
        mid_aggs[_GROUP_CWD_NUM] = _[CATEGORY_STORE].sum(where=_[_GROUP_CATEGORY_STORE_FIRST] == 1)
    item_aggs = {name: _[name].sum() for name in mid_aggs}
    if len(category_cols) > 0:
        mid_aggs[_KNOWN_STORES] = _[store_col].count()
    mid = cells.group_by(mid_keys).aggregate(**mid_aggs)

    if len(category_cols) > 0:
        # Mid rows are one per (item, category); each category total enters an item, and a group, once, and only
        # through rows at known stores.
        group_category = unique([*group_cols, *category_cols])
        mid = mid.mutate(
            **{
                _CATEGORY_TOTAL: mid[_KNOWN_SALES].sum().over(group_by=category_cols),
                _GROUP_CATEGORY_FIRST: first_in(
                    mid_keys, group_category, mid[_KNOWN_STORES].sum().over(group_by=group_category) > 0
                ),
            },
        )
        item_aggs[_ITEM_CWD_DEN] = _[_CATEGORY_TOTAL].sum(where=_[_KNOWN_STORES] > 0)
        item_aggs[_GROUP_CWD_DEN] = _[_CATEGORY_TOTAL].sum(where=_[_GROUP_CATEGORY_FIRST] == 1)
    per_item = mid.group_by(item_keys).aggregate(**item_aggs)
    if len(category_cols) > 0:
        per_item = per_item.mutate(**{_ITEM_CWD: _[_ITEM_CWD_NUM] / _[_ITEM_CWD_DEN].nullif(0)})
    return per_item


def _per_group(per_item: ibis.Table, group_cols: list[str], category_cols: list[str]) -> ibis.Table:
    """Sums the items to one row per group and adds the whole-table ACV and the ACV and CWD items-per-store ratios."""
    group_aggs = {name: _[name].sum() for name in [_SALES, _KNOWN_SALES, _ITEM_ACV, _GROUP_ACV]}
    if len(category_cols) > 0:
        group_aggs.update({name: _[name].sum() for name in [_ITEM_CWD, _GROUP_CWD_NUM, _GROUP_CWD_DEN]})
    per_group = (per_item.group_by(group_cols) if len(group_cols) > 0 else per_item).aggregate(**group_aggs)
    total_acv = per_group[_KNOWN_SALES].sum().over().nullif(0)
    # Each item's % ACV and the group's % ACV are 0-1 shares of the whole table's ACV.
    parts = {
        _TOTAL_ACV: total_acv,
        _ACV_ITEMS: (per_group[_ITEM_ACV] / total_acv) / (per_group[_GROUP_ACV] / total_acv).nullif(0),
    }
    if len(category_cols) > 0:
        group_cwd = per_group[_GROUP_CWD_NUM] / per_group[_GROUP_CWD_DEN].nullif(0)
        parts[_CWD_ITEMS] = per_group[_ITEM_CWD] / group_cwd.nullif(0)
    return per_group.mutate(**parts)


class ItemDistributionMetrics:
    """Total points of distribution and items per store, summing each item's distribution over a group.

    One query reads the transactions once. ``table`` (ibis, lazy) and ``df`` (pandas) have the ``group_col`` columns
    as ordinary columns, in no particular order. NULL group values form their own group.

    A store sells an item when the item's net ``unit_quantity`` in that store is above zero, or its net spend when the
    table has no ``unit_quantity`` column, and sells the group when it sells any of the group's items. Returns and
    zero-value lines therefore sell nothing, and adding ``unit_quantity`` can change every column. Store weights (ACV,
    a store's spend) and the denominators always cover the whole input, so filtering the table first changes them.

    Output columns, with the inputs each needs beyond the required ``unit_spend``, ``store_id`` and item column:

    - ``tdp``: the sum over the group's items of each item's % ACV, in points (0-100 per item).
    - ``tdp_cwd`` (needs ``category_col``): the same with each item's % CWD: its selling stores weighted by their
      spend in the item's categories, over those categories' total spend.
    - ``avg_items_per_store``: ``tdp`` over the group's own % ACV in points.
    - ``avg_items_per_store_cwd`` (needs ``category_col``): ``tdp_cwd`` over the group's own % CWD in points. The
      group's % CWD weights a selling store only by its spend in the categories where it has a row of the group, so
      for a group spanning several categories this can exceed the number of items a store carries.
    - ``sales_per_tdp``: the group's sales per ``tdp`` point.
    - ``avg_weekly_items`` (needs ``period`` and ``transaction_date``): items per store formed each week, with
      full-period store weights, then averaged over the weeks the group sold in.
    - ``avg_weekly_items_cwd`` (needs ``period``, ``transaction_date`` and ``category_col``): the CWD equivalent.

    With ``period`` set the result holds only the weekly columns; call again without it for the others, and rows with
    a NULL ``transaction_date`` are dropped before anything is counted.

    Rows with a NULL ``store_id`` add to the sales in ``sales_per_tdp`` only: no store weight, category total or
    selling store includes them. A zero or NULL denominator gives NaN, and a week with one is left out of the weekly
    average.

    Sales per TDP point of category-weighted distribution is ACV distribution measured on the category alone:
    filter the table to the category first and read ``sales_per_tdp``. Dividing sales by ``tdp_cwd`` gives a
    different number.

    Args:
        df (pd.DataFrame | ibis.Table): Transaction data.
        group_col (str | list[str] | None, optional): Column(s) the item distributions are summed over, e.g.
            ``"brand_name"``. May include the store or category column. Defaults to None for one total row.
        product_col (str | list[str] | None, optional): Column(s) identifying an item. Defaults to
            ``get_option("column.product_id")``.
        category_col (str | None, optional): Category column for the CWD columns. Defaults to None.
        period (str | None, optional): ``"W"`` (or ``"week"``) for the weekly columns. Defaults to None.

    Raises:
        TypeError: If ``df`` is not a pandas DataFrame or an ibis Table, ``category_col`` is not a string,
            ``period`` is not a string, or ``period`` is set and ``transaction_date`` is not a date or datetime.
        ValueError: If a required column or a named column is missing, ``period`` is not weekly, or ``period`` is
            set and ``transaction_date`` is timezone-aware.

    Examples:
        >>> from openretailscience.experimental.metrics.item_distribution import ItemDistributionMetrics
        >>> metrics = ItemDistributionMetrics(
        ...     transactions, group_col="brand", product_col="product", category_col="category"
        ... )
        >>> deepest_ranges = metrics.df.sort_values("avg_items_per_store", ascending=False).head(5)
    """

    def __init__(
        self,
        df: pd.DataFrame | ibis.Table,
        *,
        group_col: str | list[str] | None = None,
        product_col: str | list[str] | None = None,
        category_col: str | None = None,
        period: str | None = None,
    ) -> None:
        """Builds the lazy metric query."""
        self.table: ibis.Table
        df = ensure_ibis_table(df)

        group_cols = ensure_columns(df, group_col, "group_col") if group_col is not None else []
        product_cols = (
            ensure_columns(df, product_col, "product_col")
            if product_col is not None
            else [get_option("column.product_id")]
        )
        if category_col is not None and not isinstance(category_col, str):
            msg = f"category_col must be a single column name. Got {type(category_col).__name__}."
            raise TypeError(msg)
        category_cols = ensure_columns(df, category_col, "category_col") if category_col is not None else []
        required = [get_option("column.unit_spend"), get_option("column.store_id"), *product_cols]
        if period is not None:
            ensure_period(period, [WEEK])
            required.append(get_option("column.transaction_date"))
        ensure_data_has_columns(df, required)

        if period is not None:
            date_col = get_option("column.transaction_date")
            ensure_tznaive_datetime(df, date_col)
            df = df.filter(df[date_col].notnull())  # noqa: PD004 (ibis API)
            df = df.mutate(**{WEEK_COL: df[date_col].truncate(WEEK)})
            group_cols = [*group_cols, WEEK_COL]
        item_keys = unique([*group_cols, *product_cols])

        cells = _flagged_cells(df, group_cols, item_keys, category_cols)
        per_item = _per_item(cells, group_cols, item_keys, category_cols)
        per_group = _per_group(per_item, group_cols, category_cols)

        if period is not None:
            weekly = {"avg_weekly_items": _[_ACV_ITEMS].mean()}
            if len(category_cols) > 0:
                weekly["avg_weekly_items_cwd"] = _[_CWD_ITEMS].mean()
            output_groups = group_cols[:-1]
            grouped = per_group.group_by(output_groups) if len(output_groups) > 0 else per_group
            self.table = grouped.aggregate(**weekly)
            return

        tdp_share = _[_ITEM_ACV] / _[_TOTAL_ACV]
        outputs = {"tdp": tdp_share * POINTS_SCALE}
        if len(category_cols) > 0:
            outputs["tdp_cwd"] = _[_ITEM_CWD] * POINTS_SCALE
        outputs["avg_items_per_store"] = _[_ACV_ITEMS]
        if len(category_cols) > 0:
            outputs["avg_items_per_store_cwd"] = _[_CWD_ITEMS]
        outputs["sales_per_tdp"] = _[_SALES] / (tdp_share * POINTS_SCALE).nullif(0)
        self.table = per_group.select(*group_cols, **outputs)

    @functools.cached_property
    def df(self) -> pd.DataFrame:
        """Returns the materialized metrics.

        Returns:
            pd.DataFrame: One row per group with the group columns and the metric columns.
        """
        return self.table.execute()
