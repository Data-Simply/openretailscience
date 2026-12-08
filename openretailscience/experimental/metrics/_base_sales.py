"""Base sales per store-item-week cell, estimated inside the query as a store-item level times a weekly index.

Shared by ``BaselineMetrics`` and ``PromoDecomposition``. A series is one store and product within a group (and
category); a cell is one series in one week. Cells marked ``EXCLUDED`` (promoted, or the week after a promotion)
are left out of the estimate and take ``level x index`` as their base; every other cell keeps its actual sales.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import ibis
from ibis import _

from openretailscience.experimental.metrics._distribution import NET_QUANTITY, SPEND, WEEK_COL, unique
from openretailscience.options import get_option

if TYPE_CHECKING:
    import ibis.expr.types as ir

WEEK_UNIT = "week"
EXCLUDED = "__orsm_excluded__"
BASE = "__orsm_base__"
EXPECTED = "__orsm_expected__"
BASE_UNITS = "__orsm_base_units__"

_MEAN = "__orsm_mean__"
_FIRST_WEEK = "__orsm_first_week__"
_OPEN_WEEKS = "__orsm_open_weeks__"
_GAPS_PER_CELL = "__orsm_gaps_per_cell__"
_INDEX = "__orsm_index__"
_LEVEL = "__orsm_level__"
_UNIT_LEVEL = "__orsm_unit_level__"


def series_keys(table: ibis.Table, group_cols: list[str], category_cols: list[str]) -> list[str]:
    """Returns the columns of one series: the group, the category and whichever of store and product exist."""
    stores_products = [get_option("column.store_id"), get_option("column.product_id")]
    return unique([*group_cols, *category_cols, *[col for col in stores_products if col in table.columns]])


def week_cells(table: ibis.Table, keys: list[str], **aggs: ir.Value) -> ibis.Table:
    """Aggregates the rows with a date and a spend to one cell per ``keys`` and week.

    Args:
        table (ibis.Table): Transaction-level data.
        keys (list[str]): The series columns.
        **aggs (ir.Value): Further per-cell aggregates.

    Returns:
        ibis.Table: ``keys``, ``WEEK_COL``, ``SPEND`` (float64) and ``aggs``.
    """
    date_col = get_option("column.transaction_date")
    spend_col = get_option("column.unit_spend")
    recorded = table.filter(table[date_col].notnull(), table[spend_col].notnull())
    weekly = recorded.mutate(**{WEEK_COL: recorded[date_col].truncate(WEEK_UNIT)})
    return weekly.group_by([*keys, WEEK_COL]).aggregate(**{SPEND: _[spend_col].sum().cast("float64")}, **aggs)


def estimate(cells: ibis.Table, group_cols: list[str], category_cols: list[str]) -> ibis.Table:
    """Adds each cell's base sales, expected sales and, with ``NET_QUANTITY``, base units.

    For series c and week w, with the index partition being the category (or the whole input):

    - ``m_c`` is the mean spend of c's kept cells, and ``index_w`` the partition's kept spend in week w over the sum
      of ``m_c`` of those cells, or 1 when the partition has no kept cell that week.
    - ``level_c`` is the sum of c's kept spend deflated by the index, over c's open weeks: the calendar weeks from
      its first to its last cell, less its excluded cells. A week with no row is open with zero sales. With no
      open week the ratio is pooled over the series of the same group and product, when there is a product column,
      and is otherwise NULL.

    Args:
        cells (ibis.Table): One row per series and week with ``WEEK_COL``, ``SPEND``, ``EXCLUDED`` (1 or 0) and
            optionally ``NET_QUANTITY``.
        group_cols (list[str]): The caller's group columns.
        category_cols (list[str]): The category column, or empty for one index over the whole input.

    Returns:
        ibis.Table: ``cells`` plus ``EXPECTED`` (``level x index``, summing over a series to its level in every
            week of its span), ``BASE`` (spend on a kept cell, else ``level x index``) and, with ``NET_QUANTITY``,
            ``BASE_UNITS`` (units on a kept cell, else the unit level x index capped at actual units). NULL where
            the level is NULL.
    """
    series = series_keys(cells, group_cols, category_cols)
    product_col = get_option("column.product_id")
    pool = unique([*group_cols, product_col]) if product_col in cells.columns else []
    pool = pool if set(pool) != set(series) else []

    kept = cells[EXCLUDED] == 0
    week = cells[WEEK_COL]
    first_week = week.min().over(group_by=series)
    span = week.max().over(group_by=series).delta(first_week, unit=WEEK_UNIT) + 1
    cells = cells.mutate(
        **{
            _MEAN: cells[SPEND].mean(where=kept).over(group_by=series),
            _FIRST_WEEK: first_week,
            _OPEN_WEEKS: (span - cells[EXCLUDED].sum().over(group_by=series)).cast("float64"),
            _GAPS_PER_CELL: span / week.count().over(group_by=series).cast("float64") - 1,
        },
    )

    kept = cells[EXCLUDED] == 0
    partition_week = [*category_cols, WEEK_COL]
    kept_mean = cells[_MEAN].sum(where=kept).over(group_by=partition_week)
    cells = cells.mutate(
        **{_INDEX: (cells[SPEND].sum(where=kept).over(group_by=partition_week) / kept_mean.nullif(0)).fill_null(1)},
    )

    has_units = NET_QUANTITY in cells.columns
    levels = {_LEVEL: _level(cells, SPEND, series, pool)}
    if has_units:
        levels[_UNIT_LEVEL] = _level(cells, NET_QUANTITY, series, pool)
    cells = cells.mutate(**levels)

    excluded = cells[EXCLUDED] == 1
    estimated = cells[_LEVEL] * cells[_INDEX]
    outputs = {
        # A week of the span with no row has no cell to carry its expected sales: its level, at index 1, is
        # spread over the series' cells.
        EXPECTED: cells[_LEVEL] * (cells[_INDEX] + cells[_GAPS_PER_CELL]),
        BASE: excluded.ifelse(estimated, cells[SPEND]),
    }
    if has_units:
        units = cells[NET_QUANTITY]
        estimated_units = cells[_UNIT_LEVEL] * cells[_INDEX]
        # No ELSE: NULL units or a NULL estimate give NULL, where LEAST would skip the NULL on some engines.
        capped = ibis.cases((estimated_units <= units, estimated_units), (units < estimated_units, units))
        outputs[BASE_UNITS] = excluded.ifelse(capped, units)
    return cells.mutate(**outputs)


def _level(cells: ibis.Table, value_col: str, series: list[str], pool: list[str]) -> ir.FloatingValue:
    """Returns the series level of ``value_col``, pooled over ``pool`` for a series with no open week."""
    deflated = (cells[value_col] / cells[_INDEX].nullif(0)).sum(where=cells[EXCLUDED] == 0)
    open_weeks = cells[_OPEN_WEEKS]
    own = deflated.over(group_by=series).fill_null(0) / open_weeks.nullif(0)
    if len(pool) == 0:
        return own
    # Each series' open weeks enter the pool once, through its first cell.
    pooled_weeks = open_weeks.sum(where=cells[WEEK_COL] == cells[_FIRST_WEEK]).over(group_by=pool)
    pooled = deflated.over(group_by=pool).fill_null(0) / pooled_weeks.nullif(0)
    return (open_weeks > 0).ifelse(own, pooled)


def strict_sum(value: ir.NumericColumn, group_by: list[str] | None = None) -> ir.NumericValue:
    """Sums ``value``, NULL when any value is NULL, where SQL ``SUM`` would return the sum of the rest.

    Args:
        value (ir.NumericColumn): The values to sum.
        group_by (list[str] | None, optional): Window partition; None for an aggregate. Defaults to None.

    Returns:
        ir.NumericValue: The sum, or NULL.
    """
    nulls = value.isnull().ifelse(1, 0).max()
    total = value.sum()
    if group_by is not None:
        nulls = nulls.over(group_by=group_by)
        total = total.over(group_by=group_by)
    return ibis.cases((nulls == 0, total))
