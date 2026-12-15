"""Base sales per series-week, estimated inside the query as a series level times a weekly index.

Shared by ``BaselineMetrics`` and ``PromoDecomposition``. A series is one product in one store (and category); a
series-week is one series in one week. A cell is a series-week within one value of the caller's group columns, so a
group column that varies inside a series-week splits it into several cells. Every decision is made per series-week
and each cell takes its share of the series-week's estimate. Rows with a NULL store form no series.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import ibis
from ibis import _

from openretailscience.experimental.metrics._distribution import MIN_NET_SOLD, SPEND, WEEK_COL, unique
from openretailscience.experimental.metrics.base import periods_between
from openretailscience.options import get_option

if TYPE_CHECKING:
    import ibis.expr.types as ir

WEEK_UNIT = "week"
# Cells that cancel sum to a float residue, not zero: 0.1 + 0.2 - 0.3 is 5.6e-17.
NET_ZERO_TOLERANCE = 1e-9
PROMOTED = "__orsm_promoted__"
EXCLUDED = "__orsm_excluded__"
BASE = "__orsm_base__"
EXPECTED = "__orsm_expected__"
# A cell's units, NULL when any of its lines has no quantity. Not the net quantity that decides whether a store sells.
UNITS = "__orsm_units__"
BASE_UNITS = "__orsm_base_units__"

_IN_SERIES = "__orsm_in_series__"
_SERIES_WEEK_SPEND = "__orsm_series_week_spend__"
_SERIES_WEEK_GROSS_SPEND = "__orsm_series_week_gross_spend__"
_SERIES_WEEK_UNITS = "__orsm_series_week_units__"
_SERIES_WEEK_GROSS_UNITS = "__orsm_series_week_gross_units__"
_SERIES_WEEK_CELLS = "__orsm_series_week_cells__"
_FIRST_CELL = "__orsm_first_cell__"
_KNOWN = "__orsm_known__"
_KNOWN_RANK = "__orsm_known_rank__"
_NEXT_SERIES_WEEK = "__orsm_next_series_week__"
_LATER_KNOWN_WEEK = "__orsm_later_known_week__"
_NEXT_KNOWN_WEEK = "__orsm_next_known_week__"
_LAST_PROMOTED_WEEK = "__orsm_last_promoted_week__"
_KEPT = "__orsm_kept__"
_MEAN = "__orsm_mean__"
_FIRST_WEEK = "__orsm_first_week__"
_SERIES_WEEKS = "__orsm_series_weeks__"
_KNOWN_WEEKS = "__orsm_known_weeks__"
_OPEN_WEEKS = "__orsm_open_weeks__"
_UNIT_OPEN_WEEKS = "__orsm_unit_open_weeks__"
_INDEX = "__orsm_index__"
_LEVEL = "__orsm_level__"
_UNIT_LEVEL = "__orsm_unit_level__"


def series_keys(table: ibis.Table, category_cols: list[str]) -> list[str]:
    """Returns the columns of one series: the category and whichever of store and product the table has.

    Args:
        table (ibis.Table): Transaction-level data.
        category_cols (list[str]): The category column, or empty.

    Returns:
        list[str]: The series columns, category first.
    """
    stores_products = [get_option("column.store_id"), get_option("column.product_id")]
    return unique([*category_cols, *[col for col in stores_products if col in table.columns]])


def week_cells(table: ibis.Table, keys: list[str], **aggs: ir.Value) -> ibis.Table:
    """Aggregates the rows with a date and a spend to one cell per ``keys`` and week.

    Args:
        table (ibis.Table): Transaction-level data.
        keys (list[str]): The group and series columns.
        **aggs (ir.Value): Further per-cell aggregates.

    Returns:
        ibis.Table: ``keys``, ``WEEK_COL``, ``SPEND`` (float64) and ``aggs``.
    """
    date_col = get_option("column.transaction_date")
    spend_col = get_option("column.unit_spend")
    recorded = table.filter(table[date_col].notnull(), table[spend_col].notnull())
    weekly = recorded.mutate(**{WEEK_COL: recorded[date_col].truncate(WEEK_UNIT)})
    return weekly.group_by([*keys, WEEK_COL]).aggregate(**{SPEND: _[spend_col].sum().cast("float64")}, **aggs)


def estimate(cells: ibis.Table, series: list[str], category_cols: list[str], flag_cols: list[str]) -> ibis.Table:
    """Adds each cell's promotion flags, base sales, expected sales and, with ``UNITS``, base units.

    A week is known for a store when its sales in the category that week, net of returns, are above zero (all
    stores together without a store column). A series-week is promoted when a cell of it has a ``flag_cols`` flag
    on, excluded from the estimate when promoted or when its series was promoted exactly one calendar week earlier,
    and kept when it is neither and its week is known. For series c and week w, with the index partition being the
    category (or the whole input):

    - ``m_c`` is the mean spend of c's kept series-weeks, and ``index_w`` the partition's kept spend in week w over
      the sum of ``m_c`` of those series-weeks, or 1 when that is not above zero or the partition has no kept
      series-week that week.
    - ``level_c`` is the sum of c's kept spend deflated by the index, over c's open weeks: the known weeks from its
      first series-week to its last, less its excluded ones and the weeks after a promoted one in which it has no
      row. With no open week the ratio is pooled over the same product and category in every store, and is NULL
      without a store column.

    Args:
        cells (ibis.Table): One row per cell with ``WEEK_COL``, ``SPEND``, ``flag_cols`` (1 or 0) and optionally
            ``UNITS``.
        series (list[str]): The series columns, from ``series_keys`` on a table with a product column.
        category_cols (list[str]): The category column, or empty for one index over the whole input.
        flag_cols (list[str]): The cells' 1/0 promotion flags.

    Returns:
        ibis.Table: ``cells`` with each of ``flag_cols`` taken over its series-week, plus ``PROMOTED`` and
            ``EXCLUDED`` (1 or 0, never 1 on a row with no store), ``EXPECTED`` (``level x index`` plus the series'
            known weeks with no row spread over its series-weeks; actual sales in a week that is not known),
            ``BASE`` (actual sales, or ``level x index`` on
            an excluded series-week) and, with ``UNITS``, ``BASE_UNITS`` (actual units, or the unit level x
            index capped at the series-week's units). A series-week's estimates are shared among its cells by
            spend (units for ``BASE_UNITS``), equally when its cells cancel to zero. NULL where the level is NULL.
            Rows with no store keep their actual sales and units in all three.
    """
    store_col = get_option("column.store_id")
    week = cells[WEEK_COL]
    series_week = [*series, WEEK_COL]
    has_units = UNITS in cells.columns
    # A 1, not a TRUE literal: Oracle before 23c has none.
    in_series = cells[store_col].notnull().ifelse(1, 0) if store_col in series else ibis.literal(1)
    known_partition = [*category_cols, store_col] if store_col in series else category_cols
    store_week = [*known_partition, WEEK_COL]
    by_series_week = {flag: cells[flag].max().over(group_by=series_week) for flag in flag_cols}
    by_series_week |= {
        _SERIES_WEEK_SPEND: cells[SPEND].sum().over(group_by=series_week),
        _SERIES_WEEK_GROSS_SPEND: cells[SPEND].abs().sum().over(group_by=series_week),
        _SERIES_WEEK_CELLS: week.count().over(group_by=series_week),
        _FIRST_CELL: (ibis.row_number().over(group_by=series_week, order_by=WEEK_COL) == 0).ifelse(1, 0),
    }
    if has_units:
        by_series_week[_SERIES_WEEK_UNITS] = strict_sum(cells[UNITS], group_by=series_week)
        by_series_week[_SERIES_WEEK_GROSS_UNITS] = cells[UNITS].abs().sum().over(group_by=series_week)
    cells = cells.mutate(
        **by_series_week,
        **{
            _IN_SERIES: in_series,
            _KNOWN: (cells[SPEND].sum().over(group_by=store_week) > MIN_NET_SOLD).ifelse(1, 0),
            # From the cells' own flags: a week with a flagged cell is promoted, so only an unflagged week reads this.
            _LAST_PROMOTED_WEEK: week.max(where=sum(cells[flag] for flag in flag_cols) > 0).over(
                ibis.cumulative_window(group_by=series, order_by=WEEK_COL),
            ),
        },
    )

    in_series = cells[_IN_SERIES] == 1
    promoted = in_series & (sum(cells[flag] for flag in flag_cols) > 0)
    # Filled as a number: SQL Server cannot COALESCE a comparison.
    follows = periods_between(cells[_LAST_PROMOTED_WEEK], cells[WEEK_COL], WEEK_UNIT).fill_null(0) == 1
    excluded = promoted | (in_series & follows)
    known = cells[_KNOWN] == 1
    known_week = ibis.cases((known, cells[WEEK_COL]))
    later_rows = {"order_by": [WEEK_COL, _FIRST_CELL], "rows": (1, None)}
    cells = cells.mutate(
        **{
            PROMOTED: promoted.ifelse(1, 0),
            EXCLUDED: excluded.ifelse(1, 0),
            _KEPT: (in_series & ~excluded & known).ifelse(1, 0),
            # Ranks the known weeks among themselves; the rank of a week that is not known is never read.
            _KNOWN_RANK: ibis.dense_rank().over(group_by=[*known_partition, _KNOWN], order_by=WEEK_COL),
            # A series-week's first cell sorts last, so the rows after it are the series' later weeks.
            _NEXT_SERIES_WEEK: known_week.min().over(ibis.window(group_by=series, **later_rows)),
            _LATER_KNOWN_WEEK: known_week.min().over(ibis.window(group_by=known_partition, **later_rows)),
        },
    )
    # Only the last row of a store's week sees later weeks alone; the others see their own week too, which is earlier.
    cells = cells.mutate(**{_NEXT_KNOWN_WEEK: cells[_LATER_KNOWN_WEEK].max().over(group_by=store_week)})

    first_cell = cells[_FIRST_CELL] == 1
    known = cells[_KNOWN] == 1
    known_rank = ibis.cases((known, cells[_KNOWN_RANK]))
    known_weeks = known_rank.max().over(group_by=series) - known_rank.min().over(group_by=series) + 1
    excluded_weeks = cells[WEEK_COL].count(where=first_cell & known & (cells[EXCLUDED] == 1)).over(group_by=series)
    # The week after a promoted one is held out with or without a row: without one it is not an open week at zero.
    skipped = (periods_between(cells[WEEK_COL], cells[_NEXT_KNOWN_WEEK], WEEK_UNIT) == 1) & (
        periods_between(cells[WEEK_COL], cells[_NEXT_SERIES_WEEK], WEEK_UNIT) > 1
    )
    skipped_weeks = cells[WEEK_COL].count(where=first_cell & (cells[PROMOTED] == 1) & skipped).over(group_by=series)
    open_weeks = cells[_IN_SERIES] * (known_weeks - excluded_weeks - skipped_weeks)
    spans = {
        _MEAN: cells[_SERIES_WEEK_SPEND].mean(where=first_cell & (cells[_KEPT] == 1)).over(group_by=series),
        _FIRST_WEEK: cells[WEEK_COL].min().over(group_by=series),
        _SERIES_WEEKS: cells[WEEK_COL].count(where=first_cell & known).over(group_by=series).cast("float64"),
        _KNOWN_WEEKS: known_weeks.cast("float64"),
        _OPEN_WEEKS: open_weeks.cast("float64"),
    }
    if has_units:
        # A kept series-week with a line of no quantity has unknown units, so the unit level leaves the week out.
        unknown_units = first_cell & (cells[_KEPT] == 1) & cells[_SERIES_WEEK_UNITS].isnull()
        unknown_weeks = cells[WEEK_COL].count(where=unknown_units).over(group_by=series)
        spans[_UNIT_OPEN_WEEKS] = (open_weeks - unknown_weeks).cast("float64")
    cells = cells.mutate(**spans)

    kept = cells[_KEPT] == 1
    partition_week = [*category_cols, WEEK_COL]
    kept_mean = cells[_MEAN].sum(where=kept & (cells[_FIRST_CELL] == 1)).over(group_by=partition_week)
    index = cells[SPEND].sum(where=kept).over(group_by=partition_week) / kept_mean.nullif(0)
    # Kept sales that net to nothing or to a return say nothing about the week, and a NULL ratio is no kept sales.
    cells = cells.mutate(**{_INDEX: (index > 0).ifelse(index, 1)})

    pool = [*category_cols, get_option("column.product_id")] if store_col in series else []
    levels = {_LEVEL: _level(cells, cells[SPEND], cells[_OPEN_WEEKS], series, pool)}
    if has_units:
        # The series-week's units, once: a cell's own units would count the known lines of a series-week whose other
        # cells are unknown, so the level would depend on the group columns.
        series_week_units = ibis.cases((cells[_FIRST_CELL] == 1, cells[_SERIES_WEEK_UNITS]))
        levels[_UNIT_LEVEL] = _level(cells, series_week_units, cells[_UNIT_OPEN_WEEKS], series, pool)
    cells = cells.mutate(**levels)

    in_known_series = (cells[_IN_SERIES] == 1) & (cells[_KNOWN] == 1)
    excluded = cells[EXCLUDED] == 1
    n_cells = cells[_SERIES_WEEK_CELLS]
    spend_share = _share(cells[SPEND], cells[_SERIES_WEEK_SPEND], cells[_SERIES_WEEK_GROSS_SPEND], n_cells)
    gaps_per_series_week = (cells[_KNOWN_WEEKS] - cells[_SERIES_WEEKS]) / cells[_SERIES_WEEKS]
    expected = cells[_LEVEL] * (cells[_INDEX] + gaps_per_series_week) * spend_share
    outputs = {
        EXPECTED: in_known_series.ifelse(expected, cells[SPEND]),
        BASE: excluded.ifelse(cells[_LEVEL] * cells[_INDEX] * spend_share, cells[SPEND]),
    }
    if has_units:
        units, series_week_units = cells[UNITS], cells[_SERIES_WEEK_UNITS]
        estimated_units = cells[_UNIT_LEVEL] * cells[_INDEX]
        # No ELSE: NULL units or a NULL estimate give NULL, where LEAST would skip the NULL on some engines.
        capped = ibis.cases(
            (estimated_units <= series_week_units, estimated_units),
            (series_week_units < estimated_units, series_week_units),
        )
        unit_share = _share(units, series_week_units, cells[_SERIES_WEEK_GROSS_UNITS], n_cells)
        outputs[BASE_UNITS] = excluded.ifelse(capped * unit_share, units)
    return cells.mutate(**outputs)


def _share(
    value: ir.FloatingValue, total: ir.FloatingValue, gross: ir.FloatingValue, n_cells: ir.IntegerValue
) -> ir.FloatingValue:
    """Returns a cell's share of its series-week, ``value / total``, or an equal share when its cells cancel.

    ``gross`` is the series-week's summed absolute values, the scale ``total`` is judged zero against.
    """
    cancels = total.abs() <= gross * NET_ZERO_TOLERANCE
    return cancels.ifelse(1 / n_cells.cast("float64"), value / total.nullif(0))


def _level(
    cells: ibis.Table, value: ir.NumericValue, open_weeks: ir.FloatingValue, series: list[str], pool: list[str]
) -> ir.FloatingValue:
    """Returns the series level of ``value`` over ``open_weeks``, pooled over ``pool`` for a series with none."""
    deflated = (value / cells[_INDEX]).sum(where=cells[_KEPT] == 1)
    own = deflated.over(group_by=series).fill_null(0) / open_weeks.nullif(0)
    if len(pool) == 0:
        return own
    # Each series' open weeks enter the pool once, through the first cell of its first week.
    series_first = (cells[WEEK_COL] == cells[_FIRST_WEEK]) & (cells[_FIRST_CELL] == 1)
    pooled_weeks = open_weeks.sum(where=series_first).over(group_by=pool)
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
