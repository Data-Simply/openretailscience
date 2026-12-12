"""Sales, base and incremental sales by promotion condition, from one read of the transactions table."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

from openretailscience.core.validation import (
    ensure_columns,
    ensure_data_has_columns,
    ensure_ibis_table,
    ensure_single_column,
    ensure_tznaive_datetime,
)
from openretailscience.experimental.metrics._base_sales import BASE, estimate, series_keys, strict_sum, week_cells
from openretailscience.experimental.metrics._distribution import SPEND, unique
from openretailscience.options import get_option

if TYPE_CHECKING:
    import ibis
    import ibis.expr.types as ir
    import pandas as pd

NONE_CONDITION = "none"
PROMO_CONDITION_COL = "promo_condition"
LABEL_SEPARATOR = "_"
MAX_PROMO_FLAGS = 8

_SALES_TOTAL = "__orsm_sales_total__"
_BASE_TOTAL = "__orsm_base_total__"
_INCREMENTAL_TOTAL = "__orsm_incremental_total__"


def _active(flag: ir.Column) -> ir.IntegerValue:
    """Returns 1 where a boolean flag is true or a numeric flag is non-zero, else 0 (NULL included)."""
    is_on = flag if flag.type().is_boolean() else flag != 0
    return is_on.ifelse(1, 0)


def _condition_label(cells: ibis.Table, flag_cells: dict[str, str]) -> ir.StringValue:
    """Joins the names of the flags active on a cell with ``LABEL_SEPARATOR``, or ``NONE_CONDITION`` for none.

    One CASE branch per combination of flags, each with its finished label. Building the label in SQL needs an
    empty string for an inactive flag, which Oracle reads as NULL, or a regex, which SQL Server lacks.
    """
    names = list(flag_cells)
    code = sum(cells[cell_col] * 2**position for position, cell_col in enumerate(flag_cells.values()))
    labels = [
        LABEL_SEPARATOR.join(name for position, name in enumerate(names) if combination >> position & 1)
        for combination in range(1, 2 ** len(names))
    ]
    return code.cases(*enumerate(labels, start=1), else_=NONE_CONDITION)


class PromoDecomposition:
    """Sales, base and incremental sales per promotion condition, estimated per store, item and week.

    A series is one ``product_id`` in one store, within ``category_col`` when given; a series-week is one series in
    one week. A series-week's condition is the exact combination of ``promo_flag_cols`` active on any of its lines,
    the active names joined with ``"_"`` in ``promo_flag_cols`` order (``feature=1, display=1`` is
    ``"feature_display"``), or ``"none"``. A flag is active when it is non-zero and not missing. Each label is one
    exact combination, so conditions are mutually exclusive: a broader condition, such as any feature, is the sum of
    the rows whose label includes it (``"feature"``, ``"feature_display"``). Flag names containing ``"_"`` can make
    two combinations share a label. A price-cut flag passed in should follow the 5% rule of ``BaselineMetrics``.

    A series-week with an active flag, and the same series' week one calendar week later when it has a row, are held
    out and take ``level x index`` as their base; the later week keeps the condition its own flags give it, usually
    ``"none"``. Every other series-week's base is its actual sales. The level and index are those of
    ``BaselineMetrics`` with these weeks held out in place of price cuts, so weeks with no row count the same way and
    group columns never change the estimate: a group column varying inside a series-week shares its base by spend,
    equally when the spend is zero. A series-week with no base makes its condition NaN in every base column, never a
    partial sum.

    Output columns, one row per group and ``promo_condition``:

    - ``sales``: sum of spend.
    - ``base_decomposed_sales``: summed base.
    - ``incremental_decomposed_sales``: ``sales - base_decomposed_sales``.
    - ``share_of_decomposed_base``: the condition's base over the sum of the decomposed bases, summing to 1 per
      group. That total can differ from ``BaselineMetrics.base_sales``, which reads price cuts rather than flags.
    - ``pct_base_decomposed_sales_to_total_sales``: over the group's sales.
    - ``pct_incremental_decomposed_sales``: over the group's incremental sales summed across conditions.

    Rows with a NULL ``transaction_date`` or ``unit_spend`` are dropped first. With ``store_id``, rows with a NULL
    store take the condition of their product and week but are never held out: their base is their actual sales.
    ``table`` (ibis, lazy) and ``df`` (pandas) have the group columns as ordinary columns, in no particular order;
    NULL group values form their own group. Shares are 0-1 proportions; a zero denominator, or a NaN term in a
    cross-condition sum, gives NaN.

    To decompose a subset (a category, a pack size), filter the table first. For one size's base as a share of the
    sales of every size, run this class on the filtered table and divide ``base_decomposed_sales`` by ``sales`` from
    ``SalesMetrics`` on the unfiltered table.

    Args:
        df (pd.DataFrame | ibis.Table): Transaction data.
        promo_flag_cols (str | list[str]): The boolean or numeric promotion flag column(s), e.g. feature and display.
            At most 8: every combination of flags is a condition of its own.
        group_col (str | list[str] | None, optional): Column(s) to group by, in addition to ``promo_condition``.
            Defaults to None.
        category_col (str | None, optional): Category column bounding the series and the weekly index. Defaults to
            None for the whole input.

    Raises:
        TypeError: If ``df`` is not a pandas DataFrame or an ibis Table, a ``promo_flag_cols`` column is not boolean
            or numeric, ``category_col`` is not a single column name, or ``transaction_date`` is not a date or
            datetime.
        ValueError: If a required or named column is missing, a ``promo_flag_cols`` column is listed twice, more
            than 8 are given, or
            ``transaction_date`` is timezone-aware.

    Examples:
        >>> from openretailscience.experimental.metrics.promo_decomposition import PromoDecomposition
        >>> flagged = transactions.assign(
        ...     product_id=transactions["product"], feature=transactions["transaction_date"].dt.day <= 7
        ... )
        >>> decomposition = PromoDecomposition(flagged, promo_flag_cols="feature", group_col="category")
        >>> feature_lift = decomposition.df.query("promo_condition == 'feature'")
    """

    def __init__(
        self,
        df: pd.DataFrame | ibis.Table,
        *,
        promo_flag_cols: str | list[str],
        group_col: str | list[str] | None = None,
        category_col: str | None = None,
    ) -> None:
        """Builds the lazy metric query."""
        self.table: ibis.Table
        table = ensure_ibis_table(df)

        flag_cols = ensure_columns(table, promo_flag_cols, "promo_flag_cols")
        repeated = sorted({col for col in flag_cols if flag_cols.count(col) > 1})
        if len(repeated) > 0:
            msg = f"promo_flag_cols must not repeat a column: {repeated}."
            raise ValueError(msg)
        if len(flag_cols) > MAX_PROMO_FLAGS:
            msg = f"promo_flag_cols takes at most {MAX_PROMO_FLAGS} columns. Got {len(flag_cols)}."
            raise ValueError(msg)
        # Any text value, "0" and "N" included, would otherwise read as an active flag.
        not_flags = {
            col: str(table[col].type())
            for col in flag_cols
            if not (table[col].type().is_boolean() or table[col].type().is_numeric())
        }
        if len(not_flags) > 0:
            msg = f"promo_flag_cols must be boolean or numeric columns. Got {not_flags}."
            raise TypeError(msg)
        group_cols = ensure_columns(table, group_col, "group_col") if group_col is not None else []
        if category_col is not None:
            ensure_single_column(table, category_col, "category_col")
        category_cols = [category_col] if category_col is not None else []
        date_col = get_option("column.transaction_date")
        ensure_data_has_columns(table, [get_option("column.unit_spend"), date_col, get_option("column.product_id")])
        ensure_tznaive_datetime(table, date_col)

        series = series_keys(table, category_cols)
        flag_cells = {col: f"__orsm_flag_{position}__" for position, col in enumerate(flag_cols)}
        cells = week_cells(
            table, unique([*group_cols, *series]), **{flag_cells[col]: _active(table[col]).max() for col in flag_cols}
        )
        cells = estimate(cells, series, category_cols, list(flag_cells.values()))
        cells = cells.mutate(**{PROMO_CONDITION_COL: _condition_label(cells, flag_cells)})

        conditions = cells.group_by([*group_cols, PROMO_CONDITION_COL]).aggregate(
            **{SPEND: cells[SPEND].sum(), BASE: strict_sum(cells[BASE])},
        )
        conditions = conditions.mutate(
            **{
                _SALES_TOTAL: conditions[SPEND].sum().over(group_by=group_cols),
                _BASE_TOTAL: strict_sum(conditions[BASE], group_by=group_cols),
                _INCREMENTAL_TOTAL: strict_sum(conditions[SPEND] - conditions[BASE], group_by=group_cols),
            },
        )
        base, incremental = conditions[BASE], conditions[SPEND] - conditions[BASE]
        self.table = conditions.select(
            PROMO_CONDITION_COL,
            *group_cols,
            sales=conditions[SPEND],
            base_decomposed_sales=base,
            incremental_decomposed_sales=incremental,
            share_of_decomposed_base=base / conditions[_BASE_TOTAL].nullif(0),
            pct_base_decomposed_sales_to_total_sales=base / conditions[_SALES_TOTAL].nullif(0),
            pct_incremental_decomposed_sales=incremental / conditions[_INCREMENTAL_TOTAL].nullif(0),
        )

    @functools.cached_property
    def df(self) -> pd.DataFrame:
        """Returns the materialized decomposition.

        Returns:
            pd.DataFrame: One row per group and ``promo_condition`` with the metric columns.
        """
        return self.table.execute()
