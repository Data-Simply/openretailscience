"""Sales, base and incremental sales by promotion condition, from one read of the transactions table."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import ibis

from openretailscience.core.validation import (
    ensure_columns,
    ensure_data_has_columns,
    ensure_ibis_table,
    ensure_single_column,
    ensure_tznaive_datetime,
)
from openretailscience.experimental.metrics._base_sales import (
    BASE,
    EXCLUDED,
    WEEK_UNIT,
    estimate,
    series_keys,
    strict_sum,
    week_cells,
)
from openretailscience.experimental.metrics._distribution import SPEND, WEEK_COL
from openretailscience.options import get_option

if TYPE_CHECKING:
    import ibis.expr.types as ir
    import pandas as pd

NONE_CONDITION = "none"
PROMO_CONDITION_COL = "promo_condition"
LABEL_SEPARATOR = "_"

_PROMOTED = "__orsm_promoted__"
_SALES_TOTAL = "__orsm_sales_total__"
_BASE_TOTAL = "__orsm_base_total__"
_INCREMENTAL_TOTAL = "__orsm_incremental_total__"


def _active(flag: ir.Column) -> ir.IntegerValue:
    """Returns 1 where a boolean flag is true or a numeric flag is non-zero, else 0 (NULL included)."""
    is_on = flag if flag.type().is_boolean() else flag != 0
    return is_on.ifelse(1, 0)


def _condition_label(cells: ibis.Table, flag_cells: dict[str, str]) -> ir.StringValue:
    """Joins the names of the flags active on a cell with ``LABEL_SEPARATOR``, or ``NONE_CONDITION`` for none.

    Built by concatenation rather than a regex, which SQL Server lacks.
    """
    joined = ibis.literal("")
    for name, cell_col in flag_cells.items():
        joined = joined + (cells[cell_col] == 1).ifelse(LABEL_SEPARATOR + name, "")
    return (joined == "").ifelse(NONE_CONDITION, joined.substr(len(LABEL_SEPARATOR)))


class PromoDecomposition:
    """Sales, base and incremental sales per promotion condition, estimated per store, item and week.

    A store-item-week's condition is the exact combination of ``promo_flag_cols`` active on any of its lines, the
    active names joined with ``"_"`` in ``promo_flag_cols`` order (``feature=1, display=1`` is
    ``"feature_display"``), or ``"none"``. A flag is active when it is non-zero and not missing. Each label is one
    exact combination, so conditions are mutually exclusive: a broader condition, such as any feature, is the sum of
    the rows whose label includes it (``"feature"``, ``"feature_display"``). Flag names containing ``"_"`` can make
    two combinations share a label. A price-cut flag passed in should follow the 5% rule of ``BaselineMetrics``.

    A store-item-week with an active flag, and the same store-item's week exactly one calendar week later, are left
    out of the estimate and take ``level x index`` as their base; the later week keeps the condition its own flags
    give it, usually ``"none"``. Every other store-item-week's base is its actual sales. The level and index are
    those of ``BaselineMetrics`` with these weeks left out in place of price cuts, and the index is within
    ``category_col`` when given. A store-item-week with no base makes its condition NaN in every base column, never
    a partial sum.

    Output columns, one row per group and ``promo_condition``:

    - ``sales``: sum of spend.
    - ``base_decomposed_sales``: summed base.
    - ``incremental_decomposed_sales``: ``sales - base_decomposed_sales``.
    - ``pct_base_decomposed_sales``: over the group's base summed across conditions.
    - ``pct_base_decomposed_sales_to_total_sales``: over the group's sales.
    - ``pct_incremental_decomposed_sales``: over the group's incremental sales summed across conditions.

    Rows with a NULL ``transaction_date`` or ``unit_spend`` are dropped first. ``store_id`` and ``product_id`` are
    used when the table has them. ``table`` (ibis, lazy) and ``df`` (pandas) have the group columns as ordinary
    columns, in no particular order; NULL group values form their own group. Shares are 0-1 proportions; a zero
    denominator, or a NaN term in a cross-condition sum, gives NaN.

    To decompose a subset (a category, a pack size), filter the table first. For one size's base as a share of the
    sales of every size, run this class on the filtered table and divide ``base_decomposed_sales`` by ``sales`` from
    ``SalesMetrics`` on the unfiltered table.

    Args:
        df (pd.DataFrame | ibis.Table): Transaction data.
        promo_flag_cols (str | list[str]): The boolean or numeric promotion flag column(s), e.g. feature and display.
        group_col (str | list[str] | None, optional): Column(s) to group by, in addition to ``promo_condition``.
            Defaults to None.
        category_col (str | None, optional): Category column bounding the weekly index. Defaults to None for the
            whole input.

    Raises:
        TypeError: If ``df`` is not a pandas DataFrame or an ibis Table, a ``promo_flag_cols`` column is not boolean
            or numeric, ``category_col`` is not a single column name, or ``transaction_date`` is not a date or
            datetime.
        ValueError: If a required or named column is missing, a ``promo_flag_cols`` column is listed twice, or
            ``transaction_date`` is timezone-aware.

    Examples:
        >>> from openretailscience.experimental.metrics.promo_decomposition import PromoDecomposition
        >>> flagged = transactions.assign(feature=transactions["transaction_date"].dt.day <= 7)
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
        ensure_data_has_columns(table, [get_option("column.unit_spend"), date_col])
        ensure_tznaive_datetime(table, date_col)

        series = series_keys(table, group_cols, category_cols)
        flag_cells = {col: f"__orsm_flag_{position}__" for position, col in enumerate(flag_cols)}
        cells = week_cells(table, series, **{flag_cells[col]: _active(table[col]).max() for col in flag_cols})
        cells = cells.mutate(
            **{
                _PROMOTED: (sum(cells[cell_col] for cell_col in flag_cells.values()) > 0).ifelse(1, 0),
                PROMO_CONDITION_COL: _condition_label(cells, flag_cells),
            },
        )
        previous = ibis.window(group_by=series, order_by=WEEK_COL)
        follows_promotion = (cells[_PROMOTED].lag().over(previous) == 1) & (
            cells[WEEK_COL].delta(cells[WEEK_COL].lag().over(previous), unit=WEEK_UNIT) == 1
        )
        cells = cells.mutate(**{EXCLUDED: ((cells[_PROMOTED] == 1) | follows_promotion).ifelse(1, 0)})
        cells = estimate(cells, group_cols, category_cols)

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
            pct_base_decomposed_sales=base / conditions[_BASE_TOTAL].nullif(0),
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
