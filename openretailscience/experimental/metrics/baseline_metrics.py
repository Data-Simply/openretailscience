"""Base and incremental sales metrics from one read of the transactions table."""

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
from openretailscience.experimental.metrics._base_sales import (
    BASE,
    BASE_UNITS,
    EXCLUDED,
    EXPECTED,
    WEEK_UNIT,
    estimate,
    series_keys,
    strict_sum,
    week_cells,
)
from openretailscience.experimental.metrics._distribution import (
    NET_QUANTITY,
    SPEND,
    STORE_ACV,
    WEEK_COL,
    first_in,
    selling,
    unique,
)
from openretailscience.experimental.metrics.base import ACV_PER_MM, is_price_cut
from openretailscience.options import get_option

if TYPE_CHECKING:
    import ibis
    import ibis.expr.types as ir
    import pandas as pd

_DISCOUNT = "__orsm_discount__"
_PROMOTED_SALES = "__orsm_promoted_sales__"
_PROMOTED_BASE = "__orsm_promoted_base__"
_PERIOD_START = "__orsm_period_start__"
_PERIOD_END = "__orsm_period_end__"
_SELLING_WEEKS = "__orsm_selling_weeks__"
_WEIGHT = "__orsm_weight__"
_SELLS_FIRST = "__orsm_sells_first__"
_WEEKLY_WEIGHT = "__orsm_weekly_weight__"
_PERIOD_WEIGHT = "__orsm_period_weight__"
_CATEGORY_SALES = "__orsm_category_sales__"
_CATEGORY_BASE = "__orsm_category_base__"
_CATEGORY_INCREMENTAL = "__orsm_category_incremental__"


def _cells(table: ibis.Table, keys: list[str], store_acv_col: str | None) -> ibis.Table:
    """Aggregates to series x week cells; with ``unit_discount`` a cell is excluded when any line is a price cut."""
    spend_col = get_option("column.unit_spend")
    discount_col = get_option("column.unit_discount")
    quantity_col = get_option("column.unit_quantity")
    aggs = {}
    if quantity_col in table.columns:
        aggs[NET_QUANTITY] = table[quantity_col].sum().cast("float64")
    if discount_col in table.columns:
        price_cut = is_price_cut(table[spend_col], table[discount_col])
        aggs[EXCLUDED] = price_cut.ifelse(1, 0).max()
        aggs[_DISCOUNT] = table[discount_col].sum(where=price_cut).cast("float64")
    if store_acv_col is not None:
        aggs[STORE_ACV] = table[store_acv_col].max().cast("float64")
    return week_cells(table, keys, **aggs)


def _rollup(table: ibis.Table, keys: list[str], plain: list[str], strict: list[str]) -> ibis.Table:
    """Sums ``plain`` and strictly sums ``strict`` columns to one row per ``keys``, keeping the period and weight."""
    aggs = {col: table[col].sum() for col in plain} | {col: strict_sum(table[col]) for col in strict}
    if _PERIOD_START in table.columns:
        aggs |= {_PERIOD_START: table[_PERIOD_START].min(), _PERIOD_END: table[_PERIOD_END].max()}
    if STORE_ACV in table.columns:
        aggs[STORE_ACV] = table[STORE_ACV].max()
    return (table.group_by(keys) if len(keys) > 0 else table).aggregate(**aggs)


def _store_weights(
    cells: ibis.Table,
    group_cols: list[str],
    category_cols: list[str],
    plain: list[str],
    strict: list[str],
) -> ibis.Table:
    """Rolls cells up to one row per group, category and store, with the store's weight where it sells the group.

    ``_WEEKLY_WEIGHT`` is the store's weight times the weeks it sells the group; ``_PERIOD_WEIGHT`` is its weight
    when it sells the group over the period. When the group does not fix the category, a store's sales of the group
    span several rows and only one of them carries each weight.
    """
    store_col = get_option("column.store_id")
    week_keys = unique([*group_cols, *category_cols, store_col, WEEK_COL])
    weeks = _rollup(cells, week_keys, plain, strict)
    group_store_week = unique([*group_cols, store_col, WEEK_COL])
    sells_week = selling(weeks, week_keys, group_store_week, store_col)
    weeks = weeks.mutate(**{_SELLING_WEEKS: first_in(week_keys, group_store_week, sells_week == 1)})

    store_keys = unique([*group_cols, *category_cols, store_col])
    stores = _rollup(weeks, store_keys, [*plain, _SELLING_WEEKS], strict)
    weight = stores[STORE_ACV] if STORE_ACV in stores.columns else stores[SPEND].sum().over(group_by=store_col)
    group_store = unique([*group_cols, store_col])
    sells = selling(stores, store_keys, group_store, store_col)
    stores = stores.mutate(**{_WEIGHT: weight, _SELLS_FIRST: first_in(store_keys, group_store, sells == 1)})
    return stores.mutate(
        **{
            _WEEKLY_WEIGHT: stores[_WEIGHT] * stores[_SELLING_WEEKS],
            _PERIOD_WEIGHT: stores[_WEIGHT] * stores[_SELLS_FIRST],
        },
    )


def _per_group(
    table: ibis.Table,
    group_cols: list[str],
    category_cols: list[str],
    store_acv_col: str | None,
) -> ibis.Table:
    """Rolls the cells up to one row per group with every total the output columns need."""
    cells = _cells(table, series_keys(table, group_cols, category_cols), store_acv_col)
    plain, strict = [SPEND], []
    if NET_QUANTITY in cells.columns:
        plain.append(NET_QUANTITY)
    if EXCLUDED in cells.columns:
        cells = estimate(cells, group_cols, category_cols)
        promoted = cells[EXCLUDED] == 1
        cells = cells.mutate(
            **{
                _PROMOTED_SALES: promoted.ifelse(cells[SPEND], 0.0),
                _PROMOTED_BASE: promoted.ifelse(cells[BASE], 0.0),
                _PERIOD_START: cells[WEEK_COL],
                _PERIOD_END: cells[WEEK_COL],
            },
        )
        plain += [_DISCOUNT, _PROMOTED_SALES]
        strict += [BASE, EXPECTED, _PROMOTED_BASE]
        if BASE_UNITS in cells.columns:
            strict.append(BASE_UNITS)

    if get_option("column.store_id") in table.columns:
        cells = _store_weights(cells, group_cols, category_cols, plain, strict)
        plain += [_WEEKLY_WEIGHT, _PERIOD_WEIGHT]
    group_categories = _rollup(cells, unique([*group_cols, *category_cols]), plain, strict)
    if BASE in group_categories.columns:
        incremental = group_categories[SPEND] - group_categories[BASE]
        group_categories = group_categories.mutate(
            **{
                _CATEGORY_SALES: group_categories[SPEND].sum().over(group_by=category_cols),
                _CATEGORY_BASE: strict_sum(group_categories[BASE], group_by=category_cols),
                _CATEGORY_INCREMENTAL: strict_sum(incremental, group_by=category_cols),
            },
        )
        plain.append(_CATEGORY_SALES)
        strict += [_CATEGORY_BASE, _CATEGORY_INCREMENTAL]
    return _rollup(group_categories, group_cols, plain, strict)


def _outputs(groups: ibis.Table) -> dict[str, ir.Value]:
    """Returns the output columns, in order, as expressions over the per-group totals."""
    sales = groups[SPEND]
    outputs = {"sales": sales}
    has_base = BASE in groups.columns
    if has_base:
        base, incremental = groups[BASE], sales - groups[BASE]
        promoted_base = groups[_PROMOTED_BASE]
        outputs |= {
            "base_sales": base,
            "incremental_sales": incremental,
            "baseline_sales": groups[EXPECTED],
            "normal_sales": base,
            "bump_sales": incremental,
            "pct_baseline_sales_to_total_sales": groups[EXPECTED] / sales.nullif(0),
            "pct_incremental_sales_to_total_sales": incremental / sales.nullif(0),
            "pct_increase_in_sales": (groups[_PROMOTED_SALES] - promoted_base) / promoted_base.nullif(0),
            "pct_promoted_sales_incremental": incremental / groups[_PROMOTED_SALES].nullif(0),
            "incremental_sales_per_markdown_spend": incremental / groups[_DISCOUNT].nullif(0),
            "base_sales_share_of_category_base": base / groups[_CATEGORY_BASE].nullif(0),
            "incremental_sales_share_of_category_incremental": incremental / groups[_CATEGORY_INCREMENTAL].nullif(0),
            "base_sales_share_of_total_category": base / groups[_CATEGORY_SALES].nullif(0),
            "incremental_sales_share_of_category_volume": incremental / groups[_CATEGORY_SALES].nullif(0),
        }
    if BASE_UNITS in groups.columns:
        span = groups[_PERIOD_END].max().over().delta(groups[_PERIOD_START].min().over(), unit=WEEK_UNIT)
        outputs["avg_weekly_base_volume"] = groups[BASE_UNITS] / (span + 1)
    if _WEEKLY_WEIGHT in groups.columns:
        weekly_mm = (groups[_WEEKLY_WEIGHT] / ACV_PER_MM).nullif(0)
        outputs["avg_weekly_sales_per_mm_acv"] = sales / weekly_mm
        if has_base:
            outputs |= {
                "base_sales_per_mm_acv": groups[BASE] / (groups[_PERIOD_WEIGHT] / ACV_PER_MM).nullif(0),
                "avg_weekly_base_sales_per_mm_acv": groups[BASE] / weekly_mm,
                "avg_weekly_incremental_sales_per_mm_acv": (sales - groups[BASE]) / weekly_mm,
            }
    return outputs


class BaselineMetrics:
    """Base, incremental and baseline sales per group, estimated per store, item and week inside one query.

    A line is a price cut when ``unit_discount`` is positive and at least 5% of its undiscounted price
    (``unit_discount / (unit_spend + unit_discount)``); a store-item-week is promoted when any of its lines is.
    Feature and display flags are not used, and the week after a promotion is treated like any other week.

    A promoted store-item-week's base is ``level x index``. The level is the store-item's unpromoted sales, each week
    deflated by its index, over its unpromoted calendar weeks from its first week to its last; a week with no row
    counts as unpromoted with zero sales. The index is a week's unpromoted sales over the summed mean unpromoted sales
    of the store-items behind them, within the category when ``category_col`` is given, and 1 in a week with no
    unpromoted store-item. A store-item promoted in every week of its span takes the level pooled over the group's
    stores selling the same ``product_id``; without that column its base is NaN. A NaN base makes its group NaN in
    every column built on base, never a partial sum. Base and incremental sales add up across groups, provided none
    is NaN.

    Rows with a NULL ``transaction_date`` or ``unit_spend`` are dropped first. ``store_id`` and ``product_id`` are
    used when the table has them. ``table`` (ibis, lazy) and ``df`` (pandas) have the ``group_col`` columns as
    ordinary columns, in no particular order; NULL group values form their own group. Shares are 0-1 proportions;
    a zero denominator gives NaN.

    Output columns, with the inputs each needs beyond ``unit_spend`` and ``transaction_date``:

    - ``sales``: sum of spend.
    - ``unit_discount`` adds:

      - ``base_sales``: actual sales of unpromoted store-item-weeks plus ``level x index`` of promoted ones.
      - ``incremental_sales``: ``sales - base_sales``.
      - ``baseline_sales``: expected sales without promotion, ``level x index`` in every week of each
        store-item's span. A week with no row takes index 1.
      - ``normal_sales`` and ``bump_sales``: currently computed the same way as ``base_sales`` and
        ``incremental_sales``.
      - ``pct_baseline_sales_to_total_sales``, ``pct_incremental_sales_to_total_sales``: over the group's sales.
      - ``pct_increase_in_sales``: (sales - base) / base, on promoted store-item-weeks only.
      - ``pct_promoted_sales_incremental``: incremental sales over all sales of promoted store-item-weeks.
      - ``incremental_sales_per_markdown_spend``: incremental sales over ``unit_discount`` of price-cut lines.
      - ``base_sales_share_of_category_base``, ``incremental_sales_share_of_category_incremental``: over the same
        column summed across groups; NaN when any group in that sum is NaN.
      - ``base_sales_share_of_total_category``, ``incremental_sales_share_of_category_volume``: over total sales.

      With ``category_col`` these totals are the category's; a group selling in several categories divides by the
      sum of their totals.

    - ``unit_discount`` and ``unit_quantity`` add ``avg_weekly_base_volume``: base units (actual on unpromoted
      store-item-weeks, the unit level x index capped at actual units on promoted ones) over the calendar weeks from
      the input's first week to its last.
    - ``store_id`` adds ``avg_weekly_sales_per_mm_acv``: sales over the summed weekly weight of the stores selling
      the group that week, per 1,000,000. With ``unit_discount`` it also adds ``avg_weekly_base_sales_per_mm_acv``
      and ``avg_weekly_incremental_sales_per_mm_acv`` on that divisor, and ``base_sales_per_mm_acv``: base sales
      over the weight of the stores selling the group over the period, per 1,000,000. A store's weight is its
      ``store_acv_col`` value, or its spend over the input. A store sells a group when the group's net
      ``unit_quantity`` there (net spend without ``unit_quantity``) is above zero.

    Args:
        df (pd.DataFrame | ibis.Table): Transaction data.
        group_col (str | list[str] | None, optional): Column(s) to group by. Defaults to None for one total row.
        category_col (str | None, optional): Category column bounding the weekly index and the category totals.
            Defaults to None for the whole input.
        store_acv_col (str | None, optional): Numeric column holding each store's weight, the same on every row of
            a store. Needs ``store_id``. Defaults to None, for the store's spend.

    Raises:
        TypeError: If ``df`` is not a pandas DataFrame or an ibis Table, ``category_col`` or ``store_acv_col`` is not
            a single column name, ``store_acv_col`` is not numeric, or ``transaction_date`` is not a date or
            datetime.
        ValueError: If a required or named column is missing, ``store_acv_col`` is given without a ``store_id``
            column, or ``transaction_date`` is timezone-aware.

    Examples:
        >>> from openretailscience.experimental.metrics.baseline_metrics import BaselineMetrics
        >>> on_offer = transactions["transaction_date"].dt.month == 12
        >>> priced = transactions.assign(unit_discount=(0.2 * transactions["unit_spend"]).where(on_offer, 0.0))
        >>> metrics = BaselineMetrics(priced, group_col="product", category_col="category")
        >>> biggest_lifts = metrics.df.nlargest(3, "incremental_sales")
    """

    def __init__(
        self,
        df: pd.DataFrame | ibis.Table,
        *,
        group_col: str | list[str] | None = None,
        category_col: str | None = None,
        store_acv_col: str | None = None,
    ) -> None:
        """Builds the lazy metric query."""
        self.table: ibis.Table
        table = ensure_ibis_table(df)

        group_cols = ensure_columns(table, group_col, "group_col") if group_col is not None else []
        if category_col is not None:
            ensure_single_column(table, category_col, "category_col")
        category_cols = [category_col] if category_col is not None else []
        store_col = get_option("column.store_id")
        if store_acv_col is not None:
            ensure_single_column(table, store_acv_col, "store_acv_col")
            if not table[store_acv_col].type().is_numeric():
                msg = f"store_acv_col must be a numeric column. Got {table[store_acv_col].type()}."
                raise TypeError(msg)
            if store_col not in table.columns:
                msg = f"store_acv_col needs a {store_col} column."
                raise ValueError(msg)
        date_col = get_option("column.transaction_date")
        ensure_data_has_columns(table, [get_option("column.unit_spend"), date_col])
        ensure_tznaive_datetime(table, date_col)

        groups = _per_group(table, group_cols, category_cols, store_acv_col)
        self.table = groups.select(*group_cols, **_outputs(groups))

    @functools.cached_property
    def df(self) -> pd.DataFrame:
        """Returns the materialized metrics.

        Returns:
            pd.DataFrame: One row per group with the group columns and the metric columns.
        """
        return self.table.execute()
