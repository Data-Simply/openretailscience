"""Base and incremental sales metrics from one read of the transactions table."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

from openretailscience.core.validation import (
    ensure_columns,
    ensure_columns_within,
    ensure_data_has_columns,
    ensure_ibis_table,
    ensure_numeric_column,
    ensure_single_column,
    ensure_tznaive_datetime,
)
from openretailscience.experimental.metrics._base_sales import (
    BASE,
    BASE_UNITS,
    EXPECTED,
    PROMOTED,
    UNITS,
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
from openretailscience.experimental.metrics.base import ACV_PER_MM, is_price_cut, periods_between
from openretailscience.options import get_option

if TYPE_CHECKING:
    import ibis
    import ibis.expr.types as ir
    import pandas as pd

_PRICE_CUT = "__orsm_price_cut__"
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
_STORE_SALES = "__orsm_store_sales__"
_STORE_BASE = "__orsm_store_base__"


def _cells(table: ibis.Table, keys: list[str], store_acv_col: str | None, has_base: bool) -> ibis.Table:
    """Aggregates to cells per ``keys`` and week, with their price-cut flag and markdown when ``has_base``."""
    quantity_col = get_option("column.unit_quantity")
    store_col = get_option("column.store_id")
    aggs = {}
    if quantity_col in table.columns:
        aggs[NET_QUANTITY] = table[quantity_col].sum().cast("float64")
    if has_base:
        if quantity_col in table.columns:
            # Strict: a line with no quantity leaves its cell's units unknown, whichever group the line falls in.
            aggs[UNITS] = strict_sum(table[quantity_col]).cast("float64")
        discount = table[get_option("column.unit_discount")]
        price_cut = is_price_cut(table[get_option("column.unit_spend")], discount)
        aggs[_PRICE_CUT] = (price_cut & (discount > 0)).ifelse(1, 0).max()
        marked_down = price_cut
        if store_col in table.columns:
            marked_down &= table[store_col].notnull()  # noqa: PD004 (ibis API)
        aggs[_DISCOUNT] = discount.sum(where=marked_down).cast("float64")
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
    if STORE_ACV in stores.columns:
        weight = stores[STORE_ACV].max().over(group_by=store_col)
    else:
        store_spend = stores[SPEND].sum().over(group_by=store_col)
        # A store whose returns outweigh its sales carries no weight rather than a negative one.
        weight = (store_spend > 0).ifelse(store_spend, 0)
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
    geography_cols: list[str],
    store_acv_col: str | None,
) -> ibis.Table:
    """Rolls the cells up to one row per group with every total the output columns need."""
    store_col = get_option("column.store_id")
    has_base = get_option("column.unit_discount") in table.columns and get_option("column.product_id") in table.columns
    series = series_keys(table, category_cols)
    cells = _cells(table, unique([*group_cols, *series]), store_acv_col, has_base)
    plain, strict = [SPEND], []
    if NET_QUANTITY in cells.columns:
        plain.append(NET_QUANTITY)
    if has_base:
        cells = estimate(cells, series, category_cols, [_PRICE_CUT])
        promoted = cells[PROMOTED] == 1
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

    if store_col in table.columns:
        cells = _store_weights(cells, group_cols, category_cols, plain, strict)
        stored = cells[store_col].notnull()  # noqa: PD004 (ibis API)
        cells = cells.mutate(**{_STORE_SALES: stored.ifelse(cells[SPEND], 0.0)})
        plain += [_WEEKLY_WEIGHT, _PERIOD_WEIGHT, _STORE_SALES]
        if has_base:
            cells = cells.mutate(**{_STORE_BASE: stored.ifelse(cells[BASE], 0.0)})
            strict.append(_STORE_BASE)
    group_categories = _rollup(cells, unique([*group_cols, *category_cols]), plain, strict)
    if has_base:
        incremental = group_categories[SPEND] - group_categories[BASE]
        totals_within = [*category_cols, *geography_cols]
        group_categories = group_categories.mutate(
            **{
                _CATEGORY_SALES: group_categories[SPEND].sum().over(group_by=totals_within),
                _CATEGORY_BASE: strict_sum(group_categories[BASE], group_by=totals_within),
                _CATEGORY_INCREMENTAL: strict_sum(incremental, group_by=totals_within),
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
        promoted_incremental = groups[_PROMOTED_SALES] - promoted_base
        outputs |= {
            "base_sales": base,
            "incremental_sales": incremental,
            "baseline_sales": groups[EXPECTED],
            "normal_sales": base,
            "bump_sales": incremental,
            "pct_baseline_sales_to_total_sales": groups[EXPECTED] / sales.nullif(0),
            "pct_incremental_sales_to_total_sales": incremental / sales.nullif(0),
            "pct_increase_in_sales": promoted_incremental / promoted_base.nullif(0),
            "pct_promoted_sales_incremental": promoted_incremental / groups[_PROMOTED_SALES].nullif(0),
            "incremental_sales_per_markdown_spend": incremental / groups[_DISCOUNT].nullif(0),
            "base_sales_share_of_category_base": base / groups[_CATEGORY_BASE].nullif(0),
            "incremental_sales_share_of_category_incremental": incremental / groups[_CATEGORY_INCREMENTAL].nullif(0),
            "base_sales_share_of_total_category": base / groups[_CATEGORY_SALES].nullif(0),
            "incremental_sales_share_of_category_volume": incremental / groups[_CATEGORY_SALES].nullif(0),
        }
    if BASE_UNITS in groups.columns:
        span = periods_between(groups[_PERIOD_START].min().over(), groups[_PERIOD_END].max().over(), WEEK_UNIT)
        outputs["avg_weekly_base_volume"] = groups[BASE_UNITS] / (span + 1)
    if _WEEKLY_WEIGHT in groups.columns:
        weekly_mm = (groups[_WEEKLY_WEIGHT] / ACV_PER_MM).nullif(0)
        store_sales = groups[_STORE_SALES]
        outputs["avg_weekly_sales_per_mm_acv"] = store_sales / weekly_mm
        if has_base:
            store_base = groups[_STORE_BASE]
            outputs |= {
                "base_sales_per_mm_acv": store_base / (groups[_PERIOD_WEIGHT] / ACV_PER_MM).nullif(0),
                "avg_weekly_base_sales_per_mm_acv": store_base / weekly_mm,
                "avg_weekly_incremental_sales_per_mm_acv": (store_sales - store_base) / weekly_mm,
            }
    return outputs


class BaselineMetrics:
    """Base, incremental and baseline sales per group, estimated per store, item and week inside one query.

    A series is one ``product_id`` in one store, within ``category_col`` when given; a series-week is one series in
    one week. The estimate is made per series-week and group columns only decide how results are summed: when a
    group column varies inside a series-week, each of its groups takes a share of the series-week's estimates by
    spend (base units by units), or an equal share when the series-week's spend is zero. Base and incremental sales
    therefore add up across any grouping, provided no group is NaN.

    A series-week is promoted when any of its lines has a positive ``unit_discount`` of at least 5% of its
    undiscounted price (``unit_discount / (unit_spend + unit_discount)``). Feature and display flags are not used.
    A promoted series-week takes ``level x index`` as its base; every other series-week keeps its actual sales.

    A week is known when the store's net sales in the category are above zero (net sales of anything without
    ``category_col``; all stores together without ``store_id``). The level is the series' unpromoted sales, each
    week deflated by its index, over its open weeks: the known weeks from its first series-week in a known week to
    its last, less the promoted ones. A known week with no row for the series counts as zero sales; a week that is
    not known is left out, at the ends of the series as well as inside it. The index is a week's unpromoted sales
    over the summed mean unpromoted sales of the series behind them, within the category, and 1 in a week where
    either is not above zero. A series with no open week borrows the level pooled over the same product and
    category in every store; without ``store_id`` there is nothing to pool and its base is NaN. A NaN base makes its
    group NaN in every column built on base, never a partial sum.

    Rows with a NULL ``transaction_date`` or ``unit_spend`` are dropped first. With ``store_id``, rows with a NULL
    store count toward ``sales`` only: they are never promoted, their base and baseline are their actual sales, and
    they are left out of the markdown and of the per-million columns. ``table`` (ibis, lazy) and ``df`` (pandas)
    have the ``group_col`` columns as ordinary columns, in no particular order; NULL group values form their own
    group. Shares are 0-1 proportions; a zero denominator gives NaN.

    Output columns, with the inputs each needs beyond ``unit_spend`` and ``transaction_date``:

    - ``sales``: sum of spend.
    - ``unit_discount`` and ``product_id`` add:

      - ``base_sales``: actual sales of unpromoted series-weeks plus ``level x index`` of promoted ones.
      - ``incremental_sales``: ``sales - base_sales``.
      - ``baseline_sales``: expected sales without promotion, ``level x index`` in every series-week plus the level
        in each week counted as zero sales; the base in a week that is not known.
      - ``normal_sales`` and ``bump_sales``: currently computed the same way as ``base_sales`` and
        ``incremental_sales``.
      - ``pct_baseline_sales_to_total_sales``, ``pct_incremental_sales_to_total_sales``: over the group's sales.
      - ``pct_increase_in_sales``: (sales - base) / base of promoted series-weeks.
      - ``pct_promoted_sales_incremental``: (sales - base) / sales of promoted series-weeks.
      - ``incremental_sales_per_markdown_spend``: incremental sales over the ``unit_discount`` of every line at
        least 5% off, a return of one netting its discount off.
      - ``base_sales_share_of_category_base``, ``incremental_sales_share_of_category_incremental``: over the same
        column summed across groups; NaN when any group in that sum is NaN.
      - ``base_sales_share_of_total_category``, ``incremental_sales_share_of_category_volume``: over total sales.

      With ``category_col`` these totals are the category's, and with ``geography_cols`` the geography's; a group
      selling in several categories divides by the sum of their totals.

    - ``unit_discount``, ``product_id`` and ``unit_quantity`` add ``avg_weekly_base_volume``: base units (actual on
      unpromoted series-weeks, the unit level x index capped at actual units on promoted ones) over the calendar
      weeks from the input's first week to its last. NaN when a line of the group, or of a promoted series-week
      the group shares, has no quantity.
    - ``store_id`` adds ``avg_weekly_sales_per_mm_acv``: sales over the summed weekly weight of the stores selling
      the group that week, per 1,000,000. With the base columns it also adds ``avg_weekly_base_sales_per_mm_acv``
      and ``avg_weekly_incremental_sales_per_mm_acv`` on that divisor, and ``base_sales_per_mm_acv``: base sales
      over the weight of the stores selling the group over the period, per 1,000,000. A store's weight is its
      ``store_acv_col`` value, or its spend over the input. A store sells a group when the group's net
      ``unit_quantity`` there (net spend where no quantity is recorded) is above zero.

    Args:
        df (pd.DataFrame | ibis.Table): Transaction data.
        group_col (str | list[str] | None, optional): Column(s) to group by. Defaults to None for one total row.
        category_col (str | None, optional): Category column bounding the series, the weekly index and the category
            totals. Defaults to None for the whole input.
        geography_cols (str | list[str] | None, optional): ``group_col`` column(s) holding the group's geography,
            within which the share-of-category columns take their totals. Defaults to None for every geography.
        store_acv_col (str | None, optional): Numeric column holding each store's weight, the same on every row of
            a store. Needs ``store_id``. Defaults to None, for the store's spend.

    Raises:
        TypeError: If ``df`` is not a pandas DataFrame or an ibis Table, ``group_col`` or ``geography_cols`` is not a
            str or list of str, ``category_col`` or ``store_acv_col`` is not a single column name, ``store_acv_col``
            is not numeric, or ``transaction_date`` is not a date or datetime.
        ValueError: If a required or named column is missing, a ``geography_cols`` column is not in ``group_col``,
            ``store_acv_col`` is given without a ``store_id`` column, or ``transaction_date`` is timezone-aware.

    Examples:
        >>> from openretailscience.experimental.metrics.baseline_metrics import BaselineMetrics
        >>> on_offer = transactions["transaction_date"].dt.month == 12
        >>> priced = transactions.assign(
        ...     product_id=transactions["product"],
        ...     unit_discount=(0.2 * transactions["unit_spend"]).where(on_offer, 0.0),
        ... )
        >>> metrics = BaselineMetrics(priced, group_col="product", category_col="category")
        >>> biggest_lifts = metrics.df.nlargest(3, "incremental_sales")
    """

    def __init__(
        self,
        df: pd.DataFrame | ibis.Table,
        *,
        group_col: str | list[str] | None = None,
        category_col: str | None = None,
        geography_cols: str | list[str] | None = None,
        store_acv_col: str | None = None,
    ) -> None:
        """Builds the lazy metric query."""
        self.table: ibis.Table
        table = ensure_ibis_table(df)

        group_cols = ensure_columns(table, group_col, "group_col") if group_col is not None else []
        geography = ensure_columns(table, geography_cols, "geography_cols") if geography_cols is not None else []
        ensure_columns_within(geography, group_cols, "geography_cols", "group_col")
        if category_col is not None:
            ensure_single_column(table, category_col, "category_col")
        category_cols = [category_col] if category_col is not None else []
        store_col = get_option("column.store_id")
        if store_acv_col is not None:
            ensure_single_column(table, store_acv_col, "store_acv_col")
            ensure_numeric_column(table, store_acv_col, "store_acv_col")
            if store_col not in table.columns:
                msg = f"store_acv_col needs a {store_col} column."
                raise ValueError(msg)
        date_col = get_option("column.transaction_date")
        ensure_data_has_columns(table, [get_option("column.unit_spend"), date_col])
        ensure_tznaive_datetime(table, date_col)

        groups = _per_group(table, group_cols, category_cols, geography, store_acv_col)
        self.table = groups.select(*group_cols, **_outputs(groups))

    @functools.cached_property
    def df(self) -> pd.DataFrame:
        """Returns the materialized metrics.

        Returns:
            pd.DataFrame: One row per group with the group columns and the metric columns.
        """
        return self.table.execute()
