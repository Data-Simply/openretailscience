"""Store-level distribution and velocity metrics from one read of the transactions table."""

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
    ensure_single_column,
)
from openretailscience.experimental.metrics._distribution import (
    CATEGORY_STORE,
    POINTS_SCALE,
    SPEND,
    STORE_ACV,
    first_in,
    selling,
    unique,
    weighted_cells,
)
from openretailscience.experimental.metrics.base import ACV_PER_MM
from openretailscience.options import ColumnHelper, get_option

if TYPE_CHECKING:
    import pandas as pd

PER_THOUSAND = 1_000

_CATEGORY_VALUE_STORE = "__orsm_category_value_store__"
_CATEGORY_TOTAL = "__orsm_category_total__"
_SELLS = "__orsm_sells__"
_STORE_FIRST = "__orsm_store_first__"
_GROUP_STORE_FIRST = "__orsm_group_store_first__"
_STORES = "__orsm_stores__"
_ALL_STORES = "__orsm_all_stores__"
_STORE_WEIGHTS = "__orsm_store_weights__"
_SELLING_WEIGHT = "__orsm_selling_weight__"
_CWD_NUM = "__orsm_cwd_num__"
_CWD_DEN = "__orsm_cwd_den__"
_CATEGORY_VALUE_SELLING = "__orsm_category_value_selling__"
_SALES = "__orsm_sales__"
_KNOWN_SALES = "__orsm_known_sales__"
_KNOWN_STORES = "__orsm_known_stores__"
_TOTAL_ACV = "__orsm_total_acv__"
_PCT_ACV = "__orsm_pct_acv__"
# Counts and selling-store sums: with no store selling (or no rows at all) they are 0, not NULL.
_ZERO_WHEN_EMPTY = (_STORES, _STORE_FIRST, _SELLING_WEIGHT, _CWD_NUM)


def _flagged_cells(
    df: ibis.Table,
    group_cols: list[str],
    category_cols: list[str],
    category_value: str | float | None,
    geography_cols: list[str],
    store_acv_col: str | None,
) -> ibis.Table:
    """Aggregates to group x category x store cells with weights and the first-of flags the group sums need."""
    store_col = get_option("column.store_id")
    cell_keys = unique([*group_cols, *category_cols, store_col])
    group_store = unique([*group_cols, store_col])
    cells = weighted_cells(df, cell_keys, store_col, get_option("column.unit_spend"), category_cols, store_acv_col)
    cells = cells.mutate(**{_SELLS: selling(cells, cell_keys, group_store, store_col)})
    has_store = cells[store_col].notnull()  # noqa: PD004 (ibis API)
    columns = {
        _STORE_FIRST: first_in(cell_keys, unique([*geography_cols, store_col]), has_store),
        _GROUP_STORE_FIRST: first_in(cell_keys, group_store, cells[_SELLS] == 1),
    }
    if category_value is not None:
        in_category = cells[category_cols[0]] == category_value
        columns[_CATEGORY_VALUE_STORE] = cells[SPEND].sum(where=in_category).over(group_by=store_col)
    return cells.mutate(**columns)


def _per_group(
    cells: ibis.Table,
    group_cols: list[str],
    category_cols: list[str],
    geography_cols: list[str],
) -> ibis.Table:
    """Sums the cells to one row per group and attaches the all-store totals of the group's geography."""
    store_col = get_option("column.store_id")
    has_store = _[store_col].notnull()  # noqa: PD004 (ibis API)
    # Mid rows are one per (group, category), the level at which each category total enters a group once.
    mid_keys = unique([*group_cols, *category_cols])
    mid_aggs = {
        _SALES: _[SPEND].sum(),
        _STORES: _[_GROUP_STORE_FIRST].sum(),
        _STORE_FIRST: _[_STORE_FIRST].sum(),
        _STORE_WEIGHTS: _[STORE_ACV].sum(where=_[_STORE_FIRST] == 1),
        _SELLING_WEIGHT: _[STORE_ACV].sum(where=_[_GROUP_STORE_FIRST] == 1),
    }
    if len(category_cols) > 0:
        mid_aggs[_CWD_NUM] = _[CATEGORY_STORE].sum(where=_[_SELLS] == 1)
    if _CATEGORY_VALUE_STORE in cells.columns:
        mid_aggs[_CATEGORY_VALUE_SELLING] = _[_CATEGORY_VALUE_STORE].sum(where=_[_GROUP_STORE_FIRST] == 1)
    group_aggs = {name: _[name].sum().fill_null(0) if name in _ZERO_WHEN_EMPTY else _[name].sum() for name in mid_aggs}
    if len(category_cols) > 0:
        mid_aggs[_KNOWN_SALES] = _[SPEND].sum(where=has_store)
        mid_aggs[_KNOWN_STORES] = _[store_col].count()
    mid = (cells.group_by(mid_keys) if len(mid_keys) > 0 else cells).aggregate(**mid_aggs)

    if len(category_cols) > 0:
        category_total = mid[_KNOWN_SALES].sum().over(group_by=[*geography_cols, *category_cols])
        mid = mid.mutate(**{_CATEGORY_TOTAL: category_total})
        # A category enters the group's denominator only through the group's rows at known stores.
        group_aggs[_CWD_DEN] = _[_CATEGORY_TOTAL].sum(where=_[_KNOWN_STORES] > 0)
    per_group = (mid.group_by(group_cols) if len(group_cols) > 0 else mid).aggregate(**group_aggs)

    per_group = per_group.mutate(
        **{
            _TOTAL_ACV: per_group[_STORE_WEIGHTS].sum().over(group_by=geography_cols),
            _ALL_STORES: per_group[_STORE_FIRST].sum().over(group_by=geography_cols),
        },
    )
    return per_group.mutate(**{_PCT_ACV: _[_SELLING_WEIGHT] / _[_TOTAL_ACV].nullif(0)})


def _outputs(*, has_category: bool, has_category_value: bool) -> dict[str, ibis.Deferred]:
    """Returns the output columns, in order, as expressions over the per-group totals."""
    sales, stores, pct_acv = _[_SALES], _[_STORES], _[_PCT_ACV]
    stores_pct_col = ColumnHelper.join_options("column.agg.store_id", "column.suffix.percent")
    # Snowflake divides two integers to 6 decimal places.
    store_count = stores.cast("float64")
    outputs = {
        "sales": sales,
        get_option("column.agg.store_id"): stores,
        stores_pct_col: store_count / _[_ALL_STORES].nullif(0),
    }
    outputs["selling_store_weight"] = _[_SELLING_WEIGHT] / ACV_PER_MM
    outputs["total_acv"] = _[_TOTAL_ACV] / ACV_PER_MM
    outputs["pct_acv"] = pct_acv
    pct_cwd = _[_CWD_NUM] / _[_CWD_DEN].nullif(0)
    if has_category:
        outputs["pct_cwd"] = pct_cwd
    outputs["avg_sales_per_store_selling"] = sales / stores.nullif(0)
    outputs["sales_per_mm_acv"] = (sales / _[_SELLING_WEIGHT].nullif(0)) * ACV_PER_MM
    outputs["sales_per_point_acv_distribution"] = sales / (pct_acv * POINTS_SCALE).nullif(0)
    if has_category:
        outputs["sales_per_point_cwd"] = sales / (pct_cwd * POINTS_SCALE).nullif(0)
    outputs["added_sales_if_100pct_dist"] = (sales / pct_acv.nullif(0)) * (1 - pct_acv)
    if has_category_value:
        outputs["sales_per_1k_category_sales"] = (sales / _[_CATEGORY_VALUE_SELLING].nullif(0)) * PER_THOUSAND
    return outputs


class StoreDistributionMetrics:
    """Distribution and velocity metrics per group, from which stores sell the group.

    One query reads the transactions once. ``table`` (ibis, lazy) and ``df`` (pandas) have the ``group_col`` columns
    as ordinary columns, in no particular order. NULL group values form their own group.

    A store sells a group when the group's net ``unit_quantity`` in that store is above zero, or its net spend when
    the table has no ``unit_quantity`` column, so a store with only returns or zero-value lines for the group does not
    sell it and adding ``unit_quantity`` can change every distribution column. A store's weight is its
    ``store_acv_col`` value; without one it is the store's spend across the whole input, so ``total_acv`` and
    ``selling_store_weight`` depend on the length of the input. Store counts, ``total_acv`` and category totals cover
    every store in the input, or with ``geography_cols`` every store in the group's geography, so filtering the
    table first shrinks them. Shares are 0-1 proportions.

    Output columns, with the inputs each needs beyond the required ``unit_spend`` and ``store_id``:

    - ``sales``: sum of spend.
    - ``stores`` (``column.agg.store_id``): distinct stores selling the group.
    - ``stores_pct``: ``stores`` over all stores.
    - ``selling_store_weight``: weight of the stores selling the group, in millions.
    - ``total_acv``: weight of all stores, in millions.
    - ``pct_acv``: ``selling_store_weight / total_acv``.
    - ``pct_cwd`` (needs ``category_col``): each selling store weighted by its spend in the categories where it has a
      row of the group, over the total spend of the group's categories. For a group spanning several categories this
      can be lower than category-weighted distribution, which weights a selling store by its spend in all of them.
    - ``avg_sales_per_store_selling``: ``sales / stores``.
    - ``sales_per_mm_acv``: ``sales / selling_store_weight``, sales per million of the selling stores' weight.
    - ``sales_per_point_acv_distribution``: ``sales`` per point (0-100) of ``pct_acv``.
    - ``sales_per_point_cwd`` (needs ``category_col``): ``sales`` per point (0-100) of ``pct_cwd``.
    - ``added_sales_if_100pct_dist``: ``(sales / pct_acv) * (1 - pct_acv)``, the sales added at full distribution
      at today's velocity.
    - ``sales_per_1k_category_sales`` (needs ``category_col`` and ``category_value``): ``sales`` per 1,000 of
      ``category_value`` spend in the selling stores.

    Rows with a NULL ``store_id`` count toward ``sales`` only: no store count, store weight, category total or per-1K
    denominator includes them, and a category the group has only at NULL stores is not one of its categories. A
    group no store sells has zero distribution. A zero or NULL denominator gives NaN.

    Args:
        df (pd.DataFrame | ibis.Table): Transaction data. Filter it first to restrict every column to a subset.
        group_col (str | list[str] | None, optional): Column(s) defining the group measured, e.g. ``"brand_name"``
            or ``["brand_name", "product_id"]``. May include the store or category column. Defaults to None for one
            total row.
        category_col (str | None, optional): Category column for the CWD and per-1K columns. Defaults to None.
        category_value (str | float | None, optional): The category for ``sales_per_1k_category_sales``. Needs
            ``category_col``. Defaults to None.
        geography_cols (str | list[str] | None, optional): ``group_col`` column(s) holding the group's geography,
            e.g. ``"region"``. Defaults to None for the whole input.
        store_acv_col (str | None, optional): Column holding each store's yearly ACV, the same on every row of a
            store. Defaults to None.

    Raises:
        TypeError: If ``df`` is not a pandas DataFrame or an ibis Table, or ``category_col`` or ``store_acv_col`` is
            not a string.
        ValueError: If a required column or a named column is missing, a ``geography_cols`` column is not in
            ``group_col``, or ``category_value`` is given without ``category_col``.

    Examples:
        >>> from openretailscience.experimental.metrics.store_distribution import StoreDistributionMetrics
        >>> metrics = StoreDistributionMetrics(
        ...     transactions, group_col="brand", category_col="category", category_value="Dairy"
        ... )
        >>> laggards = metrics.df.sort_values("pct_acv").head(5)
    """

    def __init__(
        self,
        df: pd.DataFrame | ibis.Table,
        *,
        group_col: str | list[str] | None = None,
        category_col: str | None = None,
        category_value: str | float | None = None,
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
        if category_value is not None and len(category_cols) == 0:
            raise ValueError("category_value requires category_col.")
        if store_acv_col is not None:
            ensure_single_column(df, store_acv_col, "store_acv_col")
        ensure_data_has_columns(df, [get_option("column.unit_spend"), get_option("column.store_id")])

        cells = _flagged_cells(df, group_cols, category_cols, category_value, geo_cols, store_acv_col)
        per_group = _per_group(cells, group_cols, category_cols, geo_cols)
        outputs = _outputs(has_category=len(category_cols) > 0, has_category_value=category_value is not None)
        self.table = per_group.select(*group_cols, **outputs)

    @functools.cached_property
    def df(self) -> pd.DataFrame:
        """Returns the materialized metrics.

        Returns:
            pd.DataFrame: One row per group with the group columns and the metric columns.
        """
        return self.table.execute()
