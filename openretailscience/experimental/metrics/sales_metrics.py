"""Sales and pricing metrics that are ratios of per-group sums, from one read of the transactions table."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

from openretailscience.core.decimals import decimals_to_float
from openretailscience.core.validation import (
    ensure_columns,
    ensure_columns_within,
    ensure_data_has_columns,
    ensure_ibis_table,
)
from openretailscience.experimental.metrics.base import is_price_cut
from openretailscience.options import get_option

if TYPE_CHECKING:
    import ibis
    import pandas as pd

OUTPUT_COLS = [
    "sales",
    "sales_share_of_category",
    "units",
    "avg_price",
    "markdown_spend",
    "weighted_avg_pct_price_cut",
    "weighted_avg_pct_price_reduction",
    "weighted_avg_base_price",
]


class SalesMetrics:
    """Calculates sales and pricing metrics per group from one aggregate over the transactions.

    Only ``unit_spend`` is required. Each output column is returned when its inputs are present:

    - ``sales`` (spend): sum of ``unit_spend``.
    - ``sales_share_of_category`` (spend): group sales over the sales of all groups, or of the groups in the same
      ``geography_cols`` values, a 0-1 proportion. The input is taken to be one category, so scope it to the
      category before calling.
    - ``units`` (quantity): sum of ``unit_quantity`` over the lines that have a spend.
    - ``avg_price`` (spend, quantity): ``sales / units``. Above the level of one pack size this mixes sizes, so it
      only compares groups with the same pack mix.
    - ``markdown_spend`` (discount): sum of ``unit_discount`` over price-cut lines. A line is a price cut when its
      discount is at least 5%, and no more than all, of ``unit_spend + unit_discount``; the return of one nets
      its discount off.
    - ``weighted_avg_pct_price_cut`` and ``weighted_avg_pct_price_reduction`` (spend, discount): currently computed
      the same way, ``markdown_spend`` over ``unit_spend + unit_discount`` of the price-cut lines, a 0-1 proportion.
      The two differ in which stores and promotions count, which the transactions do not record.
    - ``weighted_avg_base_price`` (spend, quantity, discount): the price per unit before price cuts,
      ``(sales + markdown_spend) / units``.

    Every column is float64 whatever the spend and discount types, except ``units``, which is an integer when the
    quantity is.

    A line with NULL spend counts toward nothing, a line with NULL quantity toward ``sales`` and the discount
    columns only, and a NULL discount counts as 0. A ratio whose denominator is zero is NaN. A NULL group value is
    its own group.

    To measure a subset of rows (a period, a set of stores), filter the table before passing it in.

    ``table`` is the lazy ibis result; ``df`` executes it.

    Args:
        data (pd.DataFrame | ibis.Table): Transaction data with ``unit_spend`` and optionally ``unit_quantity``
            and ``unit_discount`` (per-line discount, 0 when not promoted).
        group_col (str | list[str] | None, optional): Column(s) to group by. Defaults to None for a single
            total row.
        geography_cols (str | list[str] | None, optional): The ``group_col`` column(s) that are places or periods
            rather than products (region, store, week). ``sales_share_of_category`` is then a share within each
            place and period. Defaults to None for a share of the whole input.

    Raises:
        TypeError: If data is not a pandas DataFrame or an Ibis Table, or group_col or geography_cols is not a str
            or list of str.
        ValueError: If ``unit_spend`` or a ``group_col`` column is missing from the data, or a ``geography_cols``
            column is not in ``group_col``.

    Examples:
        >>> from openretailscience.experimental.metrics.sales_metrics import SalesMetrics
        >>> brand_metrics = SalesMetrics(transactions, group_col="brand").df
        >>> top_brands = brand_metrics.nlargest(5, "sales_share_of_category")
    """

    def __init__(
        self,
        data: pd.DataFrame | ibis.Table,
        *,
        group_col: str | list[str] | None = None,
        geography_cols: str | list[str] | None = None,
    ) -> None:
        """Initializes the sales metrics calculation."""
        self.table: ibis.Table
        table = ensure_ibis_table(data)

        spend_col = get_option("column.unit_spend")
        qty_col = get_option("column.unit_quantity")
        discount_col = get_option("column.unit_discount")
        group_cols = ensure_columns(table, group_col, "group_col") if group_col is not None else []
        geography = ensure_columns(table, geography_cols, "geography_cols") if geography_cols is not None else []
        ensure_columns_within(geography, group_cols, "geography_cols", "group_col")
        ensure_data_has_columns(table, [spend_col])

        has_qty = qty_col in table.columns
        has_discount = discount_col in table.columns

        # Money is divided as float64: on Spark and Snowflake a DECIMAL ratio keeps about 6 decimal places.
        spend = table[spend_col]
        aggs = {"sales": spend.sum()}
        if has_qty:
            qty = table[qty_col]
            units = qty.sum(where=spend.notnull())  # noqa: PD004 (ibis API)
            aggs["units"] = units
            aggs["avg_price"] = spend.sum().cast("float64") / units.nullif(0)
        if has_discount:
            discount = table[discount_col].fill_null(0)
            price_cut = is_price_cut(spend, discount)
            markdown = price_cut.ifelse(discount, 0)
            pct_price_reduction = discount.sum(where=price_cut).cast("float64") / (spend + discount).sum(
                where=price_cut
            ).cast("float64").nullif(0)
            aggs["markdown_spend"] = markdown.sum().cast("float64")
            aggs["weighted_avg_pct_price_cut"] = pct_price_reduction
            aggs["weighted_avg_pct_price_reduction"] = pct_price_reduction
        if has_qty and has_discount:
            aggs["weighted_avg_base_price"] = (spend + markdown).sum().cast("float64") / units.nullif(0)

        grouped = table.group_by(group_cols) if len(group_cols) > 0 else table
        totals = grouped.aggregate(**aggs)
        scope_sales = totals.sales.sum().over(group_by=geography)
        sales = totals.sales.cast("float64")
        totals = totals.mutate(sales=sales, sales_share_of_category=sales / scope_sales.nullif(0))
        totals = decimals_to_float(totals, keys=group_cols)
        self.table = totals.select(*group_cols, *[col for col in OUTPUT_COLS if col in totals.columns])

    @functools.cached_property
    def df(self) -> pd.DataFrame:
        """Returns the materialized pandas DataFrame of the metrics.

        Returns:
            pd.DataFrame: One row per group with the group columns and the metric columns.
        """
        return self.table.execute()
