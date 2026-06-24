"""Sales and pricing metrics that are ratios of per-group sums, from one read of the transactions table."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

from openretailscience.core.validation import ensure_columns, ensure_data_has_columns, ensure_ibis_table
from openretailscience.options import get_option

if TYPE_CHECKING:
    import ibis
    import pandas as pd

OUTPUT_COLS = [
    "sales",
    "sales_share_of_category",
    "items_moved",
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
    - ``sales_share_of_category`` (spend): group sales over the sales of all groups, a 0-1 proportion.
      The input is taken to be one category, so scope it to the category before calling.
    - ``items_moved`` (quantity): sum of ``unit_quantity``.
    - ``avg_price`` (spend, quantity): ``sum(unit_spend) / sum(unit_quantity)``.
    - ``markdown_spend`` (discount): sum of ``unit_discount``.
    - ``weighted_avg_pct_price_cut`` and ``weighted_avg_pct_price_reduction`` (spend, discount): currently computed
      the same way, ``sum(unit_discount) / sum(unit_spend + unit_discount)`` over promoted lines
      (``unit_discount > 0``), a 0-1 proportion.
    - ``weighted_avg_base_price`` (spend, quantity, discount): ``sum(unit_spend + unit_discount) /
      sum(unit_quantity)``, the price per unit before discounts.

    Every column is float64 whatever the spend and discount types, except ``items_moved``, which keeps the
    quantity's type.

    NULL spend, quantity and discount values are skipped by the sums, and a NULL discount counts as no discount.
    In the price cut and reduction a NULL spend counts as 0; in the base price a NULL-spend line adds nothing to
    the numerator, its discount included, but its units still count. A ratio whose denominator is zero is NaN. A
    NULL group value is its own group.

    To measure a subset of rows (a period, a set of stores), filter the table before passing it in.

    ``table`` is the lazy ibis result; ``df`` executes it.

    Args:
        df (pd.DataFrame | ibis.Table): Transaction data with ``unit_spend`` and optionally ``unit_quantity``
            and ``unit_discount`` (per-line discount, 0 when not promoted).
        group_col (str | list[str] | None, optional): Column(s) to group by. Defaults to None for a single
            total row.

    Raises:
        TypeError: If df is not a pandas DataFrame or an Ibis Table, or group_col is not a str or list of str.
        ValueError: If ``unit_spend`` or a ``group_col`` column is missing from the data.

    Examples:
        >>> from openretailscience.experimental.metrics.sales_metrics import SalesMetrics
        >>> brand_metrics = SalesMetrics(transactions, group_col="brand").df
        >>> top_brands = brand_metrics.nlargest(5, "sales_share_of_category")
    """

    def __init__(
        self,
        df: pd.DataFrame | ibis.Table,
        *,
        group_col: str | list[str] | None = None,
    ) -> None:
        """Initializes the sales metrics calculation."""
        self.table: ibis.Table
        table = ensure_ibis_table(df)

        spend_col = get_option("column.unit_spend")
        qty_col = get_option("column.unit_quantity")
        discount_col = get_option("column.unit_discount")
        group_cols = ensure_columns(table, group_col, "group_col") if group_col is not None else []
        ensure_data_has_columns(table, [spend_col])

        has_qty = qty_col in table.columns
        has_discount = discount_col in table.columns

        # Money sums are cast to float64: on Spark and Snowflake a DECIMAL ratio keeps about 6 decimal places.
        spend = table[spend_col]
        sales = spend.sum().cast("float64")
        aggs = {"sales": sales}
        if has_qty:
            qty_total = table[qty_col].sum()
            aggs["items_moved"] = qty_total
            aggs["avg_price"] = sales / qty_total.nullif(0)
        if has_discount:
            discount = table[discount_col].coalesce(0)
            promoted = discount > 0
            pct_price_reduction = discount.sum(where=promoted).cast("float64") / (spend.coalesce(0) + discount).sum(
                where=promoted
            ).cast("float64").nullif(0)
            aggs["markdown_spend"] = discount.sum().cast("float64")
            aggs["weighted_avg_pct_price_cut"] = pct_price_reduction
            aggs["weighted_avg_pct_price_reduction"] = pct_price_reduction
        if has_qty and has_discount:
            # Spend is not coalesced here, unlike the price cut: a NULL-spend line drops out of the numerator only.
            aggs["weighted_avg_base_price"] = (spend + discount).sum().cast("float64") / qty_total.nullif(0)

        grouped = table.group_by(group_cols) if len(group_cols) > 0 else table
        totals = grouped.aggregate(**aggs)
        totals = totals.mutate(sales_share_of_category=totals.sales / totals.sales.sum().over().nullif(0))
        self.table = totals.select(*group_cols, *[col for col in OUTPUT_COLS if col in totals.columns])

    @functools.cached_property
    def df(self) -> pd.DataFrame:
        """Returns the materialized pandas DataFrame of the metrics.

        Returns:
            pd.DataFrame: One row per group with the group columns and the metric columns.
        """
        return self.table.execute()
