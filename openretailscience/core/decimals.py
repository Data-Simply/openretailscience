"""Decimal handling shared by the analysis classes."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

    import ibis

_MEDIAN_FUNCS = ("median", "approx_median")


def decimals_to_float(table: ibis.Table, keys: list[str]) -> ibis.Table:
    """Cast the decimal measures of an aggregated table to float64.

    - Call it after the last sum, window totals included: only decimals sum exactly, so that refunds cancel to 0.
    - Cast the numerator of any division before the call: some databases divide decimals to about 6 decimal places.
    - Call it before ``execute``, where ibis rounds a decimal mean to its column's scale: 3.24 units to 3.

    Args:
        table (ibis.Table): The aggregated table.
        keys (list[str]): Columns to leave as they are: a float can't tell large decimal IDs apart.

    Returns:
        ibis.Table: The table with its decimal measures as float64.
    """
    casts = {col: "float64" for col, dtype in table.schema().items() if dtype.is_decimal() and col not in keys}
    return table.cast(casts) if len(casts) > 0 else table


def get_aggregation(column: ibis.Column, func: str) -> Callable[..., ibis.Scalar]:
    """Look up an aggregation by name, for analyses where the caller picks it.

    DuckDB rounds the median of a decimal column to the column's scale, so 5.5 units becomes 5. A median therefore
    reads the column as float64; every other aggregation reads the decimals, which sum exactly.

    Args:
        column (ibis.Column): The column to aggregate.
        func (str): An aggregation name that ``ensure_agg_func`` accepts for the column.

    Returns:
        Callable[..., ibis.Scalar]: The column's aggregation method.
    """
    if func in _MEDIAN_FUNCS and column.type().is_decimal():
        column = column.cast("float64")
    return getattr(column, func)
