"""Constants and line rules shared by the metric classes."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import ibis.expr.types as ir

ACV_PER_MM = 1_000_000
# A line counts as price-reduced only when its discount is at least this share of its undiscounted price.
MIN_PRICE_REDUCTION = 0.05


def is_price_cut(spend: ir.NumericValue, discount: ir.NumericValue) -> ir.BooleanValue:
    """Tests whether a line's discount is at least ``MIN_PRICE_REDUCTION`` of its undiscounted price.

    NULL when spend or discount is NULL, so such a line is in neither side of a filtered sum.

    Args:
        spend (ir.NumericValue): The line's spend after discount.
        discount (ir.NumericValue): The line's discount.

    Returns:
        ir.BooleanValue: Whether the line is a price cut.
    """
    # Cast first: on Spark and Snowflake a DECIMAL ratio keeps about 6 decimal places.
    share = discount.cast("float64") / (spend + discount).cast("float64").nullif(0)
    # A returned line has a negative discount over a negative price, which is a positive share.
    return (discount > 0) & (share >= MIN_PRICE_REDUCTION)
