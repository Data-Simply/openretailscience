"""Constants and line rules shared by the metric classes."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import ibis.expr.types as ir

ACV_PER_MM = 1_000_000
# A line counts as price-reduced only when its discount is at least this share of its undiscounted price.
MIN_PRICE_REDUCTION = 0.05
# Slack on that comparison: 0.15 / 3.00 is a hair under 0.05 in binary floats.
PRICE_REDUCTION_TOLERANCE = 1e-9
DAYS_PER_WEEK = 7
MONTHS_PER_YEAR = 12
MONTHS_PER_PERIOD = {"month": 1, "quarter": 3, "year": MONTHS_PER_YEAR}


def is_price_cut(spend: ir.NumericValue, discount: ir.NumericValue) -> ir.BooleanValue:
    """Tests whether a line's discount is at least ``MIN_PRICE_REDUCTION``, and at most all, of its undiscounted price.

    Also true for the return of such a line, whose spend and discount are both negative, so summing the discount
    over these lines nets a return off. A discount beyond the undiscounted price means that price and the spend
    have opposite signs, which is no price cut. NULL when spend or discount is NULL.

    Args:
        spend (ir.NumericValue): The line's spend after discount.
        discount (ir.NumericValue): The line's discount.

    Returns:
        ir.BooleanValue: Whether the line is a price cut or the return of one.
    """
    # Cast first: on Spark and Snowflake a DECIMAL ratio keeps about 6 decimal places.
    share = discount.cast("float64") / (spend + discount).cast("float64").nullif(0)
    return (share >= MIN_PRICE_REDUCTION - PRICE_REDUCTION_TOLERANCE) & (share <= 1 + PRICE_REDUCTION_TOLERANCE)


def periods_between(start: ir.TemporalValue, end: ir.TemporalValue, period: str) -> ir.IntegerValue:
    """Counts the whole periods from ``start`` to ``end``.

    Built from a difference in days and from calendar parts: Oracle has no date difference in any other unit.

    Args:
        start (ir.TemporalValue): The earlier date or timestamp, truncated to ``period``.
        end (ir.TemporalValue): The later date or timestamp, truncated to ``period``.
        period (str): ``"day"``, ``"week"``, ``"month"``, ``"quarter"`` or ``"year"``.

    Returns:
        ir.IntegerValue: The number of periods, NULL when either value is NULL.
    """
    if period in MONTHS_PER_PERIOD:
        months = (end.year() - start.year()) * MONTHS_PER_YEAR + end.month() - start.month()
        return months // MONTHS_PER_PERIOD[period]
    days = end.cast("date").delta(start.cast("date"), unit="day")
    if period == "week":
        return days // DAYS_PER_WEEK
    if period == "day":
        return days
    msg = f"Unhandled period: {period!r}"
    raise ValueError(msg)
