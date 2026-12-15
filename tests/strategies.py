"""Hypothesis strategies shared by the property tests of every module.

Importable from any test module as ``from strategies import ...`` (``tests`` is on pytest's ``pythonpath``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd
from hypothesis import strategies as st

from openretailscience.options import ColumnHelper

if TYPE_CHECKING:
    from hypothesis.strategies import DrawFn

BRAND_COL = "brand_name"
CATEGORY_COL = "category_name"
REGION_COL = "region"
# Assigned by product and store number, so a brand and a category belong to a product and a region to a store.
# Three brands over two categories put Meadow Farm in both.
BRANDS = ["Meadow Farm", "Greenvale", "Hillside"]
CATEGORIES = ["Dairy", "Snacks"]
REGIONS = ["North", "South"]
FIRST_STORE = 101
FIRST_PRODUCT = 501
FIRST_CUSTOMER = 1
FIRST_MONDAY = pd.Timestamp("2025-01-06")
DAYS_PER_WEEK = 7
MAX_SPEND_PENCE = 5_000
MAX_UNITS = 3
# Discount as a share of the undiscounted price. 0.03 is below the 5% that makes a line a price cut.
DISCOUNT_SHARES = [0.0, 0.0, 0.0, 0.03, 0.1, 0.25]
# The ``ColumnHelper`` column a line is missing, when the strategy draws NULLs.
COMPLETE = "complete"
NULLABLE_COLUMNS = ["transaction_date", "store_id", "unit_spend", "unit_qty", "unit_discount"]
MISSING_FIELDS = [COMPLETE] * 6 + NULLABLE_COLUMNS
# Enough lines that most stores sell most products in several weeks.
HISTORY_MIN_LINES = 30
HISTORY_MAX_LINES = 60


@st.composite
def transactions(
    draw: DrawFn,
    *,
    min_lines: int = 1,
    max_lines: int = 40,
    max_stores: int = 4,
    max_products: int = 5,
    max_customers: int = 4,
    max_weeks: int = 8,
    returns: bool = False,
    nulls: bool = False,
) -> pd.DataFrame:
    """Draws retail transaction lines with the standard columns and brand, category and region attributes.

    Args:
        draw (DrawFn): Supplied by Hypothesis.
        min_lines (int, optional): Fewest lines to draw. Raise it for a property that needs each store and product
            to have several weeks of history. Defaults to 1.
        max_lines (int, optional): Most lines to draw. Defaults to 40.
        max_stores (int, optional): Number of stores lines are spread over. Defaults to 4.
        max_products (int, optional): Number of products. Defaults to 5.
        max_customers (int, optional): Number of customers. Defaults to 4.
        max_weeks (int, optional): Number of consecutive weeks. Defaults to 8.
        returns (bool, optional): Whether a line may be a return, with negative spend, quantity and discount.
            Defaults to False.
        nulls (bool, optional): Whether a line may have a NULL date, store, spend, quantity or discount. Defaults to
            False.

    Returns:
        pd.DataFrame: One row per line with ``transaction_date``, ``customer_id``, ``store_id``, ``product_id``,
            ``unit_spend``, ``unit_quantity``, ``unit_discount`` and the ``BRAND_COL``, ``CATEGORY_COL`` and
            ``REGION_COL`` columns. When ``nulls``, ``store_id`` is a nullable ``Int64``, ``unit_quantity`` a float, and
            a line with no store has no region.
    """
    cols = ColumnHelper()
    line = st.tuples(
        st.integers(0, max_weeks * DAYS_PER_WEEK - 1),
        st.integers(0, max_customers - 1),
        st.integers(0, max_stores - 1),
        st.integers(0, max_products - 1),
        st.integers(1, MAX_SPEND_PENCE),
        st.integers(1, MAX_UNITS),
        st.sampled_from(DISCOUNT_SHARES),
        st.booleans() if returns else st.just(value=False),
        st.sampled_from(MISSING_FIELDS) if nulls else st.just(COMPLETE),
    )
    lines = pd.DataFrame(
        draw(st.lists(line, min_size=min_lines, max_size=max_lines)),
        columns=["day", "customer", "store", "product", "pence", "units", "discount_share", "is_return", "missing"],
    )
    sign = lines["is_return"].map({True: -1, False: 1})
    spend = lines["pence"] / 100
    discount = (spend * lines["discount_share"] / (1 - lines["discount_share"])).round(2)
    df = pd.DataFrame(
        {
            cols.transaction_date: FIRST_MONDAY + pd.to_timedelta(lines["day"], unit="D"),
            cols.customer_id: FIRST_CUSTOMER + lines["customer"],
            cols.store_id: FIRST_STORE + lines["store"],
            cols.product_id: FIRST_PRODUCT + lines["product"],
            BRAND_COL: (lines["product"] % len(BRANDS)).map(dict(enumerate(BRANDS))),
            CATEGORY_COL: (lines["product"] % len(CATEGORIES)).map(dict(enumerate(CATEGORIES))),
            REGION_COL: (lines["store"] % len(REGIONS)).map(dict(enumerate(REGIONS))),
            cols.unit_spend: sign * spend,
            cols.unit_qty: sign * lines["units"],
            cols.unit_discount: sign * discount,
        },
    )
    if not nulls:
        return df
    df[cols.store_id] = df[cols.store_id].astype("Int64")
    df[cols.unit_qty] = df[cols.unit_qty].astype(float)
    for attribute in NULLABLE_COLUMNS:
        column = getattr(cols, attribute)
        df[column] = df[column].mask(lines["missing"] == attribute)
    df[REGION_COL] = df[REGION_COL].mask(df[cols.store_id].isna())
    return df


def long_histories(*, returns: bool = False, nulls: bool = False) -> st.SearchStrategy[pd.DataFrame]:
    """Draws ``transactions`` with enough lines for a property that needs several weeks of each store and product.

    Args:
        returns (bool, optional): Whether a line may be a return. Defaults to False.
        nulls (bool, optional): Whether a line may have a NULL date, store, spend, quantity or discount. Defaults to
            False.

    Returns:
        st.SearchStrategy[pd.DataFrame]: The ``transactions`` strategy with ``HISTORY_MIN_LINES`` to
            ``HISTORY_MAX_LINES`` lines.
    """
    return transactions(min_lines=HISTORY_MIN_LINES, max_lines=HISTORY_MAX_LINES, returns=returns, nulls=nulls)
