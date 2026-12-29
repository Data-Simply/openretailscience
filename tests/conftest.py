"""Suite-wide test configuration: matplotlib's default style, the Hypothesis profiles and shared fixtures."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import ibis
import matplotlib as mpl
import numpy as np
import pandas as pd
import pytest
from hypothesis import settings

from openretailscience.options import ColumnHelper, option_context

if TYPE_CHECKING:
    from collections.abc import Iterator

# Ignore any machine-wide matplotlibrc, whose fonts and dpi change the label sizes the plot tests measure.
mpl.rcdefaults()

# Examples per property. A property usually runs a query per example, so the local count keeps the pre-commit run
# short; CI can afford more.
DEV_EXAMPLES = 10
CI_EXAMPLES = 50

UNKNOWN_CUSTOMER_ID = -1
GUEST_SALES_LINES = 300
GUEST_SHARE = 0.3

# No deadline: the first query of a run pays for backend start-up. The ci profile extends Hypothesis's built-in one,
# which derandomizes, suppresses the too_slow health check and disables the example database. A derandomized test's
# examples change only with its source or its strategies, so --hypothesis-profile=ci reproduces a CI failure locally.
settings.register_profile("dev", max_examples=DEV_EXAMPLES, deadline=None)
settings.register_profile("ci", settings.get_profile("ci"), max_examples=CI_EXAMPLES)
settings.load_profile("ci" if os.environ.get("CI") else "dev")


@pytest.fixture(scope="session")
def float_transactions() -> ibis.Table:
    """Six months of transactions for 40 customers, with spend, cost and weighed quantity stored as floats."""
    cols = ColumnHelper()
    rng = np.random.default_rng(42)
    transaction_id = np.sort(rng.integers(1, 250, 500))
    transaction_date = pd.Timestamp("2025-01-01") + pd.to_timedelta(transaction_id * 180 // 250, "D")
    quantity = rng.integers(250, 4000, 500) / 1000
    spend = np.round(quantity * rng.uniform(1, 20, 500), 2)
    return ibis.memtable(
        pd.DataFrame(
            {
                cols.customer_id: transaction_id * 7 % 40 + 1,
                cols.transaction_id: transaction_id,
                cols.transaction_date: transaction_date,
                "category_name": rng.choice(["Dairy", "Bakery", "Produce"], 500),
                "quarter": np.where(transaction_date < pd.Timestamp("2025-04-01"), "2025Q1", "2025Q2"),
                cols.unit_spend: spend,
                cols.unit_cost: np.round(spend * 0.6123, 4),
                cols.unit_qty: quantity,
            },
        ),
    )


@pytest.fixture(scope="session")
def decimal_transactions(float_transactions: ibis.Table) -> ibis.Table:
    """``float_transactions`` with spend, cost and quantity stored as decimals of different scales."""
    cols = ColumnHelper()
    return float_transactions.cast(
        {cols.unit_spend: "decimal(18, 2)", cols.unit_cost: "decimal(18, 4)", cols.unit_qty: "decimal(10, 3)"},
    )


@pytest.fixture(
    params=[
        pytest.param(([pd.NA], None), id="null_ids_option_off"),
        pytest.param(([pd.NA], ibis.null()), id="null_ids"),
        pytest.param(([UNKNOWN_CUSTOMER_ID], UNKNOWN_CUSTOMER_ID), id="sentinel_ids"),
        pytest.param(([UNKNOWN_CUSTOMER_ID, pd.NA], UNKNOWN_CUSTOMER_ID), id="sentinel_and_null_ids"),
    ]
)
def guest_sales(request: pytest.FixtureRequest) -> Iterator[tuple[pd.DataFrame, pd.DataFrame]]:
    """A year of sales with guests in them, and the same sales without the guests' rows.

    ``data.unknown_customer_value`` is set to match each param's way of marking guests for the whole test. The last
    sale is a guest's, months after any other, so an analysis that lets guests set the end of the data differs too.
    """
    guest_ids, unknown_customer_value = request.param
    cols = ColumnHelper()
    rng = np.random.default_rng(1)
    dates = pd.Timestamp("2025-01-01") + pd.to_timedelta(np.sort(rng.integers(0, 365, GUEST_SALES_LINES)), unit="D")
    dates = dates[:-1].append(pd.DatetimeIndex(["2026-06-01"]))
    sales = pd.DataFrame(
        {
            cols.customer_id: pd.array(rng.integers(1, 26, GUEST_SALES_LINES), dtype="Int64"),
            cols.transaction_id: np.arange(GUEST_SALES_LINES) + 10_001,
            cols.transaction_date: dates,
            cols.store_id: rng.choice([101, 102], GUEST_SALES_LINES),
            cols.unit_spend: rng.uniform(1, 50, GUEST_SALES_LINES).round(2),
            "product_name": rng.choice(["Milk", "Bread", "Tofu", "Steak", "Coffee"], GUEST_SALES_LINES),
            "period_name": np.where(dates < "2025-07-01", "H1", "H2"),
        }
    )
    is_guest = rng.random(GUEST_SALES_LINES) < GUEST_SHARE
    is_guest[-1] = True
    with_guests = sales.copy()
    with_guests.loc[is_guest, cols.customer_id] = pd.array(
        np.resize(np.array(guest_ids, dtype=object), is_guest.sum()), dtype="Int64"
    )
    with option_context("data.unknown_customer_value", unknown_customer_value):
        yield with_guests, sales[~is_guest].reset_index(drop=True)
