"""Suite-wide test configuration: matplotlib's default style, the Hypothesis profiles and shared transactions."""

import os

import ibis
import matplotlib as mpl
import numpy as np
import pandas as pd
import pytest
from hypothesis import settings

from openretailscience.options import ColumnHelper

# Ignore any machine-wide matplotlibrc, whose fonts and dpi change the label sizes the plot tests measure.
mpl.rcdefaults()

# Examples per property. A property usually runs a query per example, so the local count keeps the pre-commit run
# short; CI can afford more.
DEV_EXAMPLES = 10
CI_EXAMPLES = 50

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
