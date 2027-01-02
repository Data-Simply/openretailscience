"""Customer purchase-frequency analysis from transaction data.

`PurchasesPerCustomer` (distinct purchase counts), `DaysBetweenPurchases` (mean gap
between a customer's purchase days), and `TransactionChurn` (retained/churned per
purchase-day ordinal).
"""

from __future__ import annotations

import datetime as dt
import functools
import operator
from typing import TYPE_CHECKING

import ibis

from openretailscience.core.validation import (
    ensure_data_has_columns,
    ensure_ibis_table,
    ensure_integer,
    ensure_number,
    ensure_positive,
    ensure_tznaive_datetime,
    ensure_unit_interval,
    ensure_value_choice,
    identified_customer_flag,
)
from openretailscience.options import ColumnHelper

if TYPE_CHECKING:
    import pandas as pd

_COMPARISONS = {
    "less_than": operator.lt,
    "less_than_equal_to": operator.le,
    "equal_to": operator.eq,
    "not_equal_to": operator.ne,
    "greater_than": operator.gt,
    "greater_than_equal_to": operator.ge,
}


def _distinct_customer_days(data: ibis.Table, customer_id_col: str, transaction_date_col: str) -> ibis.Table:
    """Project to (customer_id, transaction_day) and dedupe.

    The day-level dedup defines a "purchase day" for this module — same-day transactions
    collapse to a single purchase day. Both DaysBetweenPurchases and TransactionChurn walk
    the customer history one row per purchase day. Column names are passed in (resolved
    once by the caller) so this stays a pure function of its arguments.

    Args:
        data (ibis.Table): Transaction-level data.
        customer_id_col (str): Resolved name of the customer id column.
        transaction_date_col (str): Resolved name of the transaction date column.

    Returns:
        ibis.Table: One row per (customer, purchase day).
    """
    return data.select(
        data[customer_id_col],
        transaction_day=data[transaction_date_col].truncate("D"),
    ).distinct()


class PurchasesPerCustomer:
    """Computes the number of distinct purchases per customer.

    A purchase is a distinct ``transaction_id`` (counts, not rows or days), unlike the
    day-based siblings.

    Rows with a null customer ID, or the ``data.unknown_customer_value`` ID when that option is set, are left out.

    Attributes:
        table (ibis.Table): One row per customer with columns ``customer_id``
            and ``purchase_count``.
        df (pd.DataFrame): Materialized view of ``table``, sorted by ``customer_id``.
            Lazily computed on first access.

    Examples:
        >>> from openretailscience.analysis import PurchasesPerCustomer
        >>> ppc = PurchasesPerCustomer(data=transactions)
        >>> ppc.purchases_percentile(0.5)
        2.0
    """

    def __init__(self, data: pd.DataFrame | ibis.Table) -> None:
        """Initialize the PurchasesPerCustomer class.

        Args:
            data (pd.DataFrame | ibis.Table): Transaction data containing the
                ``customer_id`` and ``transaction_id`` columns.

        Raises:
            ValueError: If the required columns are missing.
            TypeError: If ``data`` is not a pandas DataFrame or an Ibis Table, or the
                ``data.unknown_customer_value`` option can't be compared with customer_id.
        """
        cols = ColumnHelper()
        data = ensure_ibis_table(data)
        ensure_data_has_columns(data, [cols.customer_id, cols.transaction_id])

        data = data.filter(identified_customer_flag(data))

        self._customer_id_col = cols.customer_id
        self.table = data.group_by(cols.customer_id).aggregate(
            purchase_count=data[cols.transaction_id].nunique(),
        )

    @functools.cached_property
    def df(self) -> pd.DataFrame:
        """Materialized purchase counts, sorted by customer_id."""
        return self.table.order_by(self._customer_id_col).execute()

    def purchases_percentile(self, percentile: float = 0.5) -> float:
        """Return the purchase count at the given percentile across customers.

        Args:
            percentile (float): Percentile in [0, 1]. Defaults to 0.5 (median).

        Returns:
            float: The purchase count at that percentile, using linear interpolation,
                or NaN if there are no customers.

        Raises:
            TypeError: If ``percentile`` is not a number.
            ValueError: If ``percentile`` is outside [0, 1].
        """
        ensure_unit_interval(percentile, "percentile")
        return float(self.df["purchase_count"].quantile(percentile))

    def find_purchase_percentile(
        self,
        number_of_purchases: float,
        comparison: str = "less_than_equal_to",
    ) -> float:
        """Return the share of customers whose purchase count matches a comparison.

        Args:
            number_of_purchases (float): Threshold to compare against. Typically an integer count,
                but fractional values are compared directly against the integer purchase counts
                (e.g. ``<= 2.5`` is equivalent to ``<= 2``).
            comparison (str): One of ``less_than``, ``less_than_equal_to``,
                ``equal_to``, ``not_equal_to``, ``greater_than``,
                ``greater_than_equal_to``. Defaults to ``less_than_equal_to``.
                Matching is case-insensitive.

        Returns:
            float: Fraction of customers satisfying the comparison, or NaN if there
                are no customers.

        Raises:
            TypeError: If ``number_of_purchases`` is not a number, or ``comparison`` is not a string.
            ValueError: If ``comparison`` is not a recognized operator name.
        """
        ensure_number(number_of_purchases, "number_of_purchases")
        op = _COMPARISONS[ensure_value_choice(comparison, _COMPARISONS, "comparison")]
        counts = self.df["purchase_count"]
        # mean of the boolean mask is the matching share; on an empty frame it is NaN.
        return float(op(counts, number_of_purchases).mean())


class DaysBetweenPurchases:
    """Computes the average number of days between purchases per customer.

    "Purchases" here means purchase days: same-day transactions count once. Customers with
    a single purchase day are excluded.

    Rows with a null customer ID, or the ``data.unknown_customer_value`` ID when that option is set, are left out.

    Attributes:
        table (ibis.Table): One row per customer with columns ``customer_id``
            and ``avg_days_between_purchases``.
        df (pd.DataFrame): Materialized view of ``table``, sorted by ``customer_id``.
            Lazily computed on first access.

    Examples:
        >>> from openretailscience.analysis import DaysBetweenPurchases
        >>> dbp = DaysBetweenPurchases(data=transactions)
        >>> dbp.purchases_percentile(0.5)
        120.25
    """

    def __init__(self, data: pd.DataFrame | ibis.Table) -> None:
        """Initialize the DaysBetweenPurchases class.

        Args:
            data (pd.DataFrame | ibis.Table): Transaction data containing the
                ``customer_id`` and ``transaction_date`` columns.

        Raises:
            ValueError: If the required columns are missing, or transaction_date is timezone-aware.
            TypeError: If ``data`` is not a pandas DataFrame or an Ibis Table, transaction_date
                is not a date/datetime type, or the ``data.unknown_customer_value`` option can't be
                compared with customer_id.
        """
        cols = ColumnHelper()
        data = ensure_ibis_table(data)
        ensure_data_has_columns(data, [cols.customer_id, cols.transaction_date])
        ensure_tznaive_datetime(data, cols.transaction_date)
        data = data.filter(identified_customer_flag(data))

        self._customer_id_col = cols.customer_id
        self.table = self._calculate(data, cols.customer_id, cols.transaction_date)

    @functools.cached_property
    def df(self) -> pd.DataFrame:
        """Materialized per-customer mean gaps, sorted by customer_id."""
        return self.table.order_by(self._customer_id_col).execute()

    @staticmethod
    def _calculate(data: ibis.Table, customer_id_col: str, transaction_date_col: str) -> ibis.Table:
        """Compute each customer's mean gap (in days) between consecutive purchase days.

        Args:
            data (ibis.Table): Transaction-level data.
            customer_id_col (str): Resolved name of the customer id column.
            transaction_date_col (str): Resolved name of the transaction date column.

        Returns:
            ibis.Table: One row per customer with ``avg_days_between_purchases``;
                single-purchase-day customers are excluded.
        """
        per_customer_day = _distinct_customer_days(data, customer_id_col, transaction_date_col)
        window = ibis.window(
            group_by=per_customer_day[customer_id_col],
            order_by=per_customer_day.transaction_day,
        )
        with_gap = per_customer_day.mutate(
            gap_days=per_customer_day.transaction_day.delta(
                per_customer_day.transaction_day.lag(1).over(window),
                unit="day",
            ),
        )
        filtered = with_gap.filter(with_gap.gap_days.notnull())  # noqa: PD004 (ibis API, not pandas)
        return filtered.group_by(customer_id_col).aggregate(
            avg_days_between_purchases=filtered.gap_days.mean(),
        )

    def purchases_percentile(self, percentile: float = 0.5) -> float:
        """Return the average inter-purchase gap (in days) at the given percentile.

        Args:
            percentile (float): Percentile in [0, 1]. Defaults to 0.5 (median).

        Returns:
            float: The average gap at that percentile, using linear interpolation,
                or NaN if there are no customers.

        Raises:
            TypeError: If ``percentile`` is not a number.
            ValueError: If ``percentile`` is outside [0, 1].
        """
        ensure_unit_interval(percentile, "percentile")
        return float(self.df["avg_days_between_purchases"].quantile(percentile))


class TransactionChurn:
    """Computes the churn rate per purchase-day ordinal.

    ``transaction_number`` N (1-based) is a customer's N-th distinct purchase day; same-day
    transactions count once. Row N covers customers whose N-th purchase day is more than
    ``churn_period`` days before the latest purchase day in the data; later ones have not had
    ``churn_period`` days to be followed up. Of those, ``churned`` made no later purchase and ``retained`` did;
    ``churned_pct`` = churned / (churned + retained), a fraction.

    Rows with a null customer ID, or the ``data.unknown_customer_value`` ID when that option is set, are left out.

    Construction runs one query for the customer count and latest purchase day; ``table``
    stays lazy.

    Attributes:
        table (ibis.Table): Per-``transaction_number`` ``retained``,
            ``churned``, and ``churned_pct`` columns.
        df (pd.DataFrame): Materialized view of ``table``, sorted by
            ``transaction_number``. Lazily computed on first access.
        n_unique_customers (int): Distinct identified customers in the input data.

    Examples:
        >>> from openretailscience.analysis import TransactionChurn
        >>> churn = TransactionChurn(data=transactions, churn_period=90)
        >>> churn.df
           transaction_number  retained  churned  churned_pct
        0                   1        77       29     0.273585
        1                   2        42       28     0.400000
        ...
    """

    def __init__(self, data: pd.DataFrame | ibis.Table, churn_period: int) -> None:
        """Initialize the TransactionChurn class.

        Args:
            data (pd.DataFrame | ibis.Table): Transaction data containing the
                ``customer_id`` and ``transaction_date`` columns.
            churn_period (int): Whole number of days of inactivity after which a
                customer is considered churned. Must be a positive integer.

        Raises:
            ValueError: If the required columns are missing, transaction_date is
                timezone-aware, or ``churn_period`` is not positive.
            TypeError: If ``data`` is not a pandas DataFrame or an Ibis Table,
                transaction_date is not a date/datetime type, ``churn_period``
                is not an integer, or the ``data.unknown_customer_value`` option can't be compared
                with customer_id.
        """
        cols = ColumnHelper()
        data = ensure_ibis_table(data)
        ensure_data_has_columns(data, [cols.customer_id, cols.transaction_date])
        ensure_tznaive_datetime(data, cols.transaction_date)
        ensure_integer(churn_period, "churn_period")
        ensure_positive(churn_period, "churn_period")

        data = data.filter(identified_customer_flag(data))

        # One round-trip for both scalars the build needs: the distinct customer count
        # and the latest purchase day (which anchors the churn boundary). max(truncate(x))
        # equals truncate(max(x)) since truncation is monotonic.
        stats = data.aggregate(
            n_unique_customers=data[cols.customer_id].nunique(),
            max_day=data[cols.transaction_date].truncate("D").max(),
        ).execute()
        self.n_unique_customers = int(stats["n_unique_customers"].iloc[0])
        # Empty input: max_day is NaT, so churn_boundary is NaT — harmless, because _calculate
        # then operates on zero rows and returns an empty churn table (see the empty-input test).
        churn_boundary = stats["max_day"].iloc[0] - dt.timedelta(days=churn_period)
        self.table = self._calculate(data, cols.customer_id, cols.transaction_date, churn_boundary)

    @functools.cached_property
    def df(self) -> pd.DataFrame:
        """Materialized churn table, sorted by transaction_number."""
        return self.table.order_by("transaction_number").execute()

    @staticmethod
    def _calculate(
        data: ibis.Table,
        customer_id_col: str,
        transaction_date_col: str,
        churn_boundary: dt.date | pd.Timestamp,
    ) -> ibis.Table:
        """Compute retained/churned counts and the churn rate per transaction number.

        Args:
            data (ibis.Table): Transaction-level data.
            customer_id_col (str): Resolved name of the customer id column.
            transaction_date_col (str): Resolved name of the transaction date column.
            churn_boundary (datetime.date | pd.Timestamp): Transactions on or after this day
                are outside the churn window. Pre-computed in ``__init__`` from the latest
                purchase day so this method stays a pure function of its arguments.

        Returns:
            ibis.Table: One row per ``transaction_number`` with ``retained``, ``churned``,
                and ``churned_pct``.
        """
        per_customer_day = _distinct_customer_days(data, customer_id_col, transaction_date_col)
        cust_window = ibis.window(
            group_by=per_customer_day[customer_id_col],
            order_by=per_customer_day.transaction_day,
        )

        # `is_last_transaction` must be computed BEFORE filtering to the churn window:
        # the lead must look at the customer's full history. Filtering first would
        # mark a customer's last in-window transaction as "last" even when they have
        # later transactions outside the window — the opposite of the intended flag.
        annotated = per_customer_day.mutate(
            is_last_transaction=per_customer_day.transaction_day.lead(1).over(cust_window).isnull(),  # noqa: PD003 (ibis API, not pandas)
            transaction_number=ibis.row_number().over(cust_window) + 1,
        )

        in_window = annotated.filter(annotated.transaction_day < churn_boundary)
        grouped = in_window.group_by("transaction_number").aggregate(
            retained=(~in_window.is_last_transaction).cast("int").sum(),
            churned=in_window.is_last_transaction.cast("int").sum(),
        )
        return grouped.mutate(
            churned_pct=grouped.churned / (grouped.churned + grouped.retained),
        )
