"""Decompose period-over-period revenue change into per-factor contributions.

Revenue = customers x spend per customer = customers x transactions per customer x
spend per transaction, extended with units per transaction x price per unit when
``unit_quantity`` is present (those conditional columns define the ``.df`` output).
With the ``data.unknown_customer_value`` option set, revenue = unknown-customer revenue +
identified revenue; the identified part is decomposed as above, and the unknown and total revenue
as transactions x spend per transaction. ``RevenueTree`` also splits customers into new, repeating and
lapsed, and the change in price per unit into price paid, product mix and new or dropped products.
Provides ``RevenueTree`` (with ``.draw_tree()``) and ``calc_tree_kpis``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import ibis
import numpy as np
import pandas as pd

from openretailscience.core.decimals import decimals_to_float
from openretailscience.core.validation import (
    ensure_columns,
    ensure_data_has_columns,
    ensure_dataframe,
    ensure_ibis_table,
    identified_customer_flag,
    unknown_customer_flag,
)
from openretailscience.options import ColumnHelper, get_option
from openretailscience.plots.styles import graph_utils as gu
from openretailscience.plots.tree_diagram import DetailedTreeNode, TreeGrid

if TYPE_CHECKING:
    from datetime import date

    from matplotlib.axes import Axes

MAX_PERIODS_SHOWN = 10  # period values listed in a "p1_value/p2_value not found" error
MIN_NET_UNITS = 1e-6  # fully refunded float units can sum to a trace such as 5.6e-17 instead of 0


def _contribution_ratio(df: pd.DataFrame, ratio: str, numerator: str, denominator: str) -> tuple[pd.Series, pd.Series]:
    """Return a ratio's (p1, p2) values for the contribution split.

    A 0 / 0 period takes the other period's value, and a ratio that is 0 / 0 in both periods is 0 so its factors
    contribute 0; a non-zero amount over a zero count stays NaN.

    Args:
        df (pd.DataFrame): Frame holding the period-suffixed ratio, numerator and denominator columns.
        ratio (str): Unsuffixed ratio column name.
        numerator (str): Unsuffixed numerator column name.
        denominator (str): Unsuffixed denominator column name.

    Returns:
        tuple[pd.Series, pd.Series]: The period 1 and period 2 ratio values.
    """
    p1, p2 = get_option("column.suffix.period_1"), get_option("column.suffix.period_2")
    empty_p1 = (df[f"{numerator}_{p1}"] == 0) & (df[f"{denominator}_{p1}"] == 0)
    empty_p2 = (df[f"{numerator}_{p2}"] == 0) & (df[f"{denominator}_{p2}"] == 0)
    both_empty = empty_p1 & empty_p2
    ratio_p1, ratio_p2 = df[f"{ratio}_{p1}"], df[f"{ratio}_{p2}"]
    return ratio_p1.mask(empty_p1, ratio_p2).mask(both_empty, 0), ratio_p2.mask(empty_p2, ratio_p1).mask(both_empty, 0)


def _variant(name: str, variant: str | None) -> str:
    """Return ``name`` with the unknown or total ``variant`` suffix, or unchanged for the identified metrics (None).

    Args:
        name (str): The identified metric's column name.
        variant (str | None): The ``column.suffix.unknown_customer`` or ``column.suffix.total`` suffix, or None.

    Returns:
        str: The variant's column name.
    """
    return name if variant is None else f"{name}_{variant}"


def _in_both(p1_df: pd.DataFrame, p2_df: pd.DataFrame, col: str) -> bool:
    """Return whether both period frames have ``col``.

    Args:
        p1_df (pd.DataFrame): Period 1 aggregates.
        p2_df (pd.DataFrame): Period 2 aggregates.
        col (str): The optional column.

    Returns:
        bool: True if both frames have it, False if neither does.

    Raises:
        ValueError: If only one frame has it.
    """
    in_p1 = col in p1_df.columns
    if in_p1 != (col in p2_df.columns):
        msg = f"p1_df and p2_df must both have {col!r} or neither."
        raise ValueError(msg)
    return in_p1


def _visit_ratio_parts(variant: str | None, has_quantity: bool) -> dict[str, tuple[str, str]]:
    """Return the spend per transaction branch's ``{ratio: (numerator, denominator)}`` columns for one variant.

    Args:
        variant (str | None): The unknown or total suffix, or None for the identified metrics.
        has_quantity (bool): Whether to include units per transaction and price per unit.

    Returns:
        dict[str, tuple[str, str]]: Spend per transaction first, then the units and price ratios.
    """
    cols = ColumnHelper()
    trans, spend, units = (
        _variant(c, variant) for c in (cols.agg.transaction_id, cols.agg.unit_spend, cols.agg.unit_qty)
    )
    parts = {_variant(cols.calc.spend_per_trans, variant): (spend, trans)}
    if has_quantity:
        parts[_variant(cols.calc.units_per_trans, variant)] = (units, trans)
        parts[_variant(cols.calc.price_per_unit, variant)] = (spend, units)
    return parts


def _add_period_metrics(df: pd.DataFrame, counts: list[str], ratio_parts: dict[str, tuple[str, str]]) -> None:
    """Add each ratio's period columns, then the diff and pct_diff of every count and ratio, to ``df`` in place.

    Args:
        df (pd.DataFrame): Frame holding the period-suffixed count columns.
        counts (list[str]): Unsuffixed count columns.
        ratio_parts (dict[str, tuple[str, str]]): ``{ratio: (numerator, denominator)}`` unsuffixed column names.
    """
    p1, p2 = get_option("column.suffix.period_1"), get_option("column.suffix.period_2")
    for ratio, (numerator, denominator) in ratio_parts.items():
        for period in (p1, p2):
            df[f"{ratio}_{period}"] = df[f"{numerator}_{period}"] / df[f"{denominator}_{period}"].replace(0, np.nan)

    diff, pct_diff = get_option("column.suffix.difference"), get_option("column.suffix.percent_difference")
    for col in [*counts, *ratio_parts]:
        df[f"{col}_{diff}"] = df[f"{col}_{p2}"] - df[f"{col}_{p1}"]
        df[f"{col}_{pct_diff}"] = df[f"{col}_{diff}"] / df[f"{col}_{p1}"].replace(0, np.nan)


def _add_spend_per_trans_contribs(
    df: pd.DataFrame,
    variant: str | None,
    has_quantity: bool,
    scale: pd.Series,
) -> pd.Series:
    """Add the contributions of spend per transaction and, with units, of units per transaction and price per unit.

    Args:
        df (pd.DataFrame): Frame holding the variant's period ratio columns.
        variant (str | None): The unknown or total suffix, or None for the identified metrics.
        has_quantity (bool): Whether the units and price ratios are present.
        scale (pd.Series): Product of the midpoints above this branch, which every contribution in it is
            multiplied by: mean transactions per customer x mean customers for the identified metrics, mean
            transactions for the unknown and total ones.

    Returns:
        pd.Series: Midpoint spend per transaction, which its sibling's change is multiplied by.
    """
    contrib = get_option("column.suffix.contribution")
    parts = _visit_ratio_parts(variant, has_quantity)
    spend_per_trans, *quantity_ratios = parts
    a1, a2 = _contribution_ratio(df, spend_per_trans, *parts[spend_per_trans])
    df[f"{spend_per_trans}_{contrib}"] = (a2 - a1) * scale
    if has_quantity:
        units_per_trans, price_per_unit = quantity_ratios
        u1, u2 = _contribution_ratio(df, units_per_trans, *parts[units_per_trans])
        pr1, pr2 = _contribution_ratio(df, price_per_unit, *parts[price_per_unit])
        df[f"{units_per_trans}_{contrib}"] = (u2 - u1) * (pr1 + pr2) / 2 * scale
        df[f"{price_per_unit}_{contrib}"] = (pr2 - pr1) * (u1 + u2) / 2 * scale
    return (a1 + a2) / 2


def _pair_periods(p1_df: pd.DataFrame, p2_df: pd.DataFrame, keys: list[str], columns: list[str]) -> pd.DataFrame:
    """Join the two periods' ``columns`` side by side on ``keys``, suffixed by period, sorted with a NaN group last.

    A group missing from a period gets 0 for that period. With no ``keys``, each frame holds at most one row.

    Args:
        p1_df (pd.DataFrame): Period 1 aggregates.
        p2_df (pd.DataFrame): Period 2 aggregates.
        keys (list[str]): Group columns to pair rows on; empty when ungrouped.
        columns (list[str]): Metric columns to take from each period.

    Returns:
        pd.DataFrame: The ``keys`` columns, then each of ``columns`` suffixed by period.
    """
    p1, p2 = get_option("column.suffix.period_1"), get_option("column.suffix.period_2")
    if len(keys) == 0:
        df = pd.concat(
            [
                p1_df[columns].add_suffix(f"_{p1}").reset_index(drop=True),
                p2_df[columns].add_suffix(f"_{p2}").reset_index(drop=True),
            ],
            axis=1,
        )
    else:
        # The merge puts a categorical NaN group first; sorting puts it last
        df = (
            p1_df[[*keys, *columns]]
            .merge(p2_df[[*keys, *columns]], on=keys, how="outer", suffixes=(f"_{p1}", f"_{p2}"))
            .sort_values(keys, ignore_index=True)
        )
    period_cols = [f"{col}_{period}" for period in (p1, p2) for col in columns]
    df[period_cols] = df[period_cols].fillna(0)
    return df


def calc_tree_kpis(p1_df: pd.DataFrame, p2_df: pd.DataFrame, group_col: str | list[str] | None = None) -> pd.DataFrame:
    """Calculate the revenue-tree KPIs from per-period aggregates.

    Each frame has one row per group with the option-derived columns ``column.agg.customer_id``,
    ``column.agg.transaction_id``, ``column.agg.unit_spend`` and, optionally,
    ``column.agg.unit_quantity``. Rows are paired across periods on ``group_col``, missing
    values included; a group missing from one frame gets 0 counts for that period. Without
    ``group_col``, each frame holds at most one row.

    To split out unknown customers, both frames also carry the transactions, spend and (with units)
    units of unknown-customer rows and of all rows, as ``{column}_unknown`` and ``{column}_total``
    (``column.suffix.unknown_customer`` and ``column.suffix.total``), with the plain columns covering
    identified customers only.

    Output columns are ``{metric}_p1`` / ``_p2`` / ``_diff`` / ``_pct_diff`` (suffixes
    from the ``column.suffix.*`` options) plus ``{metric}_contrib`` contribution
    columns (quantity/price columns present only when units were). ``pct_diff = diff / p1``,
    with p1 = 0 giving NaN. With unknown customers split out, the ``_unknown`` and then the
    ``_total`` transactions, spend, spend per transaction (and units, units per transaction and
    price per unit) follow, each set with its own contributions to its spend.

    Each ``_contrib`` is in spend units: the factor's change times the period midpoints
    of its sibling and of each ancestor's sibling. With C = customers, S = spend per customer,
    T = transactions per customer, A = spend per transaction, U = units per
    transaction, P = price per unit, dX = X_p2 - X_p1 and mX = (X_p1 + X_p2) / 2:

        customers                  dC * mS
        spend_per_customer         dS * mC
        transactions_per_customer  dT * mA * mC
        spend_per_transaction      dA * mT * mC
        units_per_transaction      dU * mP * mT * mC
        price_per_unit             dP * mU * mT * mC

    The unknown and total sets have no customers, so their trees start from transactions, with T
    here the transaction count: ``transactions`` dT * mA, ``spend_per_transaction`` dA * mT, and
    units and price as above without mC.

    Siblings sum exactly to their parent's contribution (the top pair to that set's spend diff)
    and an unchanged factor contributes 0. This is a level-by-level split, not the
    three-factor Shapley value of C x T x A.

    When a count is zero, the ratio inputs (S, T, A, U, P) change:

    - The ``_p1`` / ``_p2`` columns show a ratio over a zero count as NaN.
    - A period with nothing in it (0 / 0, e.g. a group that opened or closed) takes the
      other period's ratio, so that ratio's change is 0 and the group's whole change lands
      on ``customers`` (or ``transactions``). Nothing in either period, e.g. no unknown-customer
      rows, contributes 0.
    - A non-zero amount over a zero count (spend with no units, or, without unknown customers
      split out, spend with no customers because every customer_id is null) can't be split into
      those factors, so the contributions of that ratio, its sibling and every factor below them
      are NaN.

    Args:
        p1_df (pd.DataFrame): Period 1 aggregates, one row per group.
        p2_df (pd.DataFrame): Period 2 aggregates, one row per group.
        group_col (str | list[str] | None): Column(s) identifying the group in both frames.

    Returns:
        pd.DataFrame: One row per group, sorted by group with a missing group last: the
            ``group_col`` columns, then the period, difference, percent-difference, and
            contribution columns described above.

    Raises:
        TypeError: If ``p1_df`` or ``p2_df`` is not a DataFrame.
        ValueError: If a required or ``group_col`` column is missing, a frame repeats a group (or
            has several rows without ``group_col``), or only one frame has ``column.agg.unit_quantity``
            or the unknown-customer spend.

    Examples:
        >>> from openretailscience.analysis import calc_tree_kpis
        >>> p1 = pd.DataFrame({"customers": [120], "transactions": [300], "spend": [4500.0]})
        >>> p2 = pd.DataFrame({"customers": [130], "transactions": [340], "spend": [5200.0]})
        >>> calc_tree_kpis(p1, p2)[["spend_diff", "customers_contrib", "spend_per_customer_contrib"]]
           spend_diff  customers_contrib  spend_per_customer_contrib
        0       700.0              387.5                       312.5
    """
    cols = ColumnHelper()
    required_cols = [cols.agg.customer_id, cols.agg.transaction_id, cols.agg.unit_spend]
    for name, frame in (("p1_df", p1_df), ("p2_df", p2_df)):
        ensure_dataframe(frame, name)
        ensure_data_has_columns(frame, required_cols)
        keys = [] if group_col is None else ensure_columns(frame, group_col, "group_col")
        if len(keys) == 0 and len(frame) > 1:
            msg = f"{name} has {len(frame)} rows; pass group_col to pair rows across periods by group."
            raise ValueError(msg)
        if len(keys) > 0 and frame.duplicated(keys).any():
            msg = f"{name} repeats a group_col value; each group needs at most one row per period."
            raise ValueError(msg)

    has_quantity = _in_both(p1_df, p2_df, cols.agg.unit_qty)
    has_unknown = _in_both(p1_df, p2_df, cols.agg.unit_spend_unknown)
    variants = [get_option("column.suffix.unknown_customer"), get_option("column.suffix.total")] if has_unknown else []
    measures = [cols.agg.transaction_id, cols.agg.unit_spend, *([cols.agg.unit_qty] if has_quantity else [])]
    variant_measures = [_variant(measure, variant) for variant in variants for measure in measures]
    for frame in (p1_df, p2_df):
        ensure_data_has_columns(frame, variant_measures)
    p1, p2 = get_option("column.suffix.period_1"), get_option("column.suffix.period_2")

    df = _pair_periods(p1_df, p2_df, keys, [cols.agg.customer_id, *measures, *variant_measures])

    customer_parts = {
        cols.calc.spend_per_cust: (cols.agg.unit_spend, cols.agg.customer_id),
        cols.calc.trans_per_cust: (cols.agg.transaction_id, cols.agg.customer_id),
    }
    _add_period_metrics(df, [cols.agg.customer_id, *measures], customer_parts | _visit_ratio_parts(None, has_quantity))
    for variant in variants:
        counts = [_variant(measure, variant) for measure in measures]
        _add_period_metrics(df, counts, _visit_ratio_parts(variant, has_quantity))

    cust_mid = (df[cols.agg.customer_id_p1] + df[cols.agg.customer_id_p2]) / 2
    s1, s2 = _contribution_ratio(df, cols.calc.spend_per_cust, *customer_parts[cols.calc.spend_per_cust])
    t1, t2 = _contribution_ratio(df, cols.calc.trans_per_cust, *customer_parts[cols.calc.trans_per_cust])
    df[cols.agg.customer_id_contrib] = df[cols.agg.customer_id_diff] * (s1 + s2) / 2
    df[cols.calc.spend_per_cust_contrib] = (s2 - s1) * cust_mid
    spend_per_trans_mid = _add_spend_per_trans_contribs(df, None, has_quantity, (t1 + t2) / 2 * cust_mid)
    df[cols.calc.trans_per_cust_contrib] = (t2 - t1) * spend_per_trans_mid * cust_mid

    diff, contrib = get_option("column.suffix.difference"), get_option("column.suffix.contribution")
    for variant in variants:
        trans = _variant(cols.agg.transaction_id, variant)
        trans_mid = (df[f"{trans}_{p1}"] + df[f"{trans}_{p2}"]) / 2
        spend_per_trans_mid = _add_spend_per_trans_contribs(df, variant, has_quantity, trans_mid)
        df[f"{trans}_{contrib}"] = df[f"{trans}_{diff}"] * spend_per_trans_mid

    return df[[*keys, *RevenueTree._get_final_col_order(include_quantity=has_quantity, include_unknown=has_unknown)]]


def _label_periods(
    data: ibis.Table, period_col: str, p1_value: str | int | date, p2_value: str | int | date
) -> ibis.Table:
    """Keep the two periods' rows, with ``period_col`` relabelled to the period suffixes.

    Args:
        data (ibis.Table): Transaction data.
        period_col (str): Column name for the period.
        p1_value (str | int | date): Value representing period 1.
        p2_value (str | int | date): Value representing period 2.

    Returns:
        ibis.Table: The two periods' rows.
    """
    p1, p2 = get_option("column.suffix.period_1"), get_option("column.suffix.period_2")
    # Relabel in the backend, whose comparison the filter used: pandas may read the values back as another
    # type (a date column returns Timestamps, which never equal a date)
    return data.filter(data[period_col].isin([p1_value, p2_value])).mutate(
        **{period_col: (ibis._[period_col] == p1_value).ifelse(p1, p2)},
    )


def _join_to_kpis(kpis: pd.DataFrame, extra: ibis.Table, keys: list[str]) -> pd.DataFrame:
    """Run ``extra`` and add its columns to ``kpis``, which has the same groups.

    Args:
        kpis (pd.DataFrame): The ``calc_tree_kpis`` table.
        extra (ibis.Table): One row per group, or a single row when ungrouped.
        keys (list[str]): Group columns; empty when ungrouped.

    Returns:
        pd.DataFrame: ``kpis`` with the ``extra`` columns last.
    """
    extra_df = decimals_to_float(extra, keys=keys).execute()
    if len(keys) == 0:
        return kpis.merge(extra_df, how="cross")
    # A merge on a categorical and a plain column would turn the single group column into a plain one
    return kpis.merge(extra_df.astype({key: kpis[key].dtype for key in keys}), on=keys, how="left")


def _add_customer_split(kpis: pd.DataFrame, data: ibis.Table, period_col: str, keys: list[str]) -> pd.DataFrame:
    """Add the new, repeating and lapsed customers, their spend, and what new and lapsed contribute.

    Args:
        kpis (pd.DataFrame): The ``calc_tree_kpis`` table.
        data (ibis.Table): Transactions from ``_label_periods``.
        period_col (str): Column name for the period.
        keys (list[str]): Group columns; empty when ungrouped.

    Returns:
        pd.DataFrame: ``kpis`` with the customer split's columns last.
    """
    cols = ColumnHelper()
    p1, p2 = get_option("column.suffix.period_1"), get_option("column.suffix.period_2")
    in_p1, in_p2 = data[period_col] == p1, data[period_col] == p2
    customers = data.aggregate(
        by=list(dict.fromkeys([*keys, cols.customer_id])),
        lines_p1=data.count(where=in_p1),
        lines_p2=data.count(where=in_p2),
        spend_p1=data[cols.unit_spend].sum(where=in_p1),
        spend_p2=data[cols.unit_spend].sum(where=in_p2),
    )
    # Unidentified rows are left out here, not filtered, so that a group with no others still gets a row of zeros
    identified = identified_customer_flag(customers)
    new = identified & (customers.lines_p1 == 0)
    lapsed = identified & (customers.lines_p2 == 0)
    repeating = identified & (customers.lines_p1 > 0) & (customers.lines_p2 > 0)
    split = customers.aggregate(
        by=keys,
        **{
            f"{cols.agg.customer_id}_new": customers.count(where=new),
            f"{cols.agg.customer_id}_repeating": customers.count(where=repeating),
            f"{cols.agg.customer_id}_lapsed": customers.count(where=lapsed),
            f"{cols.agg.unit_spend}_new_{p2}": customers.spend_p2.sum(where=new).coalesce(0),
            f"{cols.agg.unit_spend}_repeating_{p1}": customers.spend_p1.sum(where=repeating).coalesce(0),
            f"{cols.agg.unit_spend}_repeating_{p2}": customers.spend_p2.sum(where=repeating).coalesce(0),
            f"{cols.agg.unit_spend}_lapsed_{p1}": customers.spend_p1.sum(where=lapsed).coalesce(0),
        },
    )
    kpis = _join_to_kpis(kpis, split, keys)
    # The weight calc_tree_kpis gives customers, so that new and lapsed sum to its contribution
    s1, s2 = _contribution_ratio(kpis, cols.calc.spend_per_cust, cols.agg.unit_spend, cols.agg.customer_id)
    contrib = get_option("column.suffix.contribution")
    contribs = {
        f"{cols.agg.customer_id}_new_{contrib}": kpis[f"{cols.agg.customer_id}_new"] * (s1 + s2) / 2,
        f"{cols.agg.customer_id}_lapsed_{contrib}": -kpis[f"{cols.agg.customer_id}_lapsed"] * (s1 + s2) / 2,
    }
    return pd.concat([kpis, pd.DataFrame(contribs)], axis=1)


def _agg_products(data: ibis.Table, period_col: str, keys: list[str]) -> ibis.Table:
    """Aggregate each group's units and spend, apart for products with a price in both periods and the rest.

    Args:
        data (ibis.Table): Transactions from ``_label_periods``.
        period_col (str): Column name for the period.
        keys (list[str]): Group columns; empty when ungrouped.

    Returns:
        ibis.Table: One row per group with each period's ``matched_`` and ``unmatched_`` units and spend, and the
            matched units of each period at the other period's prices.
    """
    cols = ColumnHelper()
    in_p1 = data[period_col] == get_option("column.suffix.period_1")
    in_p2 = data[period_col] == get_option("column.suffix.period_2")
    unknown_customer_value = get_option("data.unknown_customer_value")
    if unknown_customer_value is not None:
        identified = ~unknown_customer_flag(data, unknown_customer_value)
        in_p1, in_p2 = in_p1 & identified, in_p2 & identified
    products = data.aggregate(
        by=list(dict.fromkeys([*keys, cols.product_id])),
        units_p1=data[cols.unit_qty].sum(where=in_p1).coalesce(0),
        units_p2=data[cols.unit_qty].sum(where=in_p2).coalesce(0),
        spend_p1=data[cols.unit_spend].sum(where=in_p1).coalesce(0),
        spend_p2=data[cols.unit_spend].sum(where=in_p2).coalesce(0),
    )
    # Lines with no product ID can be different products, so their average price says nothing about a price change
    matched = (
        products[cols.product_id].notnull()  # noqa: PD004 (ibis API, not pandas)
        & (products.units_p1 > MIN_NET_UNITS)
        & (products.units_p2 > MIN_NET_UNITS)
    )
    price_p1 = products.spend_p1.cast("float64") / products.units_p1.nullif(0)
    price_p2 = products.spend_p2.cast("float64") / products.units_p2.nullif(0)
    measures = ("units_p1", "units_p2", "spend_p1", "spend_p2")
    return products.aggregate(
        by=keys,
        **{f"matched_{name}": products[name].sum(where=matched).coalesce(0) for name in measures},
        **{f"unmatched_{name}": products[name].sum(where=~matched).coalesce(0) for name in measures},
        units_p1_at_p2_prices=(products.units_p1 * price_p2).sum(where=matched).coalesce(0),
        units_p2_at_p1_prices=(products.units_p2 * price_p1).sum(where=matched).coalesce(0),
    )


def _add_price_split(kpis: pd.DataFrame, data: ibis.Table, period_col: str, keys: list[str]) -> pd.DataFrame:
    """Add the parts of the change in price per unit: price paid, product mix, and new or dropped products.

    With w = a product's share of units, p = its price, P = price per unit, and d and m the difference and midpoint
    of the two periods, the products sold in both add dp * mw to price paid and (mp - mP) * dw to mix, and each other
    product adds (p - mP) * dw to new or dropped. The shares sum to 1 in each period, so the three sum to dP.

    Args:
        kpis (pd.DataFrame): The ``calc_tree_kpis`` table, with units.
        data (ibis.Table): Transactions from ``_label_periods``.
        period_col (str): Column name for the period.
        keys (list[str]): Group columns; empty when ungrouped.

    Returns:
        pd.DataFrame: ``kpis`` with the price split's columns last.
    """
    cols = ColumnHelper()
    p1, p2 = get_option("column.suffix.period_1"), get_option("column.suffix.period_2")
    diff, contrib = get_option("column.suffix.difference"), get_option("column.suffix.contribution")
    df = _join_to_kpis(kpis, _agg_products(data, period_col, keys), keys)

    units_p1, units_p2 = (
        df[col].where(df[col].abs() > MIN_NET_UNITS) for col in (cols.agg.unit_qty_p1, cols.agg.unit_qty_p2)
    )
    price_mid = (df[cols.calc.price_per_unit_p1] + df[cols.calc.price_per_unit_p2]) / 2
    # Units at each period's prices, with the product shares averaged over the two periods
    matched_price_p1 = (df["matched_spend_p1"] / units_p1 + df["units_p2_at_p1_prices"] / units_p2) / 2
    matched_price_p2 = (df["units_p1_at_p2_prices"] / units_p1 + df["matched_spend_p2"] / units_p2) / 2
    matched_diff, unmatched_diff = (
        df[f"{part}_spend_p2"] / units_p2
        - df[f"{part}_spend_p1"] / units_p1
        - price_mid * (df[f"{part}_units_p2"] / units_p2 - df[f"{part}_units_p1"] / units_p1)
        for part in ("matched", "unmatched")
    )
    price_paid_diff = matched_price_p2 - matched_price_p1

    # The weight calc_tree_kpis gives price per unit, so that the parts sum to its contribution
    u1, u2 = _contribution_ratio(df, cols.calc.units_per_trans, cols.agg.unit_qty, cols.agg.transaction_id)
    t1, t2 = _contribution_ratio(df, cols.calc.trans_per_cust, cols.agg.transaction_id, cols.agg.customer_id)
    weight = (u1 + u2) / 2 * (t1 + t2) / 2 * (df[cols.agg.customer_id_p1] + df[cols.agg.customer_id_p2]) / 2
    # Spend without units has no price, so neither price per unit nor its parts get a contribution
    weight = weight.where(df[cols.calc.price_per_unit_contrib].notna())
    nothing_sold = ((df[cols.agg.unit_spend_p1] == 0) & (df[cols.agg.unit_qty_p1] == 0)) | (
        (df[cols.agg.unit_spend_p2] == 0) & (df[cols.agg.unit_qty_p2] == 0)
    )

    split = {}
    for part, part_diff in (
        ("price_paid", price_paid_diff),
        ("product_mix", matched_diff - price_paid_diff),
        ("product_new_dropped", unmatched_diff),
    ):
        split[f"{part}_{diff}"] = part_diff
        if part == "price_paid":
            pct_diff = get_option("column.suffix.percent_difference")
            split[f"{part}_{pct_diff}"] = part_diff / matched_price_p1.replace(0, np.nan)
        split[f"{part}_{contrib}"] = part_diff.mask(nothing_sold, 0) * weight
    matched_pct = f"matched_{cols.agg.unit_spend}_{get_option('column.suffix.percent')}"
    split[f"{matched_pct}_{p1}"] = df["matched_spend_p1"] / df[cols.agg.unit_spend_p1].replace(0, np.nan)
    split[f"{matched_pct}_{p2}"] = df["matched_spend_p2"] / df[cols.agg.unit_spend_p2].replace(0, np.nan)
    return pd.concat([kpis, pd.DataFrame(split)], axis=1)


class RevenueTree:
    """Period-over-period revenue decomposition with per-factor contributions.

    ``df`` (pandas) has one row per group, or a single row when ungrouped. A group
    missing from one period has 0 customers, transactions and spend for it. Columns are the
    ``group_col`` columns (Categorical for a single one), then ``{metric}_p1`` / ``_p2`` /
    ``_diff`` / ``_pct_diff`` for ``customers``, ``transactions``, ``spend``,
    ``spend_per_customer``, ``transactions_per_customer`` and ``spend_per_transaction`` (plus
    ``units``, ``units_per_transaction`` and ``price_per_unit`` with quantity data), and
    ``{metric}_contrib`` for the tree's factors. ``_pct_diff`` is a fraction (0.1 = +10%). See
    `calc_tree_kpis` for the formulas. ``draw_tree()`` renders one row as a diagram.

    Two splits follow the tree's columns:

    - Customers by the periods they bought in: ``customers_new`` (only p2), ``customers_repeating`` (both) and
      ``customers_lapsed`` (only p1), with ``spend_new_p2``, ``spend_repeating_p1`` / ``_p2`` and
      ``spend_lapsed_p1``. ``customers_new_contrib`` and ``customers_lapsed_contrib`` sum to
      ``customers_contrib``: they value each customer at the average spend per customer, not at the spend in those
      columns, which leave out spend with a null customer_id. New means no purchase in p1, not a first purchase
      ever. With ``group_col``, a customer who moved group is lapsed in one and new in the other.
    - With quantity and product_id data, the change in price per unit, as ``_diff`` and ``_contrib`` columns that sum
      to those of ``price_per_unit``: ``price_paid`` (what each product sold in both periods cost after discounts),
      ``product_mix`` (buying more of some of them and less of others) and ``product_new_dropped`` (products sold in
      only one period). ``price_paid_pct_diff`` is the price change on the products sold in both, and
      ``matched_spend_pct_p1`` / ``_p2`` the share of each period's spend it covers. A relaunch under a new
      product_id counts as new, not as a price change. Where prices differ by store, point the
      ``column.product_id`` option at a column combining store and product, or a shift between stores reads as
      price paid.

    With the ``data.unknown_customer_value`` option set, the plain metrics cover identified
    customers only (null IDs count as unknown), and ``_unknown`` and ``_total`` sets of the
    transaction, spend and unit metrics follow.

    Examples:
        >>> from openretailscience.analysis import RevenueTree
        >>> tree = RevenueTree(data=transactions, period_col="period", p1_value="2025Q1", p2_value="2025Q2")
        >>> ax = tree.draw_tree(value_labels=("Q2 2025", "Q1 2025"))
        >>> churn = tree.df[["customers_new", "customers_repeating", "customers_lapsed"]]
    """

    def __init__(
        self,
        data: pd.DataFrame | ibis.Table,
        period_col: str,
        p1_value: str | int | date,
        p2_value: str | int | date,
        group_col: str | list[str] | None = None,
    ) -> None:
        """Initialize the Revenue Tree and compute the KPI table immediately.

        If the input contains the option-derived ``column.unit_quantity`` column,
        units and price per unit metrics are added, and with ``column.product_id`` too, the price split.

        Args:
            data (pd.DataFrame | ibis.Table): Transaction data with the option-derived
                customer_id, transaction_id, unit_spend, and (optional) unit_quantity and product_id columns.
                An Ibis table is queried more than once, so ``.cache()`` one whose rows can change between queries
                (e.g. an unseeded ``.sample()``), or the splits won't add up to the tree.
            period_col (str): Column holding a caller-assigned period label per row (e.g.
                ``"2024Q1"``), not a raw transaction date: labels are matched exactly and rows
                of any other period are dropped.
            p1_value (str | int | date): Label of the first (base) period.
            p2_value (str | int | date): Label of the second period.
            group_col (str | list[str] | None): Column(s) to break the analysis down by.

        Raises:
            TypeError: If ``data`` is not a pandas DataFrame or an Ibis Table, or if the
                data.unknown_customer_value option can't be compared with customer_id.
            ValueError: If the required columns are not present in the data, if
                ``p1_value`` equals ``p2_value``, or if either matches no rows of ``period_col``.
            ibis.common.exceptions.IbisTypeError: If ``p1_value`` or ``p2_value`` can't be compared
                with ``period_col`` (e.g. a str label on an int column).
        """
        cols = ColumnHelper()

        data = ensure_ibis_table(data)
        if p1_value == p2_value:
            msg = f"p1_value and p2_value must be different, got {p1_value!r} for both."
            raise ValueError(msg)
        if group_col is not None:
            group_col = ensure_columns(data, group_col, "group_col")

        required_cols = [cols.customer_id, cols.transaction_id, cols.unit_spend, period_col]
        if cols.unit_qty in data.columns:
            required_cols.append(cols.unit_qty)
        # group_col is already validated above; only the function's hard-coded requirements remain.
        ensure_data_has_columns(data, required_cols)

        kpis = calc_tree_kpis(*self._agg_data(data, period_col, p1_value, p2_value, group_col), group_col=group_col)

        labelled = _label_periods(data, period_col, p1_value, p2_value)
        keys = [] if group_col is None else group_col
        kpis = _add_customer_split(kpis, labelled, period_col, keys)
        if cols.unit_qty in data.columns and cols.product_id in data.columns:
            kpis = _add_price_split(kpis, labelled, period_col, keys)
        self.df = kpis

    @staticmethod
    def _agg_data(
        data: pd.DataFrame | ibis.Table,
        period_col: str,
        p1_value: str | int | date,
        p2_value: str | int | date,
        group_col: list[str] | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Aggregate data by period and optional grouping columns in the Ibis engine.

        Args:
            data (pd.DataFrame | ibis.Table): Input data.
            period_col (str): Column name for the period.
            p1_value (str | int | date): Value representing period 1.
            p2_value (str | int | date): Value representing period 2.
            group_col (list[str] | None): List of column names to group by.

        Returns:
            tuple[pd.DataFrame, pd.DataFrame]: The period 1 and period 2 aggregates, one row per
                group present in that period, with the ``group_col`` columns first. A single group
                column is Categorical, with the same categories in both periods.
        """
        cols = ColumnHelper()

        table = ensure_ibis_table(data)
        p1, p2 = get_option("column.suffix.period_1"), get_option("column.suffix.period_2")
        df = _label_periods(table, period_col, p1_value, p2_value)

        unknown_customer_value = get_option("data.unknown_customer_value")
        unknown = None if unknown_customer_value is None else unknown_customer_flag(df, unknown_customer_value)
        identified = None if unknown is None else ~unknown
        measures = {
            cols.agg.transaction_id: df[cols.transaction_id].nunique,
            cols.agg.unit_spend: df[cols.unit_spend].sum,
        }
        if cols.unit_qty in df.columns:
            measures[cols.agg.unit_qty] = df[cols.unit_qty].sum
        # A sum over no rows (e.g. a group with no unknown rows) is NULL, which would turn integer units into floats
        aggs = {cols.agg.customer_id: df[cols.customer_id].nunique(where=identified)} | {
            name: agg(where=identified).coalesce(0) for name, agg in measures.items()
        }
        if unknown is not None:
            suffix = get_option("column.suffix.unknown_customer")
            aggs |= {f"{name}_{suffix}": agg(where=unknown).coalesce(0) for name, agg in measures.items()}
            # Not identified + unknown: a transaction with both kinds of line counts once
            suffix = get_option("column.suffix.total")
            aggs |= {f"{name}_{suffix}": agg().coalesce(0) for name, agg in measures.items()}

        group_by_cols = [*group_col, period_col] if group_col else [period_col]
        df = decimals_to_float(df.group_by(group_by_cols).aggregate(**aggs), keys=group_by_cols).execute()
        p1_df = df[df[period_col] == p1].drop(columns=[period_col])
        p2_df = df[df[period_col] == p2].drop(columns=[period_col])
        for name, value, period_df in (("p1_value", p1_value, p1_df), ("p2_value", p2_value, p2_df)):
            if len(period_df) == 0:
                # Sorted and capped in the backend: a mistaken raw timestamp column has millions of distinct values.
                # Nulls sort last, so one can only take a slot when there are too few values to need it.
                present = (
                    table.select(period_col)
                    .distinct()
                    .order_by(period_col)
                    .limit(MAX_PERIODS_SHOWN + 1)
                    .execute()[period_col]
                    .dropna()
                    .tolist()
                )
                shown = f"{present[:MAX_PERIODS_SHOWN]}" + (" ..." if len(present) > MAX_PERIODS_SHOWN else "")
                msg = f"{name} {value!r} does not appear in period column {period_col!r}, which has {shown}."
                raise ValueError(msg)

        p1_df, p2_df = p1_df.reset_index(drop=True), p2_df.reset_index(drop=True)
        if group_col is not None and len(group_col) == 1:
            # Categories can't be null, so a missing group value stays NaN. union() leaves equal inputs unsorted.
            col = group_col[0]
            categories = pd.Index(p1_df[col]).union(pd.Index(p2_df[col])).dropna().sort_values().rename(None)
            p1_df[col] = pd.Categorical(p1_df[col], categories=categories)
            p2_df[col] = pd.Categorical(p2_df[col], categories=categories)
        return p1_df, p2_df

    @staticmethod
    def _get_final_col_order(include_quantity: bool, include_unknown: bool) -> list[str]:
        """Get the final column order for the RevenueTree DataFrame.

        Args:
            include_quantity (bool): Whether to include quantity-related columns.
            include_unknown (bool): Whether to append the unknown, then the total, transaction trees.

        Returns:
            list[str]: Ordered list of column names for the final DataFrame.
        """
        cols = ColumnHelper()
        # (metric, whether it has a contribution column), top of the tree first
        quantity = [(cols.agg.unit_qty, False), (cols.calc.units_per_trans, True), (cols.calc.price_per_unit, True)]
        quantity = quantity if include_quantity else []
        metrics = [
            (cols.agg.customer_id, True),
            (cols.agg.transaction_id, False),
            (cols.agg.unit_spend, False),
            (cols.calc.spend_per_cust, True),
            (cols.calc.trans_per_cust, True),
            (cols.calc.spend_per_trans, True),
            *quantity,
        ]
        visit_tree = [
            (cols.agg.transaction_id, True),
            (cols.agg.unit_spend, False),
            (cols.calc.spend_per_trans, True),
            *quantity,
        ]
        if include_unknown:
            for variant in (get_option("column.suffix.unknown_customer"), get_option("column.suffix.total")):
                metrics += [(_variant(metric, variant), has_contrib) for metric, has_contrib in visit_tree]

        suffix_names = ("period_1", "period_2", "difference", "percent_difference")
        suffixes = [get_option(f"column.suffix.{name}") for name in suffix_names]
        contrib = get_option("column.suffix.contribution")
        return [
            f"{metric}_{suffix}"
            for metric, has_contrib in metrics
            for suffix in (*suffixes, *([contrib] if has_contrib else []))
        ]

    def draw_tree(
        self,
        row_index: int = 0,
        value_labels: tuple[str, str] | None = None,
        unit_spend_label: str = "Revenue",
        customer_id_label: str = "Customers",
        spend_per_customer_label: str = "Spend / Customer",
        transactions_per_customer_label: str = "Visits / Customer",
        spend_per_transaction_label: str = "Spend / Visit",
        units_per_transaction_label: str = "Units / Visit",
        price_per_unit_label: str = "Price / Unit",
        identified_spend_label: str = "Identified Revenue",
        unknown_spend_label: str = "Unidentified Revenue",
        show_customer_breakdown: bool = True,
        show_spend_per_transaction_breakdown: bool = True,
        show_price_per_unit_breakdown: bool = True,
    ) -> Axes:
        """Draw the revenue tree diagram for one row of ``df``.

        The Units / Visit and Price / Unit nodes render only when the input contained the unit_quantity
        column, and the Price Paid, Mix of Products and New/Dropped Products nodes below Price / Unit only
        when it also contained product_id. Those three, and New, Repeating and Lapsed below Customers, show
        their part of the node above: each Pct Diff is a percentage of that node's previous value. The price
        nodes start from the previous Price / Unit, and their current value is what it would be had only that
        part changed.

        With the ``data.unknown_customer_value`` option set when the tree was built, the Revenue node is
        total revenue, split into Unidentified Revenue and Identified Revenue, which the rest of the tree
        breaks down.

        Args:
            row_index (int): Row of ``df`` to draw; use it to select a group when grouped.
            value_labels (tuple[str, str] | None): (current, previous) = (p2_value, p1_value)
                labels — easy to reverse. Defaults to ("Current Period", "Previous Period").
            unit_spend_label (str): Header for the Revenue node.
            customer_id_label (str): Header for the Customers node.
            spend_per_customer_label (str): Header for the Spend / Customer node.
            transactions_per_customer_label (str): Header for the Visits / Customer node.
            spend_per_transaction_label (str): Header for the Spend / Visit node.
            units_per_transaction_label (str): Header for the Units / Visit node.
            price_per_unit_label (str): Header for the Price / Unit node.
            identified_spend_label (str): Header for the Identified Revenue node.
            unknown_spend_label (str): Header for the Unidentified Revenue node.
            show_customer_breakdown (bool): Whether to draw New, Repeating and Lapsed below Customers.
            show_spend_per_transaction_breakdown (bool): Whether to draw everything below Spend / Visit,
                which includes the Price / Unit breakdown.
            show_price_per_unit_breakdown (bool): Whether to draw Price Paid, Mix of Products and New/Dropped
                Products below Price / Unit.

        Returns:
            matplotlib.axes.Axes: The matplotlib axes containing the tree visualization.

        Raises:
            IndexError: If ``row_index`` is out of bounds for ``df``.

        """
        cols = ColumnHelper()
        graph_data = self.df.iloc[row_index].to_dict()
        period_labels = value_labels or ("Current Period", "Previous Period")
        contrib = get_option("column.suffix.contribution")
        show_units = show_spend_per_transaction_breakdown and cols.agg.unit_qty_p1 in graph_data
        show_price_split = show_units and show_price_per_unit_breakdown and f"price_paid_{contrib}" in graph_data
        has_unknown = f"{cols.agg.unit_spend_unknown}_{get_option('column.suffix.period_1')}" in graph_data
        # The split puts total revenue on top, so the identified tree moves down a row
        top = 1 if has_unknown else 0
        spend_label = identified_spend_label if has_unknown else unit_spend_label
        # Without the boxes below it, Customers moves in next to Spend / Customer
        customers_col = 4 if show_customer_breakdown else 10
        spend_col = (customers_col + 14) // 2

        tree_structure = {
            "spend": _tree_node(
                graph_data,
                cols.agg.unit_spend,
                spend_label,
                period_labels,
                position=(spend_col, top),
                children=["customers", "spend_per_customer"],
            ),
            "customers": _tree_node(
                graph_data,
                cols.agg.customer_id,
                customer_id_label,
                period_labels,
                position=(customers_col, top + 1),
                children=["new", "repeating", "lapsed"] if show_customer_breakdown else [],
            ),
            "spend_per_customer": _tree_node(
                graph_data,
                cols.calc.spend_per_cust,
                spend_per_customer_label,
                period_labels,
                position=(14, top + 1),
                children=["visits_per_customer", "spend_per_visit"],
            ),
            "visits_per_customer": _tree_node(
                graph_data,
                cols.calc.trans_per_cust,
                transactions_per_customer_label,
                period_labels,
                position=(12, top + 2),
            ),
            "spend_per_visit": _tree_node(
                graph_data,
                cols.calc.spend_per_trans,
                spend_per_transaction_label,
                period_labels,
                position=(16, top + 2),
                children=["units_per_visit", "price_per_unit"] if show_units else [],
            ),
        }
        if show_customer_breakdown:
            for segment, header, col in (("new", "New", 0), ("repeating", "Repeating", 4), ("lapsed", "Lapsed", 8)):
                metric = f"{cols.agg.customer_id}_{segment}"
                customers = graph_data[metric]
                split = _split_columns(
                    metric,
                    p1_value=0 if segment == "new" else customers,
                    p2_value=0 if segment == "lapsed" else customers,
                    p1_total=graph_data[cols.agg.customer_id_p1],
                    # Repeating customers are in both periods, so they have no contribution column
                    contribution=graph_data.get(f"{metric}_{contrib}", 0),
                )
                tree_structure[segment] = _tree_node(split, metric, header, period_labels, position=(col, top + 2))
        if show_units:
            tree_structure["units_per_visit"] = _tree_node(
                graph_data,
                cols.calc.units_per_trans,
                units_per_transaction_label,
                period_labels,
                position=(14, top + 3),
            )
            tree_structure["price_per_unit"] = _tree_node(
                graph_data,
                cols.calc.price_per_unit,
                price_per_unit_label,
                period_labels,
                position=(18, top + 3),
                children=["price_paid", "product_mix", "product_new_dropped"] if show_price_split else [],
            )
        if show_price_split:
            price_p1 = graph_data[cols.calc.price_per_unit_p1]
            for part, header, col in (
                ("price_paid", "Price Paid", 12),
                ("product_mix", "Mix of Products", 16),
                ("product_new_dropped", "New/Dropped Products", 20),
            ):
                split = _split_columns(
                    part,
                    p1_value=price_p1,
                    p2_value=price_p1 + graph_data[f"{part}_{get_option('column.suffix.difference')}"],
                    p1_total=price_p1,
                    contribution=graph_data[f"{part}_{contrib}"],
                )
                tree_structure[part] = _tree_node(split, part, header, period_labels, position=(col, top + 4))
        if has_unknown:
            # Their contributions to total revenue equal their own diffs, so neither node repeats it
            tree_structure["total_spend"] = _tree_node(
                graph_data,
                cols.agg.unit_spend_total,
                unit_spend_label,
                period_labels,
                position=(spend_col - 2, 0),
                children=["unknown_spend", "spend"],
            )
            tree_structure["unknown_spend"] = _tree_node(
                graph_data, cols.agg.unit_spend_unknown, unknown_spend_label, period_labels, position=(spend_col - 4, 1)
            )

        left = min(node["position"][0] for node in tree_structure.values())
        for node in tree_structure.values():
            node["position"] = (node["position"][0] - left, node["position"][1])
        positions = [node["position"] for node in tree_structure.values()]
        grid = TreeGrid(
            tree_structure=tree_structure,
            num_rows=max(row for _, row in positions) + 1,
            num_cols=max(col for col, _ in positions) + 1,
            node_class=DetailedTreeNode,
            # A node is 3.5 wide, so neighbours 4 columns apart have a gap of 0.5
            horizontal_spacing=1,
        )

        return grid.render()


def _tree_node(
    graph_data: dict[str, float],
    metric: str,
    header: str,
    period_labels: tuple[str, str],
    position: tuple[int, int],
    children: list[str] | None = None,
) -> dict[str, str | float | tuple[int, int] | list[str]]:
    """Build one ``draw_tree`` node from a row of ``RevenueTree.df``.

    Args:
        graph_data (dict[str, float]): The row, keyed by column name.
        metric (str): The node's unsuffixed metric column; its contribution is shown when the row has one.
        header (str): The node's header.
        period_labels (tuple[str, str]): The (current, previous) period labels.
        position (tuple[int, int]): The node's (column, row) in the grid, row 0 at the top.
        children (list[str] | None, optional): The ids of the node's children. Defaults to None (a leaf).

    Returns:
        dict[str, str | float | tuple[int, int] | list[str]]: The node's entry in the ``TreeGrid`` structure.
    """
    p1, p2 = get_option("column.suffix.period_1"), get_option("column.suffix.period_2")
    diff, pct_diff = get_option("column.suffix.difference"), get_option("column.suffix.percent_difference")
    contrib = f"{metric}_{get_option('column.suffix.contribution')}"
    node = {
        "header": header,
        "percent": graph_data[f"{metric}_{pct_diff}"] * 100,
        "current_period": gu.format_shorthand(graph_data[f"{metric}_{p2}"], decimals=2),
        "previous_period": gu.format_shorthand(graph_data[f"{metric}_{p1}"], decimals=2),
        "diff": gu.format_shorthand(graph_data[f"{metric}_{diff}"], decimals=2),
        "current_label": period_labels[0],
        "previous_label": period_labels[1],
        "position": position,
        "children": [] if children is None else children,
    }
    if contrib in graph_data:
        node["contribution"] = gu.format_shorthand(graph_data[contrib], decimals=2)
    return node


def _split_columns(
    metric: str, p1_value: float, p2_value: float, p1_total: float, contribution: float
) -> dict[str, float]:
    """Return the columns ``_tree_node`` reads, for one part of the change in the node above it.

    Args:
        metric (str): The part's unsuffixed column name.
        p1_value (float): The part's period 1 value.
        p2_value (float): The part's period 2 value.
        p1_total (float): Period 1 value of the node above, which the percentage is of so that the parts add up.
        contribution (float): The part's contribution.

    Returns:
        dict[str, float]: The values, keyed by column name.
    """
    return {
        f"{metric}_{get_option('column.suffix.period_1')}": p1_value,
        f"{metric}_{get_option('column.suffix.period_2')}": p2_value,
        f"{metric}_{get_option('column.suffix.difference')}": p2_value - p1_value,
        f"{metric}_{get_option('column.suffix.percent_difference')}": (
            (p2_value - p1_value) / p1_total if p1_total != 0 else np.nan
        ),
        f"{metric}_{get_option('column.suffix.contribution')}": contribution,
    }
