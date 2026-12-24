"""Cell-and-window helpers shared by the distribution metric classes.

Each class aggregates the transactions once to cells, attaches store and category weights to the cells with window
sums, then aggregates upward. ``first_in`` flags one row per distinct key combination so a coarser sum counts each
combination once without a join back to the table. Flags are 1/0 integers, not booleans: SQL Server cannot select a
predicate as a column.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import ibis
from ibis import _

from openretailscience.options import get_option

if TYPE_CHECKING:
    import ibis.expr.types as ir

POINTS_SCALE = 100
# A net below this is no sale: lines that cancel sum to a float residue, 0.1 + 0.2 - 0.1 - 0.2 is 2.8e-17.
MIN_NET_SOLD = 1e-9
WEEK = "week"
WEEK_COL = "__orsm_week__"
SPEND = "__orsm_spend__"
NET_QUANTITY = "__orsm_net_quantity__"
STORE_ACV = "__orsm_store_acv__"
CATEGORY_STORE = "__orsm_category_store__"


def unique(columns: list[str]) -> list[str]:
    """Drops repeated column names, keeping first-seen order (a group column may also be the store or category).

    Args:
        columns (list[str]): Column names, possibly repeated.

    Returns:
        list[str]: Each name once.
    """
    return list(dict.fromkeys(columns))


def weighted_cells(
    table: ibis.Table,
    keys: list[str],
    store_col: str,
    unit_spend_col: str,
    category_cols: list[str],
    store_acv_col: str | None = None,
) -> ibis.Table:
    """Aggregates ``table`` to one cell per ``keys`` value with its spend, its store's weight and category spend.

    Args:
        table (ibis.Table): Transaction-level data.
        keys (list[str]): Cell keys; must include ``store_col`` and ``category_cols``.
        store_col (str): Store identifier column.
        unit_spend_col (str): Spend column.
        category_cols (list[str]): The category column, or empty when no category weighting is wanted.
        store_acv_col (str | None, optional): Column holding each store's weight, the same on every row of a store.
            Defaults to None, for the store's spend over the whole table, or 0 when that is not positive.

    Returns:
        ibis.Table: ``keys`` plus ``SPEND``, ``NET_QUANTITY`` (the quantity of the lines with a spend) when the
            table has ``unit_quantity``, ``STORE_ACV`` (the store's weight) and, with a category, ``CATEGORY_STORE``
            (the store's spend in the cell's category, or 0 when that is not positive). NULL stores and categories
            are ordinary partition values.
    """
    # Float from the first sum: a DECIMAL spend would otherwise keep the engine's decimal scale through the ratios.
    aggs = {SPEND: _[unit_spend_col].sum().cast("float64")}
    quantity_col = get_option("column.unit_quantity")
    if quantity_col in table.columns:
        aggs[NET_QUANTITY] = _[quantity_col].sum(where=_[unit_spend_col].notnull())
    if store_acv_col is not None:
        aggs[STORE_ACV] = _[store_acv_col].max().cast("float64")
    cells = table.group_by(keys).aggregate(**aggs)
    if store_acv_col is None:
        store_spend = cells[SPEND].sum().over(group_by=store_col)
        # A store whose returns outweigh its sales would otherwise shrink the all-store total below the selling stores'.
        weights = {STORE_ACV: (store_spend > 0).ifelse(store_spend, 0)}
    else:
        weights = {STORE_ACV: cells[STORE_ACV].max().over(group_by=store_col)}
    if len(category_cols) > 0:
        category_spend = cells[SPEND].sum().over(group_by=[*category_cols, store_col])
        weights[CATEGORY_STORE] = (category_spend > 0).ifelse(category_spend, 0)
    return cells.mutate(**weights)


def selling(cells: ibis.Table, keys: list[str], level: list[str], store_col: str) -> ir.IntegerValue:
    """Flags the cells whose store sells at ``level``: a known store with positive net quantity there.

    Args:
        cells (ibis.Table): The output of ``weighted_cells``.
        keys (list[str]): The cell keys.
        level (list[str]): The columns the net is taken over, e.g. the group and store.
        store_col (str): Store identifier column.

    Returns:
        ir.IntegerValue: 1 where the store is not NULL and the net quantity over ``level`` (net spend when the
            table has no ``unit_quantity`` or the quantity is all NULL there) is above zero, else 0. Constant within
            each ``level`` value.
    """
    nets = [cells[name] for name in (NET_QUANTITY, SPEND) if name in cells.columns]
    if not set(keys) <= set(level):
        nets = [net.sum().over(group_by=level) for net in nets]
    # A store with no quantity recorded on any line of the level is judged on its spend. SQL Server and SQLite
    # reject a one-argument COALESCE.
    net = ibis.coalesce(*nets) if len(nets) > 1 else nets[0]
    return (cells[store_col].notnull() & (net > MIN_NET_SOLD)).ifelse(1, 0)


def first_in(level_keys: list[str], partition: list[str], present: ir.BooleanValue) -> ir.IntegerValue:
    """Flags one row per distinct ``partition`` value among rows unique on ``level_keys``, where ``present`` holds.

    Args:
        level_keys (list[str]): Columns the rows are unique on.
        partition (list[str]): Columns whose distinct combinations should each be flagged once.
        present (ir.BooleanValue): Extra condition a flagged row must meet (e.g. a non-NULL store); must be
            constant within each ``partition`` value, since an arbitrary row of each partition is flagged.

    Returns:
        ir.IntegerValue: 1 on flagged rows, else 0; just ``present`` when ``partition`` already covers
            ``level_keys``.
    """
    if set(level_keys) <= set(partition):
        return present.ifelse(1, 0)
    # Any row of the partition will do; ordering by a partition key gives the engine nothing to sort.
    return ((ibis.row_number().over(group_by=partition, order_by=partition[0]) == 0) & present).ifelse(1, 0)
