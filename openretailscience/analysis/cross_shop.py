"""Cross-shop analysis: how many customers (or baskets, or stores) are in each overlap of groups of rows."""

from __future__ import annotations

import functools
import itertools
import operator
import re
from typing import TYPE_CHECKING

import ibis
import pandas as pd

from openretailscience.core.decimals import decimals_to_float
from openretailscience.core.validation import (
    ensure_columns,
    ensure_data_has_columns,
    ensure_ibis_table,
    ensure_integer,
    unknown_customer_flag,
)
from openretailscience.options import ColumnHelper, get_option

if TYPE_CHECKING:
    import datetime as dt

    from ibis.expr.types import StringValue

MIN_GROUPS = 2
DEFAULT_MAX_GROUPS = 25
# The most sets a Venn diagram draws; df zero-fills empty regions up to this many groups
MAX_FILLED_GROUPS = 3
MEMBERS_COL = "members"
GROUP_LABELS_COL = "group_labels"
FLAG_PATTERN = r"group_[1-9]\d*"
LABEL_SEPARATOR = ", "


class CrossShop:
    r"""How many customers buy from each combination of groups, and what they spend on them.

    Each row's group is its ``label_col`` value; rows with a null label are ignored. A member (a ``group_col``
    value, customers by default) is in a group when any of its rows is, and each member falls in exactly one
    region, the combination of groups it is in.

    ``table`` (lazy, unordered) and ``df`` (sorted single groups first, then pairs, and so on) have one row per
    region with the columns:

    - ``group_1`` ... ``group_n``: 0/1 flags, where ``group_i`` is ``labels[i - 1]``.
    - ``group_labels``: the labels of the region's groups, joined with ", ".
    - ``members``: the number of ``group_col`` values in the region.
    - ``spend``, ``transactions`` and ``units`` over the region's rows in the groups, named from the
      ``column.agg.*`` options; ``units`` only when the data has ``unit_quantity``.
    - A ``_share`` of the total after each of those.

    ``table`` has only the regions with members. With up to three groups ``df`` has every region, with zeros
    where empty, so a Venn diagram can show them. Transactions add up across regions only when each transaction
    has one ``group_col`` value (as for customers, baskets or stores), not for ``group_col="product_id"``.

    ``member_table`` (lazy) has one row per member: ``group_col``, the flags and ``group_labels``.

    Rows with a null ``group_col`` are left out. When ``group_col`` is the customer column, so are rows with
    the ``data.unknown_customer_value`` ID.

    Examples:
        >>> from openretailscience.analysis import CrossShop
        >>> cs = CrossShop(transactions[transactions.category.isin(["Dairy", "Bakery"])], label_col="category")
        >>> cs.labels
        ['Bakery', 'Dairy']
        >>> cs.df
           group_1  group_2   group_labels  members  members_share    spend  \
        0        1        0         Bakery        7       0.070707    50.40
        1        0        1          Dairy       32       0.323232   489.55
        2        1        1  Bakery, Dairy       60       0.606061  1510.80
        ...

        Spend per member is ``cs.df.spend / cs.df.members``. The share of Bakery customers who also buy Dairy
        is the members of the regions with both flags over those of the regions with ``group_1``:
        ``cs.df.members[cs.df.group_1.eq(1) & cs.df.group_2.eq(1)].sum() / cs.df.members[cs.df.group_1.eq(1)].sum()``.
    """

    def __init__(
        self,
        df: pd.DataFrame | ibis.Table,
        label_col: str,
        group_col: str | None = None,
        max_groups: int = DEFAULT_MAX_GROUPS,
    ) -> None:
        """Build the cross-shop query; it runs when ``labels``, ``table``, ``df`` or ``member_table`` is first read.

        Filter the rows to the groups wanted first (``df[df.brand.isin([...])]``), or label them with
        ``openretailscience.utils.filter_and_label_by_condition`` when a group is a set of products. A row has one
        label, so a product in two of those sets counts only in the first matching one.

        Args:
            df (pd.DataFrame | ibis.Table): Transaction lines with ``label_col``, ``group_col``, transaction_id
                and unit_spend, and optionally unit_quantity.
            label_col (str): Column holding each row's group, e.g. "brand".
            group_col (str, optional): Column whose values are overlapped. Defaults to option
                ``column.customer_id``; pass ``transaction_id`` for baskets.
            max_groups (int, optional): Most distinct labels allowed. Defaults to 25.

        Raises:
            TypeError: If ``df`` is not a pandas DataFrame or an Ibis Table, ``label_col`` or ``group_col`` is not
                a string, ``max_groups`` is not an integer, or ``group_col`` is the customer column and the
                ``data.unknown_customer_value`` ID can't be compared with it.
            ValueError: If a column is missing, ``label_col`` is ``group_col``, ``group_col`` is named like a
                flag, ``group_labels`` or a measure, or ``max_groups`` is less than 2.
        """
        cols = ColumnHelper()
        table = ensure_ibis_table(df)
        group_col = cols.customer_id if group_col is None else group_col
        for name, column in (("label_col", label_col), ("group_col", group_col)):
            if not isinstance(column, str):
                msg = f"{name} must be a string. Got {type(column).__name__}."
                raise TypeError(msg)
        ensure_columns(table, label_col, "label_col")
        ensure_columns(table, group_col, "group_col")
        if label_col == group_col:
            msg = f"label_col and group_col must be different, got {label_col!r} for both."
            raise ValueError(msg)
        ensure_data_has_columns(table, [cols.transaction_id, cols.unit_spend])
        ensure_integer(max_groups, "max_groups")
        if max_groups < MIN_GROUPS:
            msg = f"max_groups must be at least {MIN_GROUPS}, got {max_groups}."
            raise ValueError(msg)

        known = table[group_col].notnull()  # noqa: PD004 (ibis API)
        unknown_customer_value = get_option("data.unknown_customer_value")
        if group_col == cols.customer_id and unknown_customer_value is not None:
            known = ~unknown_customer_flag(table, unknown_customer_value)
        rows = table.filter(table[label_col].notnull(), known)  # noqa: PD004 (ibis API)

        self._measures = {
            cols.agg.unit_spend: rows[cols.unit_spend].sum(),
            cols.agg.transaction_id: rows[cols.transaction_id].nunique(),
        }
        if cols.unit_qty in table.columns:
            self._measures[cols.agg.unit_qty] = rows[cols.unit_qty].sum()
        if re.fullmatch(FLAG_PATTERN, group_col) or group_col in {GROUP_LABELS_COL, *self._measures}:
            msg = f"group_col {group_col!r} clashes with a column of the result. Rename it first."
            raise ValueError(msg)

        self._rows = rows
        self._label_col = label_col
        self._group_col = group_col
        self._max_groups = max_groups

    @functools.cached_property
    def labels(self) -> list[str | int | float | bool | dt.date]:
        """The groups: the distinct non-null labels, sorted. ``group_i`` is ``labels[i - 1]``.

        Raises:
            ValueError: If there are fewer than two groups or more than ``max_groups``.
        """
        # Sorted in pandas: Ibis compiles distinct().order_by() on SQL Server and Oracle as a DISTINCT over every
        # column the filters use, and a database sort would number the groups by its own collation
        labels = (
            self._rows.select(self._label_col)
            .distinct()
            .limit(self._max_groups + 1)
            .execute()[self._label_col]
            .sort_values()
            .tolist()
        )
        if len(labels) < MIN_GROUPS:
            msg = (
                f"CrossShop needs at least two groups, but {self._label_col!r} has {labels} among the rows with a "
                f"known {self._group_col!r}."
            )
            raise ValueError(msg)
        if len(labels) > self._max_groups:
            msg = (
                f"{self._label_col!r} has more than max_groups={self._max_groups} groups. Filter the rows to the "
                "groups wanted, or label them with filter_and_label_by_condition, before passing them in."
            )
            raise ValueError(msg)
        return labels

    @functools.cached_property
    def _flags(self) -> list[str]:
        return [f"group_{i}" for i in range(1, len(self.labels) + 1)]

    @functools.cached_property
    def _members(self) -> ibis.Table:
        rows = self._rows
        flags = {
            flag: (rows[self._label_col] == label).ifelse(1, 0).cast("int32").max()
            for flag, label in zip(self._flags, self.labels, strict=True)
        }
        return rows.group_by(self._group_col).aggregate(**flags, **self._measures)

    @functools.cached_property
    def member_table(self) -> ibis.Table:
        """One row per ``group_col`` value: its flags and ``group_labels``. Lazy; filter before executing."""
        members = self._members
        return members.select(
            self._group_col,
            *self._flags,
            **{GROUP_LABELS_COL: _group_labels(members, self._flags, self.labels)},
        )

    @functools.cached_property
    def table(self) -> ibis.Table:
        """One row per region with members, as described on the class. Lazy and unordered."""
        members = self._members
        values = [MEMBERS_COL, *self._measures]
        regions = members.group_by(self._flags).aggregate(
            **{MEMBERS_COL: members.count()},
            **{name: members[name].sum() for name in self._measures},
        )
        shares = regions.select(
            *self._flags,
            **{GROUP_LABELS_COL: _group_labels(regions, self._flags, self.labels)},
            **{
                column: expr
                for name in values
                for column, expr in (
                    (name, regions[name]),
                    # Cast, or SQL Server divides integer counts as integers
                    (f"{name}_share", regions[name].cast("float64") / regions[name].sum().over().nullif(0)),
                )
            },
        )
        return decimals_to_float(shares, keys=self._flags)

    @functools.cached_property
    def df(self) -> pd.DataFrame:
        """``table`` as a pandas DataFrame, sorted and zero-filled as described on the class."""
        table = self.table
        if len(self._flags) > MAX_FILLED_GROUPS:
            group_count = functools.reduce(operator.add, [table[flag] for flag in self._flags])
            return table.order_by(group_count, *[ibis.desc(flag) for flag in self._flags]).execute()

        # Filled in pandas: joining a memtable in table would upload it, which a read-only database role can't do.
        # A stable sort by group count keeps product()'s order within each count, which is labels order.
        regions = sorted(itertools.product([1, 0], repeat=len(self._flags)), key=sum)[1:]
        every_region = pd.DataFrame(regions, columns=self._flags, dtype="int32")
        every_region[GROUP_LABELS_COL] = [
            LABEL_SEPARATOR.join(str(label) for label, flag in zip(self.labels, region, strict=True) if flag == 1)
            for region in regions
        ]
        result = table.execute()
        filled = every_region.merge(result.drop(columns=GROUP_LABELS_COL), on=self._flags, how="left")
        values = result.columns.drop([*self._flags, GROUP_LABELS_COL])
        filled.loc[filled[MEMBERS_COL].isna(), values] = 0
        return filled.astype(result.dtypes.to_dict())


def _group_labels(table: ibis.Table, flags: list[str], labels: list[str | int | float | bool | dt.date]) -> StringValue:
    """Join the labels of the flagged groups with ", ", in ``labels`` order.

    Args:
        table (ibis.Table): Table with the 0/1 ``flags`` columns.
        flags (list[str]): The flag columns, ``group_1`` onwards.
        labels (list[str | int | float | bool | dt.date]): The label of each flag, in the same order.

    Returns:
        StringValue: The joined labels of each row's flagged groups.
    """
    # Separator-prefixed pieces joined with "": Oracle stores '' as NULL, which + propagates, and compiles join()
    # as a CONCAT that keeps the separator around NULL pieces. CONCAT_WS skips NULLs; Oracle's CONCAT empties them.
    prefixed = [
        (table[flag] == 1).ifelse(f"{LABEL_SEPARATOR}{label}", ibis.null("string"))
        for flag, label in zip(flags, labels, strict=True)
    ]
    return ibis.literal("").join(prefixed).substr(len(LABEL_SEPARATOR))
