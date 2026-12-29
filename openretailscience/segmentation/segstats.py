"""Transaction KPIs (spend, transactions, customers, units, ratios) for any segment or dimension.

Supports grouping-set rollup/cube via `grouping_sets` and the `cube()`/`rollup()` helpers.
The sibling segmentation classes (`RFMSegmentation`, `HMLSegmentation`, `NLRSegmentation`,
`ThresholdSegmentation`) produce the segment labels this class aggregates.
"""

from __future__ import annotations

import functools
import warnings
from itertools import chain, combinations
from typing import TYPE_CHECKING, Any, Literal

import ibis
import ibis.expr.operations as ops
from ibis.backends.sql import compilers as sql_compilers
from ibis.common.exceptions import IbisTypeError
from sqlglot import exp

from openretailscience.core.decimals import decimals_to_float, get_aggregation
from openretailscience.core.validation import (
    ensure_columns,
    ensure_data_has_columns,
    ensure_dataframe,
    ensure_ibis_table,
    ensure_valid_extra_aggs,
    unknown_customer_flag,
)
from openretailscience.options import ColumnHelper, get_option

if TYPE_CHECKING:
    import pandas as pd

__all__ = ["SegTransactionStats", "cube", "rollup"]

# Maximum number of dimensions for CUBE mode before warning about exponential growth.
# CUBE generates 2^n grouping sets, so 6 dimensions = 64 sets (reasonable), but 7+ dimensions
# = 128+ sets (potentially expensive). This threshold balances flexibility with performance awareness.
MAX_CUBE_DIMENSIONS_WITHOUT_WARNING = 6

# Aggregations that are 0 over no rows; any other aggregation is null there.
_ADDITIVE_AGG_FUNCS = frozenset({"sum", "count", "nunique", "approx_nunique"})

# Backends whose dialect supports GROUP BY GROUPING SETS + GROUPING(); these use the single-scan native path.
_NATIVE_GROUPING_SETS_BACKENDS = frozenset(
    {"duckdb", "mssql", "oracle", "snowflake", "bigquery", "pyspark", "databricks"},
)


def _resolve_group_key(key: exp.Expression, selects: list[exp.Expression]) -> exp.Expression:
    """Resolve a GROUP BY key to a concrete column expression.

    Some ibis backends emit positional group keys (``GROUP BY 1, 2`` on DuckDB/Snowflake/BigQuery/
    Databricks); others emit the named columns (SQL Server/Oracle, which reject positional group-by).
    ``GROUPING()`` and ``GROUPING SETS`` need real column expressions, so a positional ordinal is
    mapped back to its SELECT-list column and a named key is returned unchanged.

    Args:
        key (exp.Expression): A single GROUP BY key expression (a positional ordinal or a column).
        selects (list[exp.Expression]): The query's SELECT-list expressions.

    Returns:
        exp.Expression: The resolved column expression.
    """
    if isinstance(key, exp.Literal) and key.is_int:
        col = selects[int(key.name) - 1]
        return (col.this if isinstance(col, exp.Alias) else col).copy()
    return key.copy()


def _rewrite_to_grouping_sets(
    tree: exp.Select,
    grouping_sets: list[tuple[str, ...]],
    segment_col: list[str],
    flag_names: list[str],
) -> None:
    """Rewrite an ibis-compiled aggregation AST in place into ``GROUP BY GROUPING SETS`` with ``GROUPING()`` flags.

    Operates on the sqlglot AST ibis produced (so aggregate expressions, quoting, and dialect quirks
    are already correct); swaps the grouping clause and appends one ``GROUPING(col)`` flag column per
    segment column, used downstream to apply rollup labels.

    Args:
        tree (exp.Select): The base aggregation SELECT, grouped by all of ``segment_col``. Mutated in place.
        grouping_sets (list[tuple[str, ...]]): The grouping sets to emit (tuples of column names).
        segment_col (list[str]): All segment columns, in the order they appear in the GROUP BY.
        flag_names (list[str]): Output names for the per-segment GROUPING() flag columns.
    """
    resolved = [_resolve_group_key(k, tree.selects) for k in tree.args["group"].expressions]
    key_by_name = dict(zip(segment_col, resolved, strict=True))

    for col, flag in zip(segment_col, flag_names, strict=True):
        tree.select(exp.func("GROUPING", key_by_name[col].copy()).as_(flag, quoted=True), copy=False)

    tuples = [exp.Tuple(expressions=[key_by_name[col].copy() for col in gs]) for gs in grouping_sets]
    tree.set("group", exp.Group(expressions=[exp.GroupingSets(expressions=tuples)]))


def _pad_segments(
    table: ibis.Table,
    expected_segments: ibis.Table,
    key_cols: list[str],
    fill_cols: list[str],
    null_safe_cols: frozenset[str] = frozenset(),
) -> ibis.Table:
    """Add a row for each expected key the aggregated table lacks.

    Args:
        table (ibis.Table): The aggregated rows, one per key.
        expected_segments (ibis.Table): Distinct expected values of every key column; key_cols[0] is never null.
        key_cols (list[str]): The columns to match on.
        fill_cols (list[str]): The aggregates that are 0 on an added row; the others are null.
        null_safe_cols (frozenset[str]): Key columns where null matches null (a null rollup label). Others keep a
            plain equality, which every backend can hash-join.

    Returns:
        ibis.Table: The table's rows plus the added ones, with the table's columns and types.
    """
    # Spelled out rather than identical_to, which compiles to IS NOT DISTINCT FROM: SQL Server only has it from 2022.
    predicates = [
        (table[col] == expected_segments[col]) | (table[col].isnull() & expected_segments[col].isnull())  # noqa: PD003
        if col in null_safe_cols
        else table[col] == expected_segments[col]
        for col in key_cols
    ]
    joined = table.outer_join(expected_segments, predicates)
    # Only an added row has key_cols[0] null on the table's side but not the other; filling just those keeps an
    # observed null aggregate (e.g. a sum of all-null values) null.
    added = table[key_cols[0]].isnull() & expected_segments[key_cols[0]].notnull()  # noqa: PD003, PD004 (ibis API)
    # Selecting through the input tables, not "<col>_right" names, can't collide with an output column.
    return joined.select(
        **{
            col: ibis.coalesce(table[col], expected_segments[col])
            if col in key_cols
            else ibis.ifelse(added, 0, table[col])
            if col in fill_cols
            else table[col]
            for col in table.columns
        },
    )


def cube(*columns: str) -> list[tuple[str, ...]]:
    """Generate CUBE grouping sets (all 2^n combinations, from full detail down to grand total).

    Matches SQL's GROUP BY CUBE(A, B), C syntax. The result can be passed directly to
    `grouping_sets`, or wrapped with fixed columns in a nested spec
    (`[(cube("store", "region"), "date")]`).

    Args:
        *columns (str): Column names to include in the CUBE operation.

    Returns:
        list[tuple[str, ...]]: All 2^n combinations, largest first, ending with the () grand total.

    Raises:
        ValueError: If no columns are provided.
        TypeError: If any column is not a string.
        UserWarning: If more than MAX_CUBE_DIMENSIONS_WITHOUT_WARNING columns.

    Examples:
        >>> from openretailscience.segmentation import SegTransactionStats, cube
        >>> cube("category", "brand")
        [('category', 'brand'), ('category',), ('brand',), ()]
        >>> # Wrap in a tuple to add a fixed column to every set: (category, brand, period) ... (period,)
        >>> stats = SegTransactionStats(
        ...     data=transactions,
        ...     segment_col=["category", "brand", "period"],
        ...     grouping_sets=[(cube("category", "brand"), "period")],
        ... )
    """
    if len(columns) == 0:
        raise ValueError("cube() requires at least one column")

    # Validate all columns are strings
    for col in columns:
        if not isinstance(col, str):
            msg = f"All column names must be strings. Got {type(col).__name__}: {col}"
            raise TypeError(msg)

    # Validation: warn if too many dimensions
    num_grouping_sets = 2 ** len(columns)
    if len(columns) > MAX_CUBE_DIMENSIONS_WITHOUT_WARNING:
        warnings.warn(
            f"CUBE with {len(columns)} dimensions will generate {num_grouping_sets} grouping sets, "
            f"which may be computationally expensive. Consider using ROLLUP mode or limiting to "
            f"{MAX_CUBE_DIMENSIONS_WITHOUT_WARNING} dimensions.",
            UserWarning,
            stacklevel=2,
        )

    # Expansion: generate all 2^n combinations and return as list
    return list(
        chain.from_iterable(combinations(columns, size) for size in range(len(columns), -1, -1)),
    )


def rollup(*columns: str) -> list[tuple[str, ...]]:
    """Generate ROLLUP grouping sets (n+1 hierarchical aggregation levels).

    Levels are built right to left by dropping the rightmost column at each step, matching
    SQL's GROUP BY ROLLUP(A, B), C syntax. The result can be passed directly to `grouping_sets`,
    or wrapped with fixed columns in a nested spec (`[(rollup("a", "b"), "c")]`).

    Args:
        *columns (str): Column names in hierarchical order (left = highest level).

    Returns:
        list[tuple[str, ...]]: n+1 tuples from the full column list down to the () grand total.

    Raises:
        ValueError: If no columns are provided.
        TypeError: If any column is not a string.

    Examples:
        >>> from openretailscience.segmentation import SegTransactionStats, rollup
        >>> rollup("category", "product")
        [('category', 'product'), ('category',), ()]
        >>> # Wrap in a tuple to add a fixed column to every set: (category, product, store_id) ... (store_id,)
        >>> stats = SegTransactionStats(
        ...     data=transactions,
        ...     segment_col=["category", "product", "store_id"],
        ...     grouping_sets=[(rollup("category", "product"), "store_id")],
        ... )
    """
    if len(columns) == 0:
        raise ValueError("rollup() requires at least one column")

    # Validate all columns are strings
    for col in columns:
        if not isinstance(col, str):
            msg = f"All column names must be strings. Got {type(col).__name__}: {col}"
            raise TypeError(msg)

    # Expansion: generate n+1 hierarchical levels and return as list
    return [tuple(columns[:i]) for i in range(len(columns), -1, -1)]


class SegTransactionStats:
    """Calculates transaction performance statistics for any business segment or dimension.

    Standard metrics: spend, transactions, customers (only when customer_id is present),
    units (only when unit_quantity is present), and derived ratios. Results are a lazy
    ibis Table (`.table`), materialized via `.df`.

    `.df` has a RangeIndex, with the segment columns as ordinary columns. Each grouping set
    contributes one row per segment combination present in the data or expected_segments; a segment column the
    set leaves out holds that column's `rollup_value`. Row order is unspecified unless
    `sort_by=True`. A ratio whose denominator is 0 is null.

    A trend grouped by a time bucket has no row for a bucket with no sales. Pass
    `expected_segments` (e.g. every category crossed with every week of a calendar) to add those
    rows rather than padding the result yourself.

    With the ``data.unknown_customer_value`` option set, the plain metrics cover identified
    customers only (null IDs count as unknown), and spend, transactions, units, their per-transaction
    and per-unit ratios and each extra_aggs column also get `_unknown` and `_total` variants.

    Examples:
        >>> from openretailscience.segmentation import SegTransactionStats
        >>> stats = SegTransactionStats(data=transactions, segment_col="category", grouping_sets="total")
    """

    def __init__(
        self,
        data: pd.DataFrame | ibis.Table,
        *,
        segment_col: str | list[str] | None = "segment_name",
        extra_aggs: dict[str, tuple[str, str]] | None = None,
        rollup_value: Any | list[Any] | None = None,  # noqa: ANN401 - Any is required for ibis.literal typing
        grouping_sets: Literal["rollup", "cube", "total"] | list[tuple[str, ...]] | None = None,
        expected_segments: pd.DataFrame | None = None,
        sort_by: bool = False,
    ) -> None:
        """Calculates transaction statistics by segment.

        Args:
            data (pd.DataFrame | ibis.Table): The transaction data. Must contain unit_spend and
                transaction_id; customer_id and unit_quantity are optional and add the
                customer-based and quantity-based columns when present.
            segment_col (str | list[str] | None, optional): The column or list of columns to use for
                the segmentation. None or [] returns a single row of metrics over all the data, with no
                segment columns. Defaults to "segment_name".
            extra_aggs (dict[str, tuple[str, str]], optional): Additional aggregations. Keys are
                output column names; values are (column_name, aggregation_function) tuples, e.g.
                {"stores": ("store_id", "nunique")} counts unique store_ids. The function is any
                no-argument Ibis column aggregation, case-sensitive ("sum", "mean", "count", "max", ...).
            rollup_value (Any | list[Any] | None, optional): The value used for rollup rows. A single
                value applies to all columns, or a list with one value per segment_col column,
                each cast to the corresponding column's type. Requires grouping_sets. None (default)
                labels them "Total".
            grouping_sets (Literal["rollup", "cube", "total"] | list[tuple[str, ...]] | None, optional):
                Grouping sets mode:
                - "rollup": SQL ROLLUP — [A,B,C], [A,B], [A], ().
                - "cube": SQL CUBE — all 2^n combinations.
                - "total": the full grouping plus the () grand total.
                - list of tuples: custom grouping sets; each tuple is either explicit columns or
                  a cube()/rollup() result plus fixed columns (see cube()). Duplicate sets are
                  dropped; every segment_col column must appear in at least one set and every set
                  column must be in segment_col.
                - None (default): one row per segment_col combination, with no subtotals or total.
            expected_segments (pd.DataFrame | None, optional): Segment combinations that must appear even
                without transactions, as a DataFrame with exactly the segment_col columns (e.g. every
                category crossed with every week). A missing combination gets 0 for counts and sums
                (including extra_aggs "sum", "count", "nunique" and "approx_nunique") and null otherwise.
                Each subtotal gets the listed values of its own columns, so a weekly total covers every
                listed week; the grand total is never padded. Unlisted rows are kept, and a combination
                with a null isn't padded. Defaults to None.
            sort_by (bool, optional): When True, sort the output rows ascending by segment_col.
                Defaults to False.

        Raises:
            ValueError: If grouping_sets or expected_segments is set without segment_col columns; if grouping_sets
                is an unknown string or an empty list, or a spec tuple holds more than one or an empty
                cube()/rollup() result; if the grouping sets and segment_col do not cover each other; if
                rollup_value is set without grouping_sets, or is a list whose length does not match segment_col;
                if rollup_value can't be cast to its segment_col column's type; if the data.unknown_customer_value
                option is set and the data has no customer_id column; or if expected_segments' columns aren't
                exactly segment_col.
            TypeError: If grouping_sets is not a str, list or None; if a grouping_sets list element is not a
                tuple, or holds a column that isn't a str, or a spec tuple holds a list that isn't a list of tuples;
                if unit_spend or unit_quantity is not numeric; if the data.unknown_customer_value option
                can't be compared with customer_id; or if expected_segments is not a DataFrame, or a column of it
                can't be compared with the data's.
        """
        data = ensure_ibis_table(data, "data")

        cols = ColumnHelper()
        unknown_customer_value = get_option("data.unknown_customer_value")

        if segment_col is None or (isinstance(segment_col, list) and len(segment_col) == 0):
            segment_col = []
            if grouping_sets is not None or expected_segments is not None:
                msg = (
                    "grouping_sets and expected_segments need segment_col columns; with no segment_col the result is "
                    "already the single total row. Drop them or pass segment_col."
                )
                raise ValueError(msg)
        else:
            segment_col = ensure_columns(data, segment_col, "segment_col")

        # segment_col is already validated above; only the function's hard-coded requirements remain.
        ensure_data_has_columns(
            data,
            [
                cols.unit_spend,
                cols.transaction_id,
                *filter(lambda x: x in data.columns, [cols.unit_qty, cols.customer_id]),
            ],
        )

        for measure_col in [cols.unit_spend, cols.unit_qty]:
            if measure_col in data.columns and not data[measure_col].type().is_numeric():
                msg = f"Column '{measure_col}' must be numeric. Got {data[measure_col].type()}."
                raise TypeError(msg)
        ensure_valid_extra_aggs(data, extra_aggs)
        if expected_segments is not None:
            expected_segments = self._validate_expected_segments(data, expected_segments, segment_col)

        if rollup_value is not None and grouping_sets is None:
            msg = (
                "rollup_value labels rolled-up rows, and with grouping_sets=None there are none. "
                "Pass grouping_sets, e.g. 'total', or drop rollup_value."
            )
            raise ValueError(msg)
        rollup_value = "Total" if rollup_value is None else rollup_value

        self.segment_col = segment_col
        self.extra_aggs = {} if extra_aggs is None else extra_aggs
        self.rollup_value = rollup_value
        self._split_unknown_customers = unknown_customer_value is not None

        self._validate_grouping_sets_params(grouping_sets)

        self.table = self._calc_seg_stats(
            data,
            segment_col,
            self.extra_aggs,
            rollup_value,
            unknown_customer_value,
            grouping_sets,
            expected_segments,
        )

        if sort_by and len(segment_col) > 0:
            self.table = self.table.order_by(segment_col)

    @staticmethod
    def _get_col_order(include_quantity: bool, include_customer: bool, include_unknown: bool = False) -> list[str]:
        """Returns the default column order.

        Args:
            include_quantity (bool): Whether to include the columns related to quantity.
            include_customer (bool): Whether to include customer-based columns.
            include_unknown (bool, optional): Whether to include unknown customer columns. Defaults to False.

        Returns:
            list[str]: The default column order.
        """
        cols = ColumnHelper()

        column_configs = [
            (cols.agg.unit_spend, True),
            (cols.agg.transaction_id, True),
            (cols.agg.customer_id, include_customer),
            (cols.agg.unit_qty, include_quantity),
            (cols.calc.spend_per_cust, include_customer),
            (cols.calc.spend_per_trans, True),
            (cols.calc.trans_per_cust, include_customer),
            (cols.calc.price_per_unit, include_quantity),
            (cols.calc.units_per_trans, include_quantity),
        ]

        # Add unknown customer columns if tracking unknown customers
        if include_unknown:
            unknown_configs = [
                (cols.agg.unit_spend_unknown, True),
                (cols.agg.transaction_id_unknown, True),
                (cols.agg.unit_qty_unknown, include_quantity),
                (cols.calc.spend_per_trans_unknown, True),
                (cols.calc.price_per_unit_unknown, include_quantity),
                (cols.calc.units_per_trans_unknown, include_quantity),
            ]
            column_configs.extend(unknown_configs)

            # Add total columns
            total_configs = [
                (cols.agg.unit_spend_total, True),
                (cols.agg.transaction_id_total, True),
                (cols.agg.unit_qty_total, include_quantity),
                (cols.calc.spend_per_trans_total, True),
                (cols.calc.price_per_unit_total, include_quantity),
                (cols.calc.units_per_trans_total, include_quantity),
            ]
            column_configs.extend(total_configs)

        return [col for col, condition in column_configs if condition]

    @staticmethod
    def _create_typed_literals(
        data: ibis.Table,
        columns: list[str],
        values: list[Any],
    ) -> dict[str, ibis.Scalar]:
        """Create a dictionary of ibis literals, each cast to the corresponding column's type.

        Args:
            data (ibis.Table): The data table containing column type information.
            columns (list[str]): List of column names.
            values (list[Any]): List of values to convert to typed literals.

        Returns:
            dict[str, ibis.Scalar]: Column names mapped to typed literals, used as rollup labels.

        Raises:
            ValueError: If a value can't be cast to its column's type.
        """
        mutations = {}
        for col, value in zip(columns, values, strict=True):
            col_type = data[col].type()
            msg = (
                f"rollup_value {value!r} can't be stored in column '{col}' ({col_type}). Pass a rollup_value "
                "of that type, or cast the column to str."
            )
            # ibis coerces any value to a boolean without raising, so "Total" would label the total row True.
            if col_type.is_boolean() and value is not None and not isinstance(value, bool):
                raise ValueError(msg)
            try:
                mutations[col] = ibis.literal(value, type=col_type)
            except (TypeError, ValueError) as err:
                raise ValueError(msg) from err
        return mutations

    @staticmethod
    def _validate_expected_segments(
        data: ibis.Table,
        expected_segments: pd.DataFrame,
        segment_col: list[str],
    ) -> ibis.Table:
        """Validate expected_segments against the data.

        Args:
            data (ibis.Table): The transaction data.
            expected_segments (pd.DataFrame): The caller's expected segment values.
            segment_col (list[str]): The validated segment columns.

        Returns:
            ibis.Table: The expected segment combinations without nulls, cast to the data's types.

        Raises:
            ValueError: If expected_segments' columns aren't exactly segment_col.
            TypeError: If expected_segments is not a pandas DataFrame, or a column of it can't be compared with the
                data's.
        """
        ensure_dataframe(expected_segments, "expected_segments")
        expected = ensure_ibis_table(expected_segments, "expected_segments")
        if set(expected.columns) != set(segment_col):
            msg = (
                f"expected_segments must have exactly the segment_col columns {segment_col}. "
                f"Got {list(expected.columns)}."
            )
            raise ValueError(msg)
        for col in expected.columns:
            try:
                data[col] == expected[col]  # noqa: B015 - only checks the types compare
            except IbisTypeError as err:
                msg = (
                    f"expected_segments column '{col}' ({expected[col].type()}) can't be compared with the data's "
                    f"({data[col].type()}). Give it the data's type."
                )
                raise TypeError(msg) from err
        # Cast before matching: a value cast only after the join would miss its row and then duplicate it. A null
        # never matches in the join either, so it would add a padded copy beside the observed row.
        return expected.cast({col: data[col].type() for col in expected.columns}).drop_null()

    @staticmethod
    def _validate_grouping_sets_params(
        grouping_sets: Literal["rollup", "cube", "total"] | list[tuple[str, ...]] | None,
    ) -> None:
        """Validate grouping_sets parameter (type checking only).

        Column validation happens in _generate_grouping_sets() since it requires segment_col.

        Args:
            grouping_sets (Literal["rollup", "cube", "total"] | list[tuple[str, ...]] | None): The
                grouping_sets parameter value.

        Raises:
            ValueError: If grouping_sets is not a valid value or is an empty list.
            TypeError: If grouping_sets is not a str, list or None, or is a list containing a non-tuple element.
        """
        if grouping_sets is None:
            return

        if isinstance(grouping_sets, str):
            if grouping_sets not in ["rollup", "cube", "total"]:
                msg = (
                    f"grouping_sets must be 'rollup', 'cube', 'total', a list of tuples,"
                    f" or None. Got: '{grouping_sets}'"
                )
                raise ValueError(msg)

        elif isinstance(grouping_sets, list):
            if len(grouping_sets) == 0:
                raise ValueError("grouping_sets list cannot be empty")

            for item in grouping_sets:
                if not isinstance(item, tuple):
                    msg = (
                        f"Each element must be a tuple of segment_col names. Got: {type(item).__name__}. "
                        "Pass e.g. [('category_1_name',), ()], or 'total', 'rollup' or 'cube'."
                    )
                    raise TypeError(msg)

        else:
            msg = (
                "grouping_sets must be 'rollup', 'cube', 'total', a list of tuples, or None. "
                f"Got {type(grouping_sets).__name__}. Pass e.g. 'total' or [('category_1_name',), ()]."
            )
            raise TypeError(msg)

    @staticmethod
    def _flatten_item(item: tuple) -> list[tuple[str, ...]]:
        """Flatten a single grouping_sets item into explicit grouping sets.

        Structural detection: a tuple of strings is an explicit grouping set (returned as-is);
        a tuple containing a list is a specification — exactly one cube()/rollup() result plus
        str fixed columns, which are appended as a suffix to every set.

        Args:
            item (tuple): A tuple that is either an explicit grouping set or a specification.

        Returns:
            list[tuple[str, ...]]: List of one or more grouping sets.

        Raises:
            ValueError: If the specification contains multiple cube()/rollup() results or an
                empty cube()/rollup() result.
            TypeError: If the item holds an element that is neither a str nor, in a specification, a
                list of tuples.

        Example:
            >>> _flatten_item(("region", "store"))
            [("region", "store")]
            >>>
            >>> # Specification (cube() result + fixed column)
            >>> cube_result = [("region", "store"), ("region",), ("store",), ()]
            >>> _flatten_item((cube_result, "date"))
            [("region", "store", "date"), ("region", "date"), ("store", "date"), ("date",)]
        """
        # Checked before hashing: dict.fromkeys and the column checks need hashable str columns.
        non_str = [elem for elem in item if not isinstance(elem, str | list)]
        if len(non_str) > 0:
            msg = f"Grouping set columns must be segment_col names (str). Got {type(non_str[0]).__name__} in {item!r}."
            raise TypeError(msg)

        # Check if tuple contains a list (cube()/rollup() result)
        has_list = any(isinstance(elem, list) for elem in item)

        if not has_list:
            # Explicit grouping set - all elements are strings
            return [item]

        # Specification to flatten - must contain exactly one cube()/rollup() result + optional fixed columns
        grouping_sets_list = None
        fixed_cols = []

        for element in item:
            if isinstance(element, list):
                # This is a cube()/rollup() result (list of tuples)
                if grouping_sets_list is not None:
                    raise ValueError("Only one cube()/rollup() call allowed per specification")
                if not all(isinstance(gs, tuple) for gs in element):
                    msg = (
                        "A list in a specification tuple must be a cube()/rollup() result (a list of tuples). "
                        "Pass e.g. [(cube('region', 'store'), 'date')], or list explicit sets as tuples."
                    )
                    raise TypeError(msg)
                grouping_sets_list = element
            else:
                fixed_cols.append(element)

        # Validate cube()/rollup() result is not empty
        if len(grouping_sets_list) == 0:
            raise ValueError("Specification tuple must contain non-empty cube() or rollup() result")

        # Flatten: append fixed columns to each set
        fixed_suffix = tuple(fixed_cols)
        return [gs + fixed_suffix for gs in grouping_sets_list]

    @staticmethod
    def _generate_grouping_sets(
        segment_col: list[str],
        grouping_sets: Literal["rollup", "cube", "total"] | list[tuple[str, ...] | tuple[list | str, ...]] | None,
    ) -> list[tuple[str, ...]]:
        """Generate the grouping sets for a grouping_sets mode.

        "rollup"/"cube" delegate to rollup()/cube(); "total" yields the full grouping plus the
        () grand total. List mode flattens each item, drops duplicate sets (keeping the first),
        and validates that the sets and segment_col cover each other. None yields the full
        segment grouping alone.

        Args:
            segment_col (list[str]): The segment columns to generate grouping sets for.
            grouping_sets (Literal["rollup", "cube", "total"] | list[tuple[str, ...]] | None): Grouping sets mode.

        Returns:
            list[tuple[str, ...]]: List of grouping set tuples; the empty tuple () represents
                the grand total.

        Raises:
            ValueError: If a grouping set references a column not in segment_col, or a
                segment_col column is missing from every grouping set.
            TypeError: If grouping_sets is none of the handled modes.

        Example:
            >>> _generate_grouping_sets(["region", "store"], "total")
            [("region", "store"), ()]
        """
        # Handle string shortcuts - delegate to helper functions
        if grouping_sets == "rollup":
            return rollup(*segment_col)

        if grouping_sets == "cube":
            return cube(*segment_col)

        if grouping_sets == "total":
            return [tuple(segment_col), ()]

        # Handle list of tuples - flatten each item
        if isinstance(grouping_sets, list):
            expanded = []
            for item in grouping_sets:
                expanded.extend(SegTransactionStats._flatten_item(item))

            # A dict, not set(): str hashing is randomized per process, so set order would make the SQL text (and so
            # warehouse result caching) differ between runs. Keyed on the column set: ("a", "b") is ("b", "a").
            first_by_cols = {}
            for gs in expanded:
                first_by_cols.setdefault(frozenset(gs), gs)
            expanded = list(first_by_cols.values())

            # Validate columns (applies to list modes)
            all_mentioned_cols = {col for gs in expanded for col in gs}
            invalid_cols = all_mentioned_cols - set(segment_col)
            if invalid_cols:
                msg = (
                    f"Columns {sorted(invalid_cols)} in grouping_sets not found in segment_col {segment_col}. "
                    f"grouping_sets entries are tuples of segment_col names, e.g. [({segment_col[0]!r},), ()]."
                )
                raise ValueError(msg)

            unmentioned_cols = set(segment_col) - all_mentioned_cols
            if unmentioned_cols:
                msg = (
                    f"Columns {sorted(unmentioned_cols)} in segment_col are not mentioned in any grouping set. "
                    f"All segment_col columns must appear in at least one grouping set. "
                    f"Either remove these columns from segment_col or include them in at least one grouping set."
                )
                raise ValueError(msg)

            return expanded

        if grouping_sets is None:
            return [tuple(segment_col)]

        msg = f"Unhandled grouping_sets: {grouping_sets!r}"
        raise TypeError(msg)

    @staticmethod
    def _execute_grouping_sets(
        data: ibis.Table,
        grouping_sets: list[tuple[str, ...]],
        segment_col: list[str],
        rollup_value: list[Any],
        aggs: dict[str, Any],
        expected_segments: ibis.Table | None,
        fill_cols: list[str],
    ) -> ibis.Table:
        """Execute all grouping sets and union the results.

        Handles all grouping sets uniformly: the base grouping, rollup subsets, and the ()
        grand total (no GROUP BY). Each set is aggregated independently and the results are
        unioned; segment columns not in a set are mutated to the corresponding rollup_value
        (typed literals).

        Args:
            data (ibis.Table): The data table to aggregate.
            grouping_sets (list[tuple[str, ...]]): List of grouping set tuples to execute;
                the empty tuple () means grand total.
            segment_col (list[str]): All segment columns (used for mutation).
            rollup_value (list[Any]): Rollup values for each segment column.
            aggs (dict[str, Any]): Aggregation specifications.
            expected_segments (ibis.Table | None): Every segment_col combination the rows must cover; each grouping
                set gets the combinations of its own columns.
            fill_cols (list[str]): The aggregates that are 0 on a padded row.

        Returns:
            ibis.Table: Union of all grouping set results.
        """
        results = []

        for gs in grouping_sets:
            if len(gs) == 0:
                # Grand total: aggregate all data, no GROUP BY
                result = data.aggregate(**aggs)
                # Mutate ALL segment columns to rollup_value
                mutations = SegTransactionStats._create_typed_literals(data, segment_col, rollup_value)
                result = result.mutate(**mutations)
            else:
                # Regular grouping: group by specified columns
                group_cols = list(gs)
                result = data.group_by(group_cols).aggregate(**aggs)
                if expected_segments is not None:
                    result = _pad_segments(
                        result, expected_segments.select(group_cols).distinct(), group_cols, fill_cols
                    )

                # Mutate columns NOT in this grouping set to rollup_value
                mutation_cols = [col for col in segment_col if col not in gs]
                if len(mutation_cols) > 0:
                    mutation_values = [rollup_value[segment_col.index(col)] for col in mutation_cols]
                    mutations = SegTransactionStats._create_typed_literals(data, mutation_cols, mutation_values)
                    result = result.mutate(**mutations)

            results.append(result)

        # Union all results - first result is the base, union the rest
        return results[0].union(*results[1:]) if len(results) > 1 else results[0]

    @staticmethod
    def _execute_grouping_sets_native(
        data: ibis.Table,
        grouping_sets: list[tuple[str, ...]],
        segment_col: list[str],
        rollup_value: list[Any],
        aggs: dict[str, Any],
        expected_segments: ibis.Table | None,
        fill_cols: list[str],
    ) -> ibis.Table:
        """Execute all grouping sets in a single backend-native ``GROUP BY GROUPING SETS`` pass.

        Equivalent in output to :meth:`_execute_grouping_sets`, but scans the source once instead of
        once per grouping set. Only valid for backends in :data:`_NATIVE_GROUPING_SETS_BACKENDS` whose
        data lives in a real table (not an in-memory table); the caller is responsible for that gate.

        Args:
            data (ibis.Table): The data table to aggregate.
            grouping_sets (list[tuple[str, ...]]): Grouping set tuples; ``()`` means grand total.
            segment_col (list[str]): All segment columns.
            rollup_value (list[Any]): Rollup label per segment column.
            aggs (dict[str, Any]): Aggregation specifications.
            expected_segments (ibis.Table | None): Every segment_col combination the rows must cover; each grouping
                set gets the combinations of its own columns.
            fill_cols (list[str]): The aggregates that are 0 on a padded row.

        Returns:
            ibis.Table: Aggregated table with rollup labels applied. Same rows and columns as the
                union path; column order is normalized later by the ``.df`` property.
        """
        backend = data.get_backend()
        compiler = getattr(sql_compilers, backend.name).compiler

        base = data.group_by(segment_col).aggregate(**aggs)

        # Lengthen the flag prefix until it can't collide with a real output column (else schema merge breaks).
        prefix = "grouping_flag_"  # Letter-led so every dialect (incl. Oracle) accepts it
        while any(f"{prefix}{i}" in base.columns for i in range(len(segment_col))):
            prefix = f"_{prefix}"
        flag_names = [f"{prefix}{i}" for i in range(len(segment_col))]

        # Rewrite ibis's own compiled AST directly (no SQL-string round trip; reuses ibis's per-backend dialect).
        tree = compiler.to_sqlglot(base.unbind())
        # to_sqlglot returns a list of statements on some backends (e.g. BigQuery scalar UDFs); the SELECT is last.
        tree = tree[-1] if isinstance(tree, list) else tree
        _rewrite_to_grouping_sets(tree, grouping_sets, segment_col, flag_names)
        native_sql = tree.sql(dialect=compiler.dialect)

        # Pass the known schema so con.sql skips inference (it mis-types float aggregates on e.g. Oracle).
        out_schema = ibis.schema({**base.schema(), **dict.fromkeys(flag_names, "int32")})
        gs_table = backend.sql(native_sql, schema=out_schema)

        # Rolled-up columns come back NULL; GROUPING(col) == 1 marks them, so replace with rollup_value. A column
        # every set keeps is never rolled up, so its rollup_value needn't fit its type (as on the union path).
        rolled = {
            col: value
            for col, value in zip(segment_col, rollup_value, strict=True)
            if any(col not in gs for gs in grouping_sets)
        }
        typed_values = SegTransactionStats._create_typed_literals(data, list(rolled), list(rolled.values()))
        labelled = gs_table.mutate(
            **{
                col: ibis.ifelse(gs_table[flag] == 1, typed_values[col], gs_table[col])
                for col, flag in zip(segment_col, flag_names, strict=True)
                if col in typed_values
            },
        )
        if expected_segments is not None:
            # One padding row per listed combination of each set's columns, labelled and flagged like that set's rows.
            # The flags keep each set's padding to its own rows and give the ON clause equalities to hash-join on.
            grids = [
                expected_segments.select(*gs)
                .distinct()
                .mutate(
                    **{col: typed_values[col] for col in segment_col if col not in gs},
                    **{
                        flag: ibis.literal(int(col not in gs), type="int32")
                        for col, flag in zip(segment_col, flag_names, strict=True)
                    },
                )
                .select(*segment_col, *flag_names)
                for gs in grouping_sets
                if len(gs) > 0
            ]
            grid = grids[0].union(*grids[1:], distinct=False) if len(grids) > 1 else grids[0]
            # Flags lead the keys: unlike a rollup label, a flag is never null.
            labelled = _pad_segments(
                labelled,
                grid,
                [*flag_names, *segment_col],
                fill_cols,
                null_safe_cols=frozenset(col for col, value in rolled.items() if value is None),
            )
        return labelled.drop(*flag_names)

    @staticmethod
    def _build_standard_aggs(
        data: ibis.Table,
        extra_aggs: dict[str, tuple[str, str]] | None = None,
    ) -> dict[str, Any]:
        """Build standard aggregations without unknown customer tracking.

        Only aggregates columns present in the data (hence the customer and quantity columns
        are conditional); extra_aggs are merged in.

        Args:
            data (ibis.Table): The data table.
            extra_aggs (dict[str, tuple[str, str]] | None): Additional aggregations.

        Returns:
            dict[str, Any]: Aggregation specifications.
        """
        cols = ColumnHelper()
        agg_specs = [
            (cols.agg.unit_spend, cols.unit_spend, "sum"),
            (cols.agg.transaction_id, cols.transaction_id, "nunique"),
            (cols.agg.unit_qty, cols.unit_qty, "sum"),
            (cols.agg.customer_id, cols.customer_id, "nunique"),
        ]

        aggs = {agg_name: getattr(data[col], func)() for agg_name, col, func in agg_specs if col in data.columns}

        # Add extra aggregations if provided
        if extra_aggs:
            aggs.update({agg_name: get_aggregation(data[col], func)() for agg_name, (col, func) in extra_aggs.items()})

        return aggs

    @staticmethod
    def _build_unknown_aggs(
        data: ibis.Table,
        unknown_flag: ibis.expr.types.BooleanColumn,
        extra_aggs: dict[str, tuple[str, str]] | None = None,
    ) -> dict[str, Any]:
        """Build aggregations with unknown customer tracking.

        Spend, transactions, units and each extra_aggs column get identified, `_unknown`, and
        `_total` variants; customers get only the identified count.

        Args:
            data (ibis.Table): The data table.
            unknown_flag (ibis.expr.types.BooleanColumn): Boolean flag identifying unknown customers.
            extra_aggs (dict[str, tuple[str, str]] | None): Additional aggregations.

        Returns:
            dict[str, Any]: Aggregation specifications for identified, unknown, and total variants.
        """
        cols = ColumnHelper()
        aggs = {}

        # Identified customers only (where NOT unknown)
        # Use coalesce to ensure proper types: int for counts, float for sums
        aggs[cols.agg.unit_spend] = data[cols.unit_spend].sum(where=~unknown_flag).coalesce(0.0)
        aggs[cols.agg.transaction_id] = data[cols.transaction_id].nunique(where=~unknown_flag).coalesce(0)
        aggs[cols.agg.customer_id] = data[cols.customer_id].nunique(where=~unknown_flag).coalesce(0)
        if cols.unit_qty in data.columns:
            aggs[cols.agg.unit_qty] = data[cols.unit_qty].sum(where=~unknown_flag).coalesce(0)

        # Unknown customers (where unknown)
        # Use coalesce to ensure proper types: int for counts, float for sums
        aggs[cols.agg.unit_spend_unknown] = data[cols.unit_spend].sum(where=unknown_flag).coalesce(0.0)
        aggs[cols.agg.transaction_id_unknown] = data[cols.transaction_id].nunique(where=unknown_flag).coalesce(0)
        if cols.unit_qty in data.columns:
            aggs[cols.agg.unit_qty_unknown] = data[cols.unit_qty].sum(where=unknown_flag).coalesce(0)

        # Total (all customers)
        aggs[cols.agg.unit_spend_total] = data[cols.unit_spend].sum()
        aggs[cols.agg.transaction_id_total] = data[cols.transaction_id].nunique()
        if cols.unit_qty in data.columns:
            aggs[cols.agg.unit_qty_total] = data[cols.unit_qty].sum()

        # Add extra aggregations with three variants
        if extra_aggs:
            suffix_unknown = get_option("column.suffix.unknown_customer")
            suffix_total = get_option("column.suffix.total")
            for agg_name, (col, func) in extra_aggs.items():
                identified = get_aggregation(data[col], func)(where=~unknown_flag)
                unknown = get_aggregation(data[col], func)(where=unknown_flag)
                if func in _ADDITIVE_AGG_FUNCS:
                    identified, unknown = identified.coalesce(0), unknown.coalesce(0)
                aggs[agg_name] = identified
                aggs[f"{agg_name}_{suffix_unknown}"] = unknown
                aggs[f"{agg_name}_{suffix_total}"] = get_aggregation(data[col], func)()

        return aggs

    @staticmethod
    def _calc_seg_stats(
        data: ibis.Table,
        segment_col: list[str],
        extra_aggs: dict[str, tuple[str, str]],
        rollup_value: Any | list[Any],  # noqa: ANN401 - Any is required for ibis.literal typing
        unknown_customer_value: int | str | ibis.expr.types.NullScalar | None,
        grouping_sets: Literal["rollup", "cube", "total"] | list[tuple[str, ...]] | None,
        expected_segments: ibis.Table | None,
    ) -> ibis.Table:
        """Calculate the transaction statistics by segment as a lazy ibis expression.

        Aggregates each grouping set (see _generate_grouping_sets) and unions the results, then
        derives the ratio metrics with nullif(0) so zero denominators yield NULL instead of a
        division error. Uses the native single-scan GROUPING SETS path when the
        optimization.use_native_sql option is set, there is more than one grouping set, the
        backend supports GROUPING SETS, and the data is not an in-memory table.

        Args:
            data (ibis.Table): The transaction data.
            segment_col (list[str]): The columns to use for the segmentation.
            extra_aggs (dict[str, tuple[str, str]]): Additional aggregations (see __init__).
            rollup_value (Any | list[Any]): Rollup label(s); a list must match the segment_col length.
            unknown_customer_value (int | str | ibis.expr.types.NullScalar | None): The
                data.unknown_customer_value option's value; None splits out no unknown customers.
            grouping_sets (Literal["rollup", "cube", "total"] | list[tuple[str, ...]] | None): Grouping sets mode.
            expected_segments (ibis.Table | None): Validated segment combinations to pad with.

        Returns:
            ibis.Table: The transaction statistics by segment.

        Raises:
            ValueError: If rollup_value is a list whose length does not match segment_col, or if
                unknown_customer_value is set but the customer_id column is missing.
            TypeError: If unknown_customer_value can't be compared with the customer_id column.
        """
        cols = ColumnHelper()

        # segment_col arrives pre-validated from __init__; no re-validation needed here.
        # Normalize rollup_value to always be a list matching segment_col length
        rollup_value = [rollup_value] * len(segment_col) if not isinstance(rollup_value, list) else rollup_value

        # Validate rollup_value list length
        if len(rollup_value) != len(segment_col):
            msg = (
                f"If rollup_value is a list, its length must match the number of segment"
                f" columns. Expected {len(segment_col)}, got {len(rollup_value)}"
            )
            raise ValueError(msg)

        unknown_flag = None if unknown_customer_value is None else unknown_customer_flag(data, unknown_customer_value)

        # Build aggregations based on unknown customer tracking
        aggs = (
            SegTransactionStats._build_unknown_aggs(data, unknown_flag, extra_aggs)
            if unknown_flag is not None
            else SegTransactionStats._build_standard_aggs(data, extra_aggs)
        )

        grouping_sets_list = SegTransactionStats._generate_grouping_sets(segment_col, grouping_sets)
        null_aggs = {name for name, (_, func) in extra_aggs.items() if func not in _ADDITIVE_AGG_FUNCS}
        if unknown_flag is not None:
            suffixes = [get_option("column.suffix.unknown_customer"), get_option("column.suffix.total")]
            null_aggs |= {f"{name}_{suffix}" for name in null_aggs for suffix in suffixes}
        fill_cols = [name for name in aggs if name not in null_aggs]

        # Native GROUPING SETS only pays off by fusing 2+ sets into one scan; a single set has no benefit.
        use_native = (
            get_option("optimization.use_native_sql")
            and len(grouping_sets_list) > 1
            and data.get_backend().name in _NATIVE_GROUPING_SETS_BACKENDS
            and len(data.op().find(ops.InMemoryTable)) == 0
        )
        execute = (
            SegTransactionStats._execute_grouping_sets_native
            if use_native
            else SegTransactionStats._execute_grouping_sets
        )
        final_metrics = execute(
            data,
            grouping_sets_list,
            segment_col,
            rollup_value,
            aggs,
            expected_segments,
            fill_cols,
        )

        final_metrics = decimals_to_float(final_metrics, keys=segment_col)

        # Calculate derived metrics
        # Note: .nullif(0) converts zero denominators to NULL, preventing division by zero errors.
        # Some database backends (e.g., SQL Server) raise errors on X/0 rather than returning NULL.
        final_metrics = final_metrics.mutate(
            **{
                cols.calc.spend_per_trans: ibis._[cols.agg.unit_spend] / ibis._[cols.agg.transaction_id].nullif(0),
            },
        )

        if cols.unit_qty in data.columns:
            final_metrics = final_metrics.mutate(
                **{
                    cols.calc.price_per_unit: ibis._[cols.agg.unit_spend] / ibis._[cols.agg.unit_qty].nullif(0),
                    cols.calc.units_per_trans: ibis._[cols.agg.unit_qty]
                    / ibis._[cols.agg.transaction_id].nullif(0).cast("float"),
                },
            )

        if cols.customer_id in data.columns:
            final_metrics = final_metrics.mutate(
                **{
                    cols.calc.spend_per_cust: ibis._[cols.agg.unit_spend] / ibis._[cols.agg.customer_id].nullif(0),
                    cols.calc.trans_per_cust: ibis._[cols.agg.transaction_id]
                    / ibis._[cols.agg.customer_id].nullif(0).cast("float"),
                },
            )

        # Add derived metrics for unknown and total when tracking unknown customers
        if unknown_flag is not None:
            # Unknown customer derived metrics
            final_metrics = final_metrics.mutate(
                **{
                    cols.calc.spend_per_trans_unknown: ibis._[cols.agg.unit_spend_unknown]
                    / ibis._[cols.agg.transaction_id_unknown].nullif(0),
                },
            )

            # Total derived metrics
            final_metrics = final_metrics.mutate(
                **{
                    cols.calc.spend_per_trans_total: ibis._[cols.agg.unit_spend_total]
                    / ibis._[cols.agg.transaction_id_total].nullif(0),
                },
            )

            # Quantity-based derived metrics for unknown and total
            if cols.unit_qty in data.columns:
                final_metrics = final_metrics.mutate(
                    **{
                        cols.calc.price_per_unit_unknown: ibis._[cols.agg.unit_spend_unknown]
                        / ibis._[cols.agg.unit_qty_unknown].nullif(0),
                        cols.calc.units_per_trans_unknown: ibis._[cols.agg.unit_qty_unknown]
                        / ibis._[cols.agg.transaction_id_unknown].nullif(0).cast("float"),
                        cols.calc.price_per_unit_total: ibis._[cols.agg.unit_spend_total]
                        / ibis._[cols.agg.unit_qty_total].nullif(0),
                        cols.calc.units_per_trans_total: ibis._[cols.agg.unit_qty_total]
                        / ibis._[cols.agg.transaction_id_total].nullif(0).cast("float"),
                    },
                )

        return final_metrics

    @functools.cached_property
    def df(self) -> pd.DataFrame:
        """Returns the materialized dataframe of transaction statistics by segment.

        Executes the lazy `.table`. Column order: segment_col, then the standard metrics
        (option names), then the extra_aggs columns.
        """
        cols = ColumnHelper()
        include_quantity = cols.agg.unit_qty in self.table.columns
        include_customer = cols.agg.customer_id in self.table.columns
        include_unknown = self._split_unknown_customers
        col_order = [
            *self.segment_col,
            *SegTransactionStats._get_col_order(
                include_quantity=include_quantity,
                include_customer=include_customer,
                include_unknown=include_unknown,
            ),
        ]

        # Add any extra aggregation columns to the column order
        if self.extra_aggs:
            if include_unknown:
                # Add identified, unknown, and total variants for each extra agg
                suffix_unknown = get_option("column.suffix.unknown_customer")
                suffix_total = get_option("column.suffix.total")
                for agg_name in self.extra_aggs:
                    col_order.append(agg_name)
                    col_order.append(f"{agg_name}_{suffix_unknown}")
                    col_order.append(f"{agg_name}_{suffix_total}")
            else:
                col_order.extend(self.extra_aggs.keys())

        return self.table.execute()[col_order]
