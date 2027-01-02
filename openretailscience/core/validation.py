"""Internal validation helpers consumed by other openretailscience modules."""

from __future__ import annotations

import datetime as dt
import numbers
from importlib.metadata import entry_points
from typing import TYPE_CHECKING

import ibis
import ibis.expr.operations as ops
import pandas as pd
from ibis.common.annotations import ValidationError
from ibis.common.exceptions import IbisError, IbisTypeError
from ibis.expr.types import Expr, NullScalar, Scalar

from openretailscience.options import get_option, list_options

if TYPE_CHECKING:
    from collections.abc import Iterable


VALID_SORT_ORDERS = ("asc", "ascending", "desc", "descending")
_EXTRA_AGG_SPEC_LEN = 2  # each extra_aggs value is a (source_col, agg_func) pair
_COMMON_AGG_FUNCS = ("sum", "mean", "min", "max", "count", "nunique")
_CONNECTING_DOCS_URL = "https://openretailscience.datasimply.co/getting_started/connecting_to_data/"

#: Period aliases (case-insensitive, short and long forms) mapped to their canonical word.
PERIOD_ALIASES: dict[str, str] = {
    "d": "day",
    "day": "day",
    "days": "day",
    "w": "week",
    "wk": "week",
    "week": "week",
    "weeks": "week",
    "m": "month",
    "mo": "month",
    "month": "month",
    "months": "month",
    "q": "quarter",
    "qtr": "quarter",
    "quarter": "quarter",
    "quarters": "quarter",
    "y": "year",
    "yr": "year",
    "year": "year",
    "years": "year",
}


def ensure_ibis_table(
    data: pd.DataFrame | ibis.Table,
    param_name: str = "data",
    *,
    accept_pandas: bool = True,
) -> ibis.Table:
    """Convert pandas DataFrame to ibis Table, or validate input is an ibis Table.

    Args:
        data (pd.DataFrame | ibis.Table): Input data to convert or validate.
        param_name (str): The caller's parameter name to surface in error messages.
            Defaults to ``"data"``.
        accept_pandas (bool): Convert a pandas DataFrame. False rejects it, for callers that also take
            expressions built from the table, which pandas can't provide. Defaults to True.

    Returns:
        ibis.Table: An ibis Table representation of the input data.

    Raises:
        TypeError: If data is neither a pandas DataFrame nor an ibis Table, has a pandas period column, or is a pandas
            DataFrame when ``accept_pandas`` is False.
    """
    if accept_pandas and isinstance(data, pd.DataFrame):
        period_cols = [col for col, dtype in data.dtypes.items() if isinstance(dtype, pd.PeriodDtype)]
        if len(period_cols) > 0:
            msg = (
                f"Columns {period_cols} have a pandas period dtype, which isn't supported. "
                "Convert them with .astype(str) or .dt.to_timestamp()."
            )
            raise TypeError(msg)
        return ibis.memtable(data)
    if isinstance(data, ibis.Table):
        return data
    expected = "either a pandas DataFrame or an Ibis Table" if accept_pandas else "an Ibis Table"
    msg = f"{param_name} must be {expected}. Got {type(data).__name__}."
    if isinstance(data, pd.DataFrame):
        msg += f" Convert it with {param_name} = ibis.memtable(df) and build the conditions from {param_name}."
        raise TypeError(msg)
    # Most backends' own objects live in a module named after them: _duckdb, pyspark.sql.dataframe. Drivers such as
    # pyodbc don't.
    module_parts = type(data).__module__.lstrip("_").split(".")
    backend = next((name for name in entry_points(group="ibis.backends").names if name in module_parts), "<backend>")
    msg += (
        f" To query a database, connect through Ibis with con = ibis.{backend}.connect(...) "
        f"and pass con.table('<your table>'). See {_CONNECTING_DOCS_URL}"
    )
    raise TypeError(msg)


def ensure_dataframe(df: pd.DataFrame, param_name: str) -> None:
    """Validate that a parameter is a pandas DataFrame, for code that has no Ibis path.

    Args:
        df (pd.DataFrame): The value supplied by the caller.
        param_name (str): The parameter name to surface in error messages.

    Raises:
        TypeError: If ``df`` is not a pandas DataFrame.
    """
    if not isinstance(df, pd.DataFrame):
        msg = f"{param_name} must be a pandas DataFrame. Got {type(df).__name__}."
        raise TypeError(msg)


def ensure_excludes_customer_col(columns: list[str], param_name: str) -> None:
    """Reject grouping columns that include the customer column, for analyses already grouped by customer.

    Args:
        columns (list[str]): The caller's grouping columns.
        param_name (str): The parameter name to surface in error messages.

    Raises:
        ValueError: If ``columns`` contains the ``column.customer_id`` option's column.
    """
    customer_col = get_option("column.customer_id")
    if customer_col in columns:
        msg = (
            f"{param_name} must not include the customer column '{customer_col}'; "
            "this analysis already groups by customer."
        )
        raise ValueError(msg)


def ensure_columns(
    data: pd.DataFrame | ibis.Table,
    columns: str | list[str],
    param_name: str,
) -> list[str]:
    """Normalize a column parameter to a list and validate it against a DataFrame/Table.

    Args:
        data (pd.DataFrame | ibis.Table): The data whose columns must contain the requested names.
        columns (str | list[str]): Column name or list of column names to validate.
        param_name (str): The caller's parameter name to surface in error messages
            (e.g. ``"group_col"`` or ``"segment_col"``).

    Returns:
        list[str]: A fresh list of validated column names.

    Raises:
        TypeError: If ``columns`` is neither a string nor a list.
        TypeError: If ``columns`` is a list whose elements are not all strings.
        ValueError: If ``columns`` is an empty list.
        ValueError: If any requested column is missing from ``data``.
    """
    if isinstance(columns, str):
        normalized = [columns]
    elif isinstance(columns, list):
        normalized = list(columns)
    else:
        msg = f"{param_name} must be a string or list of strings. Got {type(columns).__name__}."
        raise TypeError(msg)

    if len(normalized) == 0:
        msg = f"{param_name} must not be an empty list."
        raise ValueError(msg)

    if not all(isinstance(col, str) for col in normalized):
        bad_types = sorted({type(col).__name__ for col in normalized if not isinstance(col, str)})
        msg = f"{param_name} must contain only strings. Got element types: {bad_types}."
        raise TypeError(msg)

    missing_cols = sorted(set(normalized) - set(data.columns))
    if len(missing_cols) > 0:
        msg = f"{param_name} references columns not present in the data: {missing_cols}."
        raise ValueError(msg)

    return normalized


def ensure_single_column(data: pd.DataFrame | ibis.Table, column: str, param_name: str) -> None:
    """Validate a parameter that takes exactly one column name.

    Args:
        data (pd.DataFrame | ibis.Table): The data whose columns must contain the name.
        column (str): The column name to validate.
        param_name (str): The caller's parameter name to surface in error messages.

    Raises:
        TypeError: If ``column`` is not a string.
        ValueError: If ``column`` is missing from ``data``.
    """
    if not isinstance(column, str):
        msg = f"{param_name} must be a single column name. Got {type(column).__name__}."
        raise TypeError(msg)
    ensure_columns(data, column, param_name)


def ensure_numeric_column(data: ibis.Table, column: str, param_name: str) -> None:
    """Validate that a column named by a parameter holds numbers.

    Args:
        data (ibis.Table): The table holding the column.
        column (str): The column name, already known to be in ``data``.
        param_name (str): The caller's parameter name to surface in error messages.

    Raises:
        TypeError: If the column is not numeric.
    """
    col_type = data[column].type()
    if not col_type.is_numeric():
        msg = f"{param_name} must be a numeric column. Got {col_type}."
        raise TypeError(msg)


def ensure_columns_within(columns: list[str], within: list[str], param_name: str, within_name: str) -> None:
    """Validate that every column of one parameter is also named by another.

    Args:
        columns (list[str]): The column names to validate.
        within (list[str]): The column names they must be among.
        param_name (str): The caller's parameter name for ``columns``.
        within_name (str): The caller's parameter name for ``within``.

    Raises:
        ValueError: If a column of ``columns`` is not in ``within``.
    """
    outside = next((col for col in columns if col not in within), None)
    if outside is not None:
        msg = f"{param_name} column '{outside}' must also be in {within_name}. Got {within_name} {within}."
        raise ValueError(msg)


def ensure_data_has_columns(data: pd.DataFrame | ibis.Table, columns: list[str]) -> None:
    """Verify the input data contains every column the function requires.

    Use when the column list is built internally from defaults or aggregated from
    multiple sources (i.e. there is no single user-facing parameter to blame).
    For validating a single column parameter supplied by the caller, use
    ``ensure_columns`` instead so the parameter name appears in error messages.

    Args:
        data (pd.DataFrame | ibis.Table): The data being inspected.
        columns (list[str]): Column names that must be present in ``data``.

    Raises:
        TypeError: If ``columns`` is not a list (e.g. a bare string would otherwise be
            iterated as characters and silently produce a meaningless "missing columns" error).
        ValueError: If any of the listed columns is missing from ``data``.
    """
    if not isinstance(columns, list):
        msg = f"columns must be a list of column names. Got {type(columns).__name__}."
        raise TypeError(msg)
    missing = sorted(set(columns) - set(data.columns))
    if len(missing) > 0:
        msg = f"Input data is missing required columns: {missing}. The data has columns: {list(data.columns)}."
        # Input columns are column.<name>; deeper keys (column.agg.<name>) name outputs.
        input_options = [key for key in list_options() if key.startswith("column.") and key.count(".") == 1]
        calls = [f"set_option('{key}', '<your column>')" for key in input_options if get_option(key) in missing]
        if len(calls) > 0:
            msg += (
                " If a column is there under another name, map it with openretailscience.options.set_option: "
                f"{'; '.join(calls)}. Also update any argument that passes the old name."
            )
        raise ValueError(msg)


def ensure_value_choice(
    value: str,
    choices: Iterable[str],
    param_name: str,
) -> str:
    """Validate a string parameter against a fixed set of allowed values.

    Matching is case-insensitive; the returned value is the canonical entry
    from ``choices`` (so callers can use it directly in branching or lookup
    logic without further normalization).

    Args:
        value (str): The value supplied by the caller.
        choices (Iterable[str]): The full set of allowed values (any iterable of strings).
        param_name (str): The parameter name to surface in error messages.

    Returns:
        str: The canonical entry from ``choices`` matching ``value``.

    Raises:
        TypeError: If ``value`` is not a string.
        ValueError: If ``value`` is not one of ``choices``.
    """
    if not isinstance(value, str):
        msg = f"{param_name} must be a string. Got {type(value).__name__}."
        raise TypeError(msg)

    choices_list = list(choices)
    lowered = value.lower()
    for choice in choices_list:
        if choice.lower() == lowered:
            return choice

    msg = f"{param_name} must be one of {choices_list}. Got '{value}'."
    raise ValueError(msg)


def ensure_period(value: str, choices: Iterable[str], param_name: str = "period") -> str:
    """Validate a period parameter, accepting case-insensitive aliases and short forms.

    Normalizes ``value`` through :data:`PERIOD_ALIASES` ("d"/"D"/"day"/"days" all resolve to "day"),
    then matches the canonical word against ``choices`` (the caller's allowed periods). Use this for
    any period/date-unit parameter so callers can pass any casing or abbreviation.

    Args:
        value (str): The period supplied by the caller (any alias or casing).
        choices (Iterable[str]): The canonical period words this function allows, e.g. ``("day", "week")``.
        param_name (str): The parameter name to surface in error messages. Defaults to ``"period"``.

    Returns:
        str: The entry from ``choices`` matching ``value`` (the caller's own spelling).

    Raises:
        TypeError: If ``value`` is not a string.
        ValueError: If ``value`` does not resolve to one of ``choices``.
    """
    if not isinstance(value, str):
        msg = f"{param_name} must be a string. Got {type(value).__name__}."
        raise TypeError(msg)

    canonical = PERIOD_ALIASES.get(value.strip().lower())
    choices_list = list(choices)
    if canonical is not None:
        for choice in choices_list:
            if choice.lower() == canonical:
                return choice

    msg = f"{param_name} must be one of {choices_list} (aliases like 'd'/'day' accepted). Got '{value}'."
    raise ValueError(msg)


def ensure_number(value: float, param_name: str) -> None:
    """Validate that a parameter is a real number (numpy scalars included), but not a bool.

    Args:
        value (float): The value supplied by the caller.
        param_name (str): The parameter name to surface in error messages.

    Raises:
        TypeError: If ``value`` is not a real number (``bool`` is rejected).
    """
    # ``bool`` is an ``int`` subclass; reject it so a misrouted flag does not silently pass
    # as 0/1 wherever a numeric value is expected.
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        msg = f"{param_name} must be a number. Got {type(value).__name__}."
        raise TypeError(msg)


def ensure_unit_interval(value: float, param_name: str) -> None:
    """Validate that a numeric parameter lies in the closed unit interval [0, 1].

    Args:
        value (float): The value supplied by the caller (e.g. a percentile).
        param_name (str): The parameter name to surface in error messages.

    Raises:
        TypeError: If ``value`` is not a real number (``bool`` is rejected).
        ValueError: If ``value`` is outside the inclusive range [0, 1].
    """
    ensure_number(value, param_name)
    if not 0.0 <= value <= 1.0:
        msg = f"{param_name} must be between 0 and 1 (inclusive). Got {value}."
        raise ValueError(msg)


def ensure_positive(value: float, param_name: str) -> None:
    """Validate that a numeric parameter is strictly greater than zero.

    Args:
        value (float): The value supplied by the caller (e.g. a churn period in days).
        param_name (str): The parameter name to surface in error messages.

    Raises:
        TypeError: If ``value`` is not an int or float (``bool`` is rejected).
        ValueError: If ``value`` is not strictly positive.
    """
    ensure_number(value, param_name)
    if value <= 0:
        msg = f"{param_name} must be positive. Got {value}."
        raise ValueError(msg)


def ensure_integer(value: int, param_name: str) -> None:
    """Validate that a parameter is an integer (numpy integers included), not a bool or a float.

    Use for parameters that are meaningless at sub-unit granularity (e.g. a whole number of
    days), where a float would silently produce a fractional result.

    Args:
        value (int): The value supplied by the caller.
        param_name (str): The parameter name to surface in error messages.

    Raises:
        TypeError: If ``value`` is not an integer (``bool`` and ``float`` are rejected).
    """
    # ``bool`` is an ``int`` subclass; reject it alongside floats so only true integers pass.
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        msg = f"{param_name} must be an integer. Got {type(value).__name__}."
        raise TypeError(msg)


def ensure_date(value: str | dt.date, param_name: str) -> dt.date:
    """Normalize a date parameter to a ``datetime.date``; a datetime or ``pd.Timestamp`` keeps only its date part.

    A timezone-aware datetime keeps its local date, which can differ from its UTC date.

    Args:
        value (str | datetime.date): The value supplied by the caller.
        param_name (str): The parameter name to surface in error messages.

    Returns:
        datetime.date: The normalized date.

    Raises:
        TypeError: If ``value`` is not a string or ``datetime.date``.
        ValueError: If ``value`` is a string that isn't an ISO date, or is ``pd.NaT``.
    """
    if isinstance(value, str):
        try:
            return dt.date.fromisoformat(value)
        except ValueError as err:
            msg = f"{param_name} must be an ISO 'YYYY-MM-DD' date string. Got {value!r}."
            raise ValueError(msg) from err
    if value is pd.NaT:
        msg = f"{param_name} must be a date. Got NaT."
        raise ValueError(msg)
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    msg = f"{param_name} must be an ISO 'YYYY-MM-DD' date string or a datetime.date. Got {type(value).__name__}."
    raise TypeError(msg)


def unknown_customer_flag(
    data: ibis.Table,
    unknown_customer_value: int | str | NullScalar,
) -> ibis.expr.types.BooleanColumn:
    """Flag the rows the ``data.unknown_customer_value`` option marks as unknown customers.

    A null customer_id is always unknown: ``NULL = -1`` is NULL, so under a sentinel a null ID would otherwise fall
    out of both the identified and the unknown totals.

    Args:
        data (ibis.Table): The transaction data.
        unknown_customer_value (int | str | NullScalar): The option's value, which must not be None.

    Returns:
        ibis.expr.types.BooleanColumn: True on unknown-customer rows.

    Raises:
        ValueError: If ``data`` has no customer_id column.
        TypeError: If ``unknown_customer_value`` can't be compared with the customer_id column.
    """
    customer_col = get_option("column.customer_id")
    if customer_col not in data.columns:
        msg = (
            f"Column '{customer_col}' is required when the data.unknown_customer_value option is set. "
            "Add the column, or switch the option off with option_context('data.unknown_customer_value', None)."
        )
        raise ValueError(msg)
    customer_id = data[customer_col]
    flag = customer_id.isnull()  # noqa: PD003 (ibis API, not pandas)
    if isinstance(unknown_customer_value, NullScalar):
        return flag
    try:
        return flag | (customer_id == unknown_customer_value)
    except IbisTypeError as err:
        msg = (
            f"data.unknown_customer_value {unknown_customer_value!r} can't be compared with column "
            f"'{customer_col}' ({customer_id.type()}). Set the option to an ID of that type."
        )
        raise TypeError(msg) from err


def identified_customer_flag(data: ibis.Table) -> ibis.expr.types.BooleanColumn:
    """Flag the rows with an identified customer.

    A null customer_id is never a customer, even with the ``data.unknown_customer_value`` option off.

    Args:
        data (ibis.Table): The transaction data, with a customer_id column.

    Returns:
        ibis.expr.types.BooleanColumn: True on identified-customer rows.

    Raises:
        TypeError: If the ``data.unknown_customer_value`` option can't be compared with the customer_id column.
    """
    unknown_customer_value = get_option("data.unknown_customer_value")
    if unknown_customer_value is None:
        return data[get_option("column.customer_id")].notnull()  # noqa: PD004 (ibis API, not pandas)
    return ~unknown_customer_flag(data, unknown_customer_value)


def ensure_valid_extra_aggs(
    data: ibis.Table,
    extra_aggs: dict[str, tuple[str, str]] | None,
) -> None:
    """Validate an ``extra_aggs`` mapping of ``{output_col: (source_col, agg_func)}``.

    Each entry names a source column that must exist in ``data`` and an Ibis aggregation
    function (e.g. ``"sum"``, ``"nunique"``, ``"max"``) that must be available on that
    column.

    Args:
        data (ibis.Table): The table the aggregations will run against.
        extra_aggs (dict[str, tuple[str, str]] | None): The aggregation spec to validate.
            ``None`` is a no-op.

    Raises:
        ValueError: If a spec value is not a ``(source_col, agg_func)`` tuple, if a source
            column is absent from ``data``, or if ``agg_func`` is not a no-argument aggregation
            that reduces that column to a scalar.
    """
    if extra_aggs is None:
        return
    for output_col, spec in extra_aggs.items():
        if not (isinstance(spec, tuple) and len(spec) == _EXTRA_AGG_SPEC_LEN):
            msg = f"extra_aggs['{output_col}'] must be a (source_col, agg_func) tuple, got {spec!r}"
            raise ValueError(msg)
        col, func = spec
        if col not in data.columns:
            msg = f"Column '{col}' specified in extra_aggs does not exist in the data"
            raise ValueError(msg)
        ensure_agg_func(data, col, func, f"extra_aggs['{output_col}']")


def _is_aggregation(column: ibis.Column, func: str, numeric: bool) -> bool:
    # Expr's own methods (execute, to_pyarrow, visualize, ...) run or export the query, so they're never called.
    # Methods that need arguments fail with assorted exception types ("clip" ValueError, "round" ValidationError).
    try:
        if hasattr(Expr, func):
            return False
        expr = getattr(column, func)()
    except (AttributeError, TypeError, ValueError, ValidationError, IbisError):
        return False
    # find, not the root op: "notany" is Not(Any(...)).
    is_reduction = isinstance(expr, Scalar) and len(expr.op().find(ops.Reduction)) > 0
    return is_reduction and (not numeric or expr.type().is_numeric())


def ensure_agg_func(
    data: ibis.Table,
    column: str,
    func: str,
    param_name: str = "agg_func",
    *,
    numeric: bool = False,
) -> None:
    """Validate that ``func`` names an Ibis aggregation that reduces ``column`` to a scalar.

    Args:
        data (ibis.Table): The table the aggregation will run against.
        column (str): The column to aggregate; must exist in ``data``.
        func (str): The aggregation name supplied by the caller (e.g. ``"sum"``, ``"nunique"``).
        param_name (str): The parameter name to surface in error messages. Defaults to ``"agg_func"``.
        numeric (bool): Also require a numeric result, for callers that sum, rank or compare it with 0.
            Defaults to False.

    Raises:
        ValueError: If ``func`` is not a no-argument aggregation available for ``column`` (with a numeric
            result when ``numeric`` is True).
    """
    # Probe a schema-only copy: func is an arbitrary method name, and a Column one like "to_list" would query the table.
    probe = ibis.table({column: data[column].type()}, name="agg_func_probe")[column]
    if not _is_aggregation(probe, func, numeric):
        valid = [name for name in _COMMON_AGG_FUNCS if _is_aggregation(probe, name, numeric)]
        result = " with a numeric result" if numeric else ""
        msg = (
            f"{param_name} {func!r} is not an aggregation available for column '{column}' "
            f"({probe.type()}){result}. Use one of {valid}."
        )
        raise ValueError(msg)


def ensure_tznaive_datetime(data: ibis.Table, column: str) -> None:
    """Validate that a column is a timezone-naive date or datetime type.

    Day-level operations (truncation, lag/lead over ordered days) require a temporal
    column. Timezone-aware timestamps are rejected because the backend normalizes them
    to UTC, which silently shifts day boundaries for non-UTC data.

    Args:
        data (ibis.Table): The table whose column is being validated.
        column (str): The name of the column that must be a tz-naive temporal type.

    Raises:
        TypeError: If ``column`` is not a date or datetime type.
        ValueError: If ``column`` is a timezone-aware timestamp.
    """
    col_type = data[column].type()
    # is_temporal() also admits a time of day, which has no date to truncate or count days from.
    if not (col_type.is_date() or col_type.is_timestamp()):
        msg = f"Column '{column}' must be a date or datetime type. Got {col_type}."
        if col_type.is_string():
            msg += (
                f" Parse it first: df['{column}'] = pd.to_datetime(df['{column}']) for pandas,"
                f" or table.mutate({column}=table['{column}'].cast('timestamp')) for ISO strings in an ibis table."
            )
        raise TypeError(msg)
    if col_type.is_timestamp() and col_type.timezone is not None:
        msg = (
            f"Column '{column}' is timezone-aware ({col_type.timezone}). The backend normalizes "
            f"timezone-aware timestamps to UTC, which can shift day boundaries. Provide a "
            f"timezone-naive wall-clock time instead."
        )
        raise ValueError(msg)
