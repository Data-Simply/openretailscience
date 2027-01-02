"""Tests for openretailscience.core.validation."""

import datetime as dt
import re

import duckdb
import ibis
import numpy as np
import pandas as pd
import pytest

from openretailscience.core.validation import (
    ensure_agg_func,
    ensure_columns,
    ensure_columns_within,
    ensure_data_has_columns,
    ensure_dataframe,
    ensure_date,
    ensure_excludes_customer_col,
    ensure_ibis_table,
    ensure_integer,
    ensure_number,
    ensure_numeric_column,
    ensure_period,
    ensure_positive,
    ensure_single_column,
    ensure_tznaive_datetime,
    ensure_unit_interval,
    ensure_valid_extra_aggs,
    ensure_value_choice,
)
from openretailscience.options import ColumnHelper, option_context

cols = ColumnHelper()


class TestEnsureColumns:
    """Tests for the ensure_columns helper function."""

    @pytest.mark.parametrize(
        ("columns_in", "expected_out"),
        [
            ("customer_id", ["customer_id"]),
            (["customer_id", "store_id"], ["customer_id", "store_id"]),
        ],
        ids=["string", "list"],
    )
    @pytest.mark.parametrize("input_type", ["pandas", "ibis"])
    def test_returns_normalized_list(self, input_type, columns_in, expected_out):
        """Test that valid str or list input is normalized to the expected list."""
        pdf = pd.DataFrame({"customer_id": [1, 2], "store_id": [101, 102]})
        df = ibis.memtable(pdf) if input_type == "ibis" else pdf
        assert ensure_columns(df, columns_in, "group_col") == expected_out

    @pytest.mark.parametrize(
        ("columns_in", "expected_match"),
        [
            ("unit_spend", r"group_col references columns not present.*unit_spend"),
            (
                ["customer_id", "unit_spend", "store_id"],
                r"group_col references columns not present.*\['store_id', 'unit_spend'\]",
            ),
        ],
        ids=["string", "list"],
    )
    @pytest.mark.parametrize("input_type", ["pandas", "ibis"])
    def test_raises_when_columns_missing(self, input_type, columns_in, expected_match):
        """Test that ValueError surfaces param name and lists the missing columns."""
        pdf = pd.DataFrame({"customer_id": [1, 2]})
        df = ibis.memtable(pdf) if input_type == "ibis" else pdf
        with pytest.raises(ValueError, match=expected_match):
            ensure_columns(df, columns_in, "group_col")

    @pytest.mark.parametrize("bad_input", [42, None, ("customer_id",), {"customer_id"}])
    def test_raises_type_error_for_non_str_non_list_input(self, bad_input):
        """Test that TypeError surfacing the caller's param name is raised for inputs that are neither str nor list."""
        df = pd.DataFrame({"customer_id": [1]})
        with pytest.raises(TypeError, match="segment_col must be a string or list of strings"):
            ensure_columns(df, bad_input, "segment_col")

    @pytest.mark.parametrize("bad_list", [[1, 2], ["customer_id", 5], [None, "customer_id"]])
    def test_raises_type_error_when_list_contains_non_string(self, bad_list):
        """Test that TypeError surfacing the caller's param name is raised when list contains non-string elements."""
        df = pd.DataFrame({"customer_id": [1]})
        with pytest.raises(TypeError, match="segment_col must contain only strings"):
            ensure_columns(df, bad_list, "segment_col")

    def test_raises_value_error_for_empty_list(self):
        """Test that ValueError surfacing the caller's param name is raised for an empty list."""
        df = pd.DataFrame({"customer_id": [1]})
        with pytest.raises(ValueError, match="group_col must not be an empty list"):
            ensure_columns(df, [], "group_col")


class TestEnsureSingleColumn:
    """Tests for the ensure_single_column helper function."""

    def test_accepts_an_existing_column(self):
        """A string naming a column of the data passes."""
        df = pd.DataFrame({"category_name": ["Dairy"], "unit_spend": [10.0]})
        assert ensure_single_column(df, "category_name", "category_col") is None

    def test_rejects_a_list_naming_the_param(self):
        """A list is refused even with one element, since the parameter takes exactly one column."""
        df = pd.DataFrame({"category_name": ["Dairy"]})
        with pytest.raises(TypeError, match=r"category_col must be a single column name\. Got list"):
            ensure_single_column(df, ["category_name"], "category_col")

    def test_rejects_a_missing_column_naming_the_param(self):
        """A column absent from the data is reported against the caller's parameter."""
        df = pd.DataFrame({"unit_spend": [10.0]})
        with pytest.raises(ValueError, match="store_acv_col references columns not present"):
            ensure_single_column(df, "store_acv", "store_acv_col")


class TestEnsureNumericColumn:
    """Tests for the ensure_numeric_column helper function."""

    def test_rejects_a_text_column_naming_the_param_and_type(self):
        """A text column is reported against the caller's parameter with the type found."""
        table = ibis.memtable(pd.DataFrame({"store_size": ["Large", "Small"]}))
        with pytest.raises(TypeError, match=r"store_acv_col must be a numeric column\. Got string"):
            ensure_numeric_column(table, "store_size", "store_acv_col")


class TestEnsureColumnsWithin:
    """Tests for the ensure_columns_within helper function."""

    def test_accepts_columns_all_in_the_other_parameter(self):
        """Columns that are all part of the other parameter pass."""
        assert ensure_columns_within(["region"], ["region", "brand_name"], "geography_cols", "group_col") is None

    def test_error_names_the_outside_column_and_both_params(self):
        """The first column outside the other parameter is named with both parameter names."""
        with pytest.raises(ValueError, match="geography_cols column 'region' must also be in group_col"):
            ensure_columns_within(["store_id", "region"], ["store_id", "brand_name"], "geography_cols", "group_col")


class TestEnsureDataHasColumns:
    """Tests for the ensure_data_has_columns helper function."""

    @pytest.mark.parametrize("input_type", ["pandas", "ibis"])
    def test_no_op_when_all_columns_present(self, input_type):
        """Test that no error is raised when every column exists in df."""
        pdf = pd.DataFrame({"customer_id": [1], "unit_spend": [10.0], "store_id": [101]})
        df = ibis.memtable(pdf) if input_type == "ibis" else pdf
        assert ensure_data_has_columns(df, ["customer_id", "unit_spend"]) is None

    @pytest.mark.parametrize("input_type", ["pandas", "ibis"])
    def test_error_lists_only_missing_columns_in_sorted_order(self, input_type):
        """Test that the error lists only the missing columns, sorted."""
        pdf = pd.DataFrame({"customer_id": [1]})
        df = ibis.memtable(pdf) if input_type == "ibis" else pdf
        with pytest.raises(ValueError, match=r"Input data is missing required columns: \['store_id', 'unit_spend'\]"):
            ensure_data_has_columns(df, ["customer_id", "unit_spend", "store_id"])

    @pytest.mark.parametrize("input_type", ["pandas", "ibis"])
    def test_error_lists_the_columns_in_the_data(self, input_type):
        """The columns the data does have are listed, so the renamed one can be spotted."""
        pdf = pd.DataFrame({"cust_id": [1], "net_spend": [10.0]})
        df = ibis.memtable(pdf) if input_type == "ibis" else pdf
        with pytest.raises(ValueError, match=r"The data has columns: \['cust_id', 'net_spend'\]"):
            ensure_data_has_columns(df, ["customer_id"])

    @pytest.mark.parametrize(
        ("configured_name", "required", "expected_options"),
        [
            ("customer_id", ["customer_id", "unit_spend"], ["column.customer_id", "column.unit_spend"]),
            ("shopper_id", ["shopper_id"], ["column.customer_id"]),
            ("customer_id", ["customer_id", "brand_name"], ["column.customer_id"]),
            ("customer_id", ["brand_name"], []),
        ],
        ids=["standard_columns", "option_set_to_wrong_name", "mixed_with_caller_named", "caller_named_only"],
    )
    def test_error_gives_set_option_call_for_columns_an_option_names(
        self,
        configured_name,
        required,
        expected_options,
    ):
        """Only columns named by an option get a set_option call; an option can't fix a caller-named column."""
        df = pd.DataFrame({"cust_id": [1], "net_spend": [10.0]})
        with (
            option_context("column.customer_id", configured_name),
            pytest.raises(ValueError, match="missing required columns") as exc_info,
        ):
            ensure_data_has_columns(df, required)
        message = str(exc_info.value)
        assert re.findall(r"set_option\('([\w.]+)', '<your column>'\)", message) == expected_options
        # Setting the option alone doesn't fix a call that also passes the old name, e.g. value_col="product_id".
        assert message.endswith("Also update any argument that passes the old name.") == (len(expected_options) > 0)

    @pytest.mark.parametrize("bad_input", ["unit_spend", ("unit_spend",), {"unit_spend"}, None])
    def test_raises_type_error_when_columns_is_not_a_list(self, bad_input):
        """A bare string (or other non-list) would otherwise iterate as characters; surface a clean TypeError."""
        df = pd.DataFrame({"customer_id": [1]})
        with pytest.raises(TypeError, match="columns must be a list of column names"):
            ensure_data_has_columns(df, bad_input)


class TestEnsureValueChoice:
    """Tests for the ensure_value_choice helper function."""

    @pytest.mark.parametrize("value", ["ASC", "Asc", "asc"])
    def test_matching_is_case_insensitive(self, value):
        """Test that any-case input matches the canonical lowercase entry from choices."""
        assert ensure_value_choice(value, ["asc", "desc"], "sort_order") == "asc"

    def test_returns_canonical_case_from_choices(self):
        """Test that the returned value is the choice spelling, not the caller's spelling."""
        assert ensure_value_choice("MONTH", ["Year", "Month", "Day"], "period") == "Month"

    def test_error_message_surfaces_param_name_choices_and_received_value(self):
        """Test that the error message includes the param name, the valid choices, and the bad input."""
        with pytest.raises(ValueError) as exc_info:
            ensure_value_choice("sideways", ["asc", "desc"], "sort_order")
        msg = str(exc_info.value)
        assert "sort_order" in msg
        assert "['asc', 'desc']" in msg
        assert "sideways" in msg

    def test_raises_type_error_for_non_string_value(self):
        """Test that TypeError is raised when value is not a string."""
        with pytest.raises(TypeError, match="must be a string"):
            ensure_value_choice(42, ["asc", "desc"], "sort_order")

    @pytest.mark.parametrize(
        "choices_factory",
        [
            lambda: ("asc", "desc"),
            lambda: {"asc": 1, "desc": 2},
            lambda: (c for c in ["asc", "desc"]),
        ],
        ids=["tuple", "dict", "generator"],
    )
    def test_accepts_any_iterable_of_choices(self, choices_factory):
        """Tuple, dict (yields keys), and one-shot generator are all valid ``choices`` inputs."""
        assert ensure_value_choice("ASC", choices_factory(), "sort_order") == "asc"

    def test_generator_choices_still_render_in_error_message(self):
        """Materializing ``choices`` once means a generator's contents appear in the error too."""
        with pytest.raises(ValueError, match=r"\['asc', 'desc'\]"):
            ensure_value_choice("bogus", (c for c in ["asc", "desc"]), "sort_order")


class TestEnsurePeriod:
    """Tests for the ensure_period helper (alias-aware period validation)."""

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            ("d", "day"),
            ("D", "day"),
            ("day", "day"),
            ("DAYS", "day"),
            ("w", "week"),
            ("Week", "week"),
            ("weeks", "week"),
            ("m", "month"),
            ("MO", "month"),
            ("months", "month"),
        ],
    )
    def test_resolves_short_and_long_aliases_case_insensitively(self, value, expected):
        """Short/long/mixed-case forms all resolve to the canonical period word in choices."""
        assert ensure_period(value, ("day", "week", "month"), "period") == expected

    def test_returns_the_callers_choice_spelling(self):
        """The returned value is the caller's own choice spelling, ready for lookup."""
        assert ensure_period("Q", ("Year", "Quarter", "Month"), "period") == "Quarter"

    @pytest.mark.parametrize(
        "value",
        [
            "year",  # a recognized period alias, but not among the caller's choices
            "fortnight",  # not a recognized period at all
        ],
    )
    def test_period_outside_choices_raises(self, value):
        """A period outside the caller's choices is rejected, whether or not it is a recognized alias."""
        with pytest.raises(ValueError, match=rf"period must be one of .*'{value}'"):
            ensure_period(value, ("day", "week"), "period")

    def test_non_string_raises_type_error(self):
        """A non-string period raises TypeError."""
        with pytest.raises(TypeError, match="period must be a string"):
            ensure_period(7, ("day", "week"), "period")


class TestEnsureIbisTable:
    """Tests for the ensure_ibis_table helper."""

    @pytest.mark.parametrize(
        "df",
        [
            pd.DataFrame({"customer_id": [1, 2, 3], "unit_spend": [4.50, 5.99, 6.00]}),
            pd.DataFrame({"customer_id": pd.Series([], dtype="int64"), "unit_spend": pd.Series([], dtype="float64")}),
        ],
        ids=["non_empty", "empty"],
    )
    def test_pandas_dataframe_converts_to_ibis_table(self, df):
        """Test that pandas DataFrame is converted to ibis Table with data preserved."""
        result = ensure_ibis_table(df)
        assert isinstance(result, ibis.Table)
        pd.testing.assert_frame_equal(result.execute(), df)

    def test_ibis_table_returns_unchanged(self):
        """Test that ibis Table input is returned unchanged."""
        ibis_table = ibis.memtable(pd.DataFrame({"customer_id": [1, 2]}))
        assert ensure_ibis_table(ibis_table) is ibis_table

    @pytest.mark.parametrize(
        "invalid_input",
        [{"a": [1, 2, 3]}, [1, 2, 3], None, "not a dataframe", 42],
        ids=["dict", "list", "None", "string", "int"],
    )
    def test_invalid_input_raises_type_error(self, invalid_input):
        """Test that invalid input types raise TypeError with the default param name."""
        with pytest.raises(TypeError, match="data must be either a pandas DataFrame or an Ibis Table"):
            ensure_ibis_table(invalid_input)

    def test_error_surfaces_caller_param_name(self):
        """Test that a caller-supplied param_name appears in the TypeError message."""
        with pytest.raises(TypeError, match="transactions must be either a pandas DataFrame or an Ibis Table"):
            ensure_ibis_table("not a dataframe", param_name="transactions")

    @pytest.mark.parametrize(
        ("module", "backend"),
        [
            ("_duckdb", "duckdb"),
            ("pyspark.sql.dataframe", "pyspark"),
            ("snowflake.snowpark.dataframe", "snowflake"),
            ("google.cloud.bigquery.table", "bigquery"),
            ("pyodbc", "<backend>"),
            ("oracledb.connection", "<backend>"),
        ],
    )
    def test_native_backend_object_names_the_ibis_connection(self, module, backend):
        """A database library's own object gets the Ibis connect call, naming the backend when its module does."""
        native = type("NativeTable", (), {"__module__": module})()
        with pytest.raises(TypeError, match=rf"Got NativeTable\..*ibis\.{backend}\.connect\("):
            ensure_ibis_table(native)

    def test_duckdb_relation_names_the_ibis_connection(self):
        """DuckDB's own con.sql() result, easily mistaken for the Ibis one, points at ibis.duckdb.connect."""
        relation = duckdb.connect().sql("SELECT 101 AS customer_id")
        with pytest.raises(TypeError, match=r"Got DuckDBPyRelation\..*ibis\.duckdb\.connect\("):
            ensure_ibis_table(relation)

    def test_rejects_period_dtype_naming_the_column(self):
        """A pandas period column, which ibis can't convert, is named along with the conversion to apply."""
        df = pd.DataFrame(
            {
                cols.customer_id: [101, 102],
                "month": pd.PeriodIndex(["2024-01", "2024-02"], freq="M"),
            },
        )
        with pytest.raises(TypeError, match=r"\['month'\] have a pandas period dtype.*\.dt\.to_timestamp\(\)"):
            ensure_ibis_table(df)


class TestEnsureDataframe:
    """Tests for the ensure_dataframe helper."""

    def test_accepts_dataframe(self):
        """A pandas DataFrame passes without raising."""
        assert ensure_dataframe(pd.DataFrame({cols.customer_id: [101]}), "df") is None

    @pytest.mark.parametrize(
        ("value", "type_name"),
        [([24.99, 61.50], "list"), (ibis.memtable(pd.DataFrame({cols.customer_id: [101]})), "Table")],
        ids=["list", "ibis_table"],
    )
    def test_rejects_non_dataframe_naming_param_and_type(self, value, type_name):
        """Anything but a pandas DataFrame raises TypeError naming the parameter and the type passed."""
        with pytest.raises(TypeError, match=f"p1_df must be a pandas DataFrame. Got {type_name}."):
            ensure_dataframe(value, "p1_df")


class TestEnsureAggFunc:
    """Tests for the ensure_agg_func helper."""

    @pytest.fixture
    def table(self) -> ibis.Table:
        """Spend per transaction with the store name and the shopper's loyalty membership."""
        return ibis.memtable(
            pd.DataFrame(
                {
                    cols.unit_spend: [24.99, 61.50],
                    "store_name": ["Camden", "Leeds"],
                    "is_loyalty_member": [True, False],
                },
            ),
        )

    @pytest.mark.parametrize(
        ("column", "func"),
        [
            (cols.unit_spend, "sum"),
            (cols.unit_spend, "mean"),
            (cols.unit_spend, "nunique"),
            (cols.unit_spend, "max"),
            # notany is NOT bool_or(...): a reduction, though not the outermost op
            ("is_loyalty_member", "notany"),
        ],
    )
    def test_accepts_aggregation(self, table, column, func):
        """A scalar reduction available on the column passes."""
        assert ensure_agg_func(table, column, func) is None

    @pytest.mark.parametrize("func", ["execute", "to_list", "to_pandas", "visualize"])
    def test_rejects_query_method_without_running_it(self, func):
        """A method that runs or renders the query is rejected from the schema alone, so no warehouse table is read."""
        con = ibis.duckdb.connect()
        sales = con.create_table("sales", pd.DataFrame({cols.unit_spend: [24.99, 61.50]}))
        # Any query against the dropped table fails, so reaching the ValueError proves validation ran none.
        con.drop_table("sales")
        with pytest.raises(ValueError, match=f"agg_func {func!r} is not an aggregation"):
            ensure_agg_func(sales, cols.unit_spend, func)

    @pytest.mark.parametrize(
        ("column", "func"),
        [
            (cols.unit_spend, "summ"),
            # isnull exists on the column but returns a column, not a scalar
            (cols.unit_spend, "isnull"),
            # as_scalar returns a scalar subquery, not a reduction
            (cols.unit_spend, "as_scalar"),
            ("store_name", "sum"),
            (cols.unit_spend, 42),
            # clip validates its own arguments with a ValueError; round rejects a boolean in ibis's signature check
            (cols.unit_spend, "clip"),
            ("is_loyalty_member", "round"),
        ],
        ids=[
            "typo",
            "non_reduction",
            "scalar_subquery",
            "wrong_type_for_column",
            "non_string",
            "method_raising_value_error",
            "method_failing_ibis_signature",
        ],
    )
    def test_rejects_non_aggregation_naming_param_value_and_column(self, table, column, func):
        """The error names the parameter, the value passed and the column."""
        with pytest.raises(
            ValueError, match=f"agg_func {func!r} is not an aggregation available for column '{column}'"
        ):
            ensure_agg_func(table, column, func)

    @pytest.mark.parametrize(
        ("func", "numeric", "valid"),
        [("sum", False, r"\['min', 'max', 'count', 'nunique'\]"), ("max", True, r"\['count', 'nunique'\]")],
        ids=["any_result", "numeric_result"],
    )
    def test_error_lists_aggregations_valid_for_the_column(self, table, func, numeric, valid):
        """The valid options listed are the ones that work on that column's type, with a numeric result if required."""
        with pytest.raises(ValueError, match=rf"agg_func {func!r} is not an aggregation .* Use one of {valid}"):
            ensure_agg_func(table, "store_name", func, numeric=numeric)


class TestEnsureExcludesCustomerCol:
    """Tests for the ensure_excludes_customer_col helper."""

    def test_accepts_columns_without_customer(self):
        """Grouping columns that don't include the customer column pass."""
        assert ensure_excludes_customer_col([cols.store_id], "group_col") is None

    def test_rejects_customer_column_from_option(self):
        """The customer column comes from the column.customer_id option, so a renamed column is caught."""
        with (
            option_context("column.customer_id", "shopper_id"),
            pytest.raises(ValueError, match="group_col must not include the customer column 'shopper_id'"),
        ):
            ensure_excludes_customer_col([cols.store_id, "shopper_id"], "group_col")


class TestEnsureNumber:
    """Tests for the ensure_number helper."""

    @pytest.mark.parametrize("value", [0, 5, -3, 2.5, -0.1, np.float32(0.05), np.int64(3)])
    def test_accepts_int_and_float(self, value):
        """Ints and floats, including numpy scalars read from a DataFrame, pass without raising."""
        assert ensure_number(value, "value") is None

    @pytest.mark.parametrize(
        "value",
        [True, False, np.True_, "5", None, [1]],
        ids=["true", "false", "numpy_bool", "str", "none", "list"],
    )
    def test_rejects_non_number(self, value):
        """Bools (an int subclass) and non-numeric types are rejected with a TypeError."""
        with pytest.raises(TypeError, match="value must be a number"):
            ensure_number(value, "value")


class TestEnsureUnitInterval:
    """Tests for the ensure_unit_interval helper."""

    @pytest.mark.parametrize("value", [0.0, 0.5, 1.0, 0, 1])
    def test_accepts_values_in_closed_interval(self, value):
        """Values in [0, 1] pass without raising."""
        assert ensure_unit_interval(value, "percentile") is None

    @pytest.mark.parametrize("value", [-0.1, 1.1, 2, -5])
    def test_rejects_out_of_range(self, value):
        """Values outside [0, 1] raise ValueError."""
        with pytest.raises(ValueError, match="percentile must be between 0 and 1"):
            ensure_unit_interval(value, "percentile")

    def test_rejects_bool(self):
        """Booleans are rejected with a TypeError before the range check."""
        with pytest.raises(TypeError, match="percentile must be a number"):
            ensure_unit_interval(True, "percentile")


class TestEnsurePositive:
    """Tests for the ensure_positive helper."""

    @pytest.mark.parametrize("value", [1, 5, 0.5, 100])
    def test_accepts_positive(self, value):
        """Strictly positive numbers pass without raising."""
        assert ensure_positive(value, "churn_period") is None

    @pytest.mark.parametrize("value", [0, -1, -0.5])
    def test_rejects_non_positive(self, value):
        """Zero and negatives raise ValueError."""
        with pytest.raises(ValueError, match="churn_period must be positive"):
            ensure_positive(value, "churn_period")

    def test_rejects_bool(self):
        """Booleans are rejected with a TypeError before the range check."""
        with pytest.raises(TypeError, match="churn_period must be a number"):
            ensure_positive(True, "churn_period")


class TestEnsureInteger:
    """Tests for the ensure_integer helper."""

    @pytest.mark.parametrize("value", [0, 1, -3, 1000, np.int64(30)])
    def test_accepts_int(self, value):
        """Integers, including numpy integers, pass without raising."""
        assert ensure_integer(value, "churn_period") is None

    @pytest.mark.parametrize(
        "value",
        [True, 1.0, 30.5, np.float64(30.0), "30", None],
        ids=["bool", "int_float", "float", "numpy_float", "str", "none"],
    )
    def test_rejects_non_integer(self, value):
        """Bools, floats, strings, and None raise TypeError."""
        with pytest.raises(TypeError, match="churn_period must be an integer"):
            ensure_integer(value, "churn_period")


class TestEnsureDate:
    """Tests for the ensure_date helper."""

    @pytest.mark.parametrize(
        "value",
        [
            "2024-12-31",
            dt.date(2024, 12, 31),
            dt.datetime(2024, 12, 31, 18, 45, tzinfo=dt.UTC),
            pd.Timestamp("2024-12-31"),
        ],
        ids=["iso_string", "date", "datetime", "pandas_timestamp"],
    )
    def test_normalizes_to_date(self, value):
        """ISO strings, dates, datetimes and pandas Timestamps all become the plain date of year end."""
        assert ensure_date(value, "current_date") == dt.date(2024, 12, 31)

    @pytest.mark.parametrize(
        ("value", "error", "match"),
        [
            ("31/12/2024", ValueError, "current_date must be an ISO 'YYYY-MM-DD' date string. Got '31/12/2024'."),
            (
                20241231,
                TypeError,
                "current_date must be an ISO 'YYYY-MM-DD' date string or a datetime.date. Got int.",
            ),
            # NaT, e.g. the max date of an empty frame, is a datetime subclass with no date to take
            (pd.NaT, ValueError, "current_date must be a date. Got NaT."),
        ],
        ids=["non_iso_string", "integer_yyyymmdd", "missing_timestamp"],
    )
    def test_rejects_non_date_naming_param(self, value, error, match):
        """An unparseable string, a missing timestamp or a non-date type is rejected naming the parameter."""
        with pytest.raises(error, match=match):
            ensure_date(value, "current_date")


class TestEnsureTznaiveDatetime:
    """Tests for the ensure_tznaive_datetime helper."""

    @pytest.mark.parametrize(
        "dates",
        [pd.to_datetime(["2024-01-01", "2024-01-02"]), [dt.date(2024, 1, 1), dt.date(2024, 1, 2)]],
        ids=["datetime", "date"],
    )
    def test_accepts_tznaive_temporal(self, dates):
        """A tz-naive date or datetime column passes without raising."""
        table = ibis.memtable(pd.DataFrame({cols.transaction_date: dates}))
        assert ensure_tznaive_datetime(table, cols.transaction_date) is None

    def test_rejects_tz_aware(self):
        """A timezone-aware column raises ValueError pointing at the tz."""
        table = ibis.memtable(
            pd.DataFrame({cols.transaction_date: pd.to_datetime(["2024-01-01"]).tz_localize("US/Eastern")}),
        )
        with pytest.raises(ValueError, match="timezone-aware"):
            ensure_tznaive_datetime(table, cols.transaction_date)

    @pytest.mark.parametrize(
        ("dates", "type_name", "advice"),
        [
            (
                ["2024-01-01", "2024-01-02"],
                "string",
                (
                    rf" Parse it first: df\['{cols.transaction_date}'\] = "
                    rf"pd\.to_datetime\(df\['{cols.transaction_date}'\]\)"
                    rf" for pandas, or table\.mutate\({cols.transaction_date}=table\['{cols.transaction_date}'\]"
                    rf"\.cast\('timestamp'\)\) for ISO strings in an ibis table\.$"
                ),
            ),
            ([20240101, 20240102], "int64", "$"),
            ([dt.time(9, 30), dt.time(17, 5)], "time", "$"),
        ],
        ids=["iso_string", "integer_yyyymmdd", "time_of_day"],
    )
    def test_rejects_non_temporal(self, dates, type_name, advice):
        """Non-temporal values raise TypeError naming the column and its type; only strings get parsing advice."""
        table = ibis.memtable(pd.DataFrame({cols.transaction_date: dates}))
        with pytest.raises(
            TypeError,
            match=rf"^Column '{cols.transaction_date}' must be a date or datetime type\. Got {type_name}\.{advice}",
        ):
            ensure_tznaive_datetime(table, cols.transaction_date)


class TestEnsureValidExtraAggs:
    """Tests for ensure_valid_extra_aggs."""

    @pytest.mark.parametrize(
        ("extra_aggs", "match"),
        [
            ({"total_sales": ("invalid_column", "sum")}, "Column 'invalid_column' specified in extra_aggs"),
            (
                {"total_sales": (cols.unit_spend, "invalid_func")},
                r"extra_aggs\['total_sales'\] 'invalid_func' is not an aggregation available",
            ),
            # A spec that is not a 2-tuple is rejected before the column/function checks.
            ({"total_sales": (cols.unit_spend,)}, r"must be a \(source_col, agg_func\) tuple"),
        ],
    )
    def test_validate_extra_aggs_rejects_invalid_spec(self, extra_aggs, match):
        """extra_aggs validation raises ValueError for a bad spec shape, unknown column, or non-reduction func."""
        table = ibis.memtable(pd.DataFrame({"region": ["North", "South"], cols.unit_spend: [100, 200]}))
        with pytest.raises(ValueError, match=match):
            ensure_valid_extra_aggs(table, extra_aggs)
