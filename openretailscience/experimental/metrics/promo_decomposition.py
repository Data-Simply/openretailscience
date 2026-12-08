"""Base sales decomposed by promotion condition, from one weekly query and one fit per group."""

from __future__ import annotations

import ibis
import numpy as np
import pandas as pd
from ibis import _

from openretailscience.core.validation import (
    ensure_columns,
    ensure_data_has_columns,
    ensure_ibis_table,
    ensure_tznaive_datetime,
)
from openretailscience.experimental.metrics._seasonal_fit import (
    DEFAULT_HARMONICS,
    SPEND_COL,
    WEEK_COL,
    WEEK_UNIT,
    group_frames,
    nullif_zero,
    predict_baseline,
    week_positions,
)
from openretailscience.options import get_option

NONE_CONDITION = "none"
PROMO_CONDITION_COL = "promo_condition"

_ACTUAL = "__orsm_actual__"

_METRIC_COLS = ["base_decomposed_sales", "pct_base_decomposed_sales", "pct_base_decomposed_sales_to_total_sales"]


def _condition_weekly_spend(table: ibis.Table, group_cols: list[str], flag_cols: list[str]) -> ibis.Table:
    """Sums spend per (group, week, raw flag values) over dated lines with spend, the only read of the table."""
    date_col = get_option("column.transaction_date")
    spend_col = get_option("column.unit_spend")
    recorded = table.filter(table[date_col].notnull() & table[spend_col].notnull())  # noqa: PD004 (ibis API, not pandas)
    weekly = recorded.mutate(**{WEEK_COL: _[date_col].truncate(WEEK_UNIT)})
    keys = list(dict.fromkeys([*group_cols, WEEK_COL, *flag_cols]))
    return weekly.group_by(keys).aggregate(**{SPEND_COL: _[spend_col].sum().cast("float64")})


def _condition_labels(cells: pd.DataFrame, flag_cols: list[str]) -> pd.Series:
    """Labels each row with the flags that are on (non-zero, not missing), ``"_"``-joined in ``flag_cols`` order.

    A row with no flag on is ``"none"``. Flag names containing ``"_"`` can make two combinations share a label.
    """
    label = pd.Series("", index=cells.index, dtype="object")
    for col in flag_cols:
        label = label + np.where(cells[col].notna() & (cells[col] != 0), f"{col}_", "")
    label = label.str.removesuffix("_")
    return label.mask(label == "", NONE_CONDITION)


class PromoDecomposition:
    """Calculates base sales per promotion condition and its share of each group's base and total sales.

    Each row is labelled with the combination of its active ``promo_flag_cols`` (``feature=1, display=1`` is
    ``"feature_display"``; no active flag is ``"none"``). A flag is active when its value is non-zero and not
    missing. Each label is one exact combination of flags, so the conditions are mutually exclusive: a broader
    condition, such as any feature, is the sum of the rows whose label includes it (``"feature"``,
    ``"feature_display"``).

    Each (group, week) goes to the condition with the most ``unit_spend`` that week, ties to the later condition
    name. A ``"none"`` week keeps its actual sales; any other week takes a robust trend + 52-week Fourier seasonality
    fit (3 harmonics) on the group's ``"none"`` weeks. The fit drops the seasonality with fewer than 8 ``"none"``
    weeks and is their mean with fewer than 4, and its trend is held flat before the first and after the last
    ``"none"`` week. With no ``"none"`` week the base cannot be estimated and every column of the group's conditions
    is NaN. The week values are summed per (group, condition).

    Output columns, one row per group and ``promo_condition``:

    - ``base_decomposed_sales``: the summed week values.
    - ``pct_base_decomposed_sales``: over the group's summed ``base_decomposed_sales``.
    - ``pct_base_decomposed_sales_to_total_sales``: over the group's actual sales.

    Every column needs ``unit_spend``, ``transaction_date`` and the ``promo_flag_cols``. Lines with no
    ``transaction_date`` or NULL ``unit_spend`` are left out of every column, the group's sales included, so a week
    with no recorded spend adds to no condition. Ratios with a zero denominator are NaN. Rows are sorted by group
    (NULL groups last), then condition.

    To decompose a subset (a category, a pack size), filter the table first. For one size's base as a share of the
    sales of every size, run this class on the filtered table and divide ``base_decomposed_sales`` by ``sales`` from
    ``SalesMetrics`` on the unfiltered table; filtering or grouping by size changes that denominator.

    The query and fit run when the object is created; ``df`` is the result and ``table`` is a local in-memory ibis
    table of it, not an expression on the caller's backend, so it cannot be joined to a warehouse table. The weekly
    rows are fetched and fitted in pandas one group at a time, so time and memory grow with the number of groups.

    Args:
        df (pd.DataFrame | ibis.Table): Transaction data.
        promo_flag_cols (str | list[str]): The 0/1 promotion indicator column(s), e.g. feature and display flags.
        group_col (str | list[str] | None, optional): Column(s) to group by, in addition to ``promo_condition``.
            Defaults to None.

    Raises:
        TypeError: If df is not a pandas DataFrame or an Ibis Table, a ``promo_flag_cols`` column is not boolean or
            numeric, or ``transaction_date`` is not a date or datetime column.
        ValueError: If a required column is missing, a ``promo_flag_cols`` column is listed twice, or
            ``transaction_date`` is timezone-aware.

    Examples:
        >>> from openretailscience.experimental.metrics.promo_decomposition import PromoDecomposition
        >>> flagged = transactions.assign(feature=transactions["transaction_date"].dt.day <= 7)
        >>> decomposition = PromoDecomposition(flagged, promo_flag_cols="feature", group_col="category")
        >>> feature_base = decomposition.df.query("promo_condition == 'feature'")
    """

    def __init__(
        self,
        df: pd.DataFrame | ibis.Table,
        *,
        promo_flag_cols: str | list[str],
        group_col: str | list[str] | None = None,
    ) -> None:
        """Initializes the promotion decomposition."""
        df = ensure_ibis_table(df)

        date_col = get_option("column.transaction_date")
        flag_cols = ensure_columns(df, promo_flag_cols, "promo_flag_cols")
        repeated = sorted({col for col in flag_cols if flag_cols.count(col) > 1})
        if len(repeated) > 0:
            msg = f"promo_flag_cols must not repeat a column: {repeated}."
            raise ValueError(msg)
        # Any text value, "0" and "N" included, would otherwise read as an active flag.
        not_flags = {
            col: str(df[col].type())
            for col in flag_cols
            if not (df[col].type().is_boolean() or df[col].type().is_numeric())
        }
        if len(not_flags) > 0:
            msg = f"promo_flag_cols must be boolean or numeric columns. Got {not_flags}."
            raise TypeError(msg)
        group_cols = ensure_columns(df, group_col, "group_col") if group_col is not None else []
        ensure_data_has_columns(df, [get_option("column.unit_spend"), date_col])
        ensure_tznaive_datetime(df, date_col)

        cells = _condition_weekly_spend(df, group_cols, flag_cols).execute()
        if len(cells) == 0:
            self._df = cells[group_cols].assign(
                **{PROMO_CONDITION_COL: pd.Series(dtype="object")},
                **{col: pd.Series(dtype="float64") for col in _METRIC_COLS},
            )[[PROMO_CONDITION_COL, *group_cols, *_METRIC_COLS]]
            self.table = ibis.memtable(self._df)
            return

        week_keys = [*group_cols, WEEK_COL]
        by_condition = (
            cells.assign(**{PROMO_CONDITION_COL: _condition_labels(cells, flag_cols)})
            .groupby([*week_keys, PROMO_CONDITION_COL], dropna=False, as_index=False)[SPEND_COL]
            .sum()
        )
        weekly = by_condition.groupby(week_keys, dropna=False, as_index=False)[SPEND_COL].sum()
        dominant = by_condition.sort_values([SPEND_COL, PROMO_CONDITION_COL]).drop_duplicates(
            week_keys,
            keep="last",
        )
        weekly = weekly.rename(columns={SPEND_COL: _ACTUAL}).merge(
            dominant[[*week_keys, PROMO_CONDITION_COL]],
            on=week_keys,
            how="left",
        )

        attributed = []
        for sub in group_frames(weekly, group_cols):
            ordered = sub.sort_values(WEEK_COL)
            actual = ordered[_ACTUAL].to_numpy(dtype="float64")
            promoted = (ordered[PROMO_CONDITION_COL] != NONE_CONDITION).to_numpy(dtype=bool)
            baseline = predict_baseline(
                week_positions(ordered[WEEK_COL]),
                actual,
                DEFAULT_HARMONICS,
                ~promoted,
                fallback_to_mean=True,
            )
            attributed.append(
                ordered[[*group_cols, PROMO_CONDITION_COL]].assign(
                    base_decomposed_sales=np.where(promoted, baseline, actual),
                ),
            )

        result = (
            pd.concat(attributed, ignore_index=True)
            .groupby([*group_cols, PROMO_CONDITION_COL], dropna=False, as_index=False)["base_decomposed_sales"]
            .sum(min_count=1)
        )
        base = result["base_decomposed_sales"]
        if len(group_cols) > 0:
            base_total = result.groupby(group_cols, dropna=False)["base_decomposed_sales"].transform("sum")
            group_sales = by_condition.groupby(group_cols, dropna=False, as_index=False)[SPEND_COL].sum()
            sales_total = result[group_cols].merge(group_sales, on=group_cols, how="left")[SPEND_COL].to_numpy()
        else:
            base_total = base.sum()
            sales_total = by_condition[SPEND_COL].sum()
        result["pct_base_decomposed_sales"] = base / nullif_zero(base_total)
        result["pct_base_decomposed_sales_to_total_sales"] = base / nullif_zero(sales_total)

        # pandas groupby turns a NULL text group into NaN; ibis and BaselineMetrics return None.
        text_cols = result[group_cols].select_dtypes("object").columns
        result[text_cols] = result[text_cols].where(result[text_cols].notna(), None)
        self._df = result[[PROMO_CONDITION_COL, *group_cols, *_METRIC_COLS]]
        self.table = ibis.memtable(self._df)

    @property
    def df(self) -> pd.DataFrame:
        """Returns the promotion decomposition.

        Returns:
            pd.DataFrame: One row per group and ``promo_condition`` with the metric columns.
        """
        return self._df
