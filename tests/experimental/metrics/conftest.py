"""Shared fixtures for the experimental metric tests."""

import ibis
import pandas as pd
import pytest
import sqlglot
from sqlglot import exp

from openretailscience.options import ColumnHelper


def _count_reads(node: exp.Expression, ctes: dict[str, exp.Expression]) -> int:
    """Counts base-table references under ``node``, expanding every CTE reference into its body."""
    return sum(_count_reads(ctes[table.name], ctes) if table.name in ctes else 1 for table in node.find_all(exp.Table))


def _table_reads(expr: ibis.Table) -> int:
    """Counts how often ``expr`` reads its source table on an engine that reuses no subquery."""
    tree = sqlglot.parse_one(ibis.to_sql(expr, dialect="duckdb"), read="duckdb")
    ctes = {cte.alias: cte.this for cte in tree.find_all(exp.CTE)}
    with_clause = tree.args.get("with_") or tree.args.get("with")
    if with_clause is not None:
        with_clause.pop()
    return _count_reads(tree, ctes)


@pytest.fixture
def count_table_reads():
    """Provides the table-read counter: ``count_table_reads(metric.table) == 1`` is the one-read guard."""
    return _table_reads


def _baseline_weeks(
    spend: list[float],
    *,
    product_id: int = 501,
    promo_weeks: set[int] | None = None,
    discount: float = 1.0,
    quantity: list[float] | None = None,
    flags: dict[str, list[int]] | None = None,
    brand: str | None = None,
    product_name: str | None = None,
) -> pd.DataFrame:
    """Builds one transaction per consecutive week; ``promo_weeks`` adds ``unit_discount`` (``discount`` on them)."""
    cols = ColumnHelper()
    n = len(spend)
    data = {
        cols.transaction_date: pd.date_range("2025-01-06", periods=n, freq="W"),
        cols.product_id: [product_id] * n,
        cols.unit_spend: [float(s) for s in spend],
    }
    if promo_weeks is not None:
        data[cols.unit_discount] = [discount if week in promo_weeks else 0.0 for week in range(n)]
    if quantity is not None:
        data[cols.unit_qty] = [float(q) for q in quantity]
    if flags is not None:
        data.update(flags)
    if brand is not None:
        data["brand_name"] = [brand] * n
    if product_name is not None:
        data["product_name"] = [product_name] * n
    return pd.DataFrame(data)


@pytest.fixture
def baseline_weeks():
    """Provides the weekly transaction builder shared by the BaselineMetrics and PromoDecomposition tests."""
    return _baseline_weeks


def _boolean_select_aliases(expr: ibis.Table) -> list[str]:
    """Names the select-list columns that SQL Server would reject: a bare predicate given an alias."""
    tree = sqlglot.parse_one(ibis.to_sql(expr, dialect="mssql"), read="tsql")
    return [
        alias.alias
        for alias in tree.find_all(exp.Alias)
        if isinstance(alias.this, exp.Predicate | exp.Connector | exp.Not)
    ]


@pytest.fixture
def distribution_boolean_select_aliases():
    """Provides the SQL Server check for the distribution classes: it must return ``[]``."""
    return _boolean_select_aliases
