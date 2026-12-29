"""Label ibis groups by whether items meet a condition (binary or extended strategies)."""

from typing import Literal

import ibis
from ibis import _

from openretailscience.core.validation import ensure_ibis_table, ensure_value_choice, identified_customer_flag
from openretailscience.options import get_option


def label_by_condition(
    table: ibis.Table,
    condition: ibis.expr.types.BooleanColumn,
    label_col: str | None = None,
    return_col: str = "label_name",
    labeling_strategy: Literal["binary", "extended"] = "binary",
    contains_label: str | ibis.Value = "contains",
    not_contains_label: str | ibis.Value = "not_contains",
    mixed_label: str | ibis.Value = "mixed",
) -> ibis.Table:
    """Label groups in a table based on whether their items meet a condition.

    binary: a group is labeled ``contains`` if ANY item meets the condition, else
    ``not_contains``. extended: ``contains`` (all items meet it), ``mixed`` (some do),
    ``not_contains`` (none do).

    Args:
        table (ibis.Table): The ibis table to label.
        condition (ibis.expr.types.BooleanColumn): Boolean expression evaluated per row.
        label_col (str | None): Column to group by. If None, uses the ``column.customer_id``
            option. Grouped by customer, rows with a null customer ID, or the ``data.unknown_customer_value``
            ID when that option is set, are left out.
        return_col (str): Name of the added label column.
        labeling_strategy (Literal["binary", "extended"]): Labeling strategy.
        contains_label (str | ibis.Value): Label for contains.
        not_contains_label (str | ibis.Value): Label for not_contains.
        mixed_label (str | ibis.Value): Label for mixed (extended strategy only).

    Returns:
        ibis.Table: One row per group, with only the ``label_col`` and ``return_col`` columns.

    Raises:
        ValueError: If ``labeling_strategy`` is not "binary" or "extended" (case-insensitive).
        TypeError: If ``table`` is not an ibis Table, or it is grouped by customer and the
            ``data.unknown_customer_value`` option can't be compared with customer_id.

    Examples:
        >>> from openretailscience.utils import label_by_condition
        >>> table = ibis.memtable(transactions)
        >>> hot_drink_labels = label_by_condition(
        ...     table, condition=table.category == "Hot Drinks", return_col="buys_hot_drinks"
        ... )
        >>> hot_drink_labels.buys_hot_drinks.value_counts().order_by("buys_hot_drinks").to_pandas()
          buys_hot_drinks  buys_hot_drinks_count
        0        contains                     81
        1    not_contains                     30
    """
    table = ensure_ibis_table(table, "table", accept_pandas=False)
    labeling_strategy = ensure_value_choice(labeling_strategy, ["binary", "extended"], "labeling_strategy")
    if label_col is None:
        label_col = get_option("column.customer_id")

    table = table.mutate(label_condition=condition.ifelse(1, 0))
    if label_col == get_option("column.customer_id"):
        table = table.filter(identified_customer_flag(table))
    table = table.group_by(label_col)

    if labeling_strategy == "binary":
        return table.aggregate(
            {
                return_col: (_.label_condition.max() == 1).ifelse(contains_label, not_contains_label),
            },
        )

    return table.aggregate(
        {
            return_col: ibis.cases(
                ((_.label_condition.max() == 1) & (_.label_condition.min() == 1), contains_label),
                ((_.label_condition.max() == 1) & (_.label_condition.min() == 0), mixed_label),
                else_=not_contains_label,
            ),
        },
    )
