---
title: Revenue Tree Gallery
description: >-
  Revenue tree examples in Python that show which drivers, from customers to price per item, explain a change
  in revenue.
---

# Revenue Tree Gallery

The revenue tree decomposes a period-on-period change in revenue into the multiplicative drivers that produced it:
customers, visits per customer, items per visit, and price per item. Each of these nodes shows the value in both
periods, the absolute and percentage change, and the contribution that driver made to the total revenue change. Six
further nodes show who bought (new, repeating and lapsed customers) and why the average price moved (the price paid for
each product, the mix of products, and new or dropped products).

Revenue trees excel at:

- **Performance diagnostics**: pinpoint which lever moved when revenue shifts year-on-year
- **Strategic planning**: identify the largest leverage points before setting next year's targets
- **Store and region comparisons**: spot whether two units share a story or differ in what's driving them
- **Pricing vs. volume attribution**: separate how much of a revenue lift came from charging more vs. selling more units
- **Price vs. mix**: tell a price rise apart from customers moving to dearer products

```python exec="on" session="revenue_tree"
--8<-- "docs/scripts/page_helpers.py"
```

```python exec="on" source="above" session="revenue_tree"
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from openretailscience.analysis.revenue_tree import RevenueTree
```

```python exec="on" session="revenue_tree"
# Counts and per-row values are chosen so the KPIs are exact.


def _build_period(
    label: str,
    customer_id_start: int,
    transaction_id_start: int,
    n_customers: int,
    visits_split: tuple[int, int],
    visit_products: list[tuple[int, float]],  # (product_id, spend per visit), repeated in turn over the visits
    units_per_visit: int,
    region: str | None = None,
) -> pd.DataFrame:
    # Half the customers make `low` visits and half make `high`.
    low_visits, high_visits = visits_split
    half = n_customers // 2
    visits_per_customer = np.concatenate(
        [
            np.full(half, low_visits),
            np.full(n_customers - half, high_visits),
        ]
    )
    customer_ids = np.arange(customer_id_start, customer_id_start + n_customers)
    customer_col = np.repeat(customer_ids, visits_per_customer)
    n_visits = customer_col.size
    product_ids, spends = zip(*visit_products, strict=True)
    df = pd.DataFrame(
        {
            "customer_id": customer_col,
            "transaction_id": np.arange(transaction_id_start, transaction_id_start + n_visits),
            "product_id": np.resize(product_ids, n_visits),
            "unit_spend": np.resize(spends, n_visits),
            "unit_quantity": np.full(n_visits, units_per_visit),
            "period": label,
        }
    )
    if region is not None:
        df["region"] = region
    return df


# Averages $48 / visit in 2023 and $54 in 2024, when both products cost more and 3203 is new
PRODUCTS_2023 = [(3201, 40.0), (3202, 56.0)]
PRODUCTS_2024 = [(3201, 45.0), (3202, 60.0), (3203, 60.0), (3201, 45.0), (3202, 60.0)]

# 2023: $40,800 revenue, 100 customers, 850 visits, $48 / visit, $12.00 / unit
# 2024: $44,550 revenue, 110 customers, 825 visits, $54 / visit, $13.50 / unit
_p1 = _build_period(
    label="2023",
    customer_id_start=10_000,
    transaction_id_start=100_000,
    n_customers=100,
    visits_split=(8, 9),
    visit_products=PRODUCTS_2023,
    units_per_visit=4,
)
_p2 = _build_period(
    label="2024",
    customer_id_start=10_015,
    transaction_id_start=200_000,
    n_customers=110,
    visits_split=(7, 8),
    visit_products=PRODUCTS_2024,
    units_per_visit=4,
)
transactions = pd.concat([_p1, _p2], ignore_index=True)

# Without unit_quantity the tree stops at spend per visit.
transactions_no_quantity = transactions.drop(columns=["unit_quantity"])

# North: customers and prices up, revenue $24,480 to $28,350 (+15.8%)
# South: customers and prices flat, fewer visits, revenue $16,320 to $14,400 (-11.8%)
_north_p1 = _build_period(
    label="2023",
    customer_id_start=30_000,
    transaction_id_start=300_000,
    n_customers=60,
    visits_split=(8, 9),
    visit_products=PRODUCTS_2023,
    units_per_visit=4,
    region="North",
)
_north_p2 = _build_period(
    label="2024",
    customer_id_start=30_006,
    transaction_id_start=400_000,
    n_customers=70,
    visits_split=(7, 8),
    visit_products=PRODUCTS_2024,
    units_per_visit=4,
    region="North",
)
_south_p1 = _build_period(
    label="2023",
    customer_id_start=50_000,
    transaction_id_start=500_000,
    n_customers=40,
    visits_split=(8, 9),
    visit_products=PRODUCTS_2023,
    units_per_visit=4,
    region="South",
)
_south_p2 = _build_period(
    label="2024",
    customer_id_start=50_004,
    transaction_id_start=600_000,
    n_customers=40,
    visits_split=(7, 8),
    visit_products=PRODUCTS_2023,
    units_per_visit=4,
    region="South",
)
regional_transactions = pd.concat(
    [_north_p1, _north_p2, _south_p1, _south_p2],
    ignore_index=True,
)
```

## Default Tree

When `unit_quantity` and `product_id` are present in the data, `draw_tree()` renders the full 13-node tree, splitting
the spend-per-visit branch further into units per visit and price per unit, and price per unit into price paid, mix of
products, and new or dropped products. Without `product_id` the tree stops at price per unit. Cells whose driver
helped revenue render green, cells that hurt revenue render red, and cells with sub-1% movement render gray, so the eye
lands on the levers that actually moved.

The Diff, Pct Diff and Contribution of the cells below Customers and below Price / Unit add up to those of the cell above
them, so each Pct Diff there is a percentage of that cell's previous value:

- Lapsed shows the share of the first period's customers who did not come back. New means they did not buy in the first
  period, not that they have never bought before. What each group of customers spent is in `rt.df`, in the
  `spend_new_p2`, `spend_repeating_p1`, `spend_repeating_p2` and `spend_lapsed_p1` columns.
- The price cells all start from the first period's average price, and their second value is what it would be had only
  that part changed. Price Paid therefore shows how far prices moved the overall average. For how much more customers
  paid for the same products, use `price_paid_pct_diff` in `rt.df`.

Pass `value_labels=(current, previous)` to label the two periods. The first entry labels the period 2 column, the
second labels period 1.

---

```python exec="on" source="above" session="revenue_tree"
rt = RevenueTree(
    data=transactions,
    period_col="period",
    p1_value="2023",
    p2_value="2024",
)
rt.draw_tree(value_labels=("2024", "2023"))
plt.show()
show_figure(  # markdown-exec: hide
    "Revenue tree. Revenue rose 9.2% to 44.55K, from more customers and a higher price "  # markdown-exec: hide
    "per unit, while visits per customer fell. Customers paid 9.4% more for the same "  # markdown-exec: hide
    "products, and a new, dearer product also raised the average price."  # markdown-exec: hide
)  # markdown-exec: hide
```

## Custom Node Labels

The label of each revenue, customer, visit and price node is a separate parameter on `draw_tree()`, so you can rename
any subset to match your team's vocabulary without touching the underlying analysis. The shape of the tree stays the
same. Useful when "Revenue" should read as "Sales", "Customers" should read as "Shoppers", or "Visit" maps to
operational language like "Trip", "Order", or "Session".

---

```python exec="on" source="above" session="revenue_tree"
rt.draw_tree(
    value_labels=("This Year", "Last Year"),
    unit_spend_label="Sales",
    customer_id_label="Shoppers",
    spend_per_customer_label="Sales / Shopper",
    transactions_per_customer_label="Trips / Shopper",
    spend_per_transaction_label="Sales / Trip",
    units_per_transaction_label="Items / Trip",
    price_per_unit_label="Price / Item",
)
plt.show()
show_figure(  # markdown-exec: hide
    "The same revenue tree with the boxes labelled Sales, Shoppers, Trips and Items, and "  # markdown-exec: hide
    "the periods labelled This Year and Last Year."  # markdown-exec: hide
)  # markdown-exec: hide
```

## Hiding a Breakdown

Set `show_customer_breakdown`, `show_spend_per_transaction_breakdown` or `show_price_per_unit_breakdown` to `False` to
leave out the cells below Customers, Spend / Visit or Price / Unit. The figures stay in `rt.df`.

---

```python exec="on" source="above" session="revenue_tree"
rt.draw_tree(
    value_labels=("2024", "2023"),
    show_customer_breakdown=False,
    show_price_per_unit_breakdown=False,
)
plt.show()
show_figure(  # markdown-exec: hide
    "The same revenue tree without the new, repeating and lapsed customers and without "  # markdown-exec: hide
    "the three price cells."  # markdown-exec: hide
)  # markdown-exec: hide
```

## Tree Without Units

When `unit_quantity` isn't in the input data, `draw_tree()` renders a smaller tree that stops at spend per visit.
Use this shape when the upstream system only tracks transaction totals (no item-level data), or when the
units-versus-price split isn't relevant to the audience and a simpler tree communicates faster.

---

```python exec="on" source="above" session="revenue_tree"
rt_no_quantity = RevenueTree(
    data=transactions_no_quantity,
    period_col="period",
    p1_value="2023",
    p2_value="2024",
)
rt_no_quantity.draw_tree(value_labels=("2024", "2023"))
plt.show()
show_figure(  # markdown-exec: hide
    "Revenue tree without the units and price level, ending at visits per customer and "  # markdown-exec: hide
    "spend per visit."  # markdown-exec: hide
)  # markdown-exec: hide
```

## Grouped Trees with `group_col` and `row_index`

Pass `group_col` to compute one tree per group (region, store, segment, channel). `df` is still a single DataFrame,
with one row of KPIs per group. Render any group's tree by passing `row_index=N` to `draw_tree()`: index `0` is the
first group, `1` is the second, and so on. Useful for side-by-side comparisons where two units of the business have
moved in opposite directions.

---

```python exec="on" source="above" session="revenue_tree"
rt_regional = RevenueTree(
    data=regional_transactions,
    period_col="period",
    p1_value="2023",
    p2_value="2024",
    group_col="region",
)
# Index 0 -> North (sorted alphabetically). Revenue +15.8%, driven by new shoppers and higher prices.
rt_regional.draw_tree(row_index=0, value_labels=("North 2024", "North 2023"))
plt.show()
show_figure("Revenue tree for the North region. Revenue rose 15.8%.")  # markdown-exec: hide
```

Switching to `row_index=1` renders the same tree shape for the next group, surfacing a different story without any
change to the analysis. South customers held flat but visited less often, and prices didn't move to compensate.

---

```python exec="on" source="above" session="revenue_tree"
rt_regional.draw_tree(row_index=1, value_labels=("South 2024", "South 2023"))
plt.show()
show_figure(  # markdown-exec: hide
    "Revenue tree for the South region. Revenue fell 11.8%, all of it from fewer visits "  # markdown-exec: hide
    "per customer."  # markdown-exec: hide
)  # markdown-exec: hide
```
