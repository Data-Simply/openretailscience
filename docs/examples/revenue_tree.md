---
title: Why Did Revenue Change? Building a Revenue Tree
description: >-
  Sales are up on last year, but is it more customers, more visits, bigger baskets or higher prices? Build a revenue
  tree (KPI tree or sales driver tree) in Python that puts a value on each driver.
---

# Why Did Revenue Change? Building a Revenue Tree

A pet food retailer's sales for July to September are up 2.5% on the same quarter last year. The commercial team has
budget for one customer campaign next quarter and needs to know what is behind the growth before choosing between
recruiting new customers and bringing existing customers back more often. The analysis needs to answer two questions:

- Did sales grow because of customer numbers, visits, basket size or price?
- Which of those drivers is holding sales back?

A revenue tree, also called a KPI tree or sales driver tree, answers both. It splits the change in sales into those four
drivers and puts a value on each one.

```python exec="on" session="revenue_tree" workdir="docs/examples/data"
--8<-- "docs/scripts/page_helpers.py"
```

## Your transaction data

The analysis starts from transaction data, with one row per product in each transaction, the customer who bought it, the
number of units and the amount paid for them. This example uses synthetic sales for July to September 2024 and 2025,
covering about 1,850 customers in each quarter.

```bash
pip install openretailscience
```

```python exec="on" source="above" session="revenue_tree" workdir="docs/examples/data"
import pandas as pd

df = pd.read_parquet("pet_food_transactions.parquet")
df.head(3)
show_table(df.head(3))  # markdown-exec: hide
```

`unit_spend` is the total for the row, not the price of one unit. Without a `unit_quantity` column the tree stops at
spend per visit and cannot separate basket size from price.

If your columns have different names, rename them or [map your column names once](../getting_started/options_guide.md).
To run the same analysis on a table in your data warehouse rather than a pandas DataFrame, see
[Connecting to your data](../getting_started/connecting_to_data.md).

## Higher prices are behind the growth, while customers visit less often

`RevenueTree` compares two labelled periods, so add a column that says which period each row belongs to. Compare periods
of the same length and season, or the calendar will show up as a change in visits.

```python exec="on" source="above" session="revenue_tree" workdir="docs/examples/data"
from openretailscience.analysis import RevenueTree

sales = df.assign(year=df["transaction_date"].dt.year)
tree = RevenueTree(data=sales, period_col="year", p1_value=2024, p2_value=2025)
tree.draw_tree(value_labels=("2025", "2024"))
show_figure(  # markdown-exec: hide
    "Revenue tree for July to September 2025 against 2024. Revenue rose 2.5%. Price per unit "  # markdown-exec: hide
    "rose 8.6%, visits per customer fell 6.1%, and customers and units per visit changed by "  # markdown-exec: hide
    "less than 1%. Customers paid 9.6% more for the same products."  # markdown-exec: hide
)  # markdown-exec: hide
```

`value_labels` takes the later period first. In the other order, the tree labels each year's figures as the other's.

Customers paid 8.6% more per unit and came in 6.1% less often, an average of 4.58 visits in the quarter against 4.88 a
year earlier. The number of customers and the units in each basket both changed by less than 1%, which is effectively
flat.

The steady number of customers hides some turnover. Between the two quarters 376 customers stopped buying and 370
others started, and their sales almost cancel out. The 1,484 customers who bought in both spent 2.4% more.

## Fewer visits cost £12,827 of the £16,767 that a higher price per unit added

Each driver's contribution is the amount it added to sales or took away. The contributions of these four drivers add up
to the total change in sales. `transactions_per_customer` is the Visits / Customer box.

```python exec="on" source="above" session="revenue_tree" workdir="docs/examples/data"
drivers = [
    "customers_contrib",
    "transactions_per_customer_contrib",
    "units_per_transaction_contrib",
    "price_per_unit_contrib",
]
tree.df[drivers]
show_table(tree.df[drivers].round(0).astype(int))  # markdown-exec: hide
```

Sales rose by £5,017, from £199,468 to £204,485. A higher price per unit added £16,767 and slightly larger baskets
£1,730, while fewer visits took away £12,827 and slightly fewer customers £653. Apart from price, the drivers together
reduced sales by £11,750.

Each contribution values the change in one driver with the others held at their average across the two periods. It shows
how much of the change in sales sits with that driver, not what caused the driver to move. The tree cannot show whether
customers came less often because prices rose.

## The price increase is real, not a change in what customers buy

Price per unit is the average across everything sold, so it also moves when customers switch between cheaper and more
expensive products. The three boxes below Price / Unit separate the two.

```python exec="on" source="above" session="revenue_tree" workdir="docs/examples/data"
price_drivers = [
    "price_paid_pct_diff",
    "price_paid_contrib",
    "product_mix_contrib",
    "product_new_dropped_contrib",
]
tree.df[price_drivers]
show_table(tree.df[price_drivers].round(3))  # markdown-exec: hide
```

Customers paid 9.6% more for the same products, which added £18,513 to sales. They also moved slightly towards cheaper
products, which took away £1,746 and is why the average price rose by only 8.6%. No product was introduced or dropped
between the two quarters.

`price_paid` is the price after discounts, so fewer promotions raise it in the same way as a higher shelf price.

!!! success "Recommendation"
    Do not read the 2.5% as growth in demand. Spend the campaign budget on bringing existing customers back more often,
    because visits per customer fell 6.1% and took £12,827 off sales while customer numbers held steady. Before
    raising prices again, test the increase in a few stores to see whether visits fall further.

## Adapting the analysis

The same call answers related questions:

- To compare months, quarters or a campaign with the period before it, change the period column and the two values.
  Rows from any other period are ignored.
- To find where the change happened, set `group_col` to a region, store or category column. `draw_tree(row_index=0)`
  draws the first group's tree.
- To see whether the customers who stopped buying one product moved to another, use
  [gain loss analysis](gain_loss.md).

See also the [revenue tree gallery](../gallery/plots/revenue_tree.md) for labels and layouts, and the
[`RevenueTree` API reference](../api/analysis/revenue_tree.md).
