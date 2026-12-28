---
title: When Has a Customer Churned? Customer Retention Analysis
description: >-
  How many days without a purchase before a customer has churned, and after which purchase are customers most often
  lost? Customer churn and retention analysis from transaction data in Python.
---

# When Has a Customer Churned? Customer Retention Analysis

An online vitamins shop has finished its first year with 4,000 customers, many of whom have stopped ordering. The
retention team is planning a win-back email with a discount. Sent too early, the discount goes to customers who were
about to reorder at full price. Sent too late, the customer has already settled with another shop. The analysis needs
to answer three questions:

- How many days without an order should pass before a customer is treated as lapsed?
- After which order are customers most often lost?
- Which customers should receive the win-back email first?

The usual time between orders sets the lapse point, and the churn rate after each order shows where customers are lost.

```python exec="on" session="retention" workdir="docs/examples/data"
--8<-- "docs/scripts/page_helpers.py"
```

## Your transaction data

The analysis needs only a customer and a date for each order. This example uses a synthetic year of orders from the
shop's opening on 1 January 2025.

```bash
pip install openretailscience
```

```python exec="on" source="above" session="retention" workdir="docs/examples/data"
import pandas as pd

orders = pd.read_parquet("vitamins_transactions.parquet")
orders.head(3)
show_table(orders.head(3))  # markdown-exec: hide
```

The data must include each customer's first order. If your history starts partway through, long-standing customers look
new and the first-order churn rate usually comes out too low, so keep only customers who joined after the data
begins.

If your columns have different names, rename them or [map your column names once](../getting_started/options_guide.md).
To run the same analysis on a table in your data warehouse rather than a pandas DataFrame, see
[Connecting to your data](../getting_started/connecting_to_data.md).

## A customer has lapsed after 54 days without an order

`DaysBetweenPurchases` calculates the average number of days between orders for each customer. The 90th percentile is
the gap that nine in ten repeat customers stay within on average.

```python exec="on" source="above" session="retention" workdir="docs/examples/data"
from openretailscience.analysis import DaysBetweenPurchases

gaps = DaysBetweenPurchases(df=orders)
lapse_days = round(gaps.purchases_percentile(0.9))
lapse_days
print(f"```\n{lapse_days}\n```")  # markdown-exec: hide
```

```python exec="on" source="above" session="retention" workdir="docs/examples/data"
from openretailscience.plots import histogram

ax = histogram.plot(
    gaps.df,
    value_col="avg_days_between_purchases",
    bins=20,
    eyebrow="Repeat customers, 2025",
    title="Nine in ten typically reorder within 54 days",
    subtitle="Average days between orders per customer (dashed line at 54)",
    x_label="Average days between orders",
    y_label="Customers",
)
ax.axvline(lapse_days, color="black", linestyle="--")
show_figure(  # markdown-exec: hide
    "Histogram of average days between orders. Most repeat customers average 20 to 40 days, and "  # markdown-exec: hide
    "nine in ten average 54 days or less."  # markdown-exec: hide
)  # markdown-exec: hide
```

The percentile is a choice. A lower one contacts customers sooner but gives more discounts to customers who were going
to reorder. Even at 54 days, some customers will be on a longer gap than usual and would have come back without the
email.

Customers with a single order have no gap to measure, so they are not in this calculation. Applying the 54 days to them
assumes that new customers reorder on the same cycle as repeat customers.

## 44% of customers do not return after their first order

`TransactionChurn` takes the lapse point and calculates the share of customers lost after their first order, their
second, and so on.

```python exec="on" source="above" session="retention" workdir="docs/examples/data"
from openretailscience.analysis import TransactionChurn

churn = TransactionChurn(df=orders, churn_period=lapse_days).df
churn.head(6)
show_table(churn.head(6).round(3))  # markdown-exec: hide
```

Of the 3,380 customers whose first order was more than 54 days before the end of the data, 1,498 (44%) had not
ordered again by the end of the year. The remaining 620 of the 4,000 customers placed their first order too recently to
judge, and `TransactionChurn` leaves them out rather than counting them as lost. A customer who came back after more than
54 days counts as retained.

```python exec="on" source="above" session="retention" workdir="docs/examples/data"
from openretailscience.plots import bar

bar.plot(
    churn.head(6).assign(churned_pct=churn["churned_pct"] * 100),
    value_col="churned_pct",
    x_col="transaction_number",
    data_label_format="absolute",
    num_digits=1,
    eyebrow="Vitamins customers, 2025",
    title="Customers are most often lost after their first order",
    subtitle="% of customers who did not order again, by order number",
    x_label="Order number",
    y_label="% lost",
)
show_figure(  # markdown-exec: hide
    "Bar chart of the share of customers lost after each order. It falls from 44% after the first "  # markdown-exec: hide
    "order to 30% after the second and 12% after the sixth."  # markdown-exec: hide
)  # markdown-exec: hide
```

The churn rate falls with each of the first six orders, from 44% after the first to 30% after the second and 12% after
the sixth. The falling rate does not show that a second order makes a customer loyal. Customers who were unlikely to
stay leave first, so those who reach a sixth order may have been more committed from the start.

## The win-back list contains 1,498 customers

Keep the customers with one order, placed more than 54 days before the end of the data.

```python exec="on" source="above" session="retention" workdir="docs/examples/data"
customers = orders.groupby("customer_id")["transaction_date"].agg(orders="nunique", last_order="max")
cutoff = orders["transaction_date"].max() - pd.Timedelta(days=lapse_days)
winback_list = customers[(customers["orders"] == 1) & (customers["last_order"] < cutoff)]
len(winback_list)
print(f"```\n{len(winback_list)}\n```")  # markdown-exec: hide
```

The list goes back to customers who ordered in January. Sort it by `last_order`, newest first, to contact the most
recently lapsed customers first.

These customers are 59% of all lost customers, more than those lost after every later order combined.

```python exec="on" source="above" session="retention" workdir="docs/examples/data"
churn["churned"].iloc[0] / churn["churned"].sum()
print(f"```\n{churn['churned'].iloc[0] / churn['churned'].sum():.2f}\n```")  # markdown-exec: hide
```

!!! success "Recommendation"
    Treat a customer as lapsed after 54 days without an order, and send the win-back email then. Start with the 1,498
    customers who ordered once and did not return, who are 59% of all lost customers. Hold back a random group
    and compare how many in each group order again, because some would have returned without the discount.
    `winback_list.index` holds the customer IDs.

## Adapting the analysis

The same approach applies to related questions:

- To set a lapse point for each category, filter the transactions to one category first. Pet food and garden furniture
  have very different purchase cycles.
- To compare retention between groups, such as customers who joined online and in store, run `TransactionChurn` on each
  group with the same `churn_period`.
- To follow customers by the month they joined, use a [cohort chart](../gallery/plots/cohort.md).

Both classes count several orders on the same day as one purchase.

See also [Customer Segmentation](segmentation.md) and the
[customer analysis API reference](../api/analysis/customer.md).
