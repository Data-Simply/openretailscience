---
title: Who Are Your Best Customers? Heavy, Medium and Light Customer Segmentation
description: >-
  Who are your best customers, how much of your sales do they bring in, and do they visit more often or spend more per
  visit? Heavy, Medium and Light customer segmentation for retail in Python.
---

# Who Are Your Best Customers? Heavy, Medium and Light Customer Segmentation

The loyalty manager at a chain of pet stores has budget for one offer this quarter. It will go to customers who already
shop regularly but are not yet among the best customers. The offer could reward an extra visit or it could reward a
larger basket, and the choice depends on what separates the best customers from the next group down. The analysis needs
to answer three questions:

- Who are the best customers, and how much of sales do they bring in?
- Are they worth more because they visit more often or because they spend more per visit?
- Which customers should receive the offer?

Heavy, Medium and Light segmentation, which ranks customers by spend and splits them into the top 20%, the next 30% and
the remaining 50%, answers all three.

```python exec="on" session="segmentation" workdir="docs/examples/data"
--8<-- "docs/scripts/page_helpers.py"
```

## Your transaction data

The analysis starts from transaction data, with one row per item sold, the customer who bought it and a transaction ID
shared by all the items in one basket. This example uses a synthetic year of pet store sales covering 2,000 customers.

```bash
pip install openretailscience
```

```python exec="on" source="above" session="segmentation" workdir="docs/examples/data"
import pandas as pd

df = pd.read_parquet("pet_store_transactions.parquet")
df.head(4)
show_table(df.head(4))  # markdown-exec: hide
```

If your columns have different names, rename them or [map your column names once](../getting_started/options_guide.md).
To run the same analysis on a table in your data warehouse rather than a pandas DataFrame, see
[Connecting to your data](../getting_started/connecting_to_data.md).

## The best 400 customers

`HMLSegmentation` adds up each customer's spend and assigns the segment. Its result has one row per customer, so the
Heavy rows are the list of best customers.

```python exec="on" source="above" session="segmentation" workdir="docs/examples/data"
from openretailscience.segmentation import HMLSegmentation

segments = HMLSegmentation(df).df
best_customers = segments[segments["segment_name"] == "Heavy"].sort_values("unit_spend", ascending=False)
best_customers.head(3)
show_table(best_customers.head(3))  # markdown-exec: hide
```

The list contains 400 customers, and the highest spender bought £1,941 of goods in the year. Loyalty members who bought
nothing in the year have no transactions, so they do not appear in any segment.

## The top 20% of customers bring in half of sales

Add each customer's segment to the transactions, then pass the result to `SegTransactionStats` to compare the segments.
Join only the two columns shown. `segments` has its own `unit_spend` column, the total for the year, and joining it as
well would rename the `unit_spend` column that the next step needs.

```python exec="on" source="above" session="segmentation" workdir="docs/examples/data"
from openretailscience.segmentation import SegTransactionStats

df_with_segments = df.merge(segments[["customer_id", "segment_name"]], on="customer_id")
stats = SegTransactionStats(df_with_segments, segment_col="segment_name").df
```

`stats` has one row per segment. Plot the `spend` column to see each segment's share of sales.

```python exec="on" source="above" session="segmentation" workdir="docs/examples/data"
from openretailscience.plots import bar

bar.plot(
    stats,
    x_col="segment_name",
    value_col="spend",
    sort_order="descending",
    data_label_format="percentage_by_series",
    figsize=(9, 5),
    rot=0,
    y_label="Sales (£)",
    eyebrow="Pet store customers, 2025",
    title="The top 20% of customers bring in half of sales",
    subtitle="Sales by customer segment, labelled with share of total sales",
)
show_figure(  # markdown-exec: hide
    "Bar chart of sales by segment. Heavy customers bring in 50% of sales, Medium customers 33% "  # markdown-exec: hide
    "and Light customers 17%."  # markdown-exec: hide
)  # markdown-exec: hide
```

Heavy customers bring in 50% of sales, Medium customers 33% and Light customers 17%, although Light customers are half
of the customer base.

## Heavy customers are worth more mainly because they visit more often

`stats` also splits spend per customer into its two parts, the number of visits and the spend on each visit.

```python exec="on" source="above" session="segmentation" workdir="docs/examples/data"
drivers = stats.set_index("segment_name")[
    ["customers", "spend_per_customer", "transactions_per_customer", "spend_per_transaction"]
]
drivers.loc[["Heavy", "Medium", "Light"]]
show_table(drivers.loc[["Heavy", "Medium", "Light"]].round(2).reset_index())  # markdown-exec: hide
```

A Heavy customer spends £515.76 a year and a Medium customer £223.79. Dividing one row by the other shows where the
difference comes from.

```python exec="on" source="above" session="segmentation" workdir="docs/examples/data"
ratios = drivers.loc["Heavy"] / drivers.loc["Medium"]
ratios[["spend_per_customer", "transactions_per_customer", "spend_per_transaction"]]
show_table(ratios.drop("customers").round(2).rename_axis("column").reset_index(name="value"))  # markdown-exec: hide
```

Heavy customers visit 1.87 times as often as Medium customers but spend only 1.23 times as much per visit. Multiplied
together, the two give the 2.30 times difference in spend per customer. A Medium customer who visited as often as a
Heavy customer, with no change in basket, would spend £195 more a year. One who matched the Heavy basket, with no change
in visits, would spend £51 more.

These are averages of what customers did, not a forecast of how they will respond to an offer. Customers who joined
during the year also had less time to visit, so some may rank as Medium or Light only because they are new. If you have
joining dates, remove those customers before running the segmentation.

## The offer list contains 600 customers

```python exec="on" source="above" session="segmentation" workdir="docs/examples/data"
offer_list = segments[segments["segment_name"] == "Medium"]
len(offer_list)
show_value(len(offer_list))  # markdown-exec: hide
```

Medium customers spend £27.34 per visit, so one extra visit from each of the 600 would add about £16,400 of sales. That
sets a limit on the offer, because the reward for a visit has to cost less than the margin on a £27 basket.

!!! success "Recommendation"
    Send the 600 Medium customers an offer that rewards an extra visit, not a larger basket. Visit frequency is the main
    difference between them and the Heavy customers, who bring in half of sales. Leave a random group of Medium
    customers without the offer and compare the two groups' visits afterwards, which shows whether the offer worked.
    `offer_list["customer_id"]` is the customer list.

## Adapting the analysis

The same calls answer related questions:

- To rank customers by number of visits instead of spend, pass `value_col="transaction_id"` and `agg_func="nunique"` to
  `HMLSegmentation`.
- To find the best customers of each store, pass `group_col="store_id"` to `HMLSegmentation`. Customers are then ranked
  within each store, so join on both `customer_id` and `store_id`.
- To use a different cut-off, such as the top 10%, pass `thresholds=[0.9, 1.0]` and `segments=["Other", "Top 10%"]` to
  [`ThresholdSegmentation`](../api/segmentation/threshold.md). Thresholds count up from the lowest spender.
- To see what each segment buys, pass `segment_col=["segment_name", "category_name"]` to `SegTransactionStats`.
- To split basket size into items per visit and price per item, include a `unit_quantity` column in the data.
  `SegTransactionStats` then adds both.

See also [Revenue Tree](revenue_tree.md), [Customer Retention](retention.md), the
[bar plot gallery](../gallery/plots/bar.md) and the API references for
[`HMLSegmentation`](../api/segmentation/hml.md) and [`SegTransactionStats`](../api/segmentation/segstats.md).
