---
title: Which Products Are Bought Together? Market Basket Analysis
description: >-
  Which products are bought together? Market basket analysis in Python with product association rules, to choose what
  to display beside or recommend with a product using support, confidence and uplift.
---

# Which Products Are Bought Together? Market Basket Analysis

A supermarket has one free display space beside its tortilla wraps and one recommendation slot on the wraps page of its
website. The category manager wants to fill both with the product that shoppers already buy with wraps. The analysis
needs to answer two questions:

- Which product is most strongly linked to tortilla wraps in the same basket?
- Does that link rest on enough baskets to act on?

Market basket analysis, which counts how often products appear in the same transaction, answers both.

```python exec="on" session="product_association" workdir="docs/examples/data"
--8<-- "docs/scripts/page_helpers.py"
```

## Your transaction data

The analysis starts from transaction data, with one row per product in each basket. This example uses a synthetic year
of grocery sales covering 11,480 baskets and 77 products.

```bash
pip install openretailscience
```

```python exec="on" source="above" session="product_association" workdir="docs/examples/data"
import pandas as pd

groceries = pd.read_parquet("grocery_transactions.parquet")
groceries.head(3)
show_table(groceries.head(3))  # markdown-exec: hide
```

If your columns have different names, rename them or [map your column names once](../getting_started/options_guide.md).
To run the same analysis on a table in your data warehouse rather than a pandas DataFrame, see
[Connecting to your data](../getting_started/connecting_to_data.md).

## Milk is in the most wraps baskets because it is in the most baskets

Pass `group_col="transaction_id"` to count products in the same basket. Without it, everything a customer has ever
bought is treated as one basket.

```python exec="on" source="above" session="product_association" workdir="docs/examples/data"
from openretailscience.analysis import ProductAssociation

companions = ProductAssociation(
    data=groceries,
    value_col="product_name",
    group_col="transaction_id",
    target_item="Tortilla Wraps",
).df
columns = ["product_name_2", "occurrences_1", "occurrences_2", "cooccurrences", "confidence", "uplift"]
companions.nlargest(5, "confidence")[columns]
show_table(companions.nlargest(5, "confidence")[columns].round(3))  # markdown-exec: hide
```

Each row pairs tortilla wraps with the product in `product_name_2`. `occurrences_1` counts the baskets containing wraps,
`occurrences_2` those containing the other product, and `cooccurrences` those containing both. `confidence` is the share
of wraps baskets that also contain the other product.

Milk is the most frequent companion, in 379 of the 803 wraps baskets (47%). But milk is also in 47% of all baskets, so
a wraps basket is no more likely than any other to contain it. `uplift` makes that comparison. It divides the share of
wraps baskets containing the product by the share of all baskets containing it, so 1.0 means no link and 2.0 means
twice as likely. Milk and bananas both score 1.01. They are bestsellers, not companions to wraps.

## The highest uplift rests on two baskets

Rank the same table by uplift instead.

```python exec="on" source="above" session="product_association" workdir="docs/examples/data"
companions.nlargest(5, "uplift")[columns]
show_table(companions.nlargest(5, "uplift")[columns].round(3))  # markdown-exec: hide
```

Marzipan comes first, with an uplift of 9.5, but it was in only three baskets all year and two of them happened to
contain wraps. With one shared basket fewer, its uplift would halve. The products in third to fifth place each share a
single basket with wraps. Slow-selling products can reach a high uplift by chance, so set a minimum number of shared
baskets before ranking by uplift.

## Fajita seasoning is the strongest companion with enough baskets behind it

`min_cooccurrences` sets that minimum. Choose the fewest shared baskets that would make the display worthwhile. This
example uses 100, about two a week.

```python exec="on" source="above" session="product_association" workdir="docs/examples/data"
companions = ProductAssociation(
    data=groceries,
    value_col="product_name",
    group_col="transaction_id",
    target_item="Tortilla Wraps",
    min_cooccurrences=100,
).df
companions.nlargest(5, "uplift")[columns]
show_table(companions.nlargest(5, "uplift")[columns].round(3))  # markdown-exec: hide
```

Fajita seasoning is in 23% of wraps baskets but only 3% of all baskets, so it is almost seven times as likely in a
wraps basket. That rests on 182 shared baskets. Soured cream and guacamole tie for second place at 4.7.

Plotting confidence against uplift separates the bestsellers, at the bottom right, from the companions to wraps at the
top.

```python exec="on" source="above" session="product_association" workdir="docs/examples/data"
from openretailscience.plots import scatter
from openretailscience.plots.styles.graph_utils import set_axis_percent

ax = scatter.plot(
    companions,
    x_col="confidence",
    value_col="uplift",
    label_col="product_name_2",
    x_label="Share of wraps baskets containing the product (confidence)",
    y_label="Uplift (1.0 = no more likely than in any basket)",
    eyebrow="Wraps baskets, 2025",
    title="Fajita seasoning goes with wraps, milk with everything",
    subtitle="Products sharing at least 100 baskets with tortilla wraps",
    figsize=(10, 7),
)
ax.set_ylim(bottom=0)
set_axis_percent(ax.xaxis, decimals=0)
show_figure(  # markdown-exec: hide
    "Scatter plot of confidence against uplift. Fajita seasoning has the highest uplift "  # markdown-exec: hide
    "at 6.9 and is in 23% of wraps baskets, while milk is in 47% with an uplift of 1.0."  # markdown-exec: hide
)  # markdown-exec: hide
```

The other four products in the table are also fajita ingredients, which suggests that many shoppers buy wraps for that
meal.

621 of the 803 wraps baskets (77%) contained no fajita seasoning, so there is room to grow. The analysis does not show
that a display would win those sales. Some of those shoppers may have seasoning at home, and if the two products are
already shelved together, part of the link may come from the shelf. Trial the display in some stores and compare their
seasoning sales with similar stores without it.

!!! success "Recommendation"
    Trial fajita seasoning in the display space and the recommendation slot. It is almost seven times as likely to be
    in a wraps basket as in the average basket, and the link rests on 182 shared baskets. Milk is in more wraps
    baskets only because it is in nearly half of all baskets, and marzipan has a higher uplift on just two.

## Adapting the analysis

The same call answers related questions:

- To find the strongest pairs across the whole range, leave out `target_item`. Each pair appears twice, once in each
  direction. Its uplift is the same both ways, but its confidence is not.
- To plan which categories sit next to each other, set `value_col` to the category column.
- To use one threshold for stores or periods of different sizes, replace `min_cooccurrences` with `min_support`.
  `support` is the share of all baskets that contain both products, 1.6% for wraps and fajita seasoning.
- To find products bought by the same customer on any trip, pass `group_col="customer_id"`. The
  [brand affinity table](brand_affinity.md) uses this to show which brands share customers.

See also [Cross-Shopping Analysis](cross_shop.md), the [Scatter Plot gallery](../gallery/plots/scatter.md) and the
[`ProductAssociation` API reference](../api/analysis/product_association.md).
