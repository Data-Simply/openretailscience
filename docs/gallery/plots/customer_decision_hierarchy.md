---
title: Customer Decision Hierarchy Gallery
description: >-
  Customer decision hierarchy examples in Python: a dendrogram of which products customers treat as
  substitutes, for range reviews.
---

# Customer Decision Hierarchy Gallery

The customer decision hierarchy renders a dendrogram of product substitutability, derived from co-purchase patterns.
Products the same customers buy on separate trips cluster on the same branch: those are the SKUs customers treat as
interchangeable variations of the same need. Products on separate branches fill genuinely different needs.

Customer decision hierarchies excel at:

- **Range rationalization**: identify SKUs within the same cluster that are safe candidates for delisting
- **Private label strategy**: position PL alongside national brands customers already treat as variations of the same
  need
- **New product cannibalization**: predict which existing SKUs a new launch will draw volume from
- **Space productivity**: allocate facings based on whether a product fills a unique need or duplicates one

```python exec="on" session="customer_decision_hierarchy"
--8<-- "docs/scripts/page_helpers.py"
```

```python exec="on" source="above" session="customer_decision_hierarchy"
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from openretailscience.analysis.customer_decision_hierarchy import CustomerDecisionHierarchy
```

```python exec="on" session="customer_decision_hierarchy"
# The adult lines (Greek, Regular) cross-shop each other far more than Kids, so they merge first in the dendrogram and
# Kids joins last.
#
# Each customer buys their SKUs in separate transactions, so `exclude_same_transaction_products` (the default) leaves
# every pair intact.

rng = np.random.default_rng(7)

PRODUCTS = [
    "Greek Vanilla",
    "Greek Strawberry",
    "Greek Honey",
    "Regular Vanilla",
    "Regular Strawberry",
    "Regular Peach",
    "Kids Squeeze Pouch",
    "Kids Yogurt Tube",
    "Kids Mini Cup",
]
GREEK, REGULAR, KIDS = 0, 1, 2
product_line = np.repeat([GREEK, REGULAR, KIDS], 3)  # line index of each of the nine SKUs

CUSTOMERS_PER_LINE = 300
BUYS_FULL_LINE = 0.6  # otherwise the shopper skips one of their line's three SKUs
CROSS_ADULT = 0.34  # per-SKU chance an adult shopper also buys the other adult line
CROSS_KIDS = 0.12  # per-SKU chance of crossing between an adult line and Kids

# Indexed by [shopper's line, product's line]. The diagonal is zero because own-line purchases are handled below.
cross_prob_by_line = np.array(
    [
        [0.0, CROSS_ADULT, CROSS_KIDS],
        [CROSS_ADULT, 0.0, CROSS_KIDS],
        [CROSS_KIDS, CROSS_KIDS, 0.0],
    ]
)

n_customers = CUSTOMERS_PER_LINE * 3
home_line = np.repeat([GREEK, REGULAR, KIDS], CUSTOMERS_PER_LINE)

bought = product_line[None, :] == home_line[:, None]
skips_one = rng.random(n_customers) >= BUYS_FULL_LINE
skipped_sku = home_line * 3 + rng.integers(0, 3, n_customers)
bought[skips_one, skipped_sku[skips_one]] = False

bought |= rng.random((n_customers, len(PRODUCTS))) < cross_prob_by_line[home_line][:, product_line]

customer_idx, product_idx = np.nonzero(bought)
yogurt_transactions = pd.DataFrame(
    {
        "customer_id": 1_000 + customer_idx,
        "transaction_id": 5_000 + np.arange(customer_idx.size),
        "product_name": np.asarray(PRODUCTS)[product_idx],
    }
)
```

## Default Vertical Dendrogram

The simplest call: build the analysis from a transactions DataFrame and call `plot()`. The default `orientation="top"`
grows the tree downward with leaves along the bottom. Branch height encodes substitution distance: tightly
co-purchased SKUs join close to the bottom (they're substitutes), while branches that join near the top fill genuinely
different needs.

---

```python exec="on" source="above" session="customer_decision_hierarchy"
cdh = CustomerDecisionHierarchy(yogurt_transactions, product_col="product_name")

cdh.plot(
    eyebrow="Yogurt assortment",
    title="Greek and Regular cross-shop; Kids stays a distinct need",
    subtitle="Co-purchase distance across nine yogurt SKUs; lower joins indicate stronger substitution",
)
plt.show()
show_figure("Greek and Regular cross-shop; Kids stays a distinct need.")  # markdown-exec: hide
```

## Substitutes, Groups and What Shoppers Stay Loyal To

The numbers behind the chart. `substitutes` has every pair of products, closest first, so its first row for each product
is the closest substitute, once products with too few buyers to judge are filtered out. `df` has the group each product
falls in, with one `group_level_n` column per split. `partition_strength` scores any label you give the products, from 0
(shoppers cross it as often as popularity predicts) to 1 (they never cross it). Below 0, they cross it more than that.

---

```python exec="on" source="above" result="text" session="customer_decision_hierarchy"
closest = cdh.substitutes.query("buyers_2 >= 50").drop_duplicates("product_name_1")
print(closest[["product_name_1", "product_name_2", "distance"]].round(2))
print(cdh.df)

names = pd.Series(PRODUCTS, index=PRODUCTS)
print(f"Yogurt line: {cdh.partition_strength(names.str.split().str[0]):.2f}")
print(f"Flavor or format: {cdh.partition_strength(names.str.split(n=1).str[1]):.2f}")
```

## Horizontal Orientation

Pass `orientation="right"` for a horizontal layout. Leaves sit on the left, distance grows rightward. This is the most
readable shape when product names are long, since labels never need to be rotated. The function passes the
`orientation` keyword straight through to scipy's `dendrogram`; `"left"`, `"top"`, and `"bottom"` work the same way.

---

```python exec="on" source="above" session="customer_decision_hierarchy"
cdh.plot(
    orientation="right",
    eyebrow="Yogurt assortment",
    title="Kids substitutes sit apart from the adult Greek and Regular lines",
    subtitle="Horizontal layout keeps long SKU names readable without rotation",
)
plt.show()
show_figure("Kids substitutes sit apart from the adult Greek and Regular lines.")  # markdown-exec: hide
```

## Adding a Source Annotation

Pass `source_text` to drop a small attribution line at the bottom of the chart. Useful when the image will be exported
into a deck or report and the audience needs to know which dataset produced it. Combine with the `eyebrow`, `title`,
and `subtitle` block to ship a chart that reads as a finished artefact rather than an exploratory plot.

---

```python exec="on" source="above" session="customer_decision_hierarchy"
cdh.plot(
    orientation="right",
    eyebrow="Yogurt assortment",
    title="Adult yogurts blur together while Kids forms its own branch",
    subtitle="Kids SKUs join the tree only after the two adult lines merge",
    source_text="Source: synthetic yogurt panel (n=900 shoppers)",
)
plt.show()
show_figure("Adult yogurts blur together while Kids forms its own branch.")  # markdown-exec: hide
```
