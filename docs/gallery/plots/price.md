---
title: Price Plot Gallery
description: >-
  Price band chart examples in Python that compare how retailers or categories spread their products across
  budget, mid and premium prices.
---

# Price Plot Gallery

Price plots are bubble charts that show how products distribute across price bands for different groups, like
retailers, categories, or regions. Each row of the chart is a price band; each column is a group; bubble size is the
share of that group's products falling in that band.

Price plots excel at:

- **Price architecture**: see at a glance whether a retailer is anchored in the budget, mid, or premium tier
- **Competitive positioning**: read entire pricing strategies side by side without flipping between charts
- **Category mix**: understand where each category sits on the price ladder
- **White-space detection**: empty cells mark price bands no one is competing in

```python exec="on" session="price"
--8<-- "docs/scripts/page_helpers.py"
```

```python exec="on" source="above" session="price"
import matplotlib.pyplot as plt
import pandas as pd

from openretailscience.plots import price
```

```python exec="on" session="price"
# Six $20-wide bands from $10 to $130. Aldi sits low, Waitrose high, Tesco mid and M&S mid-premium.
_retailer_bin_midpoints = [20, 40, 60, 80, 100, 120]
_retailer_counts = {
    "Aldi": [50, 30, 12, 5, 2, 1],
    "Tesco": [5, 15, 30, 28, 15, 7],
    "M&S": [2, 8, 18, 30, 28, 14],
    "Waitrose": [1, 4, 10, 20, 32, 33],
}
_retailer_rows = []
for retailer, counts in _retailer_counts.items():
    for midpoint, count in zip(_retailer_bin_midpoints, counts, strict=True):
        _retailer_rows.extend([{"retailer": retailer, "price": float(midpoint)}] * count)
retailer_prices = pd.DataFrame(_retailer_rows)
retailer_prices.insert(0, "product_id", range(1, len(retailer_prices) + 1))

# Apparel concentrates in the value tiers and Electronics in the premium tiers; Home and Sports sit in the middle.
_category_bins = [0, 25, 50, 75, 100, 150, 200]
_category_bin_midpoints = [12, 37, 62, 87, 125, 175]
_category_counts = {
    "Apparel": [50, 45, 15, 6, 3, 1],
    "Home": [8, 22, 35, 25, 8, 2],
    "Sports": [5, 15, 30, 30, 18, 2],
    "Electronics": [2, 8, 15, 20, 35, 20],
}
_category_rows = []
for category, counts in _category_counts.items():
    for midpoint, count in zip(_category_bin_midpoints, counts, strict=True):
        _category_rows.extend([{"category": category, "price": float(midpoint)}] * count)
category_prices = pd.DataFrame(_category_rows)
category_prices.insert(0, "product_id", range(1, len(category_prices) + 1))
```

## Equal-Width Price Bins

Pass an integer to `bins` and the plot creates that many equal-width price bands. Useful when you want to see the raw
shape of a distribution without imposing business-specific cutoffs. The bin edges fall wherever the data range happens
to land, so the labels reflect the actual data rather than rounded thresholds.

The bubble size for each cell is the share of that group's products falling in that price band, so columns are
individually normalised. A big bubble at the top of one column means "this retailer concentrates here". It is not
directly comparable to a same-sized bubble in a column with very different total volume.

---

```python exec="on" source="above" session="price"
price.plot(
    retailer_prices,
    value_col="price",
    group_col="retailer",
    bins=6,
    eyebrow="Pricing landscape",
    title="Aldi anchors the budget bands; Waitrose tilts to premium",
    subtitle="Share of products in each price band ($), by retailer",
    move_legend_outside=True,
)
plt.show()
show_figure("Aldi anchors the budget bands; Waitrose tilts to premium.")  # markdown-exec: hide
```

## Custom Price Bin Boundaries

Pass a list of edge values to `bins` to define your own price tiers. Use this when the business already thinks in
specific bands (e.g. value, opening price point, mid, premium, super-premium) and you want the chart to reflect that
vocabulary. The edges can be listed in any order.

Custom edges also let you make the chart asymmetric, with wider bands at the top of the range where products are sparser,
narrower bands where the action is. The example below uses six tiers with two wider top bands so the premium tail does
not get split into too many sparse rows.

---

```python exec="on" source="above" session="price"
price.plot(
    category_prices,
    value_col="price",
    group_col="category",
    bins=[0, 25, 50, 75, 100, 150, 200],
    eyebrow="Category pricing",
    title="Electronics dominates the premium bands; Apparel concentrates at the value end",
    subtitle="Share of products in each price band ($), by category",
    move_legend_outside=True,
)
plt.show()
show_figure("Electronics dominates the premium bands; Apparel concentrates at the value end.")  # markdown-exec: hide
```

## Axis Labels and Source Attribution

Add `x_label`, `y_label`, and `source_text` to make the chart export-ready. The y-axis label is helpful here because
the row labels are price ranges rather than a single quantity, so a short "Price band ($)" tells the reader what they
are reading. `source_text` renders a small attribution at the foot of the chart for slides and reports.

`legend_title` overrides the default legend header (the column name) with a more readable label. Pair this with
`move_legend_outside=True` to keep the bubbles uncluttered.

---

```python exec="on" source="above" session="price"
price.plot(
    retailer_prices,
    value_col="price",
    group_col="retailer",
    bins=6,
    eyebrow="Pricing landscape",
    title="Four UK grocers, four distinct price ladders",
    subtitle="Share of products in each price band ($), by retailer",
    x_label="Retailer",
    y_label="Price band ($)",
    legend_title="Retailer",
    move_legend_outside=True,
    source_text="Source: Internal price audit, January 2026",
)
plt.show()
show_figure("Four UK grocers, four distinct price ladders.")  # markdown-exec: hide
```
