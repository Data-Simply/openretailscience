---
title: Venn Diagram Gallery
description: >-
  Venn diagram examples in Python that show overlapping customers, such as who shops both online and in store.
---

# Venn Diagram Gallery

Venn diagrams visualise relationships between two or three sets, surfacing both unique members and shared overlaps.
They work well for retail questions where a single customer or product can belong to several segments at once: who
shops both online and in-store, which categories share buyers, where two campaigns reach the same audience.

Venn diagrams excel at:

- **Set relationships**: see how customer or product groups intersect at a glance
- **Overlap analysis**: quantify the share of the audience reached by two channels at the same time
- **Cross-category buying**: surface how often customers shop across multiple categories
- **Audience deduplication**: avoid double-counting when sizing combined campaigns or segments

```python exec="on" session="venn"
--8<-- "docs/scripts/page_helpers.py"
```

```python exec="on" source="above" session="venn"
import matplotlib.pyplot as plt
import pandas as pd

from openretailscience.plots import venn
```

## Two-Set Venn Diagram

Pass two `labels` and a DataFrame with one row per region of the diagram. The flag columns `group_1` and `group_2` mark
which sets a region belongs to, 1 for in and 0 for out, so `group_1=1, group_2=0` is the first set only and `1, 1` is
the overlap. `value_col` names the column holding each region's size, which is shown as given. Two-set is the simplest
shape and the easiest to read at a glance.

This is the shape `CrossShop` returns, so a cross-shop result plots directly (see the last example).

---

```python exec="on" source="above" session="venn"
# Premium customers vs Frequent buyers. 30% are both; the other 20% of customers are in neither.
two_set_data = pd.DataFrame(
    {
        "group_1": [1, 0, 1],
        "group_2": [0, 1, 1],
        "percent": [28, 22, 30],
    },
)

venn.plot(
    two_set_data,
    labels=["Premium Customers", "Frequent Buyers"],
    value_col="percent",
    eyebrow="Customer overlap",
    title="Three in ten customers are both Premium and Frequent",
    subtitle="Share of customer base by segment membership (%)",
)
plt.show()
show_figure("Three in ten customers are both Premium and Frequent.")  # markdown-exec: hide
```

## Three-Set Venn Diagram

Pass three `labels` and add a `group_3` flag column. The diagram now has seven regions: three exclusive ones, three
pairwise overlaps, and one triple overlap in the middle.

Three-set diagrams are noticeably busier than two-set ones, so save them for cases where the central triple overlap or
the pairwise overlaps are themselves part of the story.

---

```python exec="on" source="above" session="venn"
# Cross-category buyers across Electronics, Apparel, Beauty.
# 7% buy across all three; Electronics + Apparel is the largest pairwise overlap.
three_set_data = pd.DataFrame(
    {
        "group_1": [1, 0, 0, 1, 1, 0, 1],
        "group_2": [0, 1, 0, 1, 0, 1, 1],
        "group_3": [0, 0, 1, 0, 1, 1, 1],
        "percent": [18, 14, 10, 12, 8, 9, 7],
    },
)

venn.plot(
    three_set_data,
    labels=["Electronics", "Apparel", "Beauty"],
    value_col="percent",
    eyebrow="Cross-category buyers",
    title="Electronics buyers most often also shop Apparel",
    subtitle="Share of customer base by category combination (%)",
)
plt.show()
show_figure("Electronics buyers most often also shop Apparel.")  # markdown-exec: hide
```

## Euler Diagram Mode

Set `vary_size=True` to switch from a Venn (fixed-size circles) to an Euler diagram, where each circle's area is
proportional to the size of its set. Use this when the relative sizes of the sets are themselves the story, for example
when one channel reaches a much larger audience than another.

Euler diagrams can omit empty regions entirely: if two sets do not overlap in the data, their circles will not touch.
This makes them more honest than Venn diagrams, but trickier to lay out cleanly when the proportions are unusual.

---

```python exec="on" source="above" session="venn"
# Mobile users dominate; email is a much smaller circle.
# Mobile reach total = 50 + 18 = 68; Email reach total = 12 + 18 = 30.
channel_reach_data = pd.DataFrame(
    {
        "group_1": [1, 0, 1],
        "group_2": [0, 1, 1],
        "percent": [50, 12, 18],
    },
)

venn.plot(
    channel_reach_data,
    labels=["Mobile App Users", "Email Subscribers"],
    value_col="percent",
    vary_size=True,
    eyebrow="Channel reach",
    title="Mobile reaches more than twice as many customers as email",
    subtitle="Share of customer base reachable by channel, circle area proportional",
)
plt.show()
show_figure("Mobile reaches more than twice as many customers as email.")  # markdown-exec: hide
```

## Custom Label Formatting

Pass a callable to `subset_label_formatter` to control how each region's value is rendered inside the diagram. The
function receives each region's `value_col` value and returns a string. Useful for adding units, switching between
absolute counts and percentages, or condensing very large numbers (e.g. "1.2K").

The example below appends a percent sign so the labels read as percentages without needing a chart-level legend.

---

```python exec="on" source="above" session="venn"
# Urban markets vs High-income households.
market_data = pd.DataFrame(
    {
        "group_1": [1, 0, 1],
        "group_2": [0, 1, 1],
        "percent": [30, 22, 28],
    },
)

venn.plot(
    market_data,
    labels=["Urban Markets", "High Income"],
    value_col="percent",
    subset_label_formatter=lambda value: f"{value}%",
    eyebrow="Market segments",
    title="Around three in ten households are both urban and high income",
    subtitle="Share of total market by segment membership",
    source_text="Source: Census + internal panel, 2025",
)
plt.show()
show_figure("Around three in ten households are both urban and high income.")  # markdown-exec: hide
```

## Plotting a Cross-Shop Result

`CrossShop` returns one row per region in this shape. Pass `cs.labels` as the labels, since it lists the groups in the
order of the flag columns, and choose the measure to show, here each region's share of customers.

---

```python exec="on" source="above" session="venn"
import numpy as np

from openretailscience.analysis import CrossShop

# A synthetic year of grocery lines: which of Bakery, Dairy and Produce each customer bought
rng = np.random.default_rng(7)
n_lines = 2_000
transactions = pd.DataFrame(
    {
        "customer_id": rng.integers(1, 801, n_lines),
        "transaction_id": np.arange(1, n_lines + 1),
        "category": rng.choice(["Dairy", "Bakery", "Produce"], n_lines, p=[0.5, 0.2, 0.3]),
        "unit_spend": rng.gamma(2.0, 4.0, n_lines).round(2),
    },
)

cs = CrossShop(transactions, label_col="category")
venn.plot(
    cs.df,
    labels=cs.labels,
    value_col="members_share",
    subset_label_formatter=lambda share: f"{share:.0%}",
    eyebrow="Grocery cross-shop",
    title="Dairy and Produce is the most common combination",
    subtitle="Share of customers by category combination",
)
plt.show()
show_figure("Dairy and Produce is the most common combination.")  # markdown-exec: hide
```
