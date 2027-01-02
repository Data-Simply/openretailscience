---
title: Did the Promotion Grow Sales or Cannibalize Another Brand? Gain Loss Analysis
description: >-
  Did a brand's promotion grow the category, or take sales from another brand you also sell? Promotion cannibalization
  and brand switching analysis in Python, split into new, lost and switching customers.
---

# Did the Promotion Grow Sales or Cannibalize Another Brand?

A supermarket sells two premium ice cream brands, Fernhill and Marlowe. From June to August 2025 every Fernhill tub was
£1 off, at £4.50 instead of £5.50, and Fernhill's sales rose. The supplier proposes the same offer for next summer.
Customers who only swap one brand for a cheaper tub of the other add nothing to the supermarket's sales, so the
category manager needs two answers before agreeing:

- Did premium ice cream sales grow, or only Fernhill's?
- How much of Fernhill's gain came from Marlowe customers?

Gain loss analysis, also called brand switching analysis, answers both. It compares each customer's spend on the two
brands during the promotion and in an earlier period, and splits the change in Fernhill's sales into new, lost,
continuing and switching customers.

```python exec="on" session="gain_loss" workdir="docs/examples/data"
--8<-- "docs/scripts/page_helpers.py"
```

## Your transaction data

The analysis starts from transaction data, with the date, customer, brand and spend of each sale. This example uses
synthetic sales of the two brands over two summers, covering 4,613 customers.

```bash
pip install openretailscience
```

```python exec="on" source="above" session="gain_loss" workdir="docs/examples/data"
import pandas as pd

df = pd.read_parquet("ice_cream_transactions.parquet")
df.head(3)
show_table(df.head(3))  # markdown-exec: hide
```

If your columns have different names, rename them or [map your column names once](../getting_started/options_guide.md).
To run the same analysis on a table in your data warehouse rather than a pandas DataFrame, see
[Connecting to your data](../getting_started/connecting_to_data.md).

## Fernhill's sales grew by 21%, but total premium ice cream sales did not

Label the promotion period and the period to compare it with. Ice cream sells more in summer, so comparing the
promotion with the spring before it would credit the season to the offer. The same dates a year earlier, when neither
brand was on promotion, are a fairer base.

```python exec="on" source="above" session="gain_loss" workdir="docs/examples/data"
from openretailscience.analysis import GainLoss
from openretailscience.utils import filter_and_label_by_periods

summers = filter_and_label_by_periods(
    df,
    period_ranges={
        "Summer 2024": ("2024-06-01", "2024-08-31"),
        "Summer 2025": ("2025-06-01", "2025-08-31"),
    },
)
gl = GainLoss(
    data=summers,
    period_col="period_name",
    p1_value="Summer 2024",
    p2_value="Summer 2025",
    compare_col="brand_name",
    focus_value="Fernhill",
    comparison_value="Marlowe",
)
gl.df.loc[0, :"total_diff"]
sales = gl.df.loc[0, :"total_diff"].round().astype(int)  # markdown-exec: hide
show_table(sales.rename_axis("column").reset_index(name="value"))  # markdown-exec: hide
```

`focus` is Fernhill, `comparison` is Marlowe and `total` is the two together. `p1` is summer 2024, `p2` is summer 2025
and `diff` is the change between them.

Fernhill's sales rose by £8,868 (21%), while Marlowe's fell by £9,319 (24%). Together the two brands took £79,971,
against £80,422 the summer before. A change of 0.6% is a tie, so premium ice cream sales did not grow.

The number of tubs shows what the discount cost.

```python exec="on" source="above" session="gain_loss" workdir="docs/examples/data"
df.groupby(df["transaction_date"].dt.year)["unit_quantity"].sum()
tubs = df.groupby(df["transaction_date"].dt.year)["unit_quantity"].sum()  # markdown-exec: hide
show_table(tubs.reset_index())  # markdown-exec: hide
```

The supermarket sold 13% more tubs for the same money. Unless the supplier funded the discount, that is likely to have
reduced its profit on the two brands.

## Switching from Marlowe accounts for 46% of Fernhill's gain

The remaining columns split Fernhill's £8,868 gain by what each customer did.

```python exec="on" source="above" session="gain_loss" workdir="docs/examples/data"
gl.df.loc[0, "new":]
sources = gl.df.loc[0, "new":].round().astype(int)  # markdown-exec: hide
show_table(sources.rename_axis("column").reset_index(name="value"))  # markdown-exec: hide
```

- **New and lost** customers bought in only one of the two summers. New customers spent £14,211 on Fernhill, and
  customers who did not return had spent £10,158, a net gain of £4,053. New means new to both brands. A Marlowe customer
  who tries Fernhill for the first time counts as switching or increased spend instead.
- **Switching** covers customers who bought in both summers and spent more on one brand and less on the other. Only the
  amount that matches counts, so £10 less on Marlowe and £15 more on Fernhill is £10 of switching and £5 of increased
  spend. £5,599 moved from Marlowe to Fernhill and £1,518 moved the other way, a net gain of £4,081.
- **Increased and decreased** spend is the rest of the change among customers who bought in both summers, a net gain of
  £735. A customer who bought the same number of Fernhill tubs at the lower price counts as decreased.

```python exec="on" source="above" session="gain_loss" workdir="docs/examples/data"
gl.plot(
    eyebrow="Premium ice cream, summer 2025 vs summer 2024",
    title="Fernhill gained far more from Marlowe than it lost to it",
    subtitle="Change in Fernhill sales by source",
    x_label="Change in sales (£)",
    move_legend_outside=True,
    figsize=(10, 5),
)
show_figure(  # markdown-exec: hide
    "Stacked bar of the change in Fernhill sales. Switching from Marlowe added £5,599 and "  # markdown-exec: hide
    "switching to Marlowe removed £1,518. New customers added £14,211 and lost customers "  # markdown-exec: hide
    "removed £10,158."  # markdown-exec: hide
)  # markdown-exec: hide
```

Read each pair as a net figure, because some customers come, go and change brands every summer without a promotion.

The £4,081 is likely to understate what the offer took from Marlowe. A customer who replaced a £5.25 Marlowe tub with a
£4.50 Fernhill tub counts as £4.50 of switching, and a new customer who would have chosen Marlowe at full price counts
as new. Judge the promotion on the total for both brands, and use switching to explain it.

## What the comparison cannot show

Comparing the same dates removes the usual summer peak, but not everything else that differs between two summers:

- A hotter or cooler summer, or a new competitor nearby, would also change the totals. Comparing stores that ran the
  offer with stores that did not would isolate the effect of the offer.
- Customers may have filled their freezers in August and bought less in September. Extend both periods by a few weeks
  to check.
- Sales without a customer ID, such as those with no loyalty card, are left out, because switching can only be seen for
  a customer recognised in both periods.

!!! success "Recommendation"
    Do not repeat the offer on the same terms. Fernhill gained £8,868, but Marlowe lost £9,319, and the supermarket
    sold 13% more tubs for the same money. Agree to a repeat only if the supplier funds the discount, and run it in
    some stores but not others, so that the next analysis can separate the effect of the offer from the weather.

## Adapting the analysis

The same call answers related questions:

- To compare a brand with every other brand in the category, label the brands first with
  [`filter_and_label_by_condition`](../api/utils/filter_and_label.md) and pass the label column as `compare_col`.
- To count tubs or customers instead of spend, pass `value_col="unit_quantity"`, or `value_col="customer_id"` with
  `agg_func="nunique"`.
- To see which regions or stores saw the most switching, pass `group_col`. Each customer is then assessed separately in
  each store, so one who moves between stores counts as lost in one and new in the other.
- To list the customers who switched, filter `gl.customer_table`, an Ibis table with one row per customer
  and the same columns, and call `.execute()` for a DataFrame.

See also [Cross-Shopping Analysis](cross_shop.md), [Cross-Brand Affinity](brand_affinity.md),
[Revenue Tree](revenue_tree.md) and the [`GainLoss` API reference](../api/analysis/gain_loss.md).
