---
title: Metrics
social:
  cards_layout_options:
    title: OpenRetailScience | Retail Metrics
description: "Standard retail metrics in Python: sales, baseline and incremental sales, ACV, % ACV, CWD, TDP and weeks in distribution. Experimental."
---

!!! warning "Experimental"
    These metrics are new and still settling in. Their APIs and import paths (under
    `openretailscience.experimental`) may still change as they mature, so pin a version if you rely
    on them in production.

The retail metrics come as six classes. Each class reads the transactions table once and returns a family of
related metrics as columns, one row per group. Asking for one metric therefore returns the related ones at no
extra read, so use every column you need from a single call.

Pass a pandas DataFrame or an ibis table and read the result from `.df` (pandas) or `.table` (ibis). `group_col`
sets the groups: leave it out for one total row, and a NULL group value forms its own group. To measure a subset,
such as one period or one category, filter the table before passing it in. Several metrics divide by totals of the
whole input, such as total sales or ACV, so filtering changes those totals too. Shares and percentages are 0-1
proportions, not 0-100, and a ratio with a zero denominator is NaN. The classes read the standard column names,
which you can map to your own with the [options system](../getting_started/options_guide.md).

## Which Class Has My Metric

<!-- markdownlint-disable MD013 -->
| Metric | Class | Column |
| --- | --- | --- |
| ACV | [Store Distribution](#store-distribution-metrics) | `total_acv`, `selling_store_weight` |
| Added sales if 100% distribution | [Store Distribution](#store-distribution-metrics) | `added_sales_if_100pct_dist` |
| Average items per store selling | [Item Distribution](#item-distribution-metrics) | `avg_items_per_store`, `avg_weekly_items` |
| Average price | [Sales](#sales-metrics) | `avg_price` |
| Average sales per store selling | [Store Distribution](#store-distribution-metrics) | `avg_sales_per_store_selling` |
| Average weekly % ACV or % CWD | [Weekly Distribution](#weekly-distribution-metrics) | `avg_weekly_pct_acv`, `avg_weekly_cwd` |
| Average weekly base volume | [Baseline](#baseline-metrics) | `avg_weekly_base_volume` |
| Base and incremental decomposed sales | [Promotion Decomposition](#promotion-decomposition) | `base_decomposed_sales`, `incremental_decomposed_sales` |
| Base, baseline, bump, incremental and normal sales | [Baseline](#baseline-metrics) | `base_sales`, `baseline_sales`, `bump_sales`, `incremental_sales`, `normal_sales` |
| Distribution weeks | [Weekly Distribution](#weekly-distribution-metrics) | `distribution_weeks`, `avg_weekly_share_all_weeks`, `distribution_weeks_cwd`, `avg_weekly_share_all_weeks_cwd` |
| % ACV weighted distribution | [Store Distribution](#store-distribution-metrics) | `pct_acv` |
| % base or incremental decomposed sales | [Promotion Decomposition](#promotion-decomposition) | `share_of_decomposed_base`, `pct_base_decomposed_sales_to_total_sales`, `pct_incremental_decomposed_sales` |
| % CWD | [Store Distribution](#store-distribution-metrics) | `pct_cwd` |
| % increase in sales | [Baseline](#baseline-metrics) | `pct_increase_in_sales` |
| % of stores | [Store Distribution](#store-distribution-metrics) | `stores`, `stores_pct` |
| % of total sales | [Baseline](#baseline-metrics) | `pct_baseline_sales_to_total_sales`, `pct_incremental_sales_to_total_sales` |
| % promoted sales incremental | [Baseline](#baseline-metrics) | `pct_promoted_sales_incremental` |
| Incremental sales per markdown spend | [Baseline](#baseline-metrics) | `incremental_sales_per_markdown_spend` |
| Items moved | [Item Distribution](#item-distribution-metrics) | `items_moved` |
| Markdown spend | [Sales](#sales-metrics) | `markdown_spend` |
| Sales | [Sales](#sales-metrics) | `sales` |
| Sales per MM ACV | [Store Distribution](#store-distribution-metrics), [Baseline](#baseline-metrics) | `sales_per_mm_acv`, `base_sales_per_mm_acv`, `avg_weekly_*_per_mm_acv` |
| Sales per point of distribution | [Store Distribution](#store-distribution-metrics) | `sales_per_point_acv_distribution`, `sales_per_point_cwd` |
| Sales per thousand category sales selling | [Store Distribution](#store-distribution-metrics) | `sales_per_1k_category_sales` |
| Sales per TDP | [Item Distribution](#item-distribution-metrics) | `sales_per_tdp`, `sales_per_tdp_cwd` |
| Share of category | [Sales](#sales-metrics), [Baseline](#baseline-metrics) | `sales_share_of_category`, `base_sales_share_of_*`, `incremental_sales_share_of_*` |
| Total points of distribution | [Item Distribution](#item-distribution-metrics) | `tdp`, `tdp_cwd` |
| Units | [Sales](#sales-metrics) | `units` |
| Weeks in distribution | [Weekly Distribution](#weekly-distribution-metrics) | `weeks_in_dist` |
| Weighted average base price | [Sales](#sales-metrics) | `weighted_avg_base_price` |
| Weighted average % price cut or reduction | [Sales](#sales-metrics) | `weighted_avg_pct_price_cut`, `weighted_avg_pct_price_reduction` |
<!-- markdownlint-enable MD013 -->

## How the Classes Count

A few rules are shared by the classes, so they are stated once here.

**Selling stores.** A store sells a group when the group's net `unit_quantity` in that store is above zero, over
the period or the week being measured. A store with only returns or zero-quantity lines for the group does not
sell it. Without a `unit_quantity` column, or for a store with no quantity recorded for the group, the test is
net spend above zero, so adding the column can change the distribution columns. A selling store counts with its
full weight; partial stocking does not scale it down.

**Store weight (ACV).** ACV (All Commodity Volume) is a store's sales across all products, a measure of its size.
Pass `store_acv_col`, a column holding each store's yearly ACV, to use your own figures. Without it a store's
weight is its spend across the whole input, which grows with the length of the input: compare the ACV and
per-million columns only between inputs covering the same length of time. A store whose returns outweigh its sales
has no weight, and none within a category where its returns outweigh its sales there.

**Places.** Totals described as "all stores" (store counts, total ACV, category totals) and the category share
cover the whole input. When `group_col` includes a place, such as a region, name it in `geography_cols` and those
totals cover that place only, so a group is measured against the stores of its own region.

**Categories.** Category-weighted distribution (CWD) is measured inside one category, so the column you pass as
`category_col` must also be one of the `group_col` columns. A brand sold in two categories gets a row, and a CWD,
for each.

**Price cuts.** A line counts as a price cut when its `unit_discount` is at least 5% of its undiscounted price,
`unit_spend + unit_discount`. Smaller discounts are treated as everyday price noise. The return of a price-cut line
takes its discount back off the markdown total.

**Missing values.** Rows with a NULL `store_id` count toward `sales`, including the sales in the distribution
classes' per-store and per-point ratios, and nothing else: no store count, store weight, category total or base
estimate includes them, and the baseline per-million columns leave them out entirely. Rows with a NULL
`transaction_date` are left out of every class that works by week. A NULL `unit_discount` means no discount. A line
with a NULL `unit_quantity` leaves base volume unknown for its store, item and week. A figure that cannot be
estimated is NaN, never 0.

**Weeks.** A week is the calendar week your database truncates a date to, so its first day follows the database's
setting (Monday on DuckDB). The same data can fall into slightly different weeks on another engine.

## Sales and Pricing

### Sales Metrics

`SalesMetrics` answers the everyday questions about a group's sales: how much it sold, in spend and in units, what
share of the category that is, what it sold for per unit, and how deeply it was discounted. Every column is a ratio
of sums over the group's transaction lines, with no model involved.

Only `unit_spend` is required. The unit columns appear when the data has `unit_quantity`, and the markdown and
price-cut columns when it has `unit_discount` (the discount on the line, 0 or NULL when it was not promoted).

**Sales** (`sales`) is total spend, the sum of `unit_spend`.

$$
\text{Sales} = \sum \text{unit_spend}
$$

**Share of category** (`sales_share_of_category`) is the group's sales as a 0-1 proportion of the sales of all
groups. The input is taken to be one category. When you also group by a place or a period, such as a region, a
store or a week, name those columns in `geography_cols` and the share is taken within each one: a brand's share of
its region's sales that week, not of every region's over the whole input.

**Units** (`units`) is total units sold, the sum of `unit_quantity`. **Average price** (`avg_price`) is spend per
unit. Once a group combines pack sizes, its price per unit mixes those sizes, so compare it only between groups
with the same pack mix.

$$
\text{Avg Price} = \frac{\sum \text{unit_spend}}{\sum \text{unit_quantity}}
$$

**Markdown spend** (`markdown_spend`) is the sales given up to [price cuts](#how-the-classes-count), the sum of
`unit_discount` over the price-cut lines. A line with no spend recorded is never a price cut. It reflects the
discounts actually recorded, not a re-priced counterfactual.

**Weighted average % price cut** (`weighted_avg_pct_price_cut`) is the depth of promotional discounting: how far
promoted prices fall below the regular price, as a 0-1 proportion (0.25 means price-cut lines sold 25% below the
everyday price). Over the price-cut lines, it is the summed discount over the summed undiscounted spend. Each side
is summed in spend, so deep cuts on large promotions move the figure more than the same cut on a small one.
**Weighted average % price reduction** (`weighted_avg_pct_price_reduction`) is currently computed the same way:
the two differ in which stores and promotions count, which transactions do not record. Both are NaN for a group
with no price-cut lines.

$$
\%\text{Price Cut} = \frac{\sum_{\text{price cut}} \text{unit_discount}}
{\sum_{\text{price cut}} (\text{unit_spend} + \text{unit_discount})}
$$

**Weighted average base price** (`weighted_avg_base_price`) is the everyday selling price: sales with the markdown
added back, per unit. Adding the markdown back recovers the price each unit would have carried without its price
cut. Because it divides summed spend by summed units, a high-volume item weighs more in a brand's base price than
a low-volume one. Lines missing spend or quantity are left out of both sides.

$$
\text{Base Price} = \frac{\text{Sales} + \text{Markdown Spend}}{\text{Units}}
$$

Every column is a blend over the whole period, so none of them track shelf-price changes over time or price
differences between stores.

Example:

```python
import pandas as pd
from openretailscience.experimental.metrics.sales_metrics import SalesMetrics

transactions = pd.DataFrame({
    "brand_name": ["Meadow Farm", "Meadow Farm", "Meadow Farm", "Greenvale", "Greenvale", "Hillside"],
    "unit_spend": [3.30, 4.20, 2.48, 4.90, 3.68, 2.10],
    "unit_quantity": [2, 2, 2, 2, 2, 1],
    "unit_discount": [0.00, 0.00, 0.82, 0.00, 1.22, 0.00],
})

metrics = SalesMetrics(transactions, group_col="brand_name")
metrics.df.sort_values("sales", ascending=False)[[
    "brand_name", "sales", "sales_share_of_category", "avg_price",
    "weighted_avg_pct_price_cut", "weighted_avg_base_price",
]]
```

<!-- markdownlint-disable MD013 -->
| brand_name   |   sales |   sales_share_of_category |   avg_price |   weighted_avg_pct_price_cut |   weighted_avg_base_price |
|:-------------|--------:|--------------------------:|------------:|-----------------------------:|--------------------------:|
| Meadow Farm  |    9.98 |                  0.483059 |     1.66333 |                     0.248485 |                      1.8  |
| Greenvale    |    8.58 |                  0.415295 |     2.145   |                     0.24898  |                      2.45 |
| Hillside     |    2.1  |                  0.101646 |     2.1     |                   nan        |                      2.1  |
<!-- markdownlint-enable MD013 -->

!!! warning "Filter to one category for share of category"
    `sales_share_of_category` divides by the sales of every group in the input, or in the same `geography_cols`
    values. On a table holding several categories it gives each brand's share of all of them. Filter the table to
    the category first.

## Baseline and Promotion

### Baseline Metrics

`BaselineMetrics` separates what a group would have sold anyway from the lift on top. It decides promotion and
estimates base sales for each store, item and week, then adds those up to the group, so base and incremental sales
do not depend on how you group: the total equals the sum over brands, stores, items or years.

`unit_spend` and `transaction_date` are required. The base and incremental columns appear when the data has
`unit_discount` and `product_id`, and `store_id` is used when the data has it. `avg_weekly_base_volume` also needs
`unit_quantity`, and the per-MM-ACV columns need `store_id`.

A store-item-week is **promoted** when any of its lines is a [price cut](#how-the-classes-count). That week is
held out of the estimate, and so is the same store-item's following week, because shoppers who stocked up buy less
then. Every other store-item-week keeps its actual sales as its base. A held-out one takes an estimate built from
two parts:

- The store-item's **level** is its average weekly sales over the weeks that were not held out, from its first
  week to its last. A week with no row counts as zero sales when the store sold something else in the category
  that week (anything else, without `category_col`; any store, without `store_id`). Otherwise the week is
  unknown and left out.
- The week's **index** is how the store-items that were not held out that week sold against their own usual
  sales. An index of 1.1 means the week ran 10% above usual, so season, weather, holidays and trend all
  enter through it. It is computed within the category when you pass `category_col`, and over the whole input
  otherwise.

$$
\text{Index}_w = \frac{\sum_{i \,\text{not held out in}\, w} \text{Sales}_{i,w}}
{\sum_{i \,\text{not held out in}\, w} \text{Usual Sales}_i}
$$

$$
\text{Base}_{i,w} =
\begin{cases}
\text{Sales}_{i,w} & \text{if not held out} \\
\text{Level}_i \times \text{Index}_w & \text{if held out}
\end{cases}
$$

**Base sales** (`base_sales`) is what the group would have sold without promotion, the sum of the base over its
store-item-weeks. **Incremental sales** (`incremental_sales`) is actual minus base. It is lift above the estimate
rather than a measured causal effect, and a held-out store-item-week that sold below its estimate adds a negative
amount. When a group column varies within a store-item-week (a customer segment, say), each group takes a share of
that week's base in proportion to its spend.

$$
\text{Incremental Sales} = \text{Sales} - \text{Base Sales}
$$

**Baseline sales** (`baseline_sales`) is expected sales with no promotion at all: level times index in every week
the store-item has a row, held out or not, plus the level alone for each week counted as zero sales, which has no
row to take that week's index from. **Normal sales** (`normal_sales`) is currently computed the
same way as base sales, and **bump sales** (`bump_sales`) the same way as incremental sales. Their fuller
definitions count only price reductions and main feature ads as promotion, and this class sees price cuts only.

**% increase in sales** (`pct_increase_in_sales`) is the lift on the promoted store-item-weeks as a proportion of
their base. It is NaN for a group with no promotion.

$$
\%\text{Increase in Sales} = \frac{\text{Promoted Sales} - \text{Promoted Base}}{\text{Promoted Base}}
$$

**% promoted sales incremental** (`pct_promoted_sales_incremental`) is the share of promoted sales that was
incremental: near 1 means almost all promoted sales were new, a low value means most would have sold anyway. Both
sides cover the promoted store-item-weeks only.

$$
\%\text{Promoted Sales Incremental} = \frac{\text{Promoted Sales} - \text{Promoted Base}}{\text{Promoted Sales}}
$$

**Incremental sales per markdown spend** (`incremental_sales_per_markdown_spend`) is the return on the discount:
above 1 the lift outweighs the sales given up to price cuts.

$$
\text{Incremental per Markdown} = \frac{\text{Incremental Sales}}{\sum_{\text{price cut}} \text{unit_discount}}
$$

**% of total sales** comes in two forms, each a 0-1 proportion of the group's own sales:
`pct_baseline_sales_to_total_sales` for baseline sales and `pct_incremental_sales_to_total_sales` for incremental
sales.

**Share of category** for base and incremental sales comes in four columns, all 0-1 proportions. The category is
the whole input, or each value of `category_col` when you pass it, within each `geography_cols` place when the
grouping includes one. `base_sales_share_of_category_base` and
`incremental_sales_share_of_category_incremental` divide by the same measure summed over the category's groups, so
the groups sum to 1. If any group in that sum is NaN, so are the shares. When the category's incremental sales are
near zero or negative, the incremental shares become very large or change sign.
`base_sales_share_of_total_category` and `incremental_sales_share_of_category_volume` divide by the category's
total sales. A group that spans several categories is measured against their combined total, so group by the
category as well for a share within each one.

$$
\text{Share of Category} = \frac{\text{Group Measure}}{\text{Category Measure}}
$$

**Sales per MM ACV** normalizes sales by the size of the stores they were sold in, per million of
[ACV](#how-the-classes-count). `base_sales_per_mm_acv` divides base sales by the ACV of the stores selling the
group over the period. The weekly columns, `avg_weekly_sales_per_mm_acv`, `avg_weekly_base_sales_per_mm_acv` and
`avg_weekly_incremental_sales_per_mm_acv`, divide by the ACV of the stores selling the group each week, summed
over the weeks, so a store counts only in the weeks it sold the group. With `store_acv_col` the weekly columns do
not depend on the length of the input. Rows with no store are left out of both sides.

$$
\text{Avg Weekly Sales per MM ACV} = \frac{\text{Sales}}
{\sum_w \text{ACV of stores selling in week}\ w \,/\, 1{,}000{,}000}
$$

**Average weekly base volume** (`avg_weekly_base_volume`) is base units per week. Base units are actual units on
store-item-weeks that were not held out and the unit level times the index on held-out ones, never more than the
units actually sold. They are divided by the weeks from the input's first week to its last.

Example:

```python
import pandas as pd
from openretailscience.experimental.metrics.baseline_metrics import BaselineMetrics

weeks = list(pd.date_range("2024-01-01", periods=12, freq="7D"))
transactions = pd.DataFrame({
    "brand_name": ["Meadow Farm"] * 12 + ["Greenvale"] * 12,
    "product_id": [501] * 12 + [502] * 12,
    "transaction_date": weeks * 2,
    "unit_spend": [
        500.0, 510.0, 495.0, 820.0, 505.0, 500.0, 515.0, 490.0, 800.0, 505.0, 510.0, 500.0,
        300.0, 305.0, 295.0, 300.0, 310.0, 450.0, 300.0, 295.0, 305.0, 300.0, 300.0, 305.0,
    ],
    "unit_discount": [
        0.0, 0.0, 0.0, 120.0, 0.0, 0.0, 0.0, 0.0, 110.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 60.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ],
})

metrics = BaselineMetrics(transactions, group_col="brand_name")
metrics.df.sort_values("brand_name")[[
    "brand_name", "sales", "base_sales", "incremental_sales",
    "pct_increase_in_sales", "incremental_sales_per_markdown_spend",
]]
```

<!-- markdownlint-disable MD013 -->
| brand_name   |   sales |   base_sales |   incremental_sales |   pct_increase_in_sales |   incremental_sales_per_markdown_spend |
|:-------------|--------:|-------------:|--------------------:|------------------------:|---------------------------------------:|
| Greenvale    |    3765 |      3623.63 |             141.374 |                0.500921 |                                2.35623 |
| Meadow Farm  |    6650 |      6045.93 |             604.068 |                0.605873 |                                2.62638 |
<!-- markdownlint-enable MD013 -->

A store-item held out in every week of its span has no level of its own, so it takes the level of the same product
across all stores. When no store has one, or the data has no `store_id`, its base is NaN, and so is every
base-derived column of its group, since a partial sum would understate the base.

!!! warning "What the estimate does not capture"
    - The index needs many store-items outside promotion each week to be steady. On a small input, or in a week
      when nearly the whole category is promoted, one item's unusual week moves the base of every other item. In
      a week where every store-item is held out the index is 1.
    - The level is an average over the store-item's whole span. For an item whose sales are rising or falling,
      the base lags behind: too low late in a rise, too high late in a decline.
    - A promotion that takes sales from the items around it lowers the index, and with it the promoted item's
      base.
    - A store-item that sells only when promoted, in a store that sold the rest of the category in between, has
      a level of zero, so all of its sales are incremental.
    - On very large data, include `store_id` or pass `category_col`. With neither, the query orders every item's
      weeks in a single sort, which a distributed warehouse cannot spread across workers.
    - Feature and display activity is not an input. A store-item-week promoted that way without a price cut counts
      as unpromoted, and its lift stays in base sales.

### Promotion Decomposition

`PromoDecomposition` splits a group's sales, base sales and incremental sales across merchandising conditions: how
much each type of promotion sold, and how much of that would have sold anyway. Pass the 0/1 or boolean indicator
columns to decompose by in `promo_flag_cols`, for example `["feature", "display"]`, at most 8 of them. The result
has one row per group and condition, with the condition in the `promo_condition` column. `unit_spend`,
`transaction_date` and `product_id` are required, and `store_id` is used when the data has it.

A store-item-week's condition is the exact combination of flags active on any of its lines: the active names
joined with `_` in `promo_flag_cols` order (`feature_display` when both are set, `none` when none are). Conditions
are therefore mutually exclusive, and a broader one is a sum of rows: any feature activity is `feature` plus
`feature_display`. If you pass a price-cut flag, build it with the [5% rule](#how-the-classes-count).

Base sales are estimated as in [Baseline Metrics](#baseline-metrics), with flagged store-item-weeks held out in
place of price cuts, so the two classes can give different base totals for the same data. The week after a flagged
week is held out too and keeps its own condition, usually `none`, so the dip from shoppers who stocked up shows as
negative incremental sales under `none`.

**Sales** (`sales`) is the spend of the store-item-weeks in the condition. **Base decomposed sales**
(`base_decomposed_sales`) is their base, and **incremental decomposed sales** (`incremental_decomposed_sales`) is
sales minus base.

$$
\text{Base Decomposed Sales}_c = \sum_{(i,w) \in c} \text{Base}_{i,w}
$$

**Share of decomposed base** (`share_of_decomposed_base`) is each condition's base as a 0-1 proportion of the
group's base across all conditions, so the conditions sum to 1. `pct_base_decomposed_sales_to_total_sales` divides
by the group's actual sales instead. `pct_incremental_decomposed_sales` is each condition's incremental sales as a
proportion of the group's incremental sales across all conditions.

$$
\text{Share of Decomposed Base}_c = \frac{\text{Base Decomposed Sales}_c}{\sum_c \text{Base Decomposed Sales}_c}
$$

A condition holding a store-item-week whose base cannot be estimated is NaN in every base column.

For one pack size's base as a share of the sales of every size, run this class on the table filtered to that size
and divide `base_decomposed_sales` by `sales` from [Sales Metrics](#sales-metrics) on the unfiltered table.
Filtering or grouping by size changes the denominator of `pct_base_decomposed_sales_to_total_sales`.

Example:

```python
import pandas as pd
from openretailscience.experimental.metrics.promo_decomposition import PromoDecomposition

transactions = pd.DataFrame({
    "product_id": 501,
    "transaction_date": pd.date_range("2024-01-01", periods=12, freq="7D"),
    "unit_spend": [500.0, 510.0, 495.0, 820.0, 505.0, 500.0, 640.0, 490.0, 800.0, 505.0, 510.0, 500.0],
    "feature": [0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0],
    "display": [0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0],
})

decomposition = PromoDecomposition(transactions, promo_flag_cols=["feature", "display"])
decomposition.df.sort_values("promo_condition")[[
    "promo_condition", "sales", "base_decomposed_sales",
    "incremental_decomposed_sales", "share_of_decomposed_base",
]]
```

<!-- markdownlint-disable MD013 -->
| promo_condition   |   sales |   base_decomposed_sales |   incremental_decomposed_sales |   share_of_decomposed_base |
|:------------------|--------:|------------------------:|-------------------------------:|---------------------------:|
| display           |     640 |                   502.5 |                          137.5 |                  0.0833333 |
| feature           |     800 |                   502.5 |                          297.5 |                  0.0833333 |
| feature_display   |     820 |                   502.5 |                          317.5 |                  0.0833333 |
| none              |    4515 |                  4522.5 |                           -7.5 |                   0.75     |
<!-- markdownlint-enable MD013 -->

The `none` row's incremental sales are the three weeks that followed a promotion, measured against their estimate.

!!! warning "Flag names containing `_`"
    Conditions are labelled by joining flag names with `_`, so flag names that themselves contain `_` can give two
    different combinations the same label, and their sales are then added together. Name the flag columns without
    underscores.

## Distribution

### Store Distribution Metrics

`StoreDistributionMetrics` measures how widely a group is sold and how fast it sells where it is stocked. It counts
the [stores selling](#how-the-classes-count) each group, weights them by store size (ACV) and by category size
(CWD), and divides sales by those measures.

`unit_spend` and `store_id` are required. `pct_cwd` and `sales_per_point_cwd` appear when you pass `category_col`,
which must also be in `group_col`, and `sales_per_1k_category_sales` when you also pass `category_value`. To
measure each product, pass the product column as `group_col`; `group_col` may also include the store column.

**Sales** (`sales`) is the sum of `unit_spend`.

**% of stores** (`stores_pct`) is the share of stores that sell the group, a 0-1 proportion. Every store counts
equally regardless of its sales, and `stores` is the count of selling stores. "All stores" is every store with a
row in the input, or in the group's place when you pass `geography_cols`. The names `stores` and `stores_pct` come
from the `column.agg.store_id` and `column.suffix.percent` options.

$$
\%\text{Stores} = \frac{\text{stores selling the group}}{\text{all stores}}
$$

**ACV** (All Commodity Volume) is the [weight](#how-the-classes-count) of a set of stores. `selling_store_weight`
is the ACV of the stores selling the group and `total_acv` the ACV of all stores, both in millions.

**% ACV weighted distribution** (`pct_acv`) is the share of total store volume held by the stores that sell the
group. Unlike % of stores, it rewards presence in large stores, so a product carried by a few big stores can
outrank one carried by many small ones.

$$
\%\text{ACV} = \frac{\sum_{s \in S_g} \text{ACV}_s}{\sum_{s \in S} \text{ACV}_s}
$$

**% CWD** (category weighted distribution, `pct_cwd`) is the share of category sales held by the stores that sell
the group, weighting each store by its spend in the group's [category](#how-the-classes-count). Groups in
different categories are measured against different denominators, and NULL categories are kept as a category of
their own.

$$
\%\text{CWD} = \frac{\sum_{s \in S_g} \text{CategorySales}_s}{\sum_{s \in S} \text{CategorySales}_s}
$$

**Average sales per store selling** (`avg_sales_per_store_selling`) is sales over the number of selling stores.

$$
\text{Avg Sales per Store Selling} = \frac{\text{Sales}}{\text{stores}}
$$

**Sales per MM ACV** (`sales_per_mm_acv`) is sales per million of the ACV of the stores that sell the group, so it
measures how fast the group sells where it is stocked. Of two equal stores, a group that sells the same total in
one store scores twice what it would selling in both. With `store_acv_col` the ACV is yearly while the sales cover
your input, so compare this column only between inputs of the same length.

$$
\text{Sales per MM ACV} = \frac{\text{Sales}}{\text{ACV of selling stores} \,/\, 1{,}000{,}000}
$$

**Sales per point of distribution** (`sales_per_point_acv_distribution`) is sales per percentage point of `pct_acv`,
separating selling strength from the breadth of the footprint. `sales_per_point_cwd` is sales per percentage point
of `pct_cwd`.

$$
\text{Sales per Point} = \frac{\text{Sales}}{100 \times \%\text{ACV}}
$$

**Added sales if 100% distribution** (`added_sales_if_100pct_dist`) is the extra sales the group would gain at full
ACV distribution at its current velocity. It is a pure extrapolation: it assumes every store not yet selling would
sell at today's rate per point, with no cannibalisation or diminishing returns. It is 0 at full distribution and NaN
when `pct_acv` is 0.

$$
\text{Added Sales} = \frac{\text{Sales}}{\%\text{ACV}} \times (1 - \%\text{ACV})
$$

**Sales per thousand category sales selling** (`sales_per_1k_category_sales`) is sales per 1,000 of
`category_value` sales in the stores that sell the group. A selling store's full category spend is included, so the
denominator reflects reachable category demand rather than total category demand. A group in another category is
measured against `category_value` all the same, and one whose selling stores have no spend in `category_value`
gets NaN.

$$
\text{Sales per 1K Category Sales} = \frac{\text{Sales}}{\text{Category Sales in Selling Stores} \,/\, 1{,}000}
$$

A group no store sells has zero distribution: `stores`, `selling_store_weight`, `pct_acv` and `pct_cwd` are 0, and
the ratios that divide by them are NaN.

Example:

```python
import pandas as pd
from openretailscience.experimental.metrics.store_distribution import StoreDistributionMetrics

transactions = pd.DataFrame({
    "store_id": [1, 1, 1, 2, 2, 3, 3, 4],
    "brand_name": [
        "Meadow Farm", "Greenvale", "Crunchy Co", "Meadow Farm",
        "Crunchy Co", "Meadow Farm", "Greenvale", "Crunchy Co",
    ],
    "category_name": ["Dairy", "Dairy", "Snacks", "Dairy", "Snacks", "Dairy", "Dairy", "Snacks"],
    "unit_spend": [400.0, 250.0, 300.0, 150.0, 100.0, 200.0, 80.0, 60.0],
})

metrics = StoreDistributionMetrics(
    transactions, group_col=["category_name", "brand_name"], category_col="category_name"
)
metrics.df.sort_values("brand_name")[
    ["category_name", "brand_name", "stores", "stores_pct", "pct_acv", "pct_cwd", "avg_sales_per_store_selling"]
]
```

<!-- markdownlint-disable MD013 -->
| category_name   | brand_name   |   stores |   stores_pct |   pct_acv |   pct_cwd |   avg_sales_per_store_selling |
|:----------------|:-------------|---------:|-------------:|----------:|----------:|------------------------------:|
| Snacks          | Crunchy Co   |        3 |         0.75 |  0.818182 |  1        |                       153.333 |
| Dairy           | Greenvale    |        2 |         0.5  |  0.798701 |  0.861111 |                       165     |
| Dairy           | Meadow Farm  |        3 |         0.75 |  0.961039 |  1        |                       250     |
<!-- markdownlint-enable MD013 -->

!!! danger "Broken: the store universe is inferred from your data"
    "All stores" is the distinct stores present in the input, not a real store master. `store_acv_col` supplies
    each store's size, but a store with no row in your data is still invisible. These columns are only meaningful
    on a multi-product, full-category extract that already contains every store of interest. With a single
    product, `stores_pct` and `pct_acv` report full distribution whenever every store in the data sells it, and on
    any partial extract they overstate distribution. Until an explicit store universe is supported, treat
    single-product or partial-extract results as unreliable.

### Item Distribution Metrics

`ItemDistributionMetrics` measures the depth of a group's range in store: how much distribution its items hold
between them and how many of them a selling store carries. `product_col` names the item whose distribution is
measured (default `product_id`) and `group_col` names what the items are summed over, such as a brand.

`unit_spend`, `store_id` and the item column are required. The `_cwd` columns appear when you pass `category_col`,
which must also be in `group_col`.
A [store sells](#how-the-classes-count) an item on positive net quantity, and sells the group when it sells any of
the group's items.

**Total points of distribution** (`tdp`) is the sum of each item's % ACV across the items in the group, in points,
a "distribution footprint". Each item contributes up to 100 points, so the total can exceed 100: a brand with five
items each at 80% ACV has a TDP of 400. `tdp_cwd` sums each item's % CWD instead.

$$
\text{TDP} = 100 \times \sum_{p} \%\text{ACV}_p
$$

**Average items per store selling** (`avg_items_per_store`) is the average number of the group's items a selling
store carries. It divides TDP by the group's own % ACV in points (the share held by stores selling any item in the
group), so the ratio reads as an item count. `avg_items_per_store_cwd` does the same with % CWD.

$$
\text{Avg Items per Store} = \frac{\text{TDP}}{100 \times \%\text{ACV}_{\text{group}}}
$$

**Sales per TDP** (`sales_per_tdp`) is the group's sales per point of TDP, and `sales_per_tdp_cwd` its sales per
point of `tdp_cwd`.

$$
\text{Sales per TDP} = \frac{\text{Sales}}{\text{TDP}}
$$

Pass `period="W"` (with a `transaction_date` column) for the weekly columns. With `period` set the result holds
only these, so call again without it for the others. Store weights stay full-period; only the set of selling
stores changes by week.

**Average weekly items** (`avg_weekly_items`, and `avg_weekly_items_cwd` with `category_col`) is the
items-per-store ratio formed each week, then averaged over the weeks the group sold in. That is not the same as
the average TDP over the average group distribution. A week with a zero or missing denominator is left out.

**Items moved** (`items_moved`) is the group's average weekly TDP as a count of items: each week, the group's
items' % ACV are summed as 0-1 shares, and those weekly sums are averaged over every week from the input's first
to its last, so a week without a sale counts as zero. Two items each in stores holding half the ACV make 1.0.

$$
\text{Items Moved} = \frac{1}{W}\sum_{w=1}^{W} \sum_{p} \%\text{ACV}_{p,w}
$$

Example:

```python
import pandas as pd
from openretailscience.experimental.metrics.item_distribution import ItemDistributionMetrics

transactions = pd.DataFrame({
    "store_id": [1, 1, 1, 2, 2, 3, 3, 3],
    "product_id": [101, 102, 201, 101, 201, 101, 102, 202],
    "brand_name": [
        "Meadow Farm", "Meadow Farm", "Greenvale", "Meadow Farm",
        "Greenvale", "Meadow Farm", "Meadow Farm", "Greenvale",
    ],
    "unit_spend": [400.0, 150.0, 250.0, 300.0, 100.0, 200.0, 50.0, 120.0],
})

metrics = ItemDistributionMetrics(transactions, group_col="brand_name")
metrics.df.sort_values("brand_name")[["brand_name", "tdp", "avg_items_per_store", "sales_per_tdp"]]
```

<!-- markdownlint-disable MD013 -->
| brand_name   |     tdp |   avg_items_per_store |   sales_per_tdp |
|:-------------|--------:|----------------------:|----------------:|
| Greenvale    | 100     |               1       |         4.7     |
| Meadow Farm  | 174.522 |               1.74522 |         6.30292 |
<!-- markdownlint-enable MD013 -->

### Weekly Distribution Metrics

`WeeklyDistributionMetrics` measures how consistently a group stays in distribution over time: how many weeks it
sold in, and its weighted distribution averaged or summed across the weeks.

`unit_spend`, `store_id` and `transaction_date` are required, and the `_cwd` columns appear when you pass
`category_col`, which must also be in `group_col`. For each week, the group's % ACV or % CWD is computed from the
[stores that sold it](#how-the-classes-count) that week, each contributing its full weight. Store weights and the
denominator stay full-period, so only the set of selling stores varies by week. `period` (default `"week"`) sets
the bucket every column counts in.

**Weeks in distribution** (`weeks_in_dist`) is the number of weeks in which the group's weekly % ACV is above zero.
A week in which only stores with no [weight](#how-the-classes-count) sold the group is not counted.

**Distribution weeks** (`distribution_weeks`) sums the weekly % ACV, so it accumulates distribution-weeks and grows
with the length of the period.

$$
\text{Distribution Weeks} = \sum_{w=1}^{W} \%\text{ACV}_w
$$

**Average weekly share over all weeks** (`avg_weekly_share_all_weeks`) divides distribution weeks by $W$, the
number of weeks from the input's first week to its last, so a week with no sale contributes zero. It captures how
widely and how consistently a group sells: one that drops out of stores in some weeks scores below one that holds
steady at the same peak.

$$
\text{Avg Weekly Share, All Weeks} = \frac{1}{W}\sum_{w=1}^{W} \%\text{ACV}_w
$$

**Average weekly % ACV** (`avg_weekly_pct_acv`) divides by the weeks in distribution instead, so it shows how wide
the distribution was in the weeks the group was on sale.

$$
\text{Avg Weekly \%ACV} = \frac{1}{\text{Weeks in Distribution}}\sum_{w=1}^{W} \%\text{ACV}_w
$$

`distribution_weeks_cwd`, `avg_weekly_share_all_weeks_cwd` and `avg_weekly_cwd` are the same with weekly % CWD. The
weekly shares are 0-1 proportions, so the averages are too.

Example:

```python
import pandas as pd
from openretailscience.experimental.metrics.weekly_distribution import WeeklyDistributionMetrics

transactions = pd.DataFrame({
    "store_id": [1, 2, 1, 2, 1, 2, 1, 1],
    "product_id": [101, 101, 101, 101, 101, 101, 102, 102],
    "transaction_date": pd.to_datetime([
        "2024-01-01", "2024-01-02", "2024-01-08", "2024-01-09",
        "2024-01-15", "2024-01-16", "2024-01-01", "2024-01-15",
    ]),
    "unit_spend": [300.0, 100.0, 280.0, 120.0, 310.0, 90.0, 40.0, 50.0],
})

metrics = WeeklyDistributionMetrics(transactions, group_col="product_id")
metrics.df.sort_values("product_id")[
    ["product_id", "weeks_in_dist", "distribution_weeks", "avg_weekly_share_all_weeks", "avg_weekly_pct_acv"]
]
```

<!-- markdownlint-disable MD013 -->
|   product_id |   weeks_in_dist |   distribution_weeks |   avg_weekly_share_all_weeks |   avg_weekly_pct_acv |
|-------------:|----------------:|---------------------:|-----------------------------:|---------------------:|
|          101 |               3 |              3       |                      1       |              1       |
|          102 |               2 |              1.51938 |                      0.50646 |              0.75969 |
<!-- markdownlint-enable MD013 -->
