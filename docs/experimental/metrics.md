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
| ACV | [Store Distribution](#store-distribution-metrics) | `total_acv`, `acv_selling` |
| Added sales if 100% distribution | [Store Distribution](#store-distribution-metrics) | `added_sales_if_100pct_dist` |
| Additive and cumulative weighted weeks | [Weekly Distribution](#weekly-distribution-metrics) | `aww`, `cww`, `aww_cwd`, `cww_cwd` |
| Average items per store selling | [Item Distribution](#item-distribution-metrics) | `avg_items_per_store`, `avg_weekly_items` |
| Average price | [Sales](#sales-metrics) | `avg_price` |
| Average sales per store selling | [Store Distribution](#store-distribution-metrics) | `avg_sales_per_store_selling` |
| Average weekly % ACV or % CWD | [Weekly Distribution](#weekly-distribution-metrics) | `avg_weekly_pct_acv`, `avg_weekly_cwd` |
| Average weekly base volume | [Baseline](#baseline-metrics) | `avg_weekly_base_volume` |
| Base decomposed sales | [Promotion Decomposition](#promotion-decomposition) | `base_decomposed_sales` |
| Base, baseline, bump, incremental and normal sales | [Baseline](#baseline-metrics) | `base_sales`, `baseline_sales`, `bump_sales`, `incremental_sales`, `normal_sales` |
| % ACV weighted distribution | [Store Distribution](#store-distribution-metrics) | `pct_acv` |
| % base decomposed sales | [Promotion Decomposition](#promotion-decomposition) | `pct_base_decomposed_sales` |
| % CWD | [Store Distribution](#store-distribution-metrics) | `pct_cwd` |
| % increase in sales | [Baseline](#baseline-metrics) | `pct_increase_in_sales` |
| % of stores | [Store Distribution](#store-distribution-metrics) | `stores`, `stores_pct` |
| % of total sales | [Baseline](#baseline-metrics) | `pct_baseline_sales_to_total_sales`, `pct_incremental_sales_to_total_sales` |
| % promoted sales incremental | [Baseline](#baseline-metrics) | `pct_promoted_sales_incremental` |
| Incremental sales per markdown spend | [Baseline](#baseline-metrics) | `incremental_sales_per_markdown_spend` |
| Items moved | [Sales](#sales-metrics) | `items_moved` |
| Markdown spend | [Sales](#sales-metrics) | `markdown_spend` |
| Sales | [Sales](#sales-metrics) | `sales` |
| Sales per MM ACV | [Store Distribution](#store-distribution-metrics), [Baseline](#baseline-metrics) | `sales_per_mm_acv`, `base_sales_per_mm_acv`, `avg_weekly_*_per_mm_acv` |
| Sales per point of distribution | [Store Distribution](#store-distribution-metrics) | `sales_per_point_acv_distribution` |
| Sales per thousand category sales selling | [Store Distribution](#store-distribution-metrics) | `sales_per_1k_category_sales` |
| Sales per TDP | [Item Distribution](#item-distribution-metrics) | `sales_per_tdp` |
| Share of category | [Sales](#sales-metrics), [Baseline](#baseline-metrics) | `sales_share_of_category`, `base_sales_share_of_*`, `incremental_sales_share_of_*` |
| Total points of distribution | [Item Distribution](#item-distribution-metrics) | `tdp`, `tdp_cwd` |
| Weeks in distribution | [Weekly Distribution](#weekly-distribution-metrics) | `weeks_in_dist` |
| Weighted average base price | [Sales](#sales-metrics) | `weighted_avg_base_price` |
| Weighted average % price cut or reduction | [Sales](#sales-metrics) | `weighted_avg_pct_price_cut`, `weighted_avg_pct_price_reduction` |
<!-- markdownlint-enable MD013 -->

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
groups. The input is taken to be one category.

**Items moved** (`items_moved`) is total units sold, the sum of `unit_quantity`. **Average price** (`avg_price`) is
spend per unit.

$$
\text{Avg Price} = \frac{\sum \text{unit_spend}}{\sum \text{unit_quantity}}
$$

**Markdown spend** (`markdown_spend`) is the sales given up to discounts, the sum of `unit_discount`. It reflects
the discounts actually recorded, not a re-priced counterfactual.

**Weighted average % price cut** (`weighted_avg_pct_price_cut`) is the depth of promotional discounting: how far
promoted prices fall below the regular price, as a 0-1 proportion (0.25 means promoted lines sold 25% below the
everyday price). Over promoted lines (those with a positive `unit_discount`), it is the summed discount over the
summed regular spend. Each side is summed in spend, so deep cuts on large promotions move the figure more than the
same cut on a small one. **Weighted average % price reduction** (`weighted_avg_pct_price_reduction`) is currently
computed the same way. Both are NaN for a group with no promoted lines.

$$
\%\text{Price Cut} = \frac{\sum_{\text{promoted}} \text{unit_discount}}
{\sum_{\text{promoted}} (\text{unit_spend} + \text{unit_discount})}
$$

**Weighted average base price** (`weighted_avg_base_price`) is the everyday selling price: regular spend over
units. Adding the discount back recovers the price each unit would have carried without its promotion. Because it
divides summed spend by summed units, a high-volume item weighs more in a brand's base price than a low-volume one.

$$
\text{Base Price} = \frac{\sum (\text{unit_spend} + \text{unit_discount})}{\sum \text{unit_quantity}}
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
    `sales_share_of_category` divides by the sales of every group in the input. On a table holding several
    categories it gives each brand's share of all of them. Filter the table to the category first.

## Baseline and Promotion

### Baseline Metrics

`BaselineMetrics` separates what a group would have sold anyway from the lift on top. It fits each group's weekly
sales with a trend and seasonality model, then reports the modelled baseline, the base and incremental sales around
promotions, and the shares, lift and velocity measures built on them.

The model is fitted per group on that group's weekly `unit_spend`, with all its stores and products pooled. Its
terms are a linear trend over the week's position in the series plus Fourier annual seasonality: for each harmonic
`k` in `1..n_harmonics` a `sin(2*pi*k*w/52)` and `cos(2*pi*k*w/52)` pair on a fixed 52-week cycle. The estimator
is a scikit-learn `HuberRegressor`, whose robust loss treats promotional and holiday spikes as outliers so they stay
in the residual instead of pulling the fitted level up. Fitted values are clipped at zero.

`unit_spend` and `transaction_date` are required. The base and incremental columns appear when the data has
`unit_discount`. A week counts as promoted when any of its lines has a positive discount, so a single promoted line
marks the whole week. `avg_weekly_base_volume` also needs `unit_quantity`.

**Baseline sales** (`baseline_sales`) is the smooth estimate of underlying weekly demand: the model fitted on every
week, summed. **Normal sales** (`normal_sales`) is currently computed the same way; it is the reference level that
bump sales is measured against. **Bump sales** (`bump_sales`) is actual sales minus that level, so anything the
trend and annual cycle do not capture lands here, promotions and holidays alike. Weeks below the level are kept and
offset weeks above it. A group with fewer than 2 weeks gives NaN for all three. `n_harmonics` (default 3) sets how
wiggly the seasonal shape of this fit may be.

$$
\hat{y}_w = \text{Trend}_w + \text{Seasonality}_w
$$

$$
\text{Baseline Sales} = \sum_w \hat{y}_w
$$

$$
\text{Bump Sales} = \text{Sales} - \text{Normal Sales}
$$

**Base sales** (`base_sales`) is what the group would have sold without promotion: actual sales on non-promoted
weeks and the modelled estimate on promoted weeks. The model is fitted only on the non-promoted weeks, so
promotional lift does not leak into the estimated level, and then evaluated on the promoted weeks. **Incremental
sales** (`incremental_sales`) is actual minus base, which reduces to the lift across promoted weeks. It is lift
above the fitted level rather than a measured causal effect, and a promoted week that sold below its estimate adds
a negative amount. A group with no non-promoted week gives NaN; with one, its value fills every promoted week.

$$
\text{Base Sales} = \sum_w
\begin{cases}
\text{Actual}_w & \text{if not promoted} \\
\text{Baseline}_w & \text{if promoted}
\end{cases}
$$

$$
\text{Incremental Sales} = \text{Sales} - \text{Base Sales}
$$

**% increase in sales** (`pct_increase_in_sales`) is the promotional lift as a proportion of base sales.

$$
\%\text{Increase in Sales} = \frac{\text{Sales} - \text{Base Sales}}{\text{Base Sales}}
$$

**% promoted sales incremental** (`pct_promoted_sales_incremental`) is the share of promoted sales that was
incremental: near 1 means almost all promoted sales were new, a low value means most would have sold anyway. The
denominator is spend on lines with a positive discount. **Incremental sales per markdown spend**
(`incremental_sales_per_markdown_spend`) is the return on the discount: above 1 the lift outweighs the sales given
up to markdowns.

$$
\%\text{Promoted Sales Incremental} = \frac{\text{Incremental Sales}}{\text{Sales on Promoted Lines}}
$$

$$
\text{Incremental per Markdown} = \frac{\text{Incremental Sales}}{\sum \text{unit_discount}}
$$

**% of total sales** comes in two forms, each a 0-1 proportion of the total sales of the whole input:
`pct_baseline_sales_to_total_sales` for baseline sales and `pct_incremental_sales_to_total_sales` for incremental
sales. Because the denominator is actual sales, the two need not sum to 1. The baseline here always uses 3
harmonics, so with another `n_harmonics` it is not `baseline_sales` over total sales.

**Share of category** for base and incremental sales comes in four columns, all 0-1 proportions with the input
taken to be one category. `base_sales_share_of_category_base` and `incremental_sales_share_of_category_incremental`
divide by the same measure summed over all groups, so the groups sum to 1; groups whose fit is NaN are skipped in
that sum. `base_sales_share_of_total_category` and `incremental_sales_share_of_category_volume` divide by the total
sales of the whole input. `incremental_sales_share_of_category_volume` is currently computed the same way as
`pct_incremental_sales_to_total_sales`.

$$
\text{Share of Category} = \frac{\text{Group Measure}}{\text{Category Measure}}
$$

**Sales per MM ACV** normalizes sales by the size of the store base they were sold into, per 1,000,000 of ACV. ACV
is the spend of the whole input, the same for every group. `base_sales_per_mm_acv` covers the whole period.
`avg_weekly_sales_per_mm_acv`, `avg_weekly_base_sales_per_mm_acv` and `avg_weekly_incremental_sales_per_mm_acv`
divide the measure by the group's distinct weeks first.

$$
\text{Sales per MM ACV} = \frac{\text{Sales}}{\text{ACV} \,/\, 1{,}000{,}000}
$$

**Average weekly base volume** (`avg_weekly_base_volume`) is base units per week: the same non-promoted fit run on
`unit_quantity`, divided by the group's distinct weeks.

Example:

```python
import pandas as pd
from openretailscience.experimental.metrics.baseline_metrics import BaselineMetrics

weeks = list(pd.date_range("2024-01-01", periods=12, freq="7D"))
transactions = pd.DataFrame({
    "brand_name": ["Meadow Farm"] * 12 + ["Greenvale"] * 12,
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
metrics.df[[
    "brand_name", "sales", "base_sales", "incremental_sales",
    "pct_increase_in_sales", "incremental_sales_per_markdown_spend",
]]
```

<!-- markdownlint-disable MD013 -->
| brand_name   |   sales |   base_sales |   incremental_sales |   pct_increase_in_sales |   incremental_sales_per_markdown_spend |
|:-------------|--------:|-------------:|--------------------:|------------------------:|---------------------------------------:|
| Greenvale    |    3765 |      3615.33 |             149.669 |               0.0413984 |                                2.49448 |
| Meadow Farm  |    6650 |      6040.4  |             609.6   |               0.10092   |                                2.65044 |
<!-- markdownlint-enable MD013 -->

The query runs when the class is created. The fits then run in Python, once per group, so run time grows with the
number of groups. Rows with no date form one extra week at the end of the series and are not counted in the weekly
divisors.

!!! warning "What the seasonal model does not capture"
    - The week index is the week's position in the group's series, not the calendar week. The seasonal phase is
      anchored to the group's first week, and missing or irregular weeks shift the 52-week alignment.
    - The trend is a straight line and there is a single annual cycle, with no level shifts or other
      seasonalities.
    - Holidays and named events are not modelled. Their lift never enters the baseline: it lands in
      `bump_sales`, or in `incremental_sales` when it falls on a promoted week. A holiday on a non-promoted week
      stays in `base_sales` at its actual value.
    - `pct_promoted_sales_incremental` and `incremental_sales_per_markdown_spend` classify promotion on two
      grains: per week for the numerator, per line for the denominator.

!!! warning "Total sales and ACV are the whole input"
    The % of total sales, share of total category and per-MM-ACV columns divide by the spend of the whole table
    passed in, so filtering the table shrinks the denominator. To read one pack size against every size, add the
    size column to `group_col` and read that size's rows instead of filtering.

### Promotion Decomposition

`PromoDecomposition` splits a group's base sales across merchandising conditions: how much base demand each type of
promotion carried. Pass the 0/1 or boolean indicator columns to decompose by in `promo_flag_cols`, for example
`["feature", "display"]`. Each row's condition is the names of its active flags joined with `_` in
`promo_flag_cols` order (`feature_display` when both are set, `none` when none are). The result has one row per
group and condition, with the condition in the `promo_condition` column. `unit_spend` and `transaction_date` are
required.

Each group's weeks are reduced to one dominant condition, the one with the most spend that week (ties go to the
later name), and the week's base value goes wholly to it. A `none` week keeps its actual sales. Any other week takes
the modelled baseline from the model described under [Baseline Metrics](#baseline-metrics), fitted with 3 harmonics
on the group's `none` weeks only, so promotional lift is held out. With one `none` week its value is used; with
none, the promoted weeks add 0. Summed per condition, the parts add back to total base sales.

**Base decomposed sales** (`base_decomposed_sales`) is the base sales of the weeks assigned to the condition.

$$
\text{Base Decomposed Sales}_c = \sum_{w \in c} \text{Base Sales}_w
$$

**% base decomposed sales** (`pct_base_decomposed_sales`) is each condition's base sales as a 0-1 proportion of the
group's total base sales, so the conditions sum to 1. `pct_base_decomposed_sales_to_total_sales` divides by the
group's actual sales instead, so the conditions sum to less than 1 by the promotional lift.

$$
\%\text{Base Decomposed Sales}_c = \frac{\text{Base Decomposed Sales}_c}{\text{Total Base Sales}}
$$

The split is at week resolution, not line resolution: a smaller condition running the same week is folded into the
dominant one. Holidays and named events are not modelled; on a promoted week their lift is replaced by the baseline,
and on a `none` week it stays in the actuals.

For one pack size's base as a share of the sales of every size, run this class on the table filtered to that size
and divide `base_decomposed_sales` by `sales` from [Sales Metrics](#sales-metrics) on the unfiltered table.
Filtering or grouping by size changes the denominator of `pct_base_decomposed_sales_to_total_sales`.

Example:

```python
import pandas as pd
from openretailscience.experimental.metrics.promo_decomposition import PromoDecomposition

transactions = pd.DataFrame({
    "transaction_date": pd.date_range("2024-01-01", periods=12, freq="7D"),
    "unit_spend": [500.0, 510.0, 495.0, 820.0, 505.0, 500.0, 640.0, 490.0, 800.0, 505.0, 510.0, 500.0],
    "feature": [0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0],
    "display": [0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0],
})

decomposition = PromoDecomposition(transactions, promo_flag_cols=["feature", "display"])
decomposition.df
```

<!-- markdownlint-disable MD013 -->
| promo_condition   |   base_decomposed_sales |   pct_base_decomposed_sales |   pct_base_decomposed_sales_to_total_sales |
|:------------------|------------------------:|----------------------------:|-------------------------------------------:|
| display           |                 498.074 |                   0.0826799 |                                  0.0735165 |
| feature           |                 501.926 |                   0.0833193 |                                  0.0740851 |
| feature_display   |                 509.128 |                   0.0845147 |                                  0.075148  |
| none              |                4515     |                   0.749486  |                                  0.666421  |
<!-- markdownlint-enable MD013 -->

!!! warning "Flag names containing `_`"
    Conditions are labelled by joining flag names with `_`, so flag names that themselves contain `_` can give two
    different combinations the same label, and their base sales are then added together. Name the flag columns
    without underscores.

## Distribution

### Store Distribution Metrics

`StoreDistributionMetrics` measures how widely a group is sold and how fast it sells where it is stocked. It counts
the stores selling each group, weights them by store size (ACV) and by category size (CWD), and divides sales by
those measures. A store sells a group when it records at least one transaction for it, whatever the spend, and it
then counts with its full weight; partial stocking does not scale the contribution down.

`unit_spend` and `store_id` are required. `pct_cwd` appears when you pass `category_col`, and
`sales_per_1k_category_sales` when you also pass `category_value`. To measure each product, pass the product column
as `group_col`; `group_col` may also include the store or category column.

**Sales** (`sales`) is the sum of `unit_spend`.

**% of stores** (`stores_pct`) is the share of stores in the data that sell the group, a 0-1 proportion. Every store
counts equally regardless of its sales, and `stores` is the count of selling stores. Pass `within_col`, one of the
`group_col` columns such as a region, for `stores_pct_within`: the share among the stores selling anything within
the group's value of that column. The names `stores` and `stores_pct` come from the `column.agg.store_id` and
`column.suffix.percent` options.

$$
\%\text{Stores} = \frac{\text{stores selling the group}}{\text{all stores in the data}}
$$

**ACV** (All Commodity Volume) is the total sales across all products in a set of stores, a measure of store size,
in spend units. A store's ACV is its spend across the whole input. `acv_selling` is the ACV of the stores selling
the group and `total_acv` the ACV of every store.

**% ACV weighted distribution** (`pct_acv`) is the share of total store volume held by the stores that sell the
group. Unlike % of stores, it rewards presence in large stores, so a product carried by a few big stores can
outrank one carried by many small ones.

$$
\%\text{ACV} = \frac{\sum_{s \in S_g} \text{ACV}_s}{\sum_{s \in S} \text{ACV}_s}
$$

**% CWD** (category weighted distribution, `pct_cwd`) is the share of category sales held by the stores that sell
the group, weighting each store by its spend in the group's own category. Groups in different categories are
measured against different denominators. A group sold in several categories sums numerator and denominator across
them, and NULL categories are kept as a category of their own.

$$
\%\text{CWD} = \frac{\sum_{s \in S_g} \text{CategorySales}_s}{\sum_{s \in S} \text{CategorySales}_s}
$$

**Average sales per store selling** (`avg_sales_per_store_selling`) is sales over the number of selling stores.
**Sales per MM ACV** (`sales_per_mm_acv`) is sales per 1,000,000 of `total_acv`.

$$
\text{Avg Sales per Store Selling} = \frac{\text{Sales}}{\text{stores}}
$$

$$
\text{Sales per MM ACV} = \frac{\text{Sales}}{\text{total ACV} \,/\, 1{,}000{,}000}
$$

**Sales per point of distribution** (`sales_per_point_acv_distribution`) is sales per percentage point of `pct_acv`,
separating selling strength from the breadth of the footprint.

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
`category_value` sales in the stores that sell the group. A store counts if it has any transaction for the group,
and its full category spend is then included, so the denominator reflects reachable category demand rather than
total category demand. The group's sales are not limited to `category_value`, so out-of-category rows in the group
mix into the numerator. A group whose selling stores have no spend in `category_value` gets NaN.

$$
\text{Sales per 1K Category Sales} = \frac{\text{Sales}}{\text{Category Sales in Selling Stores} \,/\, 1{,}000}
$$

Rows with a NULL `store_id` count toward `sales`, `total_acv` and `pct_cwd` (as one more store), but not toward
store counts, `acv_selling` or the per-thousand denominator. Ungrouped, `acv_selling` is `total_acv` and `pct_acv`
is 1.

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

metrics = StoreDistributionMetrics(transactions, group_col="brand_name", category_col="category_name")
metrics.df.sort_values("brand_name")[
    ["brand_name", "stores", "stores_pct", "pct_acv", "pct_cwd", "avg_sales_per_store_selling"]
]
```

<!-- markdownlint-disable MD013 -->
| brand_name   |   stores |   stores_pct |   pct_acv |   pct_cwd |   avg_sales_per_store_selling |
|:-------------|---------:|-------------:|----------:|----------:|------------------------------:|
| Crunchy Co   |        3 |         0.75 |  0.818182 |  1        |                       153.333 |
| Greenvale    |        2 |         0.5  |  0.798701 |  0.861111 |                       165     |
| Meadow Farm  |        3 |         0.75 |  0.961039 |  1        |                       250     |
<!-- markdownlint-enable MD013 -->

!!! danger "Broken: the store universe is inferred from your data"
    "All stores" is the distinct stores present in the input, and total ACV is their spend in the input, not a
    real store master. These columns are only meaningful on a multi-product, full-category extract that already
    contains every store of interest. With a single product, `stores_pct` and `pct_acv` always report full
    distribution (every store in the data sells that one product), and on any partial extract they overstate
    distribution, because stores that sell nothing in your data are invisible. Until an explicit store universe
    is supported, treat single-product or partial-extract results as unreliable.

!!! warning "Sales per point of CWD distribution"
    Sales per point of category weighted distribution is ACV distribution measured on the category alone. Filter
    the table to the category and read `sales_per_point_acv_distribution`. Dividing `sales` by `pct_cwd` gives a
    different number.

### Item Distribution Metrics

`ItemDistributionMetrics` measures the depth of a group's range in store: how much distribution its items hold
between them and how many of them a selling store carries. `product_col` names the item whose distribution is
measured (default `product_id`) and `group_col` names what the items are summed over, such as a brand.

`unit_spend`, `store_id` and the item column are required. The `_cwd` columns appear when you pass `category_col`.
A store sells an item when it records at least one transaction for it. Store weights and denominators cover the
whole input and the whole period.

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

**Sales per TDP** (`sales_per_tdp`) is the group's sales per point of TDP.

$$
\text{Sales per TDP} = \frac{\text{Sales}}{\text{TDP}}
$$

Pass `period="W"` (with a `transaction_date` column) for the weekly versions, `avg_weekly_items` and
`avg_weekly_items_cwd`: the items-per-store ratio formed each week with full-period store weights, then averaged
over the weeks the group sold in. That is not the same as the average TDP over the average group distribution. With
`period` set the result holds only these two columns, so call again without it for the others.

Rows with a NULL `store_id` do not count as a selling store for the ACV columns but do for the CWD ones. A week with
a zero or missing denominator is left out of the weekly average.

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

!!! warning "Sales per TDP of CWD distribution"
    Sales per TDP point of category weighted distribution is ACV distribution measured on the category alone.
    Filter the table to the category and read `sales_per_tdp`. Dividing sales by `tdp_cwd` gives a different
    number.

### Weekly Distribution Metrics

`WeeklyDistributionMetrics` measures how consistently a group stays in distribution over time: how many weeks it
sold in, and its weighted distribution averaged or summed across the weeks.

`unit_spend`, `store_id` and `transaction_date` are required, and the `_cwd` columns appear when you pass
`category_col`. For each week, the group's % ACV or % CWD is computed from the stores that recorded a transaction
for it that week, each contributing its full weight. Store weights and the denominator stay full-period, so only
the set of selling stores varies by week. `period` (default `"week"`) sets the bucket every column counts in.

**Weeks in distribution** (`weeks_in_dist`) is the number of distinct weeks in which the group sold.

$$
\text{Weeks in Distribution} = \text{COUNT DISTINCT}\big(\text{week}(\text{transaction_date})\big)
$$

**Additive weighted weeks** (`aww`) averages the weekly % ACV over the distinct weeks in the whole input, so a week
with no sale contributes zero. It captures how widely and how consistently a group sells: one that drops out of
stores in some weeks scores below one that holds steady at the same peak. **Average weekly % ACV**
(`avg_weekly_pct_acv`) is currently computed the same way. **Cumulative weighted weeks** (`cww`) sums the weekly
shares instead, so it accumulates distribution-weeks and grows with the length of the period. `aww_cwd`,
`avg_weekly_cwd` and `cww_cwd` are the same with weekly % CWD, and `avg_weekly_cwd` is currently computed the same
way as `aww_cwd`. The weekly shares are 0-1 proportions, so `aww` is too.

$$
\text{AWW} = \frac{1}{W}\sum_{w=1}^{W} \%\text{ACV}_w
$$

$$
\text{CWW} = \sum_{w=1}^{W} \%\text{ACV}_w
$$

Here $W$ is the number of distinct weeks in the input. Rows with a NULL `store_id` count as a selling store for the
CWD columns only. A NULL `transaction_date` makes its store count as selling in a week of its own, but that week is
not in any week count.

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
metrics.df.sort_values("product_id")[["product_id", "weeks_in_dist", "aww", "cww"]]
```

<!-- markdownlint-disable MD013 -->
|   product_id |   weeks_in_dist |     aww |     cww |
|-------------:|----------------:|--------:|--------:|
|          101 |               3 | 1       | 3       |
|          102 |               2 | 0.50646 | 1.51938 |
<!-- markdownlint-enable MD013 -->
