# Analysis, segmentation & utils reference

Every class accepts a pandas `DataFrame` or an Ibis `Table` and reads column
names from the options system unless an argument overrides them. Results come
from a `.df` (pandas) and/or `.table` (Ibis) property; some classes also render
with `.plot()` / `.draw_tree()`. Result frames carry their keys (`customer_id`, `group_col`, ...) as
columns on a RangeIndex; merge on them (`on="customer_id"`).
Classes that work per customer (customer segments, churn, cohorts, customer baskets, ...) leave out guest rows: null
customer IDs always, and the `data.unknown_customer_value` ID when set. Set the option before you construct them.
Segments joined back with `how="left"` then give guest sales a null segment; an inner join drops those sales.
Call `help(Cls)` for the authoritative
Google-style Args/Returns/Raises — the summaries below list only the key
arguments.

## Segmentation (`openretailscience.segmentation`)

Transaction KPIs by segment or dimension:

```python
from openretailscience.segmentation.segstats import SegTransactionStats, cube, rollup
```

- `SegTransactionStats(data, *, segment_col="segment_name", grouping_sets=None, extra_aggs=None, ...)` —
  spend/transactions/customers and ratios per segment. `grouping_sets` is
  `"total"`, `"rollup"`, `"cube"`, or a list of column tuples. `extra_aggs` is
  `{out: (col, agg)}`. Read `.table` / `.df` (RangeIndex, segment columns as columns, row order unspecified
  unless `sort_by=True`; columns a grouping set omits hold `rollup_value`; zero-denominator ratios are null).
  Rolled-up rows are labeled `"Total"` by default, which only fits string columns: a rolled-up int or boolean
  segment column raises unless you pass a `rollup_value` of its type. `rollup_value` requires `grouping_sets`.
  For overall KPIs with no segmentation, pass `segment_col=None` (or `[]`): one row, no segment columns, and
  `grouping_sets` and `expected_segments` must be left unset.
  With the `data.unknown_customer_value` option set (`references/configuration.md`), plain metrics cover identified
  customers only, and spend/transactions/units (+ their ratios and extra_aggs) gain `_unknown`/`_total` variants;
  customers do not.
  For a trend, pass `expected_segments`: a pandas DataFrame of the combinations that must appear, with exactly the
  `segment_col` columns (e.g. `categories.merge(weeks, how="cross")`, weeks from a calendar, not the data).
  Missing combinations get rows with 0 for counts/sums (incl. extra_aggs `sum`/`count`/`nunique`/`approx_nunique`)
  and null for ratios and other aggregations; don't pad `.df` yourself. Subtotals get the listed values of their own
  columns (a weekly total covers every listed week); list detail combinations only, never rollup labels. A
  combination with a null isn't padded.
- `cube(*columns)` → all 2ⁿ grouping-set tuples; `rollup(*columns)` → n+1
  hierarchical tuples.

`grouping_sets` worked examples (a set is a tuple of `segment_col` columns; `()` is the
grand total):

- `None` (default) — one row per `segment_col` combination, no subtotals or total.
- `"rollup"` — hierarchical subtotals over `segment_col`: `[A,B,C], [A,B], [A], ()`.
- `"cube"` — all 2ⁿ combinations of `segment_col`, including the `()` grand total.
- `"total"` — the full `[A,B,C]` set plus the `()` grand total.
- `[("region", "product"), ("product",), ()]` — custom list of tuples (`()` is the grand total).
- `[(cube("store", "region"), "date")]` — nested spec: one `cube()`/`rollup()` result per
  tuple plus str fixed columns, which are appended as a suffix to every set (produces
  `[("store", "region", "date"), ("store", "date"), ("region", "date"), ("date",)]`).

Customer segments:

```python
from openretailscience.segmentation.rfm import RFMSegmentation
from openretailscience.segmentation.hml import HMLSegmentation
from openretailscience.segmentation.threshold import ThresholdSegmentation
from openretailscience.segmentation.nlr import NLRSegmentation
```

- `RFMSegmentation(data, current_date=None, r_segments=10, f_segments=10, m_segments=10, ...)` —
  Recency/Frequency/Monetary; `transaction_date` must be date or datetime (string columns are rejected;
  `current_date` may be an ISO string). `.df` has `customer_id`, `recency_days`, `frequency`, `monetary`,
  `r_score`/`f_score`/`m_score` (0-based, higher is better: 0..n-1 for `*_segments=n`, 0..k for k cut points),
  `rfm_segment` = R*100+F*10+M and `fm_segment` = F*10+M.
- `HMLSegmentation(data, value_col=None, agg_func="sum", ...)` — Heavy/Medium/Light: bottom 50% / next 30% /
  top 20% of customers by spend (percentile ranks, not spend values); subclass of `ThresholdSegmentation`.
- `ThresholdSegmentation(data, thresholds, segments, value_col=None, ...)` — generic
  percentile thresholds, strictly ascending and ending at `1.0` (else `ValueError`);
  `.df` has `customer_id` (+ `group_col`), the aggregated `value_col` and `segment_name`. Tied values get
  distinct ranks by `customer_id`, so equal spenders can split across segments. `zero_value_customers`:
  `"separate_segment"` (own segment, unranked), `"exclude"` (dropped), `"include_with_light"` (ranked with
  everyone; tied zeros can spill past the first segment).
- `NLRSegmentation(data, period_col, p1_value, p2_value, ...)` — New / Lapsed /
  Repeating across two periods. With `count`/`nunique` the positive-value rule measures
  transaction presence, not spend.

## Analysis (`openretailscience.analysis`)

```python
from openretailscience.analysis.cross_shop import CrossShop
from openretailscience.analysis.gain_loss import GainLoss
from openretailscience.analysis.index_analysis import IndexAnalysis
from openretailscience.analysis.cohort import CohortAnalysis
from openretailscience.analysis.product_association import ProductAssociation
from openretailscience.analysis.revenue_tree import RevenueTree, calc_tree_kpis
from openretailscience.analysis.customer_decision_hierarchy import CustomerDecisionHierarchy
from openretailscience.analysis.customer import PurchasesPerCustomer, DaysBetweenPurchases, TransactionChurn
from openretailscience.analysis.composite_rank import CompositeRank
from openretailscience.analysis.haversine import haversine_distance
```

- `CrossShop(data, label_col, group_col=None, max_groups=25)` — overlap of the groups in `label_col`. Each row's
  group is its label; null labels are ignored. Filter the rows to the groups wanted first
  (`df[df.brand.isin([...])]`), or, when a group is a set of products, label them with
  `filter_and_label_by_condition(ibis.memtable(df), {...}, label_col=...)` (a row gets only its first matching
  label, so a product in two sets counts in the first only). More than `max_groups` distinct labels
  raises (an unfiltered `brand` column or `product_id` would), as do fewer than two. `group_col` defaults to the
  customer column (null and `data.unknown_customer_value` customers are left out); pass `transaction_id` for
  baskets. Needs `transaction_id` and `unit_spend`. Lazy: queries run on first read.
    - `.labels`: the distinct labels, sorted; `group_i` is `labels[i - 1]`. Read it to know which group is which.
    - `.df` (sorted singles, then pairs, ...) / `.table` (lazy): one row per region with `group_1..group_n` 0/1
      flags, `group_labels` ("Greenvale, Hillcrest"), `members`, `spend`, `transactions` and `units` (only with
      `unit_quantity`) over the rows in the groups, each followed by a `_share` of its total. `.table` has only regions
      with members; with 2-3 groups `.df` has every region (zeros where empty).
    - `.member_table` (lazy): one row per `group_col` value with its flags and `group_labels`.
    - Per-customer spend is `df.spend / df.members`. "% of group 1's customers who also buy group 2" is
      `df.members[df.group_1.eq(1) & df.group_2.eq(1)].sum() / df.members[df.group_1.eq(1)].sum()`.
    - Transactions add up across regions only when each transaction has one `group_col` value (customers, baskets,
      stores), not with `group_col="product_id"`.
    - Plot with `venn.plot(cs.df, labels=cs.labels, value_col="members_share",
      subset_label_formatter=lambda share: f"{share:.0%}")`; there is no `CrossShop.plot`. Without the formatter,
      region labels are raw fractions such as 0.2020202.
- `GainLoss(data, period_col, p1_value, p2_value, compare_col, focus_value, comparison_value, group_col=None,
  value_col=None, agg_func="sum")` — `agg_func` is "sum", "count" or "nunique". To compare against several
  values (e.g. every other brand in the category) or show display names, label a column first with
  `filter_and_label_by_condition` and pass it as `compare_col`; label date ranges with
  `filter_and_label_by_periods` for `period_col`. `.customer_table` (lazy, unordered) has one row
  per `customer_id` (per `group_col` and `customer_id` when grouped); its six components sum to `focus_diff`.
  `.df` / `.table` are one row ungrouped, else one per `group_col` value (null is its own group); `.df` raises
  if a value matches no rows. Null customer IDs, and the `data.unknown_customer_value` ID when set, are left
  out. Values are netted per customer and period: a return of an item bought outside both periods shows as
  negative `new` or positive `lost`, so drop such returns or move them to the sale's period first. `.plot(...)`.
- `IndexAnalysis(data, value_col, group_col, index_col, value_to_index, agg_func="sum", subgroup_col=None)` —
  how over- or under-represented each `group_col` value is among the rows where `index_col == value_to_index`,
  against all rows: `index = 100 * subset_share / baseline_share`. Use it instead of computing shares and
  indexes by hand. For customers, pass `value_col="customer_id", agg_func="nunique"`. `.df` / `.table` have one
  row per baseline group (per `subgroup_col` and group pair present in the data, with no row for a pair that has
  no rows; shares are then within each subgroup):
  `subset_value`, `baseline_value`, `subset_share`, `baseline_share`, `index`. A group with no subset rows has
  index 0; one whose subset rows all have a null `value_col` has a null index (0 under "nunique"), as does one
  whose baseline share or subset total is 0. If no row with a group matches
  `value_to_index`, reading `.df` raises a ValueError: the value must exist in `index_col` exactly (case,
  spacing), or its rows have null groups to fill; a value of the wrong type (int on a text column) raises
  `IbisTypeError` on construction. Null `group_col`/`subgroup_col` rows leave both totals; fill
  them with a label first to count them. There is no `.plot()`; chart it with `plots.index.plot` and the same
  arguments (`series_col` for `subgroup_col`).
- `CohortAnalysis(data, aggregation_column, agg_func="nunique", period="month", percentage=False)` —
  `period` ∈ year/quarter/month/week/day; `transaction_date` must be date or datetime (string
  columns are rejected). For retention use
  `aggregation_column="customer_id"` (nunique on a value column counts distinct values). `.df` is the cohort
  matrix: `min_period_shopped` column = first-purchase period, then integer-labelled columns = periods since, from 0
  to the first cohort's age at the end of the data. A covered period with no buyers is 0; one past the end of
  the data is NaN, so `.melt(id_vars="min_period_shopped").dropna()` gives one row per covered cohort and period;
  `percentage=True` gives fractions of period 0 rounded to 2 (pair with `plots.cohort.plot`).
- `ProductAssociation(data, value_col, group_col=None, target_item=None, min_support=0.0, ...)` —
  `.table` / `.df` with support, confidence, uplift. `group_col` is the basket: the default `customer_id`
  pools all of a customer's purchases; pass `group_col="transaction_id"` for per-transaction baskets.
  `target_item` must match `value_col`'s type: integer IDs for a numeric column, strings otherwise.
- `RevenueTree(data, period_col, p1_value, p2_value, group_col=None)` — `period_col` holds a
  caller-assigned period label per row (not a raw date); both values must exist and differ. `.df` is the
  KPI table, one row per group, `group_col` columns first (`_pct_diff` columns are fractions);
  `.draw_tree(row_index=0, ...)` → tree diagram; `show_customer_breakdown=False`,
  `show_spend_per_transaction_breakdown=False` and `show_price_per_unit_breakdown=False` leave out the boxes below
  that one. `calc_tree_kpis(p1_df, p2_df, group_col=None)` computes the
  same table from pre-aggregated per-period frames (customers/transactions/spend[/units] columns, one row per
  group), pairing rows on `group_col`; for an ungrouped comparison give each one row.
  `RevenueTree` (not `calc_tree_kpis`) also adds:
    - Customers: `customers_new` (bought only in p2), `customers_repeating` (both), `customers_lapsed` (only p1),
      `customers_new_contrib` and `customers_lapsed_contrib` (sum to `customers_contrib`, at the average spend per
      customer), and what each group really spent: `spend_new_p2`, `spend_repeating_p1`/`_p2`, `spend_lapsed_p1`.
      New means not bought in p1, not a first purchase ever. With `group_col`, a customer who moved group is lapsed
      in one and new in the other.
    - Price against mix, when the data has `unit_quantity` and `product_id`: `price_paid`, `product_mix` and
      `product_new_dropped`, each with `_diff` and `_contrib` columns summing to those of `price_per_unit`.
      `price_paid_pct_diff` is the price change on products sold in both periods, after discounts; don't read
      `price_per_unit_pct_diff` as a price rise. Check `matched_spend_pct_p1`/`_p2`, the share of spend it covers. A
      relaunch under a new `product_id` counts as new. If prices differ by store, point the `column.product_id`
      option at a column combining store and product.

  With the `data.unknown_customer_value` option set, plain metrics cover identified customers only, and
  `_unknown` and `_total` sets of transactions, spend[, units] and their per-transaction ratios follow, each
  with its own `_contrib` columns; `draw_tree` splits Revenue into Unidentified and Identified Revenue.
  `calc_tree_kpis` does the same when both frames also have the `_unknown` and `_total` transactions, spend[,
  units] columns.
- `CustomerDecisionHierarchy(data, product_col, exclude_same_transaction_products=True, *, min_buyers=50)` — substitutes
  within one category (filter to it first). Products the same customers buy on separate trips are close; a customer
  who bought two products in one basket is left out of that pair only.
  `.substitutes`: one row per ordered pair, closest first within each `{product_col}_1` (`{product_col}_1`,
  `{product_col}_2`, `buyers_1`, `buyers_2`, `distance` in [0, 1] with 0.5 = no association, `co_buyers`,
  `expected_co_buyers` from popularity alone). It includes products below `min_buyers`, and one buyer can put such a
  product at distance 0, so the closest substitute for each product is
  `.substitutes.query("buyers_2 >= 50").drop_duplicates(f"{product_col}_1")`. Check its `co_buyers`: far below
  `expected_co_buyers` at a small distance means likely complements, nearly always bought in one basket. The groups
  use the same distances, so such a pair can share a group.
  `.df`: one row per product with `buyers`, `group` (its cluster of substitutes; missing below `min_buyers` buyers) and
  the nested `group_level_1..n`, the last equal to `group`. `.df["group"].nunique()` is the number of groups.
  `.partition_strength(label)`: how far shoppers stay within one value of a Series indexed by product (brand, size, a
  format read from the name): 1 = never cross, 0 = as popularity predicts, below 0 = cross more; the highest-scoring
  label is what shoppers hold to most. `.plot(...)` → dendrogram.
- `PurchasesPerCustomer(data)` — `.df` (`customer_id`, `purchase_count`); `.purchases_percentile(0.5)`,
  `.find_purchase_percentile(n, comparison="less_than_equal_to")`.
- `DaysBetweenPurchases(data)` — `.df` (`customer_id`, `avg_days_between_purchases`);
  `.purchases_percentile(0.5)`.
- `TransactionChurn(data, churn_period)` — `.df` by 1-based purchase-day number (`transaction_number`, `retained`,
  `churned`, `churned_pct` = churned / (churned + retained)); row N counts only customers whose N-th purchase
  day is more than `churn_period` days before the last day in the data. `.n_unique_customers`.
- `CompositeRank(data, rank_cols, agg_func, ignore_ties=False, group_col=None)` —
  `rank_cols` is a list of `(col, "asc"|"desc")`; `.df` ranked. Ranks are 1-based,
  1 = best per sort direction; ties share the lowest rank; nulls rank last (first, i.e. best, in an "asc"
  column on BigQuery); lower `composite_rank` is better. Row order is unspecified, so sort by `composite_rank`.
- `haversine_distance(lat_col, lon_col, target_lat_col, target_lon_col, radius=6371.0)` —
  returns an Ibis Column expression (not materialized). For one fixed target point pass `ibis.literal(lat)` /
  `ibis.literal(lon)`; a bare float raises `AttributeError`.

## Utils (`openretailscience.utils`)

```python
from openretailscience.utils.date import (
    BEFORE_EVENT,
    filter_and_label_by_event_periods,
    filter_and_label_by_event_to_date,
    filter_and_label_by_periods,
    find_overlapping_periods,
)
from openretailscience.utils.filter_and_label import filter_and_label_by_condition
from openretailscience.utils.label import label_by_condition
```

- `filter_and_label_by_periods(transactions, period_ranges, period_col="period_name")` —
  filter a DataFrame or Ibis table to named inclusive `{name: (start, end)}` ranges and tag each row, returning an
  Ibis table; validates non-overlap. `transaction_date` must be a tz-naive date or datetime (string and tz-aware
  columns are rejected). A `"YYYY-MM-DD"` string or `date` end includes that whole day; on a timestamp column a
  datetime end is an exact instant, so `datetime(2023, 3, 31)` drops sales later on Mar 31. A tz-aware bound is read
  as wall-clock time (its offset is ignored).
- `filter_and_label_by_event_periods(transactions, events, on, windows, event_date_col="event_date",
  period_col="period_name", require_every_window=False, event_id_col=None)` — tag each row with a window around its
  own key's event date (each store's competitor opening, each customer's sign-up), returning an Ibis table.
  `events` has one row per `on` key (a column or a list of columns); a duplicate, null key or null date raises,
  checked by one query on `events` at call time. `windows` maps labels (all str or all int) to inclusive whole-day
  `(start, end)` `timedelta` offsets; overlaps raise. Windows that follow on end a day early:
  `wk, day = timedelta(weeks=1), timedelta(days=1)`, `{"pre": (-12 * wk, -day), "post": (0 * wk, 12 * wk - day)}`.
  Prior year: subtract `52 * wk` from both offsets. Weekly curve: `{n: (n * wk, (n + 1) * wk - day) for n in
  range(-12, 12)}` gives an int week label. Rows whose key has no event, or a null key, are dropped; a window the
  data only partly covers returns what it has, so check coverage first. `require_every_window=True` keeps only keys
  with a transaction in every window, such as customers who bought both pre and post. When a key has several events
  (a control store compared with several openings), pass `event_id_col="opening_id"`: `events` then has one row per
  event and key, including control stores with the date of the event they are compared with. The column is added to
  the result, and `require_every_window` applies per event and key. A sale appears once per event whose windows it
  falls in, so group by `event_id_col` as well as `period_col` and never sum across events. Overlapping events
  aren't detected: first drop rows whose store, treated or control, has another real event inside that row's windows,
  even one that isn't in `events`.
- `filter_and_label_by_event_to_date(transactions, events, on, end_date, windows, event_date_col="event_date",
  period_col="period_name", include_duration=False, duration_col="period_days", require_every_window=False)` — each
  key's test period runs from its own event date to one `end_date` (inclusive), so its length differs per key.
  `windows` maps labels to a whole-day `timedelta` added to both ends of the test period (`0 * wk` is the test
  period, `-52 * wk` the same weeks a year earlier), or `BEFORE_EVENT` for the same number of days ending the day
  before the event. Same-length windows overlap once the test period is long enough: with `BEFORE_EVENT` and
  `-52 * wk`, every event must be at most 181 days before `end_date`. One query on `events` at call time raises on
  that, on events after `end_date`, and on duplicate or null keys, naming the cutoff date. Filter early events out
  first to drop them knowingly. `include_duration=True` adds each row's period length in days.
  `require_every_window=True` keeps only keys with a transaction in every window. Use
  `filter_and_label_by_event_periods` instead when every key gets the same fixed-length windows.
- `find_overlapping_periods(start_date, end_date, return_str=True)` — split a range
  into year-aligned `(start, end)` tuples for `plots.period_on_period.plot`.
- `filter_and_label_by_condition(data, conditions, label_col="label")` — keep rows
  matching any `{label: ibis boolean expr}` and tag with its label.
- `label_by_condition(data, condition, label_col=None, labeling_strategy="binary", ...)` —
  label each `label_col` group (default customer) by whether its items meet a condition. Returns only
  `label_col` and `return_col` (one row per group); join back for other columns.

## Experimental metrics (`openretailscience.experimental.metrics`)

Flagged experimental: APIs may change. Six classes; each reads the transactions table once and returns a family of
metrics as columns, one row per group, so take every column you need from one call instead of one call per metric.

```python
from openretailscience.experimental.metrics.baseline_metrics import BaselineMetrics
from openretailscience.experimental.metrics.item_distribution import ItemDistributionMetrics
from openretailscience.experimental.metrics.promo_decomposition import PromoDecomposition
from openretailscience.experimental.metrics.sales_metrics import SalesMetrics
from openretailscience.experimental.metrics.store_distribution import StoreDistributionMetrics
from openretailscience.experimental.metrics.weekly_distribution import WeeklyDistributionMetrics
```

Shared: `group_col` (str or list; None = one total row; NULL is its own group); `.df` / `.table` (all six are lazy).
Shares and percentages are 0-1 proportions; "points" are 0-100. Optional input columns are not errors: a missing one
drops the columns that need it. To scope every column (period, category, pack size), filter the table first; totals
of the whole input (total sales, ACV, store universe, week count) then shrink with it. Zero denominators give NaN,
and so does anything that cannot be estimated.

Rules the classes share:

- A store sells a group on positive net `unit_quantity` (net spend when there is no `unit_quantity` column or the
  store has no quantity recorded), so returns-only stores do not count.
- Store weight (ACV) is `store_acv_col` (each store's yearly ACV, same on every row of the store) when passed, else
  the store's spend over the input; then ACV and per-million columns only compare between inputs of equal length.
- `geography_cols` names the `group_col` columns that are places (region, store); "all stores" totals and the
  category share are then taken within each place. For `SalesMetrics`, put a period column there too.
- `category_col` in the distribution classes must also be in `group_col`: CWD is measured inside one category, e.g.
  `group_col=["category", "brand"], category_col="category"`.
- A line is a price cut when `unit_discount / (unit_spend + unit_discount)` is from 0.05 to 1; a NULL discount is
  no discount.
- NULL `store_id` rows count in `sales` only; NULL `transaction_date` rows are dropped by every weekly measure; a
  NULL `unit_spend` line adds no sales, units or selling store, and a NULL `unit_quantity` line adds no units.

- `SalesMetrics(data, *, group_col=None, geography_cols=None)`. Needs `unit_spend`; `unit_quantity`, `unit_discount`
  optional. `sales`, `sales_share_of_category` (over all groups' sales: filter to one category first), `units`,
  `avg_price` (`sales / units`), `markdown_spend` (price-cut lines), `weighted_avg_pct_price_cut` /
  `weighted_avg_pct_price_reduction` (currently computed the same way), `weighted_avg_base_price`
  (`(sales + markdown_spend) / units`).
- `BaselineMetrics(data, *, group_col=None, category_col=None, geography_cols=None, store_acv_col=None)`. Needs
  `unit_spend`, `transaction_date` (tz-naive); uses `store_id` when present. Base is estimated per store, item and
  week: a promoted store-item-week (any price-cut line) takes the store-item's level times that week's index
  (unpromoted store-items against their usual sales, within `category_col` when given); every other
  store-item-week keeps its sales, so only promoted weeks have incremental sales. Results add up across any
  grouping.
  `sales` always. `unit_discount` with `product_id` adds `base_sales`,
  `incremental_sales`, `baseline_sales`, `normal_sales` / `bump_sales` (currently computed the same way as base /
  incremental), `pct_baseline_sales_to_total_sales` and `pct_incremental_sales_to_total_sales` (over the group's
  own sales), `pct_increase_in_sales` and `pct_promoted_sales_incremental` (promoted store-item-weeks),
  `incremental_sales_per_markdown_spend`, `base_sales_share_of_category_base`,
  `incremental_sales_share_of_category_incremental`, `base_sales_share_of_total_category`,
  `incremental_sales_share_of_category_volume` (the four shares within `geography_cols` when given); plus
  `unit_quantity` adds `avg_weekly_base_volume`. `store_id` adds `avg_weekly_sales_per_mm_acv` and, with the base
  columns, `base_sales_per_mm_acv`,
  `avg_weekly_base_sales_per_mm_acv`, `avg_weekly_incremental_sales_per_mm_acv` (per million ACV of the stores
  selling the group). The index is unsteady on a small input. Feature and display flags are not used here.
- `PromoDecomposition(data, *, promo_flag_cols, group_col=None, category_col=None)`. Needs `unit_spend`,
  `transaction_date` and `product_id`. `promo_flag_cols` takes at most 8 boolean or numeric columns. One row per
  group and
  `promo_condition` (the exact combination of active flag names joined by `_`, or `"none"`; a broader condition
  is the sum of the rows whose label includes it): `sales`, `base_decomposed_sales`,
  `incremental_decomposed_sales`, `share_of_decomposed_base` (sums to 1 per group),
  `pct_base_decomposed_sales_to_total_sales`, `pct_incremental_decomposed_sales`. Estimated as in
  `BaselineMetrics` with flagged store-item-weeks in place of price cuts, so `"none"` has no incremental sales.
- `StoreDistributionMetrics(data, *, group_col=None, category_col=None, category_value=None, geography_cols=None,
  store_acv_col=None)`. Needs `unit_spend`, `store_id`. `sales`, `stores`, `stores_pct`, `selling_store_weight` /
  `total_acv` (in millions), `pct_acv`, `pct_cwd` and `sales_per_point_cwd` (need `category_col`, in `group_col`),
  `avg_sales_per_store_selling`, `sales_per_mm_acv` (per million ACV of the stores selling the group),
  `sales_per_point_acv_distribution`, `added_sales_if_100pct_dist`, `sales_per_1k_category_sales` (needs
  `category_col` and `category_value`). The store universe is the stores in the input, so a single-product or
  partial extract overstates distribution. Per product: `group_col="product_id"`.
- `ItemDistributionMetrics(data, *, group_col=None, product_col=None, category_col=None, period=None,
  geography_cols=None, store_acv_col=None)`. `product_col` (default `product_id`) is the item; `group_col` what
  items are summed over. `tdp`, `avg_items_per_store`, `sales_per_tdp`, and with `category_col` (in `group_col`)
  `tdp_cwd`, `avg_items_per_store_cwd`, `sales_per_tdp_cwd`. With `period="W"` (needs `transaction_date`) the result holds
  only `avg_weekly_items`, `avg_weekly_items_cwd` and `items_moved` (average weekly TDP / 100).
- `WeeklyDistributionMetrics(data, *, group_col=None, category_col=None, period="week", geography_cols=None,
  store_acv_col=None)`. Needs `unit_spend`, `store_id`, `transaction_date`. `weeks_in_dist`, `distribution_weeks`
  (weekly % ACV summed), `avg_weekly_share_all_weeks` (that sum over every week from the input's first to its
  last), `avg_weekly_pct_acv` (that sum over `weeks_in_dist`), and with `category_col` (in `group_col`)
  `distribution_weeks_cwd`, `avg_weekly_share_all_weeks_cwd`, `avg_weekly_cwd`.
