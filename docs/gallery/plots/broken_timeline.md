---
title: Broken Timeline Plot Gallery
description: >-
  Broken timeline examples in Python that show when each store or category had data, to spot reporting gaps
  and closures.
---

# Broken Timeline Plot Gallery

Broken timeline plots show *when* a category had meaningful activity, drawing a horizontal bar for every continuous
run of data and leaving the gaps blank. They turn questions about coverage, seasonality, and operational continuity
into a single glance.

Broken timeline plots excel at:

- **Data quality reads**: spot reporting gaps and ingestion outages across stores or systems
- **Operational continuity**: surface store closures, refits, and other run-time interruptions
- **Seasonal availability**: visualise when each SKU or category was actually in stock and selling
- **Threshold-driven activity**: combine `threshold_value` with `agg_func` to see when a metric cleared a meaningful bar

```python exec="on" session="broken_timeline"
--8<-- "docs/scripts/page_helpers.py"
```

```python exec="on" source="above" session="broken_timeline"
import matplotlib.pyplot as plt
import pandas as pd

from openretailscience.plots import broken_timeline
```

```python exec="on" session="broken_timeline"
# Camden reports every day, Brixton closes for a refit on Jan 22, Hackney opens on Jan 14 and Westfield has a
# three-day POS outage.
_jan_2024 = pd.date_range("2024-01-01", "2024-01-31", freq="D")
_brixton_dates = _jan_2024[_jan_2024 < "2024-01-22"]
_hackney_dates = _jan_2024[_jan_2024 >= "2024-01-14"]
_westfield_dates = _jan_2024[(_jan_2024 < "2024-01-10") | (_jan_2024 > "2024-01-12")]
store_sales = pd.concat(
    [
        pd.DataFrame(
            {
                "transaction_date": _jan_2024,
                "store_id": "Camden",
                "sales_amount": 1_400,
            }
        ),
        pd.DataFrame(
            {
                "transaction_date": _brixton_dates,
                "store_id": "Brixton",
                "sales_amount": 1_650,
            }
        ),
        pd.DataFrame(
            {
                "transaction_date": _hackney_dates,
                "store_id": "Hackney",
                "sales_amount": 1_200,
            }
        ),
        pd.DataFrame(
            {
                "transaction_date": _westfield_dates,
                "store_id": "Westfield",
                "sales_amount": 2_100,
            }
        ),
    ],
    ignore_index=True,
)

# Basics miss weeks 7-8 after a stockout. Jan 1 2024 is a Monday, so the ISO weeks line up.
_q1_dates = pd.date_range("2024-01-01", "2024-03-24", freq="D")
_winter_boots_dates = _q1_dates[_q1_dates <= "2024-02-25"]
_spring_jackets_dates = _q1_dates[_q1_dates >= "2024-01-29"]
_basics_dates = _q1_dates[(_q1_dates < "2024-02-12") | (_q1_dates > "2024-02-25")]
category_sales = pd.concat(
    [
        pd.DataFrame(
            {
                "transaction_date": _winter_boots_dates,
                "product_category": "Winter Boots",
                "weekly_sales": 4_200,
            }
        ),
        pd.DataFrame(
            {
                "transaction_date": _spring_jackets_dates,
                "product_category": "Spring Jackets",
                "weekly_sales": 3_800,
            }
        ),
        pd.DataFrame(
            {
                "transaction_date": _basics_dates,
                "product_category": "Year-Round Basics",
                "weekly_sales": 2_900,
            }
        ),
    ],
    ignore_index=True,
)

# Storefront and Online stay above $1K every day, Catalog drops below for a week and Phone Orders clears it three times.
_feb_window = pd.date_range("2024-02-01", "2024-02-21", freq="D")
_catalog_values = (
    [1_500] * 7  # Feb 1-7: above threshold
    + [400] * 7  # Feb 8-14: below threshold (dry spell)
    + [1_800] * 7  # Feb 15-21: above threshold
)
_phone_values = [400] * 21
for _phone_spike_day in (3, 11, 18):  # zero-indexed positions of three spikes
    _phone_values[_phone_spike_day] = 1_400
channel_revenue = pd.concat(
    [
        pd.DataFrame(
            {
                "transaction_date": _feb_window,
                "sales_channel": "Storefront",
                "daily_revenue": 4_500,
            }
        ),
        pd.DataFrame(
            {
                "transaction_date": _feb_window,
                "sales_channel": "Online",
                "daily_revenue": 2_700,
            }
        ),
        pd.DataFrame(
            {
                "transaction_date": _feb_window,
                "sales_channel": "Catalog",
                "daily_revenue": _catalog_values,
            }
        ),
        pd.DataFrame(
            {
                "transaction_date": _feb_window,
                "sales_channel": "Phone Orders",
                "daily_revenue": _phone_values,
            }
        ),
    ],
    ignore_index=True,
)

# A road closure cuts South to about 340 a day in weeks 4-6; a campaign lifts West from about 340 to 470 in week 7.
_visit_dates = pd.date_range("2024-01-01", "2024-03-24", freq="D")
_south_values = []
_west_values = []
for _d in _visit_dates:
    _week_idx = (_d - pd.Timestamp("2024-01-01")).days // 7  # 0-indexed week
    _south_values.append(340 if 3 <= _week_idx <= 5 else 420)
    _west_values.append(470 if _week_idx >= 6 else 340)
regional_visitors = pd.concat(
    [
        pd.DataFrame(
            {
                "transaction_date": _visit_dates,
                "region": "North Region",
                "daily_visitors": 470,
            }
        ),
        pd.DataFrame(
            {
                "transaction_date": _visit_dates,
                "region": "South Region",
                "daily_visitors": _south_values,
            }
        ),
        pd.DataFrame(
            {
                "transaction_date": _visit_dates,
                "region": "West Region",
                "daily_visitors": _west_values,
            }
        ),
    ],
    ignore_index=True,
)
```

## Basic Broken Timeline

The simplest call: pass a category column and a value column, and the function draws one bar per category for every
continuous run of dates with data. Reach for this when a coverage question hits the desk: *did all my stores report?*,
*which days are missing from the feed?*

---

```python exec="on" source="above" session="broken_timeline"
ax = broken_timeline.plot(
    store_sales,
    category_col="store_id",
    value_col="sales_amount",
    eyebrow="Operational continuity",
    title="Camden was the only London store to report every day in January",
    subtitle="Daily sales activity by London store, January 2024",
)
plt.show()
show_figure("Camden was the only London store to report every day in January.")  # markdown-exec: hide
```

## Weekly Period Aggregation

Set `period="W"` to bucket data into ISO weeks before drawing. Use weekly buckets when the natural unit of analysis is
the week rather than the day, or when daily data is patchy enough that day-level gaps are noisy rather than
informative. The bar widths and gap thresholds adjust to match the chosen period.

---

```python exec="on" source="above" session="broken_timeline"
ax = broken_timeline.plot(
    category_sales,
    category_col="product_category",
    value_col="weekly_sales",
    period="W",
    eyebrow="Seasonal rotation",
    title="Winter Boots taper as Spring Jackets ramp up; Basics had a two-week supply gap",
    subtitle="Weekly sales activity by product category, Q1 2024",
)
plt.show()
show_figure("Winter Boots taper as Spring Jackets ramp up; Basics had a two-week supply gap.")  # markdown-exec: hide
```

## Threshold Filtering

`threshold_value` drops any period whose value falls below the cutoff before the bars are drawn. Use it to focus on
*meaningful* activity rather than the long tail of trickle days. The remaining bars show every period that cleared the
bar, gap segments show every period that didn't.

---

```python exec="on" source="above" session="broken_timeline"
ax = broken_timeline.plot(
    channel_revenue,
    category_col="sales_channel",
    value_col="daily_revenue",
    threshold_value=1_000,
    eyebrow="Channel activity",
    title="Storefront and Online clear $1K every day; Catalog and Phone Orders only sometimes",
    subtitle="Days exceeding $1,000 daily revenue by channel, Feb 1 to Feb 21 2024",
)
plt.show()
show_figure(  # markdown-exec: hide
    "Storefront and Online clear $1K every day; Catalog and Phone Orders only sometimes."  # markdown-exec: hide
)  # markdown-exec: hide
```

## Aggregation Function with Threshold

Pair `agg_func` with a `period` longer than a day to control what the per-period value means. Use `"mean"` to read
average daily activity per week (or month) rather than the total. Combined with `threshold_value`, this surfaces the
periods that sustained a target average rather than the periods that hit the target on any single day.

---

```python exec="on" source="above" session="broken_timeline"
ax = broken_timeline.plot(
    regional_visitors,
    category_col="region",
    value_col="daily_visitors",
    period="W",
    agg_func="mean",
    threshold_value=400,
    eyebrow="Regional traffic",
    title="North sustained 400+ avg daily visitors every week; South and West each had multi-week dry spells",
    subtitle="Weeks where mean daily visitors exceeded 400, by region, Q1 2024",
    source_text="Source: Store Footfall Counters",
)
plt.show()
show_figure(  # markdown-exec: hide
    "North sustained 400+ avg daily visitors every week; South and West each had "  # markdown-exec: hide
    "multi-week dry spells."  # markdown-exec: hide
)  # markdown-exec: hide
```
