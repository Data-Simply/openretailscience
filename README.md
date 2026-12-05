<!-- README.md is also the PyPI long description: use absolute URLs for images and links. -->
<a href="https://openretailscience.datasimply.co/">
  <img
    src="https://raw.githubusercontent.com/Data-Simply/openretailscience/main/readme_assets/hero.png"
    alt="OpenRetailScience. Months to deploy. Black box results. Someone else's cloud. There's a better way."
    width="100%"
  />
</a>

<div align="center">

**Retail analytics in Python that runs as SQL inside your own data warehouse.**

  <a href="https://pypi.org/project/openretailscience/">
    <img src="https://img.shields.io/pypi/v/openretailscience" alt="PyPI version"></a>
  <a href="https://pypi.org/project/openretailscience/">
    <img src="https://img.shields.io/pypi/pyversions/openretailscience" alt="Python versions"></a>
  <a href="https://github.com/Data-Simply/openretailscience/actions/workflows/test.yml">
    <img src="https://github.com/Data-Simply/openretailscience/actions/workflows/test.yml/badge.svg" alt="Tests"></a>
  <a href="https://github.com/Data-Simply/openretailscience/blob/main/LICENSE">
    <img src="https://img.shields.io/badge/license-Elastic%202.0-blue" alt="License: Elastic 2.0"></a>
  <br><br>
  <a href="https://openretailscience.datasimply.co/">Documentation</a> ·
  <a href="https://openretailscience.datasimply.co/analysis_modules/">Modules</a> ·
  <a href="https://openretailscience.datasimply.co/gallery/">Plot gallery</a> ·
  <a href="https://openretailscience.datasimply.co/examples/retention/">Examples</a> ·
  <a href="https://openretailscience.datasimply.co/getting_started/agent_skills/">Agent skill</a>
</div>

<br>

- **Ready-made retail analyses.** Segmentation, gain-loss, cross-shop, cohort retention and revenue trees.
- **Runs where your data lives.** Each analysis compiles to SQL through [Ibis](https://ibis-project.org/) and runs in
  your warehouse, so only results come back to Python. Every release is tested on DuckDB, BigQuery, Snowflake,
  Databricks, PySpark, SQL Server and Oracle.
- **Charts ready for the deck.** Every plot takes a headline and subtitle and applies one house style, so a result goes
  straight onto a slide.
- **Auditable.** Every calculation is readable Python you can check and extend.

## Quick start

```bash
pip install openretailscience
```

Python 3.11 to 3.14. DuckDB is included; for other databases add the Ibis extra, for example
`pip install "ibis-framework[snowflake]"`. Upgrading from `pyretailscience` (renamed in v0.45.0)? Replace it with
`openretailscience` in your installs and imports.

Split the 4,250 customers in the sample dataset into heavy, medium and light spenders, then compare the segments:

```python
import ibis
from openretailscience.segmentation import HMLSegmentation, SegTransactionStats

con = ibis.duckdb.connect()
transactions = con.read_parquet(
    "https://raw.githubusercontent.com/Data-Simply/openretailscience/main/data/transactions.parquet"
)

segments = HMLSegmentation(transactions)
customers = transactions.left_join(segments.table, "customer_id")
stats = SegTransactionStats(
    customers, segment_col="segment_name", grouping_sets="total", sort_by=True
)
cols = ["segment_name", "customers", "spend_per_customer", "transactions_per_customer"]
print(stats.df[cols].round(1))
```

```text
  segment_name  customers  spend_per_customer  transactions_per_customer
0        Heavy        850             53154.6                       10.1
1        Light       2125              6329.0                        3.3
2       Medium       1275             23888.4                        7.7
3        Total       4250             20961.9                        6.0
```

<div align="center">
  <img
    src="https://raw.githubusercontent.com/Data-Simply/openretailscience/main/readme_assets/hml_segments.svg"
    alt="Bar chart: heavy customers are 20% of customers and 51% of spend; light customers are 50% and 15%"
    width="680"
  />
</div>

To run it on your warehouse, change the connection line
([BigQuery, Snowflake, Databricks and more](https://openretailscience.datasimply.co/getting_started/connecting_to_data/)).
To read the SQL it sends, call `ibis.to_sql(stats.table)`.

## Find out why a number moved

Revenue fell from the second to the third quarter of 2023. A revenue tree splits the change into customers, visits,
basket size and price:

```python
from openretailscience.analysis import RevenueTree
from openretailscience.utils import filter_and_label_by_periods

quarters = {"Q2": ("2023-04-01", "2023-06-30"), "Q3": ("2023-07-01", "2023-09-30")}
labelled = filter_and_label_by_periods(transactions, quarters)
tree = RevenueTree(
    labelled, period_col="period_name", p1_value="Q2", p2_value="Q3"
)
tree.draw_tree(value_labels=("Q3 2023", "Q2 2023"))
```

<div align="center">
  <img
    src="https://raw.githubusercontent.com/Data-Simply/openretailscience/main/readme_assets/revenue_tree.png"
    alt="Revenue tree: revenue fell 4.5% from Q2 to Q3 2023; customers fell 9.1% while spend per customer rose 5.1%"
    width="680"
  />
</div>

Revenue fell 4.5% because 9% fewer customers shopped. Those who did spent 5% more each, through more visits and
bigger baskets, which won back about half of what the missing customers cost.

## What you can answer

<a href="https://openretailscience.datasimply.co/analysis_modules/">
  <img
    src="https://raw.githubusercontent.com/Data-Simply/openretailscience/main/readme_assets/gallery.png"
    alt="Six example charts: gain-loss, product substitutes, repeat cycle, churn, cohort retention, cross-shop"
    width="100%"
  />
</a>

- **Where did a brand's growth come from?** [`GainLoss`](https://openretailscience.datasimply.co/analysis_modules/#gain-loss)
- **Which products do customers treat as substitutes?** [`CustomerDecisionHierarchy`](https://openretailscience.datasimply.co/analysis_modules/#customer-decision-hierarchy)
- **How long until customers come back?** [`DaysBetweenPurchases`](https://openretailscience.datasimply.co/analysis_modules/#days-between-purchases)
- **When do customers stop coming back?** [`TransactionChurn`](https://openretailscience.datasimply.co/analysis_modules/#transaction-churn)
- **Which month's new customers stuck around?** [`CohortAnalysis`](https://openretailscience.datasimply.co/analysis_modules/#cohort-analysis)
- **How many customers shop across categories?** [`CrossShop`](https://openretailscience.datasimply.co/analysis_modules/#cross-shop)

Also included: [RFM](https://openretailscience.datasimply.co/analysis_modules/#rfm-segmentation),
[new, lapsed and repeating](https://openretailscience.datasimply.co/analysis_modules/#nlr-new-lapsed-repeating-segmentation)
and [threshold](https://openretailscience.datasimply.co/analysis_modules/#threshold-segmentation) segmentation,
[product association rules](https://openretailscience.datasimply.co/analysis_modules/#product-association-rules)
and [composite ranking](https://openretailscience.datasimply.co/analysis_modules/#composite-rank). The
[plot gallery](https://openretailscience.datasimply.co/gallery/) shows all 17 chart types.

## Will it work with your data?

OpenRetailScience runs on one flat table of sales. For a star schema, join the product, store and customer dimensions
you need onto the sales fact table as a view and pass that in
([example](https://openretailscience.datasimply.co/getting_started/data_structures/#star-schemas-and-denormalized-views)).
Pass an Ibis table, or a pandas DataFrame for smaller extracts.

**Granularity.** Product, brand and category analyses need one row per product per basket. Customer and basket
questions such as spend per customer, visit frequency and churn also work with one row per basket.

**Columns.** Most analyses need `customer_id`, `transaction_id`, `transaction_date` and `unit_spend`. Product and store
analyses also use `product_id` or `store_id`, and `unit_quantity` adds units and price per unit where present. Each
analysis checks only the columns it uses and names any that are missing.

**Your column names.** Map them once in an `openretailscience.toml` at your project root, and every analysis picks
them up:

```toml
[column]
customer_id = "cust_id"
transaction_date = "trans_dt"
unit_spend = "revenue"
```

**Guest checkouts.** If anonymous sales share a placeholder customer ID such as `-1`, set
`data.unknown_customer_value` to it. Customer counts then cover identified customers only, and `SegTransactionStats`
and `RevenueTree` report the anonymous sales in their own columns.

**Data quality.** Prepare the table before you run it. Dates must be timezone-naive date types, not strings, and each
ID a single column, so combine compound keys first. Decide how to treat nulls in IDs and returns (negative spend).

**Where it fits.** Call it from notebooks and scheduled jobs, including Databricks. It analyses your sales history and
returns tables and charts for your BI tool or deck.

[Data structures](https://openretailscience.datasimply.co/getting_started/data_structures/) and
[Options & configuration](https://openretailscience.datasimply.co/getting_started/options_guide/)
cover each of these in detail.

## Using it with AI coding agents

`install_skills()` adds a skill that teaches Claude Code, Databricks Genie and other coding agents the API. It ships with
the package, so it matches your installed version.

```python
from openretailscience.skills import install_skills

install_skills()
```

## Getting help

- [Documentation](https://openretailscience.datasimply.co/): guides, module reference and worked examples
- [Discussions](https://github.com/Data-Simply/openretailscience/discussions): usage questions and ideas
- [Issues](https://github.com/Data-Simply/openretailscience/issues): bugs and feature requests
- [Releases](https://github.com/Data-Simply/openretailscience/releases): what changed in each version

[Data Simply](https://datasimply.co) maintains OpenRetailScience. It grew out of analytics work for retailers
including Loblaws, Sainsbury's, Sephora, Coles, Migros, Auchan, Metro, Nectar, IKI, GANNI, Mindful Chef and
Domino's Pizza. For help with your own retail analytics, [email us](mailto:murray@datasimply.co).

## Contributing

[CONTRIBUTING.md](https://github.com/Data-Simply/openretailscience/blob/main/CONTRIBUTING.md)
covers development setup and tests.

## License

[Elastic License 2.0](https://github.com/Data-Simply/openretailscience/blob/main/LICENSE) (`Elastic-2.0`)
