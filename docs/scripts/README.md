# docs/scripts

Maintenance scripts for regenerating committed documentation assets. These are
intentionally **not** referenced from the public docs — they are tools for
maintainers, not library users.

## build_docs.py

Builds the site into `site/` with Zensical. CI and the deploy run this, because `zensical build --strict` passes when a
page's code block raises:

```sh
uv run python docs/scripts/build_docs.py
```

To preview while writing, use `uv run zensical serve`.

## regenerate_analysis_modules_svgs.py

Regenerates every SVG used on `docs/analysis_modules.md`. Run after touching
plot styling, chart copy, or the synthetic-data shapes the curated charts depend
on:

```sh
uv run python docs/scripts/regenerate_analysis_modules_svgs.py
```

Outputs land in `docs/assets/images/analysis_modules/`. Commit the resulting SVGs
alongside whatever change motivated the regeneration.

## regenerate_homepage_charts.py

Regenerates the showcase charts on the homepage (`docs/overrides/home.html`):

```sh
uv run python docs/scripts/regenerate_homepage_charts.py
```

Outputs land in `docs/assets/images/home/chart-*.svg`. The chart alt text in `home.html` quotes the chart data, so
update it if the data changes.

## regenerate_readme_charts.py

Regenerates the README's charts: the HML bar chart and revenue tree from `data/transactions.parquet`, using the
README examples' calls, and the module gallery from the docs SVGs:

```sh
uv run --with cairosvg python docs/scripts/regenerate_readme_charts.py
```

Outputs land in `readme_assets/`. The README prose and chart titles quote the results, so check them after changing
the sample data or a module.

## regenerate_readme_hero.py

Regenerates the README banner, a raster copy of the homepage hero:

```sh
uv run python docs/scripts/regenerate_readme_hero.py
```

Output lands in `readme_assets/hero.png`. Keep its copy in step with the hero in `docs/overrides/home.html`.
