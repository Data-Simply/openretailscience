# Plotting reference

Each chart is a module-level `plot(...)` function under `openretailscience.plots`
that returns a matplotlib `Axes`. Import the module and call `.plot`:

```python
from openretailscience.plots import bar, line, area, scatter, histogram
from openretailscience.plots import waterfall, venn, heatmap, cohort
from openretailscience.plots import time, period_on_period, broken_timeline, callout_line, price, index
```

Most `plot()` functions share these chrome keywords: `title`, `eyebrow`,
`subtitle`, `source_text`, `x_label`, `y_label`, `ax`, `legend_title`,
`move_legend_outside`. Omitting `x_label`/`y_label` leaves the axis unlabelled (not the column
name). An outside legend too tall for the plot wraps into columns,
up to half the figure width; past that it overflows, so prefer a taller figure — or,
on the charts that take it, `legend_style="end_of_line"`. Pass `ax=` to draw onto one
axes you manage. The chrome
(title/eyebrow/subtitle/source) is placed on the figure and shrinks the axes to
make room, so it does not compose with a `plt.subplots` grid: give
each chart its own figure rather than tiling several into one. Only the
distinctive arguments are listed below; see each function's docstring for the rest.

## Charts

- `bar.plot(df, value_col=None, x_col=None, orientation="vertical", sort_order=None, data_label_format=None, ...)` —
  bar / grouped bar. `data_label_format` ∈ absolute / percentage_by_bar_group /
  percentage_by_series.
- `line.plot(df, value_col=None, x_col=None, group_col=None, legend_style=None, highlight=None, ...)` —
  line chart; `legend_style` ∈ box / end_of_line.
- `area.plot(df, value_col, x_col=None, group_col=None, legend_style=None, ...)` — stacked
  area; for time series you resample or aggregate by period, prefer `time.plot`.
- `scatter.plot(df, value_col, x_col=None, group_col=None, size_col=None, label_col=None, ...)` —
  scatter / bubble.
- `histogram.plot(df, value_col=None, group_col=None, clip_range=None, ...)` — histogram.
- `waterfall.plot(amounts, labels, data_label_format=None, display_net_bar=False, ...)` —
  waterfall; also exposes `waterfall.format_data_labels(...)`.
- `venn.plot(df, labels, value_col, vary_size=False, subset_label_formatter=None, ...)` — 2/3-set
  Venn: one row per region with 0/1 flags `group_1..group_n` (`group_i` is `labels[i - 1]`) and `value_col`,
  shown unscaled (pass `subset_label_formatter=lambda share: f"{share:.0%}"` for shares). Usually
  `venn.plot(cs.df, labels=cs.labels, value_col="members_share", subset_label_formatter=...)` for a `CrossShop`.
- `heatmap.plot(df, cbar_label, colormap_style="discrete", y_col=None, ...)` — generic heatmap: `y_col`
  (or the index when None) labels the rows, every other column is a cell column.
- `cohort.plot(df, cbar_label, percentage=True, y_col="min_period_shopped", ...)` — cohort heatmap (wraps
  `heatmap.plot`); feed it `CohortAnalysis(..., percentage=True).df`, or pass `percentage=False` for
  counts (a count of 25 would otherwise render as "2500%").
- `time.plot(df, value_col, period="D", agg_func="sum", group_col=None, ...)` — resampled
  time series.
- `period_on_period.plot(df, x_col, value_col, periods, ...)` — overlay periods aligned to
  a reference start (`periods` from `utils.date.find_overlapping_periods`).
- `broken_timeline.plot(df, category_col, value_col, period="D", threshold_value=None, ...)` —
  data-availability / gaps timeline; the date column comes from the `column.transaction_date`
  option (not a parameter).
- `callout_line.plot(df, value_col, callouts, callout_title_col=None, callout_text_col=None, x_col=None,
  callout_x_col=None, figsize=None, show_markers=True, ...)` — one line with events called out on it;
  `callouts` is a frame with one row per event (x value, plus a bold title, wrapped text or both). Its x
  column is `callout_x_col`, which defaults to `x_col` and is required when the line's x is the index.
  Raises `ValueError` if the callouts cannot all fit without overlapping. The layout is fixed at call time:
  do not resize the figure or change the axis limits afterwards.
- `price.plot(df, value_col, group_col, bins, ...)` — price-band bubble distribution.
- `index.plot(data, value_col, group_col, index_col, value_to_index, top_n=None, bottom_n=None, ...)` —
  index plot (baseline 100). For the counts and shares behind the bars as a table, use
  `analysis.IndexAnalysis` with the same arguments (`references/analysis.md`).

## Trendlines

Add a fitted trend line to any line / scatter / bar axes:

```python
from openretailscience.plots.styles.trend import add_trend_line

ax = scatter.plot(df, value_col="spend", x_col="visits")
add_trend_line(ax, trend_type="linear", show_equation=True, show_r2=True)
```

- `add_trend_line(ax, trend_type="linear", color="red", show_equation=True, show_r2=True, ...)` —
  `trend_type` ∈ linear / power / logarithmic / exponential; annotates the equation and R².

## Styling, colors & fonts (`openretailscience.plots.styles`)

```python
from openretailscience.plots.styles.colors import get_plot_colors, get_named_color, get_base_cmap, get_sequential_cmap
from openretailscience.plots.styles.graph_utils import format_shorthand, set_axis_shorthand, set_axis_percent
from openretailscience.plots.styles.styling_helpers import standard_graph_styles, apply_chart_chrome
from openretailscience.plots.styles.font_utils import get_font_properties
```

- Colors: `get_plot_colors(num_series)` (palette for N series),
  `get_named_color("positive"|"negative"|"neutral"|"difference"|"context"|"primary")`,
  `get_base_cmap()`, `get_sequential_cmap()`, plus `get_color_list`, `get_listed_cmap`,
  `get_linear_cmap`.
- Axis/number: `format_shorthand(...)` (1.2K/3.4M), `set_axis_shorthand(...)`,
  `set_axis_percent(...)`, `apply_hatches(ax, n)`, `draw_end_of_line_labels(ax)`.
- Chrome: `apply_chart_chrome(...)`, `apply_base_styling(ax, ...)`, `apply_legend(...)`,
  `standard_graph_styles(...)`.
- Fonts: `get_font_properties(font_name)` returns matplotlib `FontProperties` for the
  bundled Poppins fonts.

All colors and fonts are driven by `plot.color.*` / `plot.font.*` / `plot.style.*`
options — override them (see `references/configuration.md`) rather than editing
matplotlib directly, so every chart stays visually consistent. The raw Tailwind
palette is available as `constants.COLORS[hue][shade]`.
