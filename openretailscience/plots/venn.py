"""Venn and Euler diagrams from pre-aggregated region sizes, such as ``CrossShop.df``.

Only 2- or 3-set diagrams are supported; no aggregation is performed. vary_size=True switches
from equal circles to area-accurate regions.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from matplotlib import pyplot as plt
from matplotlib_set_diagrams import EulerDiagram, VennDiagram

from openretailscience.core.validation import ensure_data_has_columns
from openretailscience.options import PlotStyleHelper
from openretailscience.plots.styles.colors import get_plot_colors
from openretailscience.plots.styles.font_utils import get_font_properties
from openretailscience.plots.styles.styling_helpers import apply_chart_chrome

if TYPE_CHECKING:
    from collections.abc import Callable

    import pandas as pd
    from matplotlib.axes import Axes, SubplotBase

MAX_SUPPORTED_SETS = 3
MIN_SUPPORTED_SETS = 2

_VENN_FILL_ALPHA = 0.55


def _tighten_to_artists(ax: Axes, padding: float = 0.02) -> None:
    """Shrink the axes data limits to wrap around the rendered patches and texts.

    The Venn library sets data limits with extra padding around the circles, so
    on a wide figure (with ``aspect='equal'`` preserving circle shape) the diagram
    floats in horizontal whitespace. Recomputing the limits from the actual
    artist bounding boxes — including the set labels outside the circles —
    pulls the data window in tightly so the diagram fills the available area.
    """
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    xs: list[float] = []
    ys: list[float] = []
    for artist in (*ax.patches, *ax.texts):
        if artist in ax.texts and not artist.get_text():
            continue
        bb_disp = artist.get_window_extent(renderer=renderer)
        bb_data = bb_disp.transformed(ax.transData.inverted())
        xs.extend([bb_data.x0, bb_data.x1])
        ys.extend([bb_data.y0, bb_data.y1])
    if len(xs) == 0 or len(ys) == 0:
        return
    xspan = max(xs) - min(xs)
    yspan = max(ys) - min(ys)
    ax.set_xlim(min(xs) - padding * xspan, max(xs) + padding * xspan)
    ax.set_ylim(min(ys) - padding * yspan, max(ys) + padding * yspan)
    # adjustable="box" shrinks the axes rectangle to match the data aspect
    # rather than expanding the data limits to fit the rectangle. Without this,
    # equal-aspect would re-pad the data window and undo the tightening above.
    # anchor="W" pins the resulting square to the left of the chart area so the
    # venn aligns with the title/eyebrow rather than floating in the middle of a
    # wider figure (square figures are still recommended for venns).
    ax.set_aspect("equal", adjustable="box", anchor="W")


def plot(
    df: pd.DataFrame,
    labels: list[str],
    value_col: str,
    title: str | None = None,
    eyebrow: str | None = None,
    subtitle: str | None = None,
    source_text: str | None = None,
    vary_size: bool = False,
    figsize: tuple[int, int] | None = None,
    ax: Axes | None = None,
    subset_label_formatter: Callable | None = None,
    **kwargs: Any,  # noqa: ANN401
) -> SubplotBase:
    """Plot a Venn or Euler diagram from one row per region, as in ``CrossShop.df``.

    df has 0/1 flag columns ``group_1`` ... ``group_n``, where ``group_i`` means membership of
    ``labels[i - 1]``, and ``value_col``, the region's size, shown as given. A row with every
    flag 0 is not drawn.

    Args:
        df (pd.DataFrame): Frame with the flag columns and ``value_col``.
        labels (list[str]): Labels for the sets (2 or 3).
        value_col (str): Column holding each region's size, e.g. "members_share".
        title (str, optional): Plot title.
        eyebrow (str, optional): Uppercase label rendered above the title.
        subtitle (str, optional): Supporting copy rendered below the title.
        source_text (str, optional): Source attribution rendered at the bottom.
        vary_size (bool, optional): False draws equal circles; True sizes each region by its
            subset size.
        figsize (tuple[int, int], optional): Figure size, used only when ax is None.
        ax (Axes, optional): Axes to plot on.
        subset_label_formatter (callable, optional): Applied to each subset size; if None,
            the raw value is stringified.
        **kwargs: Forwarded to matplotlib_set_diagrams' ``VennDiagram``, or ``EulerDiagram`` when
            ``vary_size`` is True.

    Returns:
        SubplotBase: The matplotlib axes object.

    Raises:
        ValueError: If the number of sets (len(labels)) is not 2 or 3, a flag column or
            ``value_col`` is missing, or two rows have the same flags.

    Examples:
        >>> from openretailscience.analysis import CrossShop
        >>> from openretailscience.plots import venn
        >>> cs = CrossShop(transactions[transactions.category.isin(["Dairy", "Bakery"])], label_col="category")
        >>> ax = venn.plot(
        ...     cs.df, labels=cs.labels, value_col="members_share", subset_label_formatter=lambda share: f"{share:.0%}",
        ...     eyebrow="Cross-shopping", title="Most customers buy both", subtitle="Share of customers",
        ... )
    """
    num_sets = len(labels)
    if num_sets not in {MIN_SUPPORTED_SETS, MAX_SUPPORTED_SETS}:
        raise ValueError("Only 2-set or 3-set Venn diagrams are supported")
    flags = [f"group_{i}" for i in range(1, num_sets + 1)]
    ensure_data_has_columns(df, [*flags, value_col])
    if df[flags].duplicated().any():
        msg = f"df must have one row per region of {flags}; pass one label per group_i flag column."
        raise ValueError(msg)

    default_colors = get_plot_colors(num_sets)
    colors = kwargs.pop("color", default_colors)

    regions = df[df[flags].any(axis=1)]
    subset_sizes = dict(zip(regions[flags].itertuples(index=False, name=None), regions[value_col], strict=True))

    subset_labels = {
        k: subset_label_formatter(v) if subset_label_formatter else str(v) for k, v in subset_sizes.items()
    }

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)

    diagram_class = EulerDiagram if vary_size else VennDiagram
    diagram = diagram_class(
        set_labels=labels,
        subset_sizes=subset_sizes,
        subset_labels=subset_labels,
        set_colors=colors,
        ax=ax,
        **kwargs,
    )

    for patch in ax.patches:
        patch.set_alpha(_VENN_FILL_ALPHA)

    center_x, center_y, displacement = 0.5, 0.5, 0.1
    style = PlotStyleHelper()
    for text in diagram.set_label_artists:
        text.set_fontproperties(get_font_properties(style.legend_font))
        text.set_fontsize(style.legend_size)
        if num_sets == MAX_SUPPORTED_SETS and not vary_size:
            x, y = text.get_position()
            direction_x, direction_y = x - center_x, y - center_y
            scale = displacement / (direction_x**2 + direction_y**2) ** 0.5
            text.set_position((x + scale * direction_x, y + scale * direction_y))

    for subset_id in subset_sizes:
        if subset_id not in diagram.subset_label_artists:
            continue
        text = diagram.subset_label_artists[subset_id]
        text.set_fontproperties(get_font_properties(style.data_label_font))
        text.set_fontsize(style.data_label_size)

    ax.set_xticklabels([], visible=False)
    ax.set_yticklabels([], visible=False)

    # The library leaves generous padding in the data limits; shrink the window
    # to the real artist extents so the diagram fills the chart area.
    _tighten_to_artists(ax)

    apply_chart_chrome(
        ax,
        eyebrow=eyebrow,
        title=title,
        subtitle=subtitle,
        source_text=source_text,
        warn_stacklevel=3,
    )

    return ax
