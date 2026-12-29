"""Display helpers that each page's hidden setup block includes with ``--8<--``."""

from __future__ import annotations

import base64
import html
from io import BytesIO
from typing import TYPE_CHECKING

import matplotlib as mpl
import matplotlib.pyplot as plt

if TYPE_CHECKING:
    import pandas as pd

# A visible plt.show() would otherwise open a window and block the build on a machine with a display.
mpl.use("Agg")


def show_table(df: pd.DataFrame) -> None:
    """Print a DataFrame as a Markdown table, without the midnight times on date columns."""
    dates = df.select_dtypes("datetime").columns
    print(df.assign(**{col: df[col].dt.date for col in dates}).to_markdown(index=False))


def show_value(value: str | float | list[str]) -> None:
    """Print a single result as plain output, so it doesn't look like another code block."""
    print(f'<pre class="ds-output">{html.escape(str(value))}</pre>')


def show_figure(alt: str) -> None:
    """Print the current figure as an image; docs/scripts/build_docs.py moves the data URI into a linked file."""
    buffer = BytesIO()
    # Labels drawn beside the last point sit outside the figure, so a fixed-size export would cut them off.
    plt.gcf().savefig(buffer, format="png", dpi=110, bbox_inches="tight")
    plt.close("all")
    # Inside a block element, Markdown doesn't read "$" or backticks in the alt text as math or code.
    print(f'<p><img alt="{alt}" src="data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode()}"></p>')
