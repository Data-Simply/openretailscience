"""Regenerate the README charts from ``data/transactions.parquet``, with the README examples' modules and periods.

The README prose quotes these results, so check it after changing the sample data or a module.

Run from the repo root (cairosvg rasterises the gallery tiles and is not a project dependency)::

    uv run --with cairosvg python docs/scripts/regenerate_readme_charts.py
"""

from __future__ import annotations

import io
from pathlib import Path

import cairosvg
import ibis
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

mpl.use("Agg")

from openretailscience.analysis import RevenueTree
from openretailscience.plots import bar
from openretailscience.segmentation import HMLSegmentation, SegTransactionStats
from openretailscience.utils import filter_and_label_by_periods

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "readme_assets"
SEGMENT_ORDER = ["Heavy", "Medium", "Light"]
QUARTERS = {"Q2": ("2023-04-01", "2023-06-30"), "Q3": ("2023-07-01", "2023-09-30")}
TREE_DPI = 150
CROP_PADDING = 24
IMAGES = REPO_ROOT / "docs" / "assets" / "images"
# Row-major, two per row. Keep in step with the module list under the gallery in README.md.
GALLERY_TILES = [
    IMAGES / "analysis_modules" / "gain_loss.svg",
    IMAGES / "analysis_modules" / "customer_decision_hierarchy.svg",
    IMAGES / "analysis_modules" / "days_between_purchases.svg",
    IMAGES / "analysis_modules" / "transaction_churn.svg",
    IMAGES / "home" / "chart-cohort.svg",
    IMAGES / "home" / "chart-venn.svg",
]
GALLERY_COLUMNS = 2
TILE_WIDTH, TILE_HEIGHT = 1100, 860
TILE_PADDING = 40
GUTTER = 40
CARD_RADIUS = 28
CARD_BORDER = (229, 229, 229)


def regenerate_hml(transactions: ibis.Table) -> None:
    segments = HMLSegmentation(transactions)
    customers = transactions.left_join(segments.table, "customer_id")
    df = SegTransactionStats(customers, segment_col="segment_name").df.set_index("segment_name").loc[SEGMENT_ORDER]
    # Plot shares, not raw values: customers (~4K) and spend (~89M) share one y-axis.
    shares = (df[["customers", "spend"]] / df[["customers", "spend"]].sum()).round(2)
    heavy = shares.loc["Heavy"]

    ax = bar.plot(
        shares,
        value_col=["customers", "spend"],
        legend_labels=["Share of customers", "Share of spend"],
        data_label_format="percentage_by_series",
        eyebrow="HML segmentation",
        title=f"The top {heavy['customers']:.0%} of customers drive {heavy['spend']:.0%} of spend",
        subtitle="Heavy, medium and light customers by share of customers and of spend",
        x_label="Segment",
        y_label="",
        move_legend_outside=True,
        figsize=(8, 5.4),
    )
    ax.yaxis.set_visible(False)
    path = OUT_DIR / "hml_segments.svg"
    # No bbox_inches="tight": it shifts the ORS title chrome.
    ax.figure.savefig(path, metadata={"Date": None})
    plt.close(ax.figure)
    print(f"wrote {path}")


def regenerate_revenue_tree(transactions: ibis.Table) -> None:
    labelled = filter_and_label_by_periods(transactions, QUARTERS)
    tree = RevenueTree(labelled, period_col="period_name", p1_value="Q2", p2_value="Q3")
    ax = tree.draw_tree(value_labels=("Q3 2023", "Q2 2023"))
    path = OUT_DIR / "revenue_tree.png"
    ax.figure.savefig(path, dpi=TREE_DPI)
    plt.close(ax.figure)

    # The tree has no title chrome, so trimming the figure's empty margins is safe.
    image = Image.open(path).convert("RGB")
    ink = np.argwhere(np.asarray(image).min(axis=2) < 250)
    (top, left), (bottom, right) = ink.min(axis=0), ink.max(axis=0)
    image.crop(
        (left - CROP_PADDING, top - CROP_PADDING, right + CROP_PADDING, bottom + CROP_PADDING),
    ).save(path, optimize=True)
    print(f"wrote {path}")


def regenerate_gallery() -> None:
    rows = -(-len(GALLERY_TILES) // GALLERY_COLUMNS)
    card_w, card_h = TILE_WIDTH + 2 * TILE_PADDING, TILE_HEIGHT + 2 * TILE_PADDING
    gallery = Image.new(
        "RGB",
        (
            GALLERY_COLUMNS * card_w + (GALLERY_COLUMNS - 1) * GUTTER + 2 * GUTTER,
            rows * card_h + (rows - 1) * GUTTER + 2 * GUTTER,
        ),
        "white",
    )
    draw = ImageDraw.Draw(gallery)
    for i, svg in enumerate(GALLERY_TILES):
        x = GUTTER + (i % GALLERY_COLUMNS) * (card_w + GUTTER)
        y = GUTTER + (i // GALLERY_COLUMNS) * (card_h + GUTTER)
        draw.rounded_rectangle((x, y, x + card_w - 1, y + card_h - 1), CARD_RADIUS, outline=CARD_BORDER, width=3)
        tile = Image.open(io.BytesIO(cairosvg.svg2png(url=str(svg), output_width=TILE_WIDTH))).convert("RGBA")
        tile.thumbnail((TILE_WIDTH, TILE_HEIGHT), Image.LANCZOS)
        tile_x = x + TILE_PADDING + (TILE_WIDTH - tile.width) // 2
        gallery.paste(tile, (tile_x, y + TILE_PADDING + (TILE_HEIGHT - tile.height) // 2), tile)
    path = OUT_DIR / "gallery.png"
    gallery.save(path, optimize=True)
    print(f"wrote {path}")


def main() -> None:
    transactions = ibis.duckdb.connect().read_parquet(REPO_ROOT / "data" / "transactions.parquet")
    regenerate_hml(transactions)
    regenerate_revenue_tree(transactions)
    regenerate_gallery()


if __name__ == "__main__":
    main()
