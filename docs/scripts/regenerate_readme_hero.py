"""Regenerate the README banner, a raster copy of the docs homepage hero (``docs/overrides/home.html``).

Keep the copy and colours in step with the homepage hero. Run from the repo root::

    uv run python docs/scripts/regenerate_readme_hero.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
FONTS = REPO_ROOT / "openretailscience" / "assets" / "fonts"
LIQUID_O = REPO_ROOT / "docs" / "assets" / "images" / "home" / "liquid-o.webp"
OUT_PATH = REPO_ROOT / "readme_assets" / "hero.png"

# 2x the ~830px GitHub README column, so it stays sharp on high-DPI screens.
WIDTH, HEIGHT = 2400, 1000
MARGIN_X = 150
WHITE = (255, 255, 255)
GREEN_400 = (74, 222, 128)
BODY = (255, 255, 255, 205)
DARK, DARK_GREEN = np.array([10, 10, 10]), np.array([5, 17, 10])
# (centre x, centre y, radius, rgb, peak alpha), as fractions of the canvas, from the homepage hero's radial glows.
GLOWS = [(0.76, 0.48, 0.42, (22, 163, 74), 0.30), (0.10, 0.95, 0.35, (34, 197, 94), 0.10)]
TRACKING_EM = -0.03
# Top of a text line to its baseline. The bundled fonts declare a shorter ascent (see font_utils.py), so Pillow's
# default top anchor would draw the text too high.
ASCENT_EM = 1.05
WORDMARK_HEIGHT = 76

HEADLINE = ["Months to deploy.", "Black box results.", "Someone else's cloud."]
ANSWER = "There's a better way."
BODY_LINES = [
    "Open source retail analytics that runs in your database,",
    "on pandas, DuckDB, BigQuery, Snowflake or Databricks.",
]


def _background() -> Image.Image:
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(float)
    t = ((xx / WIDTH + yy / HEIGHT) / 2)[..., None]
    rgb = DARK * (1 - t) + DARK_GREEN * t
    for cx, cy, radius, colour, peak in GLOWS:
        dist = np.hypot(xx / WIDTH - cx, (yy / HEIGHT - cy) * HEIGHT / WIDTH) / radius
        alpha = (peak * np.clip(1 - dist, 0, 1) ** 2)[..., None]
        rgb = rgb * (1 - alpha) + np.array(colour) * alpha
    return Image.fromarray(rgb.astype(np.uint8)).convert("RGBA")


def _baseline(top: float, font: ImageFont.FreeTypeFont) -> float:
    return top + math.ceil(ASCENT_EM * font.size)


def _draw_tracked(
    draw: ImageDraw.ImageDraw, xy: tuple[float, float], text: str, font: ImageFont.FreeTypeFont, fill: tuple
) -> None:
    """Draw text with the homepage's negative letter spacing, keeping the font's kerning between characters."""
    x, top = xy
    y = _baseline(top, font)
    tracking = TRACKING_EM * font.size
    for i, char in enumerate(text):
        draw.text((x, y), char, font=font, fill=fill, anchor="ls")
        x += font.getlength(text[: i + 1]) - font.getlength(text[:i]) + tracking


def main(out_path: Path = OUT_PATH) -> None:
    """Render the banner to ``out_path``."""
    canvas = _background()

    o_img = Image.open(LIQUID_O).convert("RGBA")
    o_height = int(HEIGHT * 0.84)
    o_img = o_img.resize((int(o_img.width * o_height / o_img.height), o_height), Image.LANCZOS)
    o_x, o_y = int(WIDTH * 0.76 - o_img.width / 2), (HEIGHT - o_height) // 2
    glow = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    ImageDraw.Draw(glow).ellipse(
        (o_x + 90, o_y + 90, o_x + o_img.width - 90, o_y + o_height - 90), fill=(34, 197, 94, 90)
    )
    canvas = Image.alpha_composite(canvas, glow.filter(ImageFilter.GaussianBlur(110)))
    canvas.alpha_composite(o_img, (o_x, o_y))

    draw = ImageDraw.Draw(canvas)
    headline_font = ImageFont.truetype(FONTS / "Poppins-Bold.ttf", 104)
    body_font = ImageFont.truetype(FONTS / "Poppins-Regular.ttf", 40)
    name_font = ImageFont.truetype(FONTS / "Poppins-SemiBold.ttf", 50)
    line_height = int(headline_font.size * 1.06)
    block_height = WORDMARK_HEIGHT + 64 + line_height * 4 + 18 + 70 + 2 * 58
    y = (HEIGHT - block_height) // 2

    # Wordmark as in the docs site header: the liquid O beside the name.
    mark = Image.open(LIQUID_O).convert("RGBA")
    mark = mark.resize((int(mark.width * WORDMARK_HEIGHT / mark.height), WORDMARK_HEIGHT), Image.LANCZOS)
    canvas.alpha_composite(mark, (MARGIN_X, y))
    name_top = y + (WORDMARK_HEIGHT - name_font.size) // 2 - 8
    name_xy = (MARGIN_X + mark.width + 20, _baseline(name_top, name_font))
    draw.text(name_xy, "OpenRetailScience", font=name_font, fill=WHITE, anchor="ls")
    y += WORDMARK_HEIGHT + 64
    for line in HEADLINE:
        _draw_tracked(draw, (MARGIN_X, y), line, headline_font, WHITE)
        y += line_height
    y += 18
    _draw_tracked(draw, (MARGIN_X, y), ANSWER, headline_font, GREEN_400)
    y += line_height + 70
    for line in BODY_LINES:
        draw.text((MARGIN_X, _baseline(y, body_font)), line, font=body_font, fill=BODY, anchor="ls")
        y += 58

    canvas.convert("RGB").save(out_path, optimize=True)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else OUT_PATH)
