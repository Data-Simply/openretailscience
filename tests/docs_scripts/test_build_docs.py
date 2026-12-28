"""Tests for the docs build script, run through real Zensical builds of a small site."""

from __future__ import annotations

import base64
import re
import struct
import zlib
from pathlib import Path

import build_docs
import pytest

ZENSICAL_YML = """
site_name: Retail Analytics
site_url: https://docs.example-retailer.com/
site_description: Retail analytics in Python.
plugins:
  - markdown-exec
  - mkdocstrings
  - llmstxt:
      sections:
        Examples:
          - examples/*.md
nav:
  - Home: index.md
  - Cross-Shopping: examples/cross_shop.md
"""
HOME = "---\ndescription: Retail analytics for merchants.\n---\n# Home\n"
CROSS_SHOP = "---\ndescription: Count customers who buy both categories.\n---\n# Cross-Shopping\n"
IMG_TAG = re.compile(r'<img [^>]*alt="Venn[^>]*>')


def _png_chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def _png(width: int, height: int) -> bytes:
    """Build a valid white RGB PNG of the given size, like a saved matplotlib figure."""
    rows = b"".join(b"\x00" + b"\xff" * (3 * width) for _ in range(height))
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", header)
        + _png_chunk(b"IDAT", zlib.compress(rows))
        + _png_chunk(b"IEND", b"")
    )


def _figure(png: bytes) -> str:
    """Return a Markdown block that prints a plot the way page_helpers.show_figure does."""
    tag = f'<p><img alt="Venn diagram" src="data:image/png;base64,{base64.b64encode(png).decode()}"></p>'
    return f"\n```python exec=\"on\"\nprint('{tag}')\n```\n"


@pytest.fixture
def docs_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Create a two-page docs project, make it the working directory and return its docs folder."""
    docs = tmp_path / "docs"
    (docs / "examples").mkdir(parents=True)
    (tmp_path / "mkdocs.yml").write_text(ZENSICAL_YML)
    (docs / "index.md").write_text(HOME)
    (docs / "examples" / "cross_shop.md").write_text(CROSS_SHOP)
    monkeypatch.chdir(tmp_path)
    return docs


class TestBuildDocs:
    """Tests for the checks and output fixes made around the Zensical build."""

    def test_plots_become_linked_files(self, docs_dir):
        """Each plot is written out unchanged and linked with its size; all but the first load lazily."""
        first, second = _png(640, 480), _png(600, 300)
        (docs_dir / "examples" / "cross_shop.md").write_text(CROSS_SHOP + _figure(first) + _figure(second))

        build_docs.main()

        html = Path("site/examples/cross_shop/index.html").read_text()
        tags = IMG_TAG.findall(html)
        sources = [re.search(r'src="\.\./\.\./([^"]+)"', tag).group(1) for tag in tags]
        assert [Path("site", src).read_bytes() for src in sources] == [first, second]
        assert ['width="640" height="480"' in tags[0], 'width="600" height="300"' in tags[1]] == [True, True]
        assert ['loading="lazy"' in tag for tag in tags] == [False, True]
        assert "data:image/png" not in html

    def test_llms_txt_lists_each_page_with_its_description(self, docs_dir):
        """The plugin lists only titles, so an agent could not tell which page to read."""
        build_docs.main()

        assert (
            "[Cross-Shopping](<https://docs.example-retailer.com/examples/cross_shop/index.md>)"
            ": Count customers who buy both categories.\n"
        ) in Path("site/llms.txt").read_text()

    @pytest.mark.parametrize(
        ("page", "message"),
        [
            pytest.param(
                CROSS_SHOP + '\n```python exec="on"\nraise KeyError("category_name")\n```\n',
                "code block failed",
                id="broken example",
            ),
            pytest.param("# Cross-Shopping\n", r"no meta description: examples/cross_shop/", id="no description"),
            pytest.param(CROSS_SHOP + "\n[Gone](gain_loss.md)\n", "Zensical build failed", id="missing page"),
            pytest.param(
                CROSS_SHOP + "\n[Gone](gain_loss.ipynb)\n",
                r"examples/cross_shop/ -> \.\./gain_loss\.ipynb",
                id="link to a missing file",
            ),
            pytest.param(
                CROSS_SHOP + "\n[Options](../options_guide/)\n",
                r"examples/cross_shop/ -> \.\./\.\./options_guide/",
                id="link to a missing directory",
            ),
            pytest.param(CROSS_SHOP + "\n::: pricing\n", "docstring", id="docstring that contradicts its signature"),
        ],
    )
    def test_build_fails_on_a_page_problem(self, docs_dir, page, message):
        """A page with a failing example, no description, a dead link or a wrong docstring must not be published."""
        Path("pricing.py").write_text(
            "def margin(price: float) -> float:\n"
            '    """Get margin.\n\n    Args:\n        cost (float): Unit cost.\n    """\n'
        )
        (docs_dir / "examples" / "cross_shop.md").write_text(page)

        with pytest.raises(SystemExit, match=message):
            build_docs.main()
