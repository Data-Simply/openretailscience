"""Build the docs site into ``site/``, failing on problems that Zensical's strict mode lets through.

Run from the repo root::

    uv run python docs/scripts/build_docs.py
"""

from __future__ import annotations

import base64
import hashlib
import html
import itertools
import re
import struct
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote

SITE_DIR = Path("site")
IMAGE_DIR = SITE_DIR / "assets" / "plots"
# markdown-exec logs this for a failing code block, but Zensical 0.1.7 still exits 0, even with --strict.
_BLOCK_FAILED = "exited with errors"
# Griffe only logs a docstring that contradicts its signature; the build still passes.
_DOCSTRING_WARNING = re.compile(r"^griffe: ", re.MULTILINE)
_DESCRIPTION = re.compile(r'<meta name="?description"? content="([^"]*)"')
_PNG_IMAGE = re.compile(r'src="data:image/png;base64,([A-Za-z0-9+/=]+)"')
_RELATIVE_LINK = re.compile(r'<a [^>]*?href="(?![a-z]+:|[/#])([^"#?]+)')
_LLMS_ENTRY = re.compile(r"^- \[.*\]\(<?https?://[^/]+/(.*)index\.md>?\)$", re.MULTILINE)
_HASH_LENGTH = 12
# A PNG's width and height are big-endian uint32s at bytes 16-24, inside the mandatory first (IHDR) chunk.
_PNG_SIZE = slice(16, 24)


def main() -> None:
    """Build the site, check every page, and move plots out of the HTML.

    Raises:
        SystemExit: If the build fails, an example raises, a docstring is wrong, a link is dead, or a page has no meta
            description.
    """
    build = subprocess.run(
        [sys.executable, "-m", "zensical", "build", "--clean", "--strict"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    sys.stdout.write(build.stdout)
    if build.returncode != 0:
        sys.exit("Zensical build failed")
    if _BLOCK_FAILED in build.stdout:
        sys.exit("A code block failed; see the traceback above")
    if _DOCSTRING_WARNING.search(build.stdout):
        sys.exit("A docstring is wrong; see the griffe lines above")

    descriptions = {}
    dead_links = []
    for path in SITE_DIR.rglob("index.html"):
        page = path.read_text(encoding="utf-8")
        name = path.parent.relative_to(SITE_DIR).as_posix()
        descriptions[name] = _DESCRIPTION.search(page)[1]
        dead_links += [f"{name}/ -> {link}" for link in _dead_links(page, path.parent)]
        path.write_text(_link_plots(page, depth=len(path.relative_to(SITE_DIR).parts) - 1), encoding="utf-8")

    if len(dead_links) > 0:
        sys.exit("Dead links:\n" + "\n".join(dead_links))
    _check_descriptions(descriptions)
    _describe_llms_entries(descriptions)


def _dead_links(page: str, folder: Path) -> list[str]:
    # Strict mode checks only links to .md files, so a nav entry or a link to anything else can go nowhere.
    links = sorted({html.unescape(link) for link in _RELATIVE_LINK.findall(page)})
    return [
        link for link in links if not (folder / unquote(link) / ("index.html" if link.endswith("/") else "")).exists()
    ]


def _link_plots(page: str, depth: int) -> str:
    # The first plot may be the largest contentful paint, which lazy loading would delay.
    index = itertools.count()
    return _PNG_IMAGE.sub(lambda match: _link_plot(match[1], depth, lazy=next(index) > 0), page)


def _link_plot(data: str, depth: int, *, lazy: bool) -> str:
    png = base64.b64decode(data)
    # The content hash in the name means changed output can't be masked by a cached old copy.
    path = IMAGE_DIR / f"{hashlib.sha256(png).hexdigest()[:_HASH_LENGTH]}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)
    # The size lets the browser reserve the plot's space before it loads, so text below doesn't jump.
    width, height = struct.unpack(">II", png[_PNG_SIZE])
    loading = ' loading="lazy" decoding="async"' if lazy else ""
    return f'src="{"../" * depth}{path.relative_to(SITE_DIR).as_posix()}" width="{width}" height="{height}"{loading}'


def _check_descriptions(descriptions: dict[str, str]) -> None:
    # Zensical falls back to site_description, which would be every such page's search result snippet.
    default = _DESCRIPTION.search((SITE_DIR / "404.html").read_text(encoding="utf-8"))[1]
    missing = sorted(f"{page}/" for page, description in descriptions.items() if description == default)
    if len(missing) > 0:
        sys.exit(f"Pages with no meta description: {', '.join(missing)}")


def _describe_llms_entries(descriptions: dict[str, str]) -> None:
    path = SITE_DIR / "llms.txt"
    listing = _LLMS_ENTRY.sub(
        lambda match: f"{match[0]}: {html.unescape(descriptions[match[1].rstrip('/')])}",
        path.read_text(encoding="utf-8"),
    )
    path.write_text(listing, encoding="utf-8")


if __name__ == "__main__":
    main()
