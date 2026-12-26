"""Self-contained HTML pages shared by every module."""

from __future__ import annotations

import json
import re
from importlib.resources import files
from pathlib import Path

LANGUAGES = ("en", "es")


def write_page(path, script: str, data: dict, lang: str = "en") -> Path:
    """Write ``data`` and the page code ``<script>.js`` into one HTML file."""
    if lang not in LANGUAGES:
        raise ValueError(f"lang must be one of {LANGUAGES}")

    def read(name):
        return files(__package__).joinpath(name).read_text(encoding="utf-8")

    parts = {
        "LANG": lang,
        "CSS": read("base.css"),
        "JS": read("base.js") + "\n" + read(script + ".js"),
        # names cannot close the script element
        "DATA": json.dumps(data, ensure_ascii=False).replace("<", "\\u003c"),
    }
    page = re.sub(r"__(LANG|CSS|JS|DATA)__", lambda m: parts[m[1]], read("page.html"))
    path = Path(path)
    path.write_text(page, encoding="utf-8")
    return path
