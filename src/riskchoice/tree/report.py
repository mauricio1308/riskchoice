"""Interactive report for a decision tree."""

from __future__ import annotations

from .._report import write_page


def write_report(tree, path, title=None, lang="en", tornado=None):
    root = tree.nodes[0]
    data = {
        "title": title or root.name,
        "maximize": tree.maximize,
        "risk_tolerance": tree.risk_tolerance,
        "nodes": [vars(n) for n in tree.nodes],
        "tornado": tornado or [],
    }
    return write_page(path, "tree", data, lang)
