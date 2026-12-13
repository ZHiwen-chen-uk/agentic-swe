"""Helpers for tests that inspect the Cockpit front end (index.html + cockpit.css + js/*.js)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

STATIC_DIR = Path(__file__).resolve().parents[1] / "src" / "agentic_swe" / "dashboard" / "static"
_ASSET_REF = re.compile(r'(?:href|src)="(/static/[^"]+)"')


def asset_paths(html: str) -> list[str]:
    """URL paths of the stylesheets and scripts index.html loads, in page order."""
    return _ASSET_REF.findall(html)


def cockpit_bundle(app: Any) -> str:
    """The page as a browser receives it: index.html plus every asset it references.

    Each asset must be served with 200, so a missing or unserved file fails the caller.
    """
    html = app.handle("GET", "/").text
    parts = [html]
    for ref in asset_paths(html):
        resp = app.handle("GET", ref)
        assert resp.status == 200, f"{ref} -> {resp.status}"
        parts.append(resp.text)
    return "\n".join(parts)


def cockpit_source_text() -> str:
    """index.html plus every asset it references, read straight from the source tree."""
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    parts = [html]
    for ref in asset_paths(html):
        parts.append((STATIC_DIR / ref.removeprefix("/static/")).read_text(encoding="utf-8"))
    return "\n".join(parts)
