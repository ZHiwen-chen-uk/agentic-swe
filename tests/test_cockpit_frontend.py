"""Cockpit front end: asset serving and a load-time smoke test of the page scripts."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from agentic_swe.config import AppConfig
from agentic_swe.core.billing import BillingCalibrationStore, BillingService
from agentic_swe.dashboard.server import DashboardApp
from tests.cockpit_assets import STATIC_DIR, asset_paths

SMOKE_SCRIPT = Path(__file__).resolve().parent / "cockpit_smoke.js"


def _app(tmp_path: Path) -> DashboardApp:
    cfg = AppConfig.load(project_root=Path(__file__).resolve().parents[1])
    store = BillingCalibrationStore(tmp_path / "billing_baselines.json")
    return DashboardApp(BillingService(cfg.registry, calibration_store=store, scan_roots=[]))


def _index_html() -> str:
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


def test_index_references_every_asset_and_keeps_no_inline_code() -> None:
    html = _index_html()
    refs = asset_paths(html)
    assert "/static/cockpit.css" in refs
    on_disk = {
        "/static/" + p.relative_to(STATIC_DIR).as_posix()
        for p in STATIC_DIR.rglob("*")
        if p.suffix in (".css", ".js")
    }
    assert set(refs) == on_disk, "every CSS/JS file is loaded by index.html, and only those"
    # Code lives in the asset files; inline blocks would split it again.
    assert "<style" not in html
    assert not re.search(r"<script(?![^>]*\bsrc=)", html)


def test_assets_are_served_with_content_types_and_unknown_paths_404(tmp_path: Path) -> None:
    app = _app(tmp_path)
    for ref in asset_paths(_index_html()):
        resp = app.handle("GET", ref)
        assert resp.status == 200, ref
        expected = "text/css" if ref.endswith(".css") else "text/javascript"
        assert resp.content_type.startswith(expected), ref
        assert resp.body == (STATIC_DIR / ref.removeprefix("/static/")).read_bytes()
    for bad in (
        "/static/missing.js",
        "/static/../server.py",
        "/static/%2e%2e/server.py",
        "/static/index.html",
    ):
        assert app.handle("GET", bad).status == 404, bad


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_page_scripts_load_without_errors_in_page_order() -> None:
    """Run every page script in one shared context with a stub DOM, in index.html order.

    Catches syntax errors and load-time failures such as a top-level reference to a
    function that only a later script defines.
    """
    scripts = [
        str(STATIC_DIR / ref.removeprefix("/static/"))
        for ref in asset_paths(_index_html())
        if ref.endswith(".js")
    ]
    assert scripts
    proc = subprocess.run(
        ["node", str(SMOKE_SCRIPT), *scripts],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    report = json.loads(proc.stdout) if proc.stdout.strip().startswith("{") else None
    assert proc.returncode == 0 and report and report["ok"], proc.stdout or proc.stderr
    # The bootstrap script ran to its end (it starts the 5 s status poll).
    assert report["timers"]["intervals"] >= 1


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_smoke_harness_reports_a_forward_reference(tmp_path: Path) -> None:
    early = tmp_path / "early.js"
    late = tmp_path / "late.js"
    early.write_text("wire(defined_later);\nfunction wire(fn) { fn(); }\n", encoding="utf-8")
    late.write_text("function defined_later() {}\n", encoding="utf-8")
    proc = subprocess.run(
        ["node", str(SMOKE_SCRIPT), str(early), str(late)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert proc.returncode == 1
    assert "ReferenceError" in proc.stdout
