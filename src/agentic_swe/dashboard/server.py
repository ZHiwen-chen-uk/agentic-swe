"""Lightweight zero-dependency HTTP server for the Model Billing & Usage Dashboard.

Architecture:
- `DashboardApp`: pure in-process HTTP router (`handle(method, path, body)`) cleanly
  decoupled from TCP sockets (testable in any sandbox and easy to mount onto FastAPI in Phase 3).
- `DashboardServer`: thin `ThreadingHTTPServer` wrapper serving `DashboardApp` locally.

Endpoints:
- GET    /                               -> Self-contained dark-mode telemetry UI
- GET    /api/health                     -> Health & version check
- GET    /api/billing/summary            -> Aggregated accounts, models, roles, 14d chart & ticks
- POST   /api/billing/calibrate          -> Upsert Tier-3 manual balance baseline for an account
- DELETE /api/billing/calibrate/{acct}   -> Clear balance baseline for an account
"""

from __future__ import annotations

import argparse
import json
import logging
import threading
import webbrowser
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Self
from urllib.parse import parse_qs, unquote, urlparse

from pydantic import BaseModel, Field, ValidationError

from agentic_swe import __version__
from agentic_swe.config import AppConfig
from agentic_swe.core.billing import BillingService

logger = logging.getLogger(__name__)

_STATIC_DIR = Path(__file__).resolve().parent / "static"
_MAX_BODY_BYTES = 65_536


class CalibrateRequest(BaseModel):
    """Payload accepted by POST /api/billing/calibrate."""

    account_id: str = Field(..., min_length=1, max_length=120)
    balance_usd: float = Field(..., ge=0.0)
    calibrated_at: str | None = None
    monthly_budget_usd: float | None = Field(default=None, ge=0.0)
    warn_threshold_usd: float | None = Field(default=None, ge=0.0)
    billing_url: str | None = None
    note: str = Field(default="", max_length=300)


@dataclass(frozen=True)
class DashboardResponse:
    """Transport-agnostic HTTP response emitted by DashboardApp."""

    status: int
    content_type: str
    body: bytes

    def json(self) -> dict[str, Any]:
        return json.loads(self.body.decode("utf-8"))

    @property
    def text(self) -> str:
        return self.body.decode("utf-8")


class DashboardApp:
    """Transport-agnostic HTTP router for the billing visualization dashboard."""

    def __init__(self, billing_service: BillingService, *, html_bytes: bytes | None = None) -> None:
        self.billing_service = billing_service
        self._html_bytes = (
            html_bytes if html_bytes is not None else (_STATIC_DIR / "index.html").read_bytes()
        )

    @staticmethod
    def _json_resp(status: int, payload: dict[str, Any]) -> DashboardResponse:
        return DashboardResponse(
            status=int(status),
            content_type="application/json; charset=utf-8",
            body=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        )

    def handle(self, method: str, raw_path: str, body: bytes = b"") -> DashboardResponse:
        """Route a single HTTP request and return a DashboardResponse."""
        verb = method.upper()
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"

        if verb == "GET":
            if path in ("/", "/index.html"):
                return DashboardResponse(
                    status=int(HTTPStatus.OK),
                    content_type="text/html; charset=utf-8",
                    body=self._html_bytes,
                )
            if path == "/api/health":
                return self._json_resp(HTTPStatus.OK, {"ok": True, "version": __version__})
            if path == "/api/billing/summary":
                qs = parse_qs(parsed.query)
                try:
                    days = max(1, min(90, int(qs.get("days", ["14"])[0])))
                    limit = max(1, min(200, int(qs.get("limit", ["30"])[0])))
                except ValueError:
                    return self._json_resp(
                        HTTPStatus.BAD_REQUEST, {"error": "Invalid query parameters."}
                    )
                snap = self.billing_service.build_snapshot(
                    daily_window_days=days, recent_limit=limit
                )
                return self._json_resp(HTTPStatus.OK, snap.model_dump())
            return self._json_resp(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})

        if verb == "POST":
            if path != "/api/billing/calibrate":
                return self._json_resp(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})
            if not body or len(body) > _MAX_BODY_BYTES:
                return self._json_resp(
                    HTTPStatus.BAD_REQUEST,
                    {"error": f"Request body size must be between 1 and {_MAX_BODY_BYTES} bytes."},
                )
            try:
                raw_data = json.loads(body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                return self._json_resp(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
            if not isinstance(raw_data, dict):
                return self._json_resp(
                    HTTPStatus.BAD_REQUEST, {"error": "JSON payload must be an object."}
                )

            try:
                req = CalibrateRequest.model_validate(raw_data)
                baseline = self.billing_service.calibration_store.upsert(
                    account_id=req.account_id,
                    balance_usd=req.balance_usd,
                    calibrated_at=req.calibrated_at,
                    monthly_budget_usd=req.monthly_budget_usd,
                    warn_threshold_usd=req.warn_threshold_usd,
                    billing_url=req.billing_url,
                    note=req.note,
                )
            except (ValidationError, ValueError) as exc:
                return self._json_resp(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

            snap = self.billing_service.build_snapshot()
            return self._json_resp(
                HTTPStatus.OK,
                {"ok": True, "baseline": baseline.model_dump(), "snapshot": snap.model_dump()},
            )

        if verb == "DELETE":
            prefix = "/api/billing/calibrate/"
            if not path.startswith(prefix):
                return self._json_resp(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})
            account_id = unquote(path[len(prefix) :]).strip()
            if not account_id:
                return self._json_resp(HTTPStatus.BAD_REQUEST, {"error": "Missing account_id."})
            deleted = self.billing_service.calibration_store.delete(account_id)
            snap = self.billing_service.build_snapshot()
            return self._json_resp(
                HTTPStatus.OK,
                {"ok": True, "deleted": deleted, "snapshot": snap.model_dump()},
            )

        return self._json_resp(
            HTTPStatus.METHOD_NOT_ALLOWED, {"error": f"Method '{verb}' not allowed."}
        )


def _make_handler(app: DashboardApp) -> type[BaseHTTPRequestHandler]:
    class _DashboardHandler(BaseHTTPRequestHandler):
        server_version = f"AgenticSWEDashboard/{__version__}"

        def log_message(self, format: str, *args: Any) -> None:
            logger.debug("Dashboard HTTP: " + format, *args)

        def _dispatch(self, method: str) -> None:
            body = b""
            raw_len = self.headers.get("Content-Length")
            if raw_len is not None:
                try:
                    length = int(raw_len)
                except ValueError:
                    length = -1
                if length > 0:
                    body = self.rfile.read(min(length, _MAX_BODY_BYTES + 1))

            resp = app.handle(method, self.path, body)
            self.send_response(resp.status)
            self.send_header("Content-Type", resp.content_type)
            self.send_header("Content-Length", str(len(resp.body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(resp.body)

        def do_GET(self) -> None:
            self._dispatch("GET")

        def do_POST(self) -> None:
            self._dispatch("POST")

        def do_DELETE(self) -> None:
            self._dispatch("DELETE")

    return _DashboardHandler


class DashboardServer:
    """Managed threaded HTTP server for local dashboard hosting."""

    def __init__(
        self,
        billing_service: BillingService,
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
    ) -> None:
        self.billing_service = billing_service
        self.app = DashboardApp(billing_service)
        self.host = host
        handler_cls = _make_handler(self.app)
        self._httpd = ThreadingHTTPServer((host, port), handler_cls)
        self.port = int(self._httpd.server_address[1])
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start(self) -> Self:
        if self._thread is not None and self._thread.is_alive():
            return self
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.2},
            daemon=True,
            name="agentic-swe-dashboard",
        )
        self._thread.start()
        return self

    def serve_forever(self) -> None:
        self._httpd.serve_forever(poll_interval=0.2)

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    def __enter__(self) -> Self:
        return self.start()

    def __exit__(self, *_args: object) -> None:
        self.stop()


def create_dashboard_server(
    *,
    project_root: str | Path | None = None,
    models_yaml: str | Path | None = None,
    extra_scan_roots: list[Path] | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> DashboardServer:
    """Build a DashboardServer directly from AppConfig + models.yaml."""
    cfg = AppConfig.load(project_root=project_root, models_yaml=models_yaml)
    service = BillingService.from_app_config(cfg, extra_scan_roots=extra_scan_roots)
    return DashboardServer(service, host=host, port=port)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="agentic-swe-dashboard",
        description="Launch the local Agentic SWE Model Billing & Usage Visualization Dashboard.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--project-root", default=None, help="Path to Agentic SWE project root")
    parser.add_argument("--models-yaml", default=None, help="Path to custom models.yaml")
    parser.add_argument(
        "--scan-dir",
        action="append",
        default=[],
        help="Additional directory containing events.jsonl files (repeatable)",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        dest="open_browser",
        help="Open the dashboard automatically in your default browser",
    )
    args = parser.parse_args(argv)

    extra_roots = [Path(p).resolve() for p in args.scan_dir]
    srv = create_dashboard_server(
        project_root=args.project_root,
        models_yaml=args.models_yaml,
        extra_scan_roots=extra_roots or None,
        host=args.host,
        port=args.port,
    )
    print(f"Agentic SWE Billing Dashboard running at {srv.url} (Ctrl+C to stop)")
    if args.open_browser:
        webbrowser.open(srv.url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down dashboard...")
    finally:
        srv.stop()
