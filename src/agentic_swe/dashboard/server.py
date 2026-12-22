"""Phase 3 HTTP + SSE Cockpit Server for Mission Control, Steering, Billing, and Wiki.

Endpoints:
- GET    /                                    -> 3-Tab Agentic SWE Cockpit Web/Desktop UI
- GET    /api/health                          -> Health & version check
- GET    /api/billing/summary                 -> Tier-3 model balances, 14d chart & COST_TICKs
- POST   /api/billing/calibrate               -> Upsert manual balance baseline
- DELETE /api/billing/calibrate/{account_id}  -> Delete manual balance baseline
- GET    /api/cockpit/status                  -> Live ProjectState DAG + steering status
- POST   /api/runs/start                      -> Launch ParallelDAGPipeline from Cockpit UI
- POST   /api/steering                        -> Live PAUSE / RESUME / INJECT_HINT / ABORT
- POST   /api/approvals/plan                  -> Live approve/reject WAIT_FOR_APPROVAL
- POST   /api/approvals/amendment             -> Live approve/reject ContractAmendmentRequest
- POST   /api/approvals/dependency            -> Live approve/reject an undeclared package install
- POST   /api/models/usage                    -> Per-model manual use switch (auto/enabled/disabled)
- GET    /api/events/recent                   -> Recent pipeline events
- GET    /api/events/stream                   -> Server-Sent Events (SSE) live stream
- GET    /api/knowledge/snapshot              -> AST Repo Map + Wiki staleness + Preferences
- POST   /api/knowledge/preferences/resolve   -> Approve/reject user_preferences.md proposal
"""

from __future__ import annotations

import argparse
import json
import logging
import queue
import secrets
import threading
import time
import webbrowser
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Literal, Self
from urllib.parse import parse_qs, unquote, urlparse

from pydantic import BaseModel, Field, ValidationError

from agentic_swe import __version__
from agentic_swe.config import AppConfig, MCPAllowedRole, MCPTransport, ProviderType
from agentic_swe.core.billing import BillingService
from agentic_swe.core.state import TopologyMode
from agentic_swe.dashboard.run_manager import CockpitRuntime
from agentic_swe.knowledge.workspace_memory import WorkspaceConfirmationRequiredError
from agentic_swe.mcp.manager import ExternalClientId

logger = logging.getLogger(__name__)

_STATIC_DIR = Path(__file__).resolve().parent / "static"
_MAX_BODY_BYTES = 65_536
_STATIC_CONTENT_TYPES = {
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
}


def _load_static_assets(static_dir: Path) -> dict[str, tuple[str, bytes]]:
    """Read the Cockpit's CSS/JS files once, keyed by URL path (``/static/js/core.js``).

    Only files present at startup are served, so request paths never touch the filesystem.
    """
    assets: dict[str, tuple[str, bytes]] = {}
    if not static_dir.is_dir():
        return assets
    for f in sorted(static_dir.rglob("*")):
        ctype = _STATIC_CONTENT_TYPES.get(f.suffix.lower())
        if ctype and f.is_file():
            assets["/static/" + f.relative_to(static_dir).as_posix()] = (ctype, f.read_bytes())
    return assets


class CalibrateRequest(BaseModel):
    account_id: str = Field(..., min_length=1, max_length=120)
    balance_usd: float = Field(..., ge=0.0)
    calibrated_at: str | None = None
    monthly_budget_usd: float | None = Field(default=None, ge=0.0)
    warn_threshold_usd: float | None = Field(default=None, ge=0.0)
    billing_url: str | None = None
    note: str = Field(default="", max_length=300)


class StartRunRequest(BaseModel):
    goal: str = Field(..., min_length=1)
    workspace_root: str = Field(..., min_length=1)
    session_id: str | None = None
    topology_mode: TopologyMode = "auto"
    enable_parallel: bool = True
    enable_critic: bool = True
    require_approval: bool = False
    enable_librarian: bool = False
    read_only_audit: bool = False
    budget_usd: float | None = Field(default=None, gt=0.0)
    force_workspace: bool = False


class RetryNodeRequest(BaseModel):
    run_id: str = Field(..., min_length=1)
    node_id: str = Field(..., min_length=1)
    mode: Literal["repair", "verify"] = "repair"


class SteeringActionRequest(BaseModel):
    action: Literal["pause", "resume", "inject_hint", "abort"]
    hint: str = ""
    workspace_root: str | None = None
    run_id: str | None = None


class PlanApprovalRequest(BaseModel):
    decision: Literal["approved", "rejected"]
    note: str = ""


class AmendmentApprovalRequest(BaseModel):
    request_id: str = Field(..., min_length=1)
    decision: Literal["approved", "rejected"]
    note: str = ""


class DependencyApprovalRequest(BaseModel):
    request_id: str = Field(..., min_length=1)
    decision: Literal["approved", "rejected"]
    note: str = ""


class ModelUsageRequest(BaseModel):
    alias: str = Field(..., min_length=1)
    mode: Literal["auto", "enabled", "disabled"]
    clear_suspension: bool = False


class UpdateBudgetRequest(BaseModel):
    budget_usd: float | None = Field(default=None, gt=0.0, le=5000.0)
    add_usd: float | None = Field(default=None, gt=0.0, le=5000.0)
    workspace_root: str | None = None
    run_id: str | None = None
    request_id: str | None = None


class BudgetApprovalRequest(BaseModel):
    workspace_root: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    request_id: str = Field(min_length=1)
    approved: bool
    add_usd: float = Field(default=0.0, ge=0.0, le=5000.0)
    note: str = ""


class PreferenceResolveRequest(BaseModel):
    proposal_id: str = Field(..., min_length=1)
    approved: bool


class RegisterModelSlotRequest(BaseModel):
    alias: str = Field(..., min_length=1, max_length=80)
    provider: ProviderType
    model_id: str = Field(..., min_length=1, max_length=160)
    api_key_env: str = ""
    base_url: str | None = None
    billing_url: str | None = None
    assign_role: str | None = None
    station_title: str = ""
    station_subtitle: str = ""
    input_price: float = Field(default=0.0, ge=0.0)
    output_price: float = Field(default=0.0, ge=0.0)
    persist: bool = False
    append_seat: bool = False


class AssignRoleModelRequest(BaseModel):
    role: str = Field(..., min_length=1)
    model_alias: str = Field(..., min_length=1)
    fallbacks: list[str] | None = None
    persist: bool = False
    station_id: str | None = None


class AddRoleSeatRequest(BaseModel):
    role: str = Field(..., min_length=1)
    model_alias: str = Field(..., min_length=1)
    title: str = ""


class RemoveRoleSeatRequest(BaseModel):
    station_id: str = Field(..., min_length=1)


class BatchAssignRolesRequest(BaseModel):
    assignments: dict[str, dict[str, Any]]
    persist: bool = False


class SwapRolesRequest(BaseModel):
    role_a: str = "architect"
    role_b: str = "critic"
    persist: bool = True


class WorkspacePickRequest(BaseModel):
    initial_dir: str | None = None


class WorkspaceSelectRequest(BaseModel):
    workspace_root: str = Field(..., min_length=1)
    remove_previous: str | None = None
    session_id: str | None = None


class SessionCreateRequest(BaseModel):
    workspace_root: str | None = None
    title: str = Field(default="新会话", max_length=80)


class SessionSelectRequest(BaseModel):
    workspace_root: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1, max_length=80)


class SessionRenameRequest(BaseModel):
    workspace_root: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1, max_length=80)
    title: str = Field(..., min_length=1, max_length=80)


class SessionDeleteRequest(BaseModel):
    workspace_root: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1, max_length=80)


class ConfigureCLIWorkerRequest(BaseModel):
    seat_id: str = Field(..., min_length=1, max_length=60)
    enabled: bool | None = None
    window_limit: int | None = Field(default=None, ge=1, le=5000)
    window_hours: float | None = Field(default=None, gt=0.1, le=168.0)
    binary_override: str | None = None
    clear_cooldown: bool = False
    reset_usage: bool = False
    trigger_cooldown_sec: int | None = Field(default=None, ge=0, le=21600)
    cooldown_reason: str = ""


class SetCLIRoutingModeRequest(BaseModel):
    routing_mode: Literal["cli_first", "api_first"]


class RefreshHudRequest(BaseModel):
    include_agy: bool = False


class UpdateGlobalSettingsRequest(BaseModel):
    ui_language: str | None = Field(default=None, max_length=24)
    enforce_chinese_ui_descriptions: bool | None = None
    allow_english_llm_reasoning: bool | None = None
    allow_english_error_messages: bool | None = None
    custom_global_instructions: str | None = Field(default=None, max_length=8000)
    reset: bool = False


class UpsertMCPServerRequest(BaseModel):
    alias: str = Field(..., min_length=1, max_length=32)
    previous_alias: str | None = Field(default=None, max_length=32)
    transport: MCPTransport = "stdio"
    enabled: bool = True
    command: str = ""
    args: list[str] = Field(default_factory=list)
    cwd: str | None = None
    url: str | None = None
    env_updates: dict[str, str] = Field(default_factory=dict)
    remove_env_keys: list[str] = Field(default_factory=list)
    replace_env: bool = False
    env_allowlist: list[str] = Field(default_factory=list)
    headers_env: dict[str, str] = Field(default_factory=dict)
    allowed_roles: list[MCPAllowedRole] | None = None
    tool_allowlist: list[str] = Field(default_factory=list)
    tool_denylist: list[str] = Field(default_factory=list)
    timeout_sec: float = Field(default=30.0, gt=0.0, le=300.0)


class ToggleMCPServerRequest(BaseModel):
    alias: str = Field(..., min_length=1, max_length=32)
    enabled: bool


class DeleteMCPServerRequest(BaseModel):
    alias: str = Field(..., min_length=1, max_length=32)


class ImportMCPServersRequest(BaseModel):
    raw_json: str = Field(..., min_length=2, max_length=32_000)
    default_roles: list[MCPAllowedRole] | None = None
    fallback_alias: str = Field(default="imported-mcp", max_length=32)
    overwrite: bool = True


class ProbeMCPServerRequest(BaseModel):
    alias: str | None = Field(default=None, max_length=32)
    draft: dict[str, Any] | None = None
    timeout_sec: float = Field(default=12.0, gt=0.0, le=25.0)


class ConfigureMCPClientRequest(BaseModel):
    client_id: ExternalClientId
    action: Literal["install", "remove"] = "install"
    bind_workspace: bool = False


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
    """Transport-agnostic HTTP router backing both local ThreadingHTTPServer and tests."""

    def __init__(
        self,
        billing_service: BillingService,
        *,
        runtime: CockpitRuntime | None = None,
        html_bytes: bytes | None = None,
        auth_token: str | None = None,
    ) -> None:
        self.billing_service = billing_service
        self.runtime = runtime
        self.auth_token = auth_token.strip() if auth_token else None
        raw_html = (
            html_bytes if html_bytes is not None else (_STATIC_DIR / "index.html").read_bytes()
        )
        if self.auth_token:
            meta_tag = f'<meta name="cockpit-token" content="{self.auth_token}">\n</head>'.encode()
            if b"</head>" in raw_html:
                raw_html = raw_html.replace(b"</head>", meta_tag, 1)
        self._html_bytes = raw_html
        self._static_assets = _load_static_assets(_STATIC_DIR)
        self._mcp_server: Any = None

    def _build_enriched_billing(
        self,
        *,
        daily_window_days: int = 14,
        recent_limit: int = 30,
    ) -> dict[str, Any]:
        if self.runtime is not None:
            hud_snap = self.runtime.get_hud_snapshot()
            snap = self.billing_service.build_snapshot(
                daily_window_days=daily_window_days,
                recent_limit=recent_limit,
                live_balances=hud_snap.live_balances,
                hud_payload=hud_snap.model_dump(),
            )
            return snap.model_dump()
        return self.billing_service.build_snapshot(
            daily_window_days=daily_window_days,
            recent_limit=recent_limit,
        ).model_dump()

    def _get_mcp_server(self) -> Any:
        if self._mcp_server is None and self.runtime is not None:
            from agentic_swe.mcp.server import AgenticSWEMCPServer
            from agentic_swe.mcp.workbench import MCPWorkbenchService

            wb = MCPWorkbenchService(
                self.runtime.app_config,
                live_runtime=self.runtime,
                probe_cockpit=False,
            )
            self._mcp_server = AgenticSWEMCPServer(wb)
        return self._mcp_server

    def _is_authorized(self, headers: dict[str, str] | None) -> bool:
        if not self.auth_token:
            return True
        if not headers:
            return False
        norm = {k.lower(): v for k, v in headers.items()}
        tok = (norm.get("x-cockpit-token") or "").strip()
        if not tok:
            auth = (norm.get("authorization") or "").strip()
            if auth.lower().startswith("bearer "):
                tok = auth[7:].strip()
        return bool(tok) and secrets.compare_digest(tok, self.auth_token)

    @staticmethod
    def _json_resp(status: int, payload: dict[str, Any]) -> DashboardResponse:
        return DashboardResponse(
            status=int(status),
            content_type="application/json; charset=utf-8",
            body=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        )

    def _parse_json_obj(
        self, body: bytes
    ) -> tuple[dict[str, Any] | None, DashboardResponse | None]:
        if not body or len(body) > _MAX_BODY_BYTES:
            return None, self._json_resp(
                HTTPStatus.BAD_REQUEST,
                {"error": f"Request body size must be between 1 and {_MAX_BODY_BYTES} bytes."},
            )
        try:
            raw_data = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return None, self._json_resp(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
        if not isinstance(raw_data, dict):
            return None, self._json_resp(
                HTTPStatus.BAD_REQUEST, {"error": "JSON payload must be an object."}
            )
        return raw_data, None

    def handle(
        self,
        method: str,
        raw_path: str,
        body: bytes = b"",
        *,
        headers: dict[str, str] | None = None,
    ) -> DashboardResponse:
        """Route a single HTTP request and return a DashboardResponse."""
        verb = method.upper()
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        qs = parse_qs(parsed.query)

        if verb in ("POST", "PUT", "PATCH", "DELETE") and not self._is_authorized(headers):
            return self._json_resp(
                HTTPStatus.UNAUTHORIZED,
                {"error": "Unauthorized: missing or invalid X-Cockpit-Token."},
            )

        if verb == "GET":
            if path in ("/", "/index.html"):
                return DashboardResponse(
                    status=int(HTTPStatus.OK),
                    content_type="text/html; charset=utf-8",
                    body=self._html_bytes,
                )
            if path.startswith("/static/"):
                asset = self._static_assets.get(path)
                if asset is None:
                    return self._json_resp(HTTPStatus.NOT_FOUND, {"error": "Not found."})
                return DashboardResponse(
                    status=int(HTTPStatus.OK), content_type=asset[0], body=asset[1]
                )
            if path == "/api/health":
                return self._json_resp(HTTPStatus.OK, {"ok": True, "version": __version__})
            if path == "/api/billing/summary":
                try:
                    days = max(1, min(90, int(qs.get("days", ["14"])[0])))
                    limit = max(1, min(200, int(qs.get("limit", ["30"])[0])))
                except ValueError:
                    return self._json_resp(
                        HTTPStatus.BAD_REQUEST, {"error": "Invalid query parameters."}
                    )
                return self._json_resp(
                    HTTPStatus.OK,
                    self._build_enriched_billing(daily_window_days=days, recent_limit=limit),
                )

            if path == "/api/hud/summary":
                if self.runtime is None:
                    return self._json_resp(
                        HTTPStatus.SERVICE_UNAVAILABLE,
                        {"error": "Cockpit runtime not configured."},
                    )
                return self._json_resp(HTTPStatus.OK, self.runtime.get_hud_snapshot().model_dump())

            if path == "/api/cockpit/status":
                if self.runtime is None:
                    return self._json_resp(
                        HTTPStatus.OK,
                        {
                            "running": False,
                            "active_run_id": None,
                            "workspace_root": "",
                            "steering": {"paused": False, "aborted": False, "queued_hints": []},
                            "state": None,
                        },
                    )
                return self._json_resp(HTTPStatus.OK, self.runtime.cockpit_status())

            if path == "/api/cockpit/roster":
                if self.runtime is None:
                    return self._json_resp(
                        HTTPStatus.SERVICE_UNAVAILABLE,
                        {"error": "Cockpit runtime not configured."},
                    )
                return self._json_resp(HTTPStatus.OK, self.runtime.get_roster())

            if path == "/api/cli_workers/status":
                if self.runtime is None:
                    return self._json_resp(
                        HTTPStatus.SERVICE_UNAVAILABLE,
                        {"error": "Cockpit runtime not configured."},
                    )
                return self._json_resp(HTTPStatus.OK, self.runtime.get_cli_workers_status())

            if path == "/api/settings/global":
                if self.runtime is None:
                    return self._json_resp(
                        HTTPStatus.SERVICE_UNAVAILABLE,
                        {"error": "Cockpit runtime not configured."},
                    )
                return self._json_resp(HTTPStatus.OK, self.runtime.get_global_settings())

            if path == "/api/workspace/browse":
                if self.runtime is None:
                    return self._json_resp(
                        HTTPStatus.SERVICE_UNAVAILABLE,
                        {"error": "Cockpit runtime not configured."},
                    )
                target = qs.get("path", [None])[0]
                return self._json_resp(HTTPStatus.OK, self.runtime.browse_directories(target))

            if path == "/api/workspace/inspect":
                if self.runtime is None:
                    return self._json_resp(
                        HTTPStatus.SERVICE_UNAVAILABLE,
                        {"error": "Cockpit runtime not configured."},
                    )
                target = qs.get("path", [None])[0]
                try:
                    return self._json_resp(HTTPStatus.OK, self.runtime.inspect_workspace(target))
                except PermissionError as exc:
                    return self._json_resp(HTTPStatus.FORBIDDEN, {"error": str(exc)})
                except ValueError as exc:
                    return self._json_resp(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

            if path == "/api/sessions":
                if self.runtime is None:
                    return self._json_resp(
                        HTTPStatus.SERVICE_UNAVAILABLE,
                        {"error": "Cockpit runtime not configured."},
                    )
                ws = qs.get("workspace", [None])[0]
                try:
                    return self._json_resp(HTTPStatus.OK, self.runtime.list_workspace_sessions(ws))
                except PermissionError as exc:
                    return self._json_resp(HTTPStatus.FORBIDDEN, {"error": str(exc)})
                except ValueError as exc:
                    return self._json_resp(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

            if path == "/api/events/recent":
                try:
                    limit = max(1, min(300, int(qs.get("limit", ["80"])[0])))
                except ValueError:
                    limit = 80
                events = self.runtime.recent_events(limit=limit) if self.runtime is not None else []
                return self._json_resp(HTTPStatus.OK, {"events": events})

            if path == "/api/knowledge/snapshot":
                if self.runtime is None:
                    return self._json_resp(
                        HTTPStatus.SERVICE_UNAVAILABLE,
                        {"error": "Cockpit runtime not configured."},
                    )
                ws = qs.get("workspace", [None])[0]
                return self._json_resp(
                    HTTPStatus.OK, self.runtime.knowledge_snapshot(workspace_root=ws)
                )

            if path == "/api/mcp/status":
                if self.runtime is None:
                    return self._json_resp(
                        HTTPStatus.SERVICE_UNAVAILABLE,
                        {"error": "Cockpit runtime not configured."},
                    )
                bind_ws = qs.get("bind_workspace", ["0"])[0] in ("1", "true", "yes")
                return self._json_resp(
                    HTTPStatus.OK,
                    self.runtime.mcp_status(bind_workspace_preview=bind_ws),
                )

            return self._json_resp(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})

        if verb == "POST":
            raw_data, err_resp = self._parse_json_obj(body)
            if err_resp is not None or raw_data is None:
                return err_resp or self._json_resp(
                    HTTPStatus.BAD_REQUEST, {"error": "Bad request."}
                )

            if path == "/api/billing/calibrate":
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
                return self._json_resp(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "baseline": baseline.model_dump(),
                        "snapshot": self._build_enriched_billing(),
                    },
                )

            if self.runtime is None and path in (
                "/api/hud/refresh",
                "/api/runs/start",
                "/api/runs/retry-node",
                "/api/runs/reset",
                "/api/runs/budget",
                "/api/steering",
                "/api/approvals/plan",
                "/api/approvals/amendment",
                "/api/approvals/dependency",
                "/api/models/usage",
                "/api/approvals/budget",
                "/api/knowledge/preferences/resolve",
                "/api/cockpit/roster/register",
                "/api/cockpit/roster/assign",
                "/api/cockpit/roster/assign_batch",
                "/api/cockpit/roster/seat/add",
                "/api/cockpit/roster/seat/remove",
                "/api/cli_workers/configure",
                "/api/cli_workers/mode",
                "/api/settings/global",
                "/api/workspace/pick",
                "/api/workspace/select",
                "/api/sessions/create",
                "/api/sessions/select",
                "/api/sessions/rename",
                "/api/sessions/delete",
                "/api/mcp/servers/upsert",
                "/api/mcp/servers/toggle",
                "/api/mcp/servers/delete",
                "/api/mcp/servers/import",
                "/api/mcp/servers/probe",
                "/api/mcp/clients/configure",
                "/api/mcp/self_test",
                "/mcp",
            ):
                return self._json_resp(
                    HTTPStatus.SERVICE_UNAVAILABLE, {"error": "Cockpit runtime not configured."}
                )

            if path == "/mcp" and self.runtime is not None:
                mcp_srv = self._get_mcp_server()
                mcp_reply = mcp_srv.handle_message(raw_data)
                if mcp_reply is None:
                    return DashboardResponse(
                        status=int(HTTPStatus.ACCEPTED),
                        content_type="application/json; charset=utf-8",
                        body=b"",
                    )
                return self._json_resp(HTTPStatus.OK, mcp_reply)

            if path == "/api/hud/refresh" and self.runtime is not None:
                try:
                    req = RefreshHudRequest.model_validate(raw_data)
                except ValidationError as exc:
                    return self._json_resp(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                hud_snap = self.runtime.refresh_hud(include_agy=req.include_agy)
                billing_snap = self.billing_service.build_snapshot(
                    live_balances=hud_snap.live_balances,
                    hud_payload=hud_snap.model_dump(),
                )
                return self._json_resp(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "hud": hud_snap.model_dump(),
                        "billing": billing_snap.model_dump(),
                        "cli_workers": self.runtime.cli_workers.build_status_snapshot(),
                    },
                )

            if path == "/api/cli_workers/mode" and self.runtime is not None:
                try:
                    req = SetCLIRoutingModeRequest.model_validate(raw_data)
                    res = self.runtime.set_cli_routing_mode(req.routing_mode)
                    return self._json_resp(HTTPStatus.OK, res)
                except (ValidationError, ValueError) as exc:
                    return self._json_resp(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

            if path == "/api/settings/global" and self.runtime is not None:
                try:
                    req = UpdateGlobalSettingsRequest.model_validate(raw_data)
                    if req.reset:
                        res = self.runtime.reset_global_settings()
                    else:
                        res = self.runtime.update_global_settings(
                            ui_language=req.ui_language,
                            enforce_chinese_ui_descriptions=req.enforce_chinese_ui_descriptions,
                            allow_english_llm_reasoning=req.allow_english_llm_reasoning,
                            allow_english_error_messages=req.allow_english_error_messages,
                            custom_global_instructions=req.custom_global_instructions,
                        )
                    return self._json_resp(HTTPStatus.OK, res)
                except (ValidationError, ValueError) as exc:
                    return self._json_resp(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

            if path == "/api/cli_workers/configure" and self.runtime is not None:
                try:
                    req = ConfigureCLIWorkerRequest.model_validate(raw_data)
                    res = self.runtime.configure_cli_worker(
                        seat_id=req.seat_id,
                        enabled=req.enabled,
                        window_limit=req.window_limit,
                        window_hours=req.window_hours,
                        binary_override=req.binary_override,
                        clear_cooldown=req.clear_cooldown,
                        reset_usage=req.reset_usage,
                        trigger_cooldown_sec=req.trigger_cooldown_sec,
                        cooldown_reason=req.cooldown_reason,
                    )
                    return self._json_resp(HTTPStatus.OK, res)
                except (ValidationError, ValueError) as exc:
                    return self._json_resp(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

            if path == "/api/workspace/pick" and self.runtime is not None:
                try:
                    req = WorkspacePickRequest.model_validate(raw_data)
                    return self._json_resp(
                        HTTPStatus.OK, self.runtime.pick_workspace_folder(req.initial_dir)
                    )
                except PermissionError as exc:
                    return self._json_resp(HTTPStatus.FORBIDDEN, {"error": str(exc)})
                except (ValidationError, ValueError, RuntimeError) as exc:
                    return self._json_resp(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

            if path == "/api/workspace/select" and self.runtime is not None:
                try:
                    req = WorkspaceSelectRequest.model_validate(raw_data)
                    return self._json_resp(
                        HTTPStatus.OK,
                        self.runtime.select_workspace(
                            req.workspace_root,
                            remove_previous=req.remove_previous,
                            session_id=req.session_id,
                        ),
                    )
                except PermissionError as exc:
                    return self._json_resp(HTTPStatus.FORBIDDEN, {"error": str(exc)})
                except RuntimeError as exc:
                    return self._json_resp(HTTPStatus.CONFLICT, {"error": str(exc)})
                except (ValidationError, ValueError, KeyError) as exc:
                    return self._json_resp(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

            if path == "/api/sessions/create" and self.runtime is not None:
                try:
                    req = SessionCreateRequest.model_validate(raw_data)
                    return self._json_resp(
                        HTTPStatus.OK,
                        self.runtime.create_session(req.workspace_root, title=req.title),
                    )
                except PermissionError as exc:
                    return self._json_resp(HTTPStatus.FORBIDDEN, {"error": str(exc)})
                except RuntimeError as exc:
                    return self._json_resp(HTTPStatus.CONFLICT, {"error": str(exc)})
                except (ValidationError, ValueError) as exc:
                    return self._json_resp(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

            if path == "/api/sessions/select" and self.runtime is not None:
                try:
                    req = SessionSelectRequest.model_validate(raw_data)
                    return self._json_resp(
                        HTTPStatus.OK,
                        self.runtime.select_session(req.workspace_root, req.session_id),
                    )
                except PermissionError as exc:
                    return self._json_resp(HTTPStatus.FORBIDDEN, {"error": str(exc)})
                except RuntimeError as exc:
                    return self._json_resp(HTTPStatus.CONFLICT, {"error": str(exc)})
                except KeyError as exc:
                    return self._json_resp(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                except (ValidationError, ValueError) as exc:
                    return self._json_resp(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

            if path == "/api/sessions/rename" and self.runtime is not None:
                try:
                    req = SessionRenameRequest.model_validate(raw_data)
                    return self._json_resp(
                        HTTPStatus.OK,
                        self.runtime.rename_session(req.workspace_root, req.session_id, req.title),
                    )
                except PermissionError as exc:
                    return self._json_resp(HTTPStatus.FORBIDDEN, {"error": str(exc)})
                except KeyError as exc:
                    return self._json_resp(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                except (ValidationError, ValueError) as exc:
                    return self._json_resp(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

            if path == "/api/sessions/delete" and self.runtime is not None:
                try:
                    req = SessionDeleteRequest.model_validate(raw_data)
                    return self._json_resp(
                        HTTPStatus.OK,
                        self.runtime.delete_session(req.workspace_root, req.session_id),
                    )
                except PermissionError as exc:
                    return self._json_resp(HTTPStatus.FORBIDDEN, {"error": str(exc)})
                except RuntimeError as exc:
                    return self._json_resp(HTTPStatus.CONFLICT, {"error": str(exc)})
                except KeyError as exc:
                    return self._json_resp(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                except (ValidationError, ValueError) as exc:
                    return self._json_resp(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

            if path == "/api/cockpit/roster/register" and self.runtime is not None:
                try:
                    req = RegisterModelSlotRequest.model_validate(raw_data)
                    res = self.runtime.register_model_slot(
                        alias=req.alias,
                        provider=req.provider,
                        model_id=req.model_id,
                        api_key_env=req.api_key_env,
                        base_url=req.base_url,
                        billing_url=req.billing_url,
                        assign_role=req.assign_role,
                        station_title=req.station_title,
                        station_subtitle=req.station_subtitle,
                        input_price=req.input_price,
                        output_price=req.output_price,
                        persist=req.persist,
                        append_seat=req.append_seat,
                    )
                    return self._json_resp(HTTPStatus.OK, res)
                except (ValidationError, ValueError) as exc:
                    return self._json_resp(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

            if path == "/api/cockpit/roster/assign" and self.runtime is not None:
                try:
                    req = AssignRoleModelRequest.model_validate(raw_data)
                    res = self.runtime.assign_role_model(
                        role=req.role,
                        model_alias=req.model_alias,
                        fallbacks=req.fallbacks,
                        persist=req.persist,
                        station_id=req.station_id,
                    )
                    return self._json_resp(HTTPStatus.OK, res)
                except (ValidationError, ValueError) as exc:
                    return self._json_resp(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

            if path == "/api/cockpit/roster/seat/add" and self.runtime is not None:
                try:
                    req = AddRoleSeatRequest.model_validate(raw_data)
                    res = self.runtime.add_role_seat(
                        role=req.role, model_alias=req.model_alias, title=req.title
                    )
                    return self._json_resp(HTTPStatus.OK, res)
                except (ValidationError, ValueError) as exc:
                    return self._json_resp(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

            if path == "/api/cockpit/roster/seat/remove" and self.runtime is not None:
                try:
                    req = RemoveRoleSeatRequest.model_validate(raw_data)
                    res = self.runtime.remove_role_seat(station_id=req.station_id)
                    return self._json_resp(HTTPStatus.OK, res)
                except (ValidationError, ValueError) as exc:
                    return self._json_resp(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

            if path == "/api/cockpit/roster/assign_batch" and self.runtime is not None:
                try:
                    req = BatchAssignRolesRequest.model_validate(raw_data)
                    res = self.runtime.assign_roles_batch(
                        assignments=req.assignments, persist=req.persist
                    )
                    return self._json_resp(HTTPStatus.OK, res)
                except (ValidationError, ValueError) as exc:
                    return self._json_resp(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

            if path == "/api/cockpit/roster/swap" and self.runtime is not None:
                try:
                    req = SwapRolesRequest.model_validate(raw_data)
                    res = self.runtime.swap_role_models(
                        role_a=req.role_a, role_b=req.role_b, persist=req.persist
                    )
                    return self._json_resp(HTTPStatus.OK, res)
                except (ValidationError, ValueError) as exc:
                    return self._json_resp(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

            if path == "/api/runs/start" and self.runtime is not None:
                try:
                    req = StartRunRequest.model_validate(raw_data)
                    info = self.runtime.start_run(
                        goal=req.goal,
                        workspace_root=req.workspace_root,
                        session_id=req.session_id,
                        topology_mode=req.topology_mode,
                        enable_parallel=req.enable_parallel,
                        enable_critic=req.enable_critic,
                        require_approval=req.require_approval,
                        enable_librarian=req.enable_librarian,
                        read_only_audit=req.read_only_audit,
                        budget_usd=req.budget_usd,
                        force_workspace=req.force_workspace,
                    )
                    return self._json_resp(HTTPStatus.OK, info)
                except WorkspaceConfirmationRequiredError as exc:
                    return self._json_resp(
                        HTTPStatus.CONFLICT,
                        {
                            "ok": False,
                            "code": "WORKSPACE_CONFIRMATION_REQUIRED",
                            "error": exc.inspection.message,
                            "workspace_inspection": exc.inspection.model_dump(),
                        },
                    )
                except PermissionError as exc:
                    return self._json_resp(HTTPStatus.FORBIDDEN, {"error": str(exc)})
                except (ValidationError, ValueError) as exc:
                    return self._json_resp(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                except RuntimeError as exc:
                    return self._json_resp(HTTPStatus.CONFLICT, {"error": str(exc)})

            if path == "/api/runs/retry-node" and self.runtime is not None:
                try:
                    req = RetryNodeRequest.model_validate(raw_data)
                    return self._json_resp(
                        HTTPStatus.OK,
                        self.runtime.retry_node(
                            run_id=req.run_id, node_id=req.node_id, mode=req.mode
                        ),
                    )
                except PermissionError as exc:
                    return self._json_resp(HTTPStatus.FORBIDDEN, {"error": str(exc)})
                except (ValidationError, ValueError) as exc:
                    return self._json_resp(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                except RuntimeError as exc:
                    return self._json_resp(HTTPStatus.CONFLICT, {"error": str(exc)})

            if path == "/api/runs/reset" and self.runtime is not None:
                reason = str(raw_data.get("reason") or "Reset from Cockpit UI.").strip()
                try:
                    res = self.runtime.reset_workspace_state(reason=reason)
                except RuntimeError as exc:
                    return self._json_resp(HTTPStatus.CONFLICT, {"error": str(exc)})
                return self._json_resp(HTTPStatus.OK, res)

            if path == "/api/runs/budget" and self.runtime is not None:
                try:
                    req = UpdateBudgetRequest.model_validate(raw_data)
                    res = self.runtime.update_budget(**req.model_dump())
                    return self._json_resp(HTTPStatus.OK, res)
                except (ValidationError, ValueError) as exc:
                    return self._json_resp(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

            if path == "/api/steering" and self.runtime is not None:
                try:
                    req = SteeringActionRequest.model_validate(raw_data)
                    res = self.runtime.apply_steering(
                        req.action, req.hint, workspace_root=req.workspace_root, run_id=req.run_id
                    )
                    return self._json_resp(HTTPStatus.OK, res)
                except (ValidationError, ValueError) as exc:
                    return self._json_resp(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

            if path == "/api/approvals/plan" and self.runtime is not None:
                try:
                    req = PlanApprovalRequest.model_validate(raw_data)
                    res = self.runtime.submit_plan_approval(req.decision, req.note)
                    return self._json_resp(HTTPStatus.OK, res)
                except (ValidationError, ValueError) as exc:
                    return self._json_resp(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

            if path == "/api/approvals/amendment" and self.runtime is not None:
                try:
                    req = AmendmentApprovalRequest.model_validate(raw_data)
                    res = self.runtime.submit_amendment_approval(
                        req.request_id, req.decision, req.note
                    )
                    return self._json_resp(HTTPStatus.OK, res)
                except (ValidationError, ValueError) as exc:
                    return self._json_resp(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

            if path == "/api/approvals/dependency" and self.runtime is not None:
                try:
                    req = DependencyApprovalRequest.model_validate(raw_data)
                    res = self.runtime.submit_dependency_approval(
                        req.request_id, req.decision, req.note
                    )
                    return self._json_resp(HTTPStatus.OK, res)
                except (ValidationError, ValueError) as exc:
                    return self._json_resp(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

            if path == "/api/models/usage" and self.runtime is not None:
                try:
                    req = ModelUsageRequest.model_validate(raw_data)
                    res = self.runtime.set_model_usage(
                        req.alias, req.mode, clear_suspension=req.clear_suspension
                    )
                    return self._json_resp(HTTPStatus.OK, res)
                except (ValidationError, ValueError) as exc:
                    return self._json_resp(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

            if path == "/api/approvals/budget" and self.runtime is not None:
                try:
                    req = BudgetApprovalRequest.model_validate(raw_data)
                    res = self.runtime.submit_budget_approval(**req.model_dump())
                    return self._json_resp(HTTPStatus.OK, res)
                except (ValidationError, ValueError) as exc:
                    return self._json_resp(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

            if path == "/api/knowledge/preferences/resolve" and self.runtime is not None:
                try:
                    req = PreferenceResolveRequest.model_validate(raw_data)
                    res = self.runtime.resolve_preference(req.proposal_id, approved=req.approved)
                    return self._json_resp(HTTPStatus.OK, res)
                except (ValidationError, ValueError, KeyError) as exc:
                    return self._json_resp(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

            if path == "/api/mcp/servers/upsert" and self.runtime is not None:
                try:
                    req = UpsertMCPServerRequest.model_validate(raw_data)
                    res = self.runtime.upsert_mcp_server(
                        alias=req.alias,
                        previous_alias=req.previous_alias,
                        transport=req.transport,
                        enabled=req.enabled,
                        command=req.command,
                        args=req.args,
                        cwd=req.cwd,
                        url=req.url,
                        env_updates=req.env_updates,
                        remove_env_keys=req.remove_env_keys,
                        replace_env=req.replace_env,
                        env_allowlist=req.env_allowlist,
                        headers_env=req.headers_env,
                        allowed_roles=req.allowed_roles,
                        tool_allowlist=req.tool_allowlist,
                        tool_denylist=req.tool_denylist,
                        timeout_sec=req.timeout_sec,
                    )
                    return self._json_resp(HTTPStatus.OK, res)
                except (ValidationError, ValueError) as exc:
                    return self._json_resp(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

            if path == "/api/mcp/servers/toggle" and self.runtime is not None:
                try:
                    req = ToggleMCPServerRequest.model_validate(raw_data)
                    res = self.runtime.toggle_mcp_server(req.alias, req.enabled)
                    return self._json_resp(HTTPStatus.OK, res)
                except KeyError as exc:
                    return self._json_resp(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                except (ValidationError, ValueError) as exc:
                    return self._json_resp(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

            if path == "/api/mcp/servers/delete" and self.runtime is not None:
                try:
                    req = DeleteMCPServerRequest.model_validate(raw_data)
                    res = self.runtime.delete_mcp_server(req.alias)
                    return self._json_resp(HTTPStatus.OK, res)
                except KeyError as exc:
                    return self._json_resp(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                except (ValidationError, ValueError) as exc:
                    return self._json_resp(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

            if path == "/api/mcp/servers/import" and self.runtime is not None:
                try:
                    req = ImportMCPServersRequest.model_validate(raw_data)
                    res = self.runtime.import_mcp_servers_json(
                        req.raw_json,
                        default_roles=req.default_roles,
                        fallback_alias=req.fallback_alias,
                        overwrite=req.overwrite,
                    )
                    return self._json_resp(HTTPStatus.OK, res)
                except (ValidationError, ValueError, TypeError) as exc:
                    return self._json_resp(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

            if path == "/api/mcp/servers/probe" and self.runtime is not None:
                try:
                    req = ProbeMCPServerRequest.model_validate(raw_data)
                    res = self.runtime.probe_mcp_server(
                        alias=req.alias,
                        draft=req.draft,
                        timeout_sec=req.timeout_sec,
                    )
                    return self._json_resp(HTTPStatus.OK, res)
                except KeyError as exc:
                    return self._json_resp(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                except (ValidationError, ValueError, TypeError) as exc:
                    return self._json_resp(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

            if path == "/api/mcp/clients/configure" and self.runtime is not None:
                try:
                    req = ConfigureMCPClientRequest.model_validate(raw_data)
                    res = self.runtime.configure_external_mcp_client(
                        req.client_id,
                        action=req.action,
                        bind_workspace=req.bind_workspace,
                    )
                    return self._json_resp(HTTPStatus.OK, res)
                except (ValidationError, ValueError, TypeError) as exc:
                    return self._json_resp(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

            if path == "/api/mcp/self_test" and self.runtime is not None:
                return self._json_resp(HTTPStatus.OK, self.runtime.self_test_mcp_server())

            return self._json_resp(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})

        if verb == "DELETE":
            prefix = "/api/billing/calibrate/"
            if not path.startswith(prefix):
                return self._json_resp(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})
            account_id = unquote(path[len(prefix) :]).strip()
            if not account_id:
                return self._json_resp(HTTPStatus.BAD_REQUEST, {"error": "Missing account_id."})
            deleted = self.billing_service.calibration_store.delete(account_id)
            return self._json_resp(
                HTTPStatus.OK,
                {
                    "ok": True,
                    "deleted": deleted,
                    "snapshot": self._build_enriched_billing(),
                },
            )

        return self._json_resp(
            HTTPStatus.METHOD_NOT_ALLOWED, {"error": f"Method '{verb}' not allowed."}
        )


def _make_handler(
    app: DashboardApp,
    stop_event: threading.Event,
    activity_hooks: dict[str, Any] | None = None,
) -> type[BaseHTTPRequestHandler]:
    on_request = activity_hooks.get("on_request") if activity_hooks else None
    on_sse_open = activity_hooks.get("on_sse_open") if activity_hooks else None
    on_sse_close = activity_hooks.get("on_sse_close") if activity_hooks else None

    class _DashboardHandler(BaseHTTPRequestHandler):
        server_version = f"AgenticSWECockpit/{__version__}"

        def log_message(self, format: str, *args: Any) -> None:
            logger.debug("Dashboard HTTP: " + format, *args)

        def _handle_sse_stream(self) -> None:
            if app.runtime is None:
                self.send_response(HTTPStatus.SERVICE_UNAVAILABLE)
                self.end_headers()
                return

            if on_sse_open is not None:
                on_sse_open()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()

            sub_q, unsub = app.runtime.subscribe_sse()
            try:
                self.wfile.write(b": connected\n\n")
                self.wfile.flush()
                while not stop_event.is_set():
                    try:
                        ev = sub_q.get(timeout=5.0)
                        payload = json.dumps(ev.model_dump(), ensure_ascii=False)
                        self.wfile.write(f"data: {payload}\n\n".encode())
                        self.wfile.flush()
                        if on_request is not None:
                            on_request()
                    except queue.Empty:
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                        if on_request is not None:
                            on_request()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                unsub()
                if on_sse_close is not None:
                    on_sse_close()

        def _dispatch(self, method: str) -> None:
            if on_request is not None:
                on_request()
            if method == "GET" and urlparse(self.path).path.rstrip("/") == "/api/events/stream":
                self._handle_sse_stream()
                return

            body = b""
            raw_len = self.headers.get("Content-Length")
            if raw_len is not None:
                try:
                    length = int(raw_len)
                except ValueError:
                    length = -1
                if length > 0:
                    body = self.rfile.read(min(length, _MAX_BODY_BYTES + 1))

            req_headers = {k.lower(): v for k, v in self.headers.items()}
            resp = app.handle(method, self.path, body, headers=req_headers)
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


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


class DashboardServer:
    """Managed threaded HTTP/SSE server for the Agentic SWE Cockpit."""

    def __init__(
        self,
        billing_service: BillingService,
        *,
        runtime: CockpitRuntime | None = None,
        host: str = "127.0.0.1",
        port: int = 8765,
        auth_token: str | None = None,
        allow_remote: bool = False,
    ) -> None:
        if host not in _LOOPBACK_HOSTS and (
            not allow_remote or not (auth_token and auth_token.strip())
        ):
            raise ValueError(
                f"Refusing to bind Cockpit server to non-loopback host '{host}' "
                "without allow_remote=True and an explicit auth_token."
            )
        effective_token = (
            auth_token.strip()
            if (auth_token is not None and auth_token.strip())
            else secrets.token_urlsafe(24)
        )
        self.billing_service = billing_service
        self.runtime = runtime
        self.auth_token = effective_token
        self.app = DashboardApp(billing_service, runtime=runtime, auth_token=effective_token)
        self.host = host
        self._stop_event = threading.Event()
        self._activity_lock = threading.Lock()
        self._active_sse_clients = 0
        self._total_requests = 0
        self._last_activity_ts = 0.0

        def _on_req() -> None:
            with self._activity_lock:
                self._total_requests += 1
                self._last_activity_ts = time.monotonic()

        def _on_sse_open() -> None:
            with self._activity_lock:
                self._active_sse_clients += 1
                self._last_activity_ts = time.monotonic()

        def _on_sse_close() -> None:
            with self._activity_lock:
                self._active_sse_clients = max(0, self._active_sse_clients - 1)
                self._last_activity_ts = time.monotonic()

        handler_cls = _make_handler(
            self.app,
            self._stop_event,
            activity_hooks={
                "on_request": _on_req,
                "on_sse_open": _on_sse_open,
                "on_sse_close": _on_sse_close,
            },
        )
        self._httpd = ThreadingHTTPServer((host, port), handler_cls)
        self.port = int(self._httpd.server_address[1])
        self._thread: threading.Thread | None = None

    def activity_snapshot(self) -> tuple[int, int, float]:
        """Return `(active_sse_clients, total_requests, last_activity_monotonic)`."""
        with self._activity_lock:
            return self._active_sse_clients, self._total_requests, self._last_activity_ts

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start(self) -> Self:
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.2},
            daemon=True,
            name="agentic-swe-cockpit",
        )
        self._thread.start()
        return self

    def serve_forever(self) -> None:
        self._httpd.serve_forever(poll_interval=0.2)

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._httpd.shutdown()
            self._thread.join(timeout=3.0)
        self._thread = None
        self._httpd.server_close()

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
    """Build a full Phase 3 Cockpit DashboardServer from AppConfig + models.yaml."""
    cfg = AppConfig.load(project_root=project_root, models_yaml=models_yaml)
    service = BillingService.from_app_config(cfg, extra_scan_roots=extra_scan_roots)
    runtime = CockpitRuntime(
        app_config=cfg,
        billing_service=service,
        enable_hud_background_probes=True,
    )
    return DashboardServer(service, runtime=runtime, host=host, port=port)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="agentic-swe-dashboard",
        description="Launch the local Agentic SWE Cockpit & Billing Dashboard server.",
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
        help="Open in default browser",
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
    print(f"Agentic SWE Cockpit running at {srv.url} (Ctrl+C to stop)")
    if args.open_browser:
        webbrowser.open(srv.url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Cockpit...")
    finally:
        srv.stop()
