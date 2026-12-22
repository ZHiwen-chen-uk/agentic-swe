"""AgenticSWEMCPServer: MCP JSON-RPC 2.0 Server (stdio CLI + HTTP handler) for Direction B."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import IO, Any, Literal
from urllib.parse import parse_qs, urlparse

from pydantic import BaseModel, Field, ValidationError

from agentic_swe import __version__
from agentic_swe.config import AppConfig
from agentic_swe.mcp.protocol import (
    INTERNAL_ERROR,
    INVALID_PARAMS,
    INVALID_REQUEST,
    METHOD_NOT_FOUND,
    PARSE_ERROR,
    MCPCallToolResult,
    MCPError,
    MCPResourceContent,
    MCPResourceSpec,
    MCPResourceTemplateSpec,
    MCPServerInfo,
    MCPTextContent,
    MCPToolSpec,
    make_jsonrpc_error,
    make_jsonrpc_result,
    negotiate_protocol_version,
    read_jsonrpc_message,
    write_jsonrpc_message,
)
from agentic_swe.mcp.workbench import MCPWorkbenchService

logger = logging.getLogger(__name__)


# === Typed MCP Tool Input Schemas ===


class HandoffContextArgs(BaseModel):
    workspace_root: str | None = Field(
        default=None,
        description="Target project workspace path (defaults to server's configured workspace).",
    )
    node_id: str | None = Field(
        default=None,
        description="Optional DAG node ID to inspect; auto-selects active/failed node if omitted.",
    )


class QueryKnowledgeArgs(BaseModel):
    workspace_root: str | None = Field(
        default=None,
        description="Target project workspace path.",
    )
    query: str = Field(
        default="",
        description="Search keywords for historical pitfall RAG entries.",
    )
    wiki_ref: str | None = Field(
        default=None,
        description="Optional Wiki section reference (e.g. 'architecture.md#Heading') to fetch verbatim.",
    )
    include_repo_map: bool = Field(
        default=False,
        description="Whether to generate a role-scoped AST Repo Map.",
    )
    seed_files: list[str] | None = Field(
        default=None,
        description="Optional relative file paths to center 1~2 hop AST Repo Map around.",
    )
    role: Literal["architect", "critic", "coder", "tester"] = Field(
        default="coder",
        description="Role scope for AST Repo Map detail level.",
    )
    top_k: int = Field(default=5, ge=1, le=20, description="Max pitfall RAG entries to return.")


class RunVerificationGateArgs(BaseModel):
    workspace_root: str | None = Field(
        default=None,
        description="Target project workspace path to verify.",
    )
    node_id: str | None = Field(
        default=None,
        description="Optional DAG node ID being verified after external repair.",
    )
    run_id: str | None = Field(default=None, description="Expected interrupted run ID.")
    mark_verified: bool = Field(
        default=False,
        description="Certify a clean Git commit for an interrupted node after a full test run.",
    )
    scoped_test_files: list[str] | None = Field(
        default=None,
        description="Optional diagnostic test subset. Formal verification always runs all tests.",
    )
    require_tests: bool = Field(
        default=True,
        description="Require tests for diagnostics. Formal verification always requires tests.",
    )


class ControlPipelineArgs(BaseModel):
    action: Literal["status", "start", "retry_node", "pause", "resume", "inject_hint", "abort"] = (
        Field(
            ...,
            description="Control action to inspect, launch, retry, or steer an Agentic SWE pipeline run.",
        )
    )
    workspace_root: str | None = Field(
        default=None,
        description="Target project workspace path.",
    )
    run_id: str | None = Field(
        default=None, description="Expected active run ID for steering or retry."
    )
    goal: str = Field(
        default="",
        description="Task goal description (required when action='start').",
    )
    node_id: str = Field(
        default="",
        description="Target node ID (required when action='retry_node').",
    )
    retry_mode: Literal["repair", "verify"] = Field(
        default="verify",
        description="'verify' runs deterministic gate on external fix; 'repair' launches AI fix turn.",
    )
    hint: str = Field(
        default="",
        description="Optional steering hint message for 'inject_hint', 'pause', or 'abort'.",
    )
    force_workspace: bool = Field(
        default=False,
        description="Confirm starting on a parent/uninitialized workspace if prompted.",
    )


_SERVER_TOOL_DEFS: tuple[tuple[str, str, type[BaseModel]], ...] = (
    (
        "swe_get_handoff_context",
        (
            "Fetch Agentic SWE handoff bundle (ProjectState DAG progress, active/failed node "
            "contract, acceptance criteria, failure fingerprint, retained worktree path, and "
            "verbatim Wiki/RAG slices) to continue coding seamlessly in an external AI IDE."
        ),
        HandoffContextArgs,
    ),
    (
        "swe_query_knowledge",
        (
            "Query Agentic SWE project/global Wiki sections, historical pitfall RAG lessons, "
            "and multi-language AST Repo Map."
        ),
        QueryKnowledgeArgs,
    ),
    (
        "swe_run_verification_gate",
        (
            "Run Agentic SWE deterministic IntegrationGate (Python AST + Ruff + mypy/pyright + "
            "pytest JUnit + test integrity check) and optionally mark a DAG node verified."
        ),
        RunVerificationGateArgs,
    ),
    (
        "swe_control_pipeline",
        (
            "Check live/persisted pipeline status, start a new Agentic SWE multi-agent run, "
            "retry/verify a specific DAG node, or send pause/resume/inject_hint/abort steering."
        ),
        ControlPipelineArgs,
    ),
)


class AgenticSWEMCPServer:
    """Transport-neutral MCP JSON-RPC 2.0 server backed by `MCPWorkbenchService`."""

    def __init__(self, workbench: MCPWorkbenchService) -> None:
        self.workbench = workbench

    @staticmethod
    def list_tools() -> list[MCPToolSpec]:
        return [
            MCPToolSpec(
                name=name,
                description=desc,
                inputSchema=schema_cls.model_json_schema(),
            )
            for name, desc, schema_cls in _SERVER_TOOL_DEFS
        ]

    def list_resources(self) -> list[MCPResourceSpec]:
        ws = self.workbench.resolve_workspace()
        ws_label = ws.name or str(ws)
        return [
            MCPResourceSpec(
                uri="swe://projects",
                name="Managed Projects Index",
                description="All project workspaces tracked in .agent_workspace/projects/",
                mimeType="application/json",
            ),
            MCPResourceSpec(
                uri="swe://state",
                name=f"ProjectState ({ws_label})",
                description="Latest DAG ProjectState and handoff summary for the default workspace.",
                mimeType="application/json",
            ),
            MCPResourceSpec(
                uri="swe://wiki/index",
                name=f"Wiki Index ({ws_label})",
                description="Addressable project & global Wiki section references.",
                mimeType="application/json",
            ),
            MCPResourceSpec(
                uri="swe://repomap",
                name=f"AST Repo Map ({ws_label})",
                description="Structural AST Repo Map of the default workspace.",
                mimeType="text/plain",
            ),
            MCPResourceSpec(
                uri="swe://pitfalls",
                name=f"Pitfall RAG ({ws_label})",
                description="Historical failure/fix RAG entries for the default workspace.",
                mimeType="application/json",
            ),
        ]

    @staticmethod
    def list_resource_templates() -> list[MCPResourceTemplateSpec]:
        return [
            MCPResourceTemplateSpec(
                uriTemplate="swe://state?workspace={workspace}",
                name="Workspace ProjectState",
                description="Read latest ProjectState handoff summary for a specific workspace path.",
                mimeType="application/json",
            ),
            MCPResourceTemplateSpec(
                uriTemplate="swe://wiki/index?workspace={workspace}",
                name="Workspace Wiki Index",
                description="List addressable Wiki section IDs for a workspace.",
                mimeType="application/json",
            ),
            MCPResourceTemplateSpec(
                uriTemplate="swe://wiki/section?workspace={workspace}&ref={ref}",
                name="Verbatim Wiki Section",
                description="Read a verbatim Markdown Wiki section by 'file.md#Heading' reference.",
                mimeType="text/markdown",
            ),
            MCPResourceTemplateSpec(
                uriTemplate="swe://repomap?workspace={workspace}",
                name="Workspace AST Repo Map",
                description="Generate coarse AST Repo Map for a specific workspace path.",
                mimeType="text/plain",
            ),
            MCPResourceTemplateSpec(
                uriTemplate="swe://pitfalls?workspace={workspace}",
                name="Workspace Pitfall RAG",
                description="Read recent pitfall RAG lessons for a specific workspace path.",
                mimeType="application/json",
            ),
        ]

    def call_tool(self, name: str, arguments: dict[str, Any] | None) -> MCPCallToolResult:
        raw_args = arguments or {}
        try:
            if name == "swe_get_handoff_context":
                parsed_hc = HandoffContextArgs.model_validate(raw_args)
                data = self.workbench.get_handoff_context(
                    parsed_hc.workspace_root, node_id=parsed_hc.node_id
                )
            elif name == "swe_query_knowledge":
                parsed_qk = QueryKnowledgeArgs.model_validate(raw_args)
                data = self.workbench.query_knowledge(
                    parsed_qk.workspace_root,
                    query=parsed_qk.query,
                    wiki_ref=parsed_qk.wiki_ref,
                    include_repo_map=parsed_qk.include_repo_map,
                    seed_files=parsed_qk.seed_files,
                    role=parsed_qk.role,
                    top_k=parsed_qk.top_k,
                )
            elif name == "swe_run_verification_gate":
                parsed_vg = RunVerificationGateArgs.model_validate(raw_args)
                data = self.workbench.run_verification_gate(
                    parsed_vg.workspace_root,
                    run_id=parsed_vg.run_id,
                    node_id=parsed_vg.node_id,
                    mark_verified=parsed_vg.mark_verified,
                    scoped_test_files=parsed_vg.scoped_test_files,
                    require_tests=parsed_vg.require_tests,
                )
            elif name == "swe_control_pipeline":
                parsed_cp = ControlPipelineArgs.model_validate(raw_args)
                data = self.workbench.control_pipeline(
                    parsed_cp.action,
                    workspace_root=parsed_cp.workspace_root,
                    run_id=parsed_cp.run_id,
                    goal=parsed_cp.goal,
                    node_id=parsed_cp.node_id,
                    retry_mode=parsed_cp.retry_mode,
                    hint=parsed_cp.hint,
                    force_workspace=parsed_cp.force_workspace,
                )
            else:
                raise MCPError(f"Unknown MCP tool: '{name}'.", code=INVALID_PARAMS)
        except MCPError:
            raise
        except (
            ValidationError,
            ValueError,
            FileNotFoundError,
            PermissionError,
            RuntimeError,
        ) as exc:
            err_payload = {"ok": False, "error": str(exc)}
            return MCPCallToolResult(
                content=[
                    MCPTextContent(text=json.dumps(err_payload, ensure_ascii=False, indent=2))
                ],
                structuredContent=err_payload,
                isError=True,
            )

        rendered = json.dumps(data, ensure_ascii=False, indent=2)
        return MCPCallToolResult(
            content=[MCPTextContent(text=rendered)],
            structuredContent=data,
            isError=False,
        )

    def read_resource(self, uri: str) -> list[MCPResourceContent]:
        parsed = urlparse(uri.strip())
        if parsed.scheme != "swe":
            raise MCPError(
                f"Unsupported resource URI scheme in '{uri}' (expected 'swe://').",
                code=INVALID_PARAMS,
            )
        route = f"{parsed.netloc}{parsed.path}".rstrip("/")
        qs = parse_qs(parsed.query)
        ws_param = qs.get("workspace", [None])[0]

        if route == "projects":
            data = self.workbench.list_managed_projects()
            return [
                MCPResourceContent(
                    uri=uri,
                    mimeType="application/json",
                    text=json.dumps(data, ensure_ascii=False, indent=2),
                )
            ]

        if route == "state":
            data = self.workbench.get_handoff_context(ws_param)
            return [
                MCPResourceContent(
                    uri=uri,
                    mimeType="application/json",
                    text=json.dumps(data, ensure_ascii=False, indent=2),
                )
            ]

        if route == "wiki/index":
            know = self.workbench.query_knowledge(ws_param)
            payload = {
                "workspace_root": know["workspace_root"],
                "wiki_index": know["wiki_index"],
            }
            return [
                MCPResourceContent(
                    uri=uri,
                    mimeType="application/json",
                    text=json.dumps(payload, ensure_ascii=False, indent=2),
                )
            ]

        if route == "wiki/section":
            ref = qs.get("ref", [""])[0].strip()
            if not ref:
                raise MCPError(
                    "Missing required 'ref' query parameter for 'swe://wiki/section'.",
                    code=INVALID_PARAMS,
                )
            know = self.workbench.query_knowledge(ws_param, wiki_ref=ref)
            sec = know.get("wiki_section")
            if sec is None:
                raise MCPError(f"Wiki section '{ref}' not found.", code=INVALID_PARAMS)
            return [
                MCPResourceContent(
                    uri=uri,
                    mimeType="text/markdown",
                    text=str(sec["content"]),
                )
            ]

        if route == "repomap":
            know = self.workbench.query_knowledge(ws_param, include_repo_map=True, role="architect")
            rmap = know.get("repo_map") or {}
            return [
                MCPResourceContent(
                    uri=uri,
                    mimeType="text/plain",
                    text=str(rmap.get("content") or "(Empty Repo Map)"),
                )
            ]

        if route == "pitfalls":
            know = self.workbench.query_knowledge(ws_param, top_k=20)
            payload = {
                "workspace_root": know["workspace_root"],
                "pitfalls": know["pitfalls"],
            }
            return [
                MCPResourceContent(
                    uri=uri,
                    mimeType="application/json",
                    text=json.dumps(payload, ensure_ascii=False, indent=2),
                )
            ]

        raise MCPError(f"Unknown MCP resource URI: '{uri}'.", code=INVALID_PARAMS)

    def handle_message(self, message: dict[str, Any]) -> dict[str, Any] | None:
        """Process one incoming JSON-RPC 2.0 dict; returns `None` for notifications."""
        if message.get("jsonrpc") != "2.0":
            return make_jsonrpc_error(
                message.get("id"),
                INVALID_REQUEST,
                "Expected jsonrpc='2.0'.",
            )

        method = message.get("method")
        has_id = "id" in message
        req_id = message.get("id")

        if not isinstance(method, str) or not method:
            return make_jsonrpc_error(req_id, INVALID_REQUEST, "Missing JSON-RPC 'method'.")

        # Notifications (e.g. `notifications/initialized`, `notifications/cancelled`) emit no reply
        if not has_id:
            return None

        raw_params = message.get("params")
        if raw_params is not None and not isinstance(raw_params, dict):
            return make_jsonrpc_error(
                req_id, INVALID_PARAMS, "JSON-RPC 'params' must be an object."
            )
        params: dict[str, Any] = raw_params or {}

        try:
            if method == "initialize":
                client_ver = params.get("protocolVersion")
                negotiated = negotiate_protocol_version(
                    client_ver if isinstance(client_ver, str) else None
                )
                return make_jsonrpc_result(
                    req_id,
                    {
                        "protocolVersion": negotiated,
                        "capabilities": {
                            "tools": {"listChanged": False},
                            "resources": {"subscribe": False, "listChanged": False},
                        },
                        "serverInfo": MCPServerInfo(
                            name="agentic-swe", version=__version__
                        ).model_dump(),
                    },
                )

            if method == "ping":
                return make_jsonrpc_result(req_id, {})

            if method == "tools/list":
                return make_jsonrpc_result(
                    req_id,
                    {"tools": [t.model_dump() for t in self.list_tools()]},
                )

            if method == "tools/call":
                tool_name = params.get("name")
                if not isinstance(tool_name, str) or not tool_name.strip():
                    return make_jsonrpc_error(
                        req_id, INVALID_PARAMS, "Missing string 'name' in tools/call."
                    )
                tool_args = params.get("arguments")
                if tool_args is not None and not isinstance(tool_args, dict):
                    return make_jsonrpc_error(
                        req_id, INVALID_PARAMS, "'arguments' in tools/call must be an object."
                    )
                call_res = self.call_tool(tool_name.strip(), tool_args)
                return make_jsonrpc_result(req_id, call_res.model_dump(exclude_none=True))

            if method == "resources/list":
                return make_jsonrpc_result(
                    req_id,
                    {"resources": [r.model_dump() for r in self.list_resources()]},
                )

            if method == "resources/templates/list":
                return make_jsonrpc_result(
                    req_id,
                    {
                        "resourceTemplates": [
                            rt.model_dump() for rt in self.list_resource_templates()
                        ]
                    },
                )

            if method == "resources/read":
                uri = params.get("uri")
                if not isinstance(uri, str) or not uri.strip():
                    return make_jsonrpc_error(
                        req_id, INVALID_PARAMS, "Missing string 'uri' in resources/read."
                    )
                contents = self.read_resource(uri.strip())
                return make_jsonrpc_result(
                    req_id,
                    {"contents": [c.model_dump() for c in contents]},
                )

            return make_jsonrpc_error(req_id, METHOD_NOT_FOUND, f"Method not found: '{method}'.")
        except MCPError as exc:
            return make_jsonrpc_error(req_id, exc.code, str(exc), data=exc.data)
        except Exception as exc:
            logger.exception("Unhandled error in MCP server method '%s'", method)
            return make_jsonrpc_error(req_id, INTERNAL_ERROR, f"Internal MCP error: {exc}")

    def serve_stdio(
        self,
        stdin: IO[bytes] | None = None,
        stdout: IO[bytes] | None = None,
    ) -> None:
        """Run blocking JSON-RPC 2.0 loop over binary `stdin`/`stdout`."""
        in_stream = stdin if stdin is not None else sys.stdin.buffer
        out_stream = stdout if stdout is not None else sys.stdout.buffer

        while True:
            try:
                msg = read_jsonrpc_message(in_stream)
            except MCPError as exc:
                write_jsonrpc_message(out_stream, make_jsonrpc_error(None, exc.code, str(exc)))
                if exc.code == PARSE_ERROR:
                    continue
                continue

            if msg is None:
                break

            resp = self.handle_message(msg)
            if resp is not None:
                write_jsonrpc_message(out_stream, resp)


def create_mcp_server(
    *,
    project_root: str | Path | None = None,
    models_yaml: str | Path | None = None,
    default_workspace: str | Path | None = None,
    cockpit_url: str | None = None,
    probe_cockpit: bool = True,
) -> AgenticSWEMCPServer:
    """Factory building a standalone `AgenticSWEMCPServer` from `AppConfig`."""
    cfg = AppConfig.load(project_root=project_root, models_yaml=models_yaml)
    workbench = MCPWorkbenchService(
        cfg,
        default_workspace=default_workspace,
        cockpit_url=cockpit_url,
        probe_cockpit=probe_cockpit,
    )
    return AgenticSWEMCPServer(workbench)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="agentic-swe-mcp",
        description="Launch the Agentic SWE MCP (Model Context Protocol) stdio server.",
    )
    parser.add_argument(
        "--default-workspace",
        default=None,
        help="Default target project workspace directory for MCP tools & resources.",
    )
    parser.add_argument(
        "--project-root",
        default=None,
        help="Path to Agentic SWE installation root (containing models.yaml).",
    )
    parser.add_argument(
        "--models-yaml",
        default=None,
        help="Optional custom path to models.yaml.",
    )
    parser.add_argument(
        "--cockpit-url",
        default=None,
        help="Optional local Cockpit URL for live status/control sync (default: http://127.0.0.1:8765).",
    )
    parser.add_argument(
        "--no-cockpit-probe",
        action="store_true",
        help="Disable probing local Cockpit HTTP server (strict offline disk mode).",
    )
    args = parser.parse_args(argv)

    # Keep all logging strictly on stderr so stdout remains pure MCP JSON-RPC frames.
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)

    server = create_mcp_server(
        project_root=args.project_root,
        models_yaml=args.models_yaml,
        default_workspace=args.default_workspace,
        cockpit_url=args.cockpit_url,
        probe_cockpit=not args.no_cockpit_probe,
    )
    server.serve_stdio()


if __name__ == "__main__":
    main()
