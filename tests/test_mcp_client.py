"""Unit and integration tests for Direction A: MCPClientSession, MCPToolBridge & ContextPacker."""

from __future__ import annotations

import textwrap
from pathlib import Path

import httpx
import pytest

from agentic_swe.agents.architect import ArchitectPlan, TaskNodeSpec
from agentic_swe.config import (
    AppConfig,
    MCPRegistry,
    MCPServerConfig,
    ModelConfig,
    ModelsRegistry,
    RoleRouteConfig,
    SafetySettings,
    StoragePaths,
)
from agentic_swe.core.billing import BillingService
from agentic_swe.core.state import ContextRefs
from agentic_swe.dashboard.run_manager import CockpitRuntime
from agentic_swe.dashboard.server import DashboardApp
from agentic_swe.knowledge.context_packer import ContextPacker
from agentic_swe.mcp.bridge import MCPToolBridge, format_mcp_tool_name
from agentic_swe.mcp.client import MCPClientSession
from agentic_swe.orchestrator.debate_arbiter import CachingReadExecutor, ExplorationCache
from agentic_swe.orchestrator.validators import validate_task_dag
from agentic_swe.tools.executor import LocalExecutor
from agentic_swe.tools.schemas import ExecutorPolicy

_MOCK_STDIO_MCP_SERVER = textwrap.dedent(
    """\
    import json
    import os
    import sys

    for raw in sys.stdin.buffer:
        line = raw.strip()
        if not line:
            continue
        msg = json.loads(line.decode("utf-8"))
        if "id" not in msg:
            continue
        mid = msg["id"]
        method = msg.get("method")
        params = msg.get("params") or {}

        if method == "initialize":
            res = {
                "protocolVersion": "2025-03-26",
                "capabilities": {"tools": {}, "resources": {}},
                "serverInfo": {"name": "mock-ext-rag", "version": "1.0.0"},
            }
        elif method == "tools/list":
            res = {
                "tools": [
                    {
                        "name": "z_search_docs",
                        "description": "Search external docs.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"q": {"type": "string"}},
                            "required": ["q"],
                        },
                    },
                    {
                        "name": "a_inspect_env",
                        "description": "Check isolated subprocess env.",
                        "inputSchema": {"type": "object", "properties": {}},
                    },
                    {
                        "name": "dangerous_delete",
                        "description": "Blocked by tool_denylist.",
                        "inputSchema": {"type": "object", "properties": {}},
                    },
                ]
            }
        elif method == "tools/call":
            tname = params.get("name")
            args = params.get("arguments") or {}
            if tname == "a_inspect_env":
                payload = {
                    "has_openai_key": "OPENAI_API_KEY" in os.environ,
                    "rag_token": os.environ.get("EXT_RAG_TOKEN", ""),
                }
                res = {"content": [{"type": "text", "text": json.dumps(payload)}], "isError": False}
            elif tname == "z_search_docs":
                q = args.get("q", "")
                big = ("Result for " + q + " ") * 40
                res = {"content": [{"type": "text", "text": big}], "isError": False}
            else:
                res = {"content": [{"type": "text", "text": "unknown"}], "isError": True}
        elif method == "resources/list":
            res = {
                "resources": [
                    {
                        "uri": "wiki://specs/oauth2",
                        "name": "OAuth2 Spec",
                        "description": "External team OAuth2 contract",
                        "mimeType": "text/markdown",
                    }
                ]
            }
        elif method == "resources/read":
            uri = params.get("uri")
            if uri == "wiki://specs/oauth2":
                res = {
                    "contents": [
                        {
                            "uri": uri,
                            "mimeType": "text/markdown",
                            "text": "# External OAuth2 Spec\\nUse PKCE S256 challenge.",
                        }
                    ]
                }
            else:
                res = {"contents": []}
        else:
            sys.stdout.buffer.write(
                (json.dumps({"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": "not found"}}) + "\\n").encode("utf-8")
            )
            sys.stdout.buffer.flush()
            continue

        sys.stdout.buffer.write(
            (json.dumps({"jsonrpc": "2.0", "id": mid, "result": res}) + "\\n").encode("utf-8")
        )
        sys.stdout.buffer.flush()
    """
)


def test_stdio_mcp_bridge_env_isolation_scrubbing_and_role_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server_script = tmp_path / "mock_mcp_srv.py"
    server_script.write_text(_MOCK_STDIO_MCP_SERVER, encoding="utf-8")
    ws = tmp_path / "repo"
    (ws / "src").mkdir(parents=True)
    (ws / "tests").mkdir(parents=True)
    log_dir = tmp_path / "logs"

    # Host has both an LLM API key (must NOT leak to MCP child) and an allowlisted RAG token
    monkeypatch.setenv("OPENAI_API_KEY", "sk-proj-hostsecretkey1234567890abcdef")
    monkeypatch.setenv("EXT_RAG_TOKEN", "rag_tok_supersecret_987654")

    reg = MCPRegistry(
        servers={
            "ext_rag": MCPServerConfig(
                transport="stdio",
                command="python",
                args=[str(server_script)],
                env_allowlist=["EXT_RAG_TOKEN"],
                allowed_roles=["architect", "coder"],
                tool_denylist=["dangerous_delete"],
                timeout_sec=10.0,
            )
        }
    )

    bridge = MCPToolBridge(reg, log_dir=log_dir)
    try:
        # 1. Architect & Coder get sorted tools; `dangerous_delete` is filtered out
        arch_policy = ExecutorPolicy.for_role("architect")
        arch_exec = LocalExecutor(ws, policy=arch_policy, log_dir=log_dir, mcp_bridge=bridge)
        cached_exec = CachingReadExecutor(arch_exec, ExplorationCache())
        arch_tool_names = [t.name for t in cached_exec.get_tool_definitions()]

        mcp_exposed = [n for n in arch_tool_names if n.startswith("mcp__")]
        assert mcp_exposed == [
            "mcp__ext_rag__a_inspect_env",
            "mcp__ext_rag__z_search_docs",
        ]

        # 2. Subprocess env isolation + secret scrubbing on returned text
        env_res = cached_exec.dispatch("mcp__ext_rag__a_inspect_env", {})
        assert env_res.ok is True
        assert '"has_openai_key": false' in env_res.output
        assert "rag_tok_supersecret_987654" not in env_res.output
        assert "[REDACTED" in env_res.output

        # 3. Truncation + full log persistence when output exceeds policy max_output_chars
        small_policy = ExecutorPolicy(
            role="coder",
            max_output_chars=220,
            head_chars=60,
            tail_chars=60,
        )
        coder_exec = LocalExecutor(ws, policy=small_policy, log_dir=log_dir, mcp_bridge=bridge)
        search_res = coder_exec.dispatch("mcp__ext_rag__z_search_docs", {"q": "PKCE"})
        assert search_res.ok is True
        assert search_res.truncated is True
        assert search_res.log_path is not None and Path(search_res.log_path).is_file()

        # 4. Tester role is NOT in `allowed_roles` -> sees zero MCP tools and dispatch is blocked
        tester_exec = LocalExecutor(
            ws, policy=ExecutorPolicy.for_role("tester"), log_dir=log_dir, mcp_bridge=bridge
        )
        assert not any(t.name.startswith("mcp__") for t in tester_exec.get_tool_definitions())
        blocked = tester_exec.dispatch("mcp__ext_rag__z_search_docs", {"q": "PKCE"})
        assert blocked.ok is False
        assert "tester" in (blocked.error or "")

        # 5. ContextPacker unpacks verbatim `context_refs.mcp_resources` (including label suffix tolerance)
        res_idx = bridge.list_resource_index(role="architect")
        assert res_idx == ["ext_rag::wiki://specs/oauth2 (OAuth2 Spec)"]

        packer = ContextPacker(ws, mcp_bridge=bridge)
        packet = packer.pack(
            role="coder",
            node_id="node_oauth",
            context_refs=ContextRefs(
                mcp_resources=["ext_rag::wiki://specs/oauth2 (OAuth2 Spec)"]
            ),
        )
        assert len(packet.slices) == 1
        assert packet.slices[0].kind == "mcp_resource"
        assert "PKCE S256" in packet.slices[0].content
    finally:
        bridge.close()


def test_dag_validator_checks_mcp_resources_syntax_and_server_alias(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    (ws / "src").mkdir(parents=True)
    (ws / "tests").mkdir(parents=True)

    bad_plan = ArchitectPlan(
        summary="Test MCP validation",
        nodes=[
            TaskNodeSpec(
                id="n1",
                title="Auth node",
                description="Implement auth",
                target_files=["src/auth.py"],
                test_files=["tests/test_auth.py"],
                context_refs=ContextRefs(
                    mcp_resources=["missing_delimiters", "unknown_srv::wiki://doc"]
                ),
                acceptance_criteria=["pytest passes"],
            )
        ],
    )
    res = validate_task_dag(bad_plan, workspace_root=ws, known_mcp_servers={"ext_rag"})
    assert res.valid is False
    joined = "\n".join(res.errors)
    assert "expected format '<server_alias>::<resource_uri>'" in joined
    assert "unknown or disabled MCP server 'unknown_srv'" in joined

    good_plan = ArchitectPlan(
        summary="Valid MCP ref",
        nodes=[
            TaskNodeSpec(
                id="n1",
                title="Auth node",
                description="Implement auth",
                target_files=["src/auth.py"],
                test_files=["tests/test_auth.py"],
                context_refs=ContextRefs(mcp_resources=["ext_rag::wiki://specs/oauth2"]),
                acceptance_criteria=["pytest passes"],
            )
        ],
    )
    ok_res = validate_task_dag(good_plan, workspace_root=ws, known_mcp_servers={"ext_rag"})
    assert ok_res.valid is True


def test_http_mcp_client_interoperates_with_cockpit_mcp_endpoint_and_sse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # End-to-end A <-> B interoperability: MCPClientSession (HTTP) talking to DashboardApp POST /mcp
    root = tmp_path / "install"
    ws_store = tmp_path / "store"
    paths = StoragePaths(
        project_root=root,
        workspace_root=ws_store,
        log_dir=ws_store / "logs",
        rag_dir=ws_store / "rag",
        global_wiki_dir=ws_store / "global_wiki",
    )
    paths.ensure_dirs()
    root.mkdir(parents=True, exist_ok=True)
    cfg = AppConfig(
        paths=paths,
        safety=SafetySettings(),
        registry=ModelsRegistry(
            models={
                "m": ModelConfig(
                    provider="openai_compatible",
                    model_id="m",
                    base_url="http://127.0.0.1:11434/v1",
                )
            },
            roles={
                r: RoleRouteConfig(primary="m")
                for r in ("architect", "critic", "coder", "tester", "librarian")
            },
        ),
    )
    billing = BillingService.from_app_config(cfg)
    runtime = CockpitRuntime(app_config=cfg, billing_service=billing)
    app = DashboardApp(billing, runtime=runtime, html_bytes=b"<head></head>", auth_token="mcp_tok")

    monkeypatch.setenv("COCKPIT_MCP_TOKEN", "mcp_tok")

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        resp = app.handle(
            request.method,
            str(request.url.raw_path.decode("ascii")),
            request.content,
            headers=dict(request.headers),
        )
        # Exercise Streamable HTTP SSE framing on `resources/list` to verify SSE parser too
        if b'"resources/list"' in request.content and resp.body:
            sse_payload = f"event: message\ndata: {resp.text}\n\n".encode()
            return httpx.Response(
                200,
                headers={
                    "Content-Type": "text/event-stream",
                    "Mcp-Session-Id": "sess-xyz",
                },
                content=sse_payload,
            )
        return httpx.Response(
            resp.status,
            headers={"Content-Type": resp.content_type, "Mcp-Session-Id": "sess-xyz"},
            content=resp.body,
        )

    srv_cfg = MCPServerConfig(
        alias="local_swe",
        transport="http",
        url="http://127.0.0.1:8765/mcp",
        headers_env={"Authorization": "COCKPIT_MCP_TOKEN"},
    )
    mock_http = httpx.Client(transport=httpx.MockTransport(_mock_handler))
    with MCPClientSession(srv_cfg, http_client=mock_http) as client:
        tools = client.list_tools()
        assert any(t.name == "swe_get_handoff_context" for t in tools)

        resources = client.list_resources()
        assert any(r.uri == "swe://projects" for r in resources)

        call_res = client.call_tool("swe_control_pipeline", {"action": "status"})
        assert call_res.isError is False
        assert call_res.structuredContent is not None
        assert call_res.structuredContent["cockpit_online"] is True

    mock_http.close()

    # Verify long tool name bounding (<= 64 chars)
    long_name = format_mcp_tool_name("team_server", "very_long_tool_name_" * 5)
    assert len(long_name) <= 64
    assert long_name.startswith("mcp__team_server__")
