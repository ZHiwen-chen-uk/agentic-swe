"""End-to-end tests for Cockpit MCP Integration Center UI & HTTP APIs."""

from __future__ import annotations

import json
import textwrap
import tomllib
from pathlib import Path

from agentic_swe.config import (
    AppConfig,
    MCPRegistry,
    ModelConfig,
    ModelsRegistry,
    RoleRouteConfig,
    SafetySettings,
    StoragePaths,
)
from agentic_swe.core.billing import BillingCalibrationStore, BillingService
from agentic_swe.dashboard.run_manager import CockpitRuntime
from agentic_swe.dashboard.server import DashboardApp
from tests.cockpit_assets import cockpit_bundle

_MINI_STDIO_SERVER = textwrap.dedent(
    """\
    import json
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
        if method == "initialize":
            res = {
                "protocolVersion": "2025-03-26",
                "capabilities": {"tools": {}, "resources": {}},
                "serverInfo": {"name": "demo-docs-mcp", "version": "2.1.0"},
            }
        elif method == "tools/list":
            res = {
                "tools": [
                    {
                        "name": "query_api_docs",
                        "description": "Query SDK reference docs.",
                        "inputSchema": {"type": "object", "properties": {"pkg": {"type": "string"}}},
                    },
                    {
                        "name": "drop_index",
                        "description": "Admin destructive tool.",
                        "inputSchema": {"type": "object", "properties": {}},
                    },
                ]
            }
        elif method == "resources/list":
            res = {
                "resources": [
                    {
                        "uri": "docs://guide/quickstart",
                        "name": "Quickstart",
                        "description": "Quickstart markdown",
                        "mimeType": "text/markdown",
                    }
                ]
            }
        else:
            res = {}
        sys.stdout.buffer.write((json.dumps({"jsonrpc": "2.0", "id": mid, "result": res}) + "\\n").encode("utf-8"))
        sys.stdout.buffer.flush()
    """
)


def _build_test_dashboard(tmp_path: Path) -> tuple[DashboardApp, CockpitRuntime, Path, Path]:
    swe_root = tmp_path / "swe_root"
    ws_runtime = tmp_path / "ws_runtime"
    fake_home = tmp_path / "fake_home"
    target_project = tmp_path / "demo_target"
    for d in (swe_root, ws_runtime, fake_home, target_project / "src", target_project / "tests"):
        d.mkdir(parents=True, exist_ok=True)

    paths = StoragePaths(
        project_root=swe_root,
        workspace_root=ws_runtime,
        log_dir=ws_runtime / "logs",
        rag_dir=ws_runtime / "rag",
        global_wiki_dir=ws_runtime / "global_wiki",
    )
    paths.ensure_dirs()
    registry = ModelsRegistry(
        models={
            "local-mock": ModelConfig(
                provider="openai_compatible",
                model_id="qwen-coder",
                base_url="http://127.0.0.1:11434/v1",
            )
        },
        roles={
            r: RoleRouteConfig(primary="local-mock")
            for r in ("architect", "critic", "coder", "tester", "librarian")
        },
    )
    app_cfg = AppConfig(
        paths=paths,
        safety=SafetySettings(),
        registry=registry,
        mcp_yaml_path=swe_root / "mcp_servers.yaml",
    )
    cal_store = BillingCalibrationStore(ws_runtime / "billing_baselines.json")
    billing = BillingService(registry, calibration_store=cal_store, scan_roots=[ws_runtime])
    runtime = CockpitRuntime(
        app_config=app_cfg,
        billing_service=billing,
        mcp_home_dir=fake_home,
    )
    runtime.select_workspace(str(target_project))
    app = DashboardApp(billing, runtime=runtime, auth_token="tok_mcp_ui_test")
    return app, runtime, fake_home, target_project


def test_mcp_ui_html_and_auth_protection(tmp_path: Path) -> None:
    app, _rt, _home, _proj = _build_test_dashboard(tmp_path)

    raw_index = app.handle("GET", "/").text
    sidebar_block = raw_index.split('<aside class="sidebar">', 1)[1].split("</aside>", 1)[0]
    assert 'class="sidebar-nav"' not in sidebar_block
    assert 'data-view="billing"' not in sidebar_block
    assert 'data-view="knowledge"' not in sidebar_block
    assert 'data-view="mcp"' not in sidebar_block
    assert 'id="recentWsList"' in sidebar_block
    assert 'id="openGlobalSettingsBtn"' in sidebar_block

    settings_block = raw_index.split('id="globalSettingsModal"', 1)[1].split(
        "<!-- ==================== MODAL 7:", 1
    )[0]
    assert 'data-view="billing"' in settings_block
    assert 'data-view="knowledge"' in settings_block
    assert 'data-view="mcp"' in settings_block

    html = cockpit_bundle(app)
    assert 'id="view-mcp"' in html
    assert 'id="headerMcpBtn"' in html
    assert 'id="mcpServerModal"' in html
    assert 'id="mcpImportModal"' in html

    # Mutating MCP routes must reject missing X-Cockpit-Token
    unauth = app.handle(
        "POST",
        "/api/mcp/clients/configure",
        json.dumps({"client_id": "antigravity", "action": "install"}).encode("utf-8"),
    )
    assert unauth.status == 401


def test_one_click_external_ide_clients_install_preserve_and_remove(tmp_path: Path) -> None:
    app, _rt, fake_home, target_project = _build_test_dashboard(tmp_path)
    hdrs = {"x-cockpit-token": "tok_mcp_ui_test"}

    # Pre-seed existing unrelated MCP entries in Antigravity JSON & Codex TOML
    agy_cfg = fake_home / ".gemini" / "config" / "mcp_config.json"
    agy_cfg.parent.mkdir(parents=True, exist_ok=True)
    agy_cfg.write_text(
        json.dumps({"mcpServers": {"existing-sqlite": {"command": "sqlite-mcp"}}}),
        encoding="utf-8",
    )

    codex_cfg = fake_home / ".codex" / "config.toml"
    codex_cfg.parent.mkdir(parents=True, exist_ok=True)
    codex_cfg.write_text(
        'model = "gpt-5"\n\n[mcp_servers.other_tool]\ncommand = "npx"\nargs = ["-y", "other"]\n',
        encoding="utf-8",
    )

    # 1. Install into Antigravity with workspace binding
    r_agy = app.handle(
        "POST",
        "/api/mcp/clients/configure",
        json.dumps(
            {"client_id": "antigravity", "action": "install", "bind_workspace": True}
        ).encode("utf-8"),
        headers=hdrs,
    )
    assert r_agy.status == 200
    agy_saved = json.loads(agy_cfg.read_text(encoding="utf-8"))
    assert "existing-sqlite" in agy_saved["mcpServers"]
    assert "agentic-swe" in agy_saved["mcpServers"]
    assert str(target_project.resolve()) in agy_saved["mcpServers"]["agentic-swe"]["args"]

    # 2. Install into Claude Code (includes type="stdio") & Codex CLI (valid TOML)
    r_claude = app.handle(
        "POST",
        "/api/mcp/clients/configure",
        json.dumps({"client_id": "claude_code", "action": "install"}).encode("utf-8"),
        headers=hdrs,
    )
    assert r_claude.status == 200
    claude_saved = json.loads((fake_home / ".claude.json").read_text(encoding="utf-8"))
    assert claude_saved["mcpServers"]["agentic-swe"]["type"] == "stdio"

    r_codex = app.handle(
        "POST",
        "/api/mcp/clients/configure",
        json.dumps({"client_id": "codex", "action": "install", "bind_workspace": True}).encode(
            "utf-8"
        ),
        headers=hdrs,
    )
    assert r_codex.status == 200
    codex_parsed = tomllib.loads(codex_cfg.read_text(encoding="utf-8"))
    assert codex_parsed["model"] == "gpt-5"
    assert "other_tool" in codex_parsed["mcp_servers"]
    assert "agentic-swe" in codex_parsed["mcp_servers"]
    assert str(target_project.resolve()) in codex_parsed["mcp_servers"]["agentic-swe"]["args"]

    # Status summary reflects 3 connected IDEs
    st_data = app.handle("GET", "/api/cockpit/status").json()
    assert st_data["mcp_summary"]["connected_clients_count"] == 3

    # Self-test endpoint verifies inbound AgenticSWEMCPServer tools & resources
    self_test = app.handle("POST", "/api/mcp/self_test", b"{}", headers=hdrs).json()
    assert self_test["ok"] is True
    assert len(self_test["tools"]) == 4

    # 3. Remove from Antigravity & Codex while preserving sibling entries
    r_rm_agy = app.handle(
        "POST",
        "/api/mcp/clients/configure",
        json.dumps({"client_id": "antigravity", "action": "remove"}).encode("utf-8"),
        headers=hdrs,
    )
    assert r_rm_agy.status == 200
    agy_after = json.loads(agy_cfg.read_text(encoding="utf-8"))
    assert "agentic-swe" not in agy_after["mcpServers"]
    assert "existing-sqlite" in agy_after["mcpServers"]

    r_rm_codex = app.handle(
        "POST",
        "/api/mcp/clients/configure",
        json.dumps({"client_id": "codex", "action": "remove"}).encode("utf-8"),
        headers=hdrs,
    )
    assert r_rm_codex.status == 200
    codex_after = tomllib.loads(codex_cfg.read_text(encoding="utf-8"))
    assert "agentic-swe" not in codex_after["mcp_servers"]
    assert "other_tool" in codex_after["mcp_servers"]


def test_external_mcp_crud_secret_masking_json_import_and_live_probe(tmp_path: Path) -> None:
    app, runtime, _home, _proj = _build_test_dashboard(tmp_path)
    hdrs = {"x-cockpit-token": "tok_mcp_ui_test"}

    srv_script = tmp_path / "mini_docs_mcp.py"
    srv_script.write_text(_MINI_STDIO_SERVER, encoding="utf-8")

    # 1. Upsert external stdio server with static secret env & tool_denylist
    raw_secret = "tok_top_secret_value_123456"
    r_up = app.handle(
        "POST",
        "/api/mcp/servers/upsert",
        json.dumps(
            {
                "alias": "sdk_docs",
                "transport": "stdio",
                "enabled": True,
                "command": "python",
                "args": [str(srv_script)],
                "env_updates": {"DOCS_SECRET_TOKEN": raw_secret},
                "allowed_roles": ["architect", "coder"],
                "tool_denylist": ["drop_index"],
                "timeout_sec": 12.0,
            }
        ).encode("utf-8"),
        headers=hdrs,
    )
    assert r_up.status == 200

    # Verify secret is masked over HTTP GET /api/mcp/status, yet persisted to mcp_servers.yaml
    snap = app.handle("GET", "/api/mcp/status").json()
    assert raw_secret not in json.dumps(snap)
    srv_card = snap["external_servers"]["servers"][0]
    assert srv_card["alias"] == "sdk_docs"
    assert srv_card["env_keys"] == ["DOCS_SECRET_TOKEN"]
    assert "***" in srv_card["masked_env"]["DOCS_SECRET_TOKEN"]

    loaded_reg = MCPRegistry.load_yaml(runtime.mcp_manager.resolve_mcp_yaml_path())
    assert loaded_reg.servers["sdk_docs"].env["DOCS_SECRET_TOKEN"] == raw_secret

    # Editing without replace_env preserves saved static secret
    r_edit = app.handle(
        "POST",
        "/api/mcp/servers/upsert",
        json.dumps(
            {
                "alias": "sdk_docs",
                "previous_alias": "sdk_docs",
                "transport": "stdio",
                "enabled": True,
                "command": "python",
                "args": [str(srv_script)],
                "allowed_roles": ["architect", "critic", "coder"],
                "tool_denylist": ["drop_index"],
            }
        ).encode("utf-8"),
        headers=hdrs,
    )
    assert r_edit.status == 200
    assert (
        runtime.app_config.mcp_registry.servers["sdk_docs"].env["DOCS_SECRET_TOKEN"] == raw_secret
    )

    # 2. Live connection probe discovers tools, applies denylist flag, and lists resources
    r_probe = app.handle(
        "POST",
        "/api/mcp/servers/probe",
        json.dumps({"alias": "sdk_docs", "timeout_sec": 10.0}).encode("utf-8"),
        headers=hdrs,
    )
    assert r_probe.status == 200
    pdata = r_probe.json()
    assert pdata["ok"] is True
    assert pdata["server_info"]["name"] == "demo-docs-mcp"
    assert pdata["permitted_tool_count"] == 1
    by_name = {t["name"]: t for t in pdata["tools"]}
    assert by_name["query_api_docs"]["namespaced_name"] == "mcp__sdk_docs__query_api_docs"
    assert by_name["query_api_docs"]["permitted"] is True
    assert by_name["drop_index"]["permitted"] is False
    assert pdata["resources"][0]["context_ref"] == "sdk_docs::docs://guide/quickstart"

    # 3. Paste standard mcpServers JSON snippet import + toggle + delete
    pasted = json.dumps(
        {
            "mcpServers": {
                "@upstash/context7": {
                    "command": "npx",
                    "args": ["-y", "@upstash/context7-mcp"],
                    "env": {"CTX_KEY": "${HOST_CTX_KEY}"},
                },
                "remote.gateway": {
                    "serverUrl": "http://127.0.0.1:9123/mcp",
                },
            }
        }
    )
    r_imp = app.handle(
        "POST",
        "/api/mcp/servers/import",
        json.dumps({"raw_json": pasted, "default_roles": ["architect", "coder"]}).encode("utf-8"),
        headers=hdrs,
    )
    assert r_imp.status == 200
    imp_list = r_imp.json()["imported"]
    assert "upstash-context7" in imp_list
    assert "remote-gateway" in imp_list
    assert runtime.app_config.mcp_registry.servers["upstash-context7"].env_allowlist == [
        "HOST_CTX_KEY"
    ]
    assert runtime.app_config.mcp_registry.servers["remote-gateway"].transport == "http"

    r_tog = app.handle(
        "POST",
        "/api/mcp/servers/toggle",
        json.dumps({"alias": "remote-gateway", "enabled": False}).encode("utf-8"),
        headers=hdrs,
    )
    assert r_tog.status == 200
    assert runtime.app_config.mcp_registry.servers["remote-gateway"].enabled is False

    r_del = app.handle(
        "POST",
        "/api/mcp/servers/delete",
        json.dumps({"alias": "remote-gateway"}).encode("utf-8"),
        headers=hdrs,
    )
    assert r_del.status == 200
    assert "remote-gateway" not in runtime.app_config.mcp_registry.servers
