"""Unit and integration tests for Direction B: AgenticSWEMCPServer & Cockpit POST /mcp."""

from __future__ import annotations

import io
import json
import subprocess
from pathlib import Path

from agentic_swe.config import (
    AppConfig,
    ModelConfig,
    ModelsRegistry,
    RoleRouteConfig,
    SafetySettings,
    StoragePaths,
)
from agentic_swe.core.billing import BillingService
from agentic_swe.core.state import (
    ContextRefs,
    InterfaceContract,
    NodeFailureRecord,
    ProjectState,
    TaskNode,
)
from agentic_swe.dashboard.run_manager import CockpitRuntime
from agentic_swe.dashboard.server import DashboardApp
from agentic_swe.knowledge.context_packer import RAGEntry
from agentic_swe.knowledge.wiki_manager import WikiSectionUpdate
from agentic_swe.mcp.protocol import read_jsonrpc_message, write_jsonrpc_message
from agentic_swe.mcp.server import AgenticSWEMCPServer
from agentic_swe.mcp.workbench import MCPWorkbenchService


def _make_app_config(tmp_path: Path) -> AppConfig:
    root = tmp_path / "swe_install"
    ws_store = tmp_path / "agent_ws"
    paths = StoragePaths(
        project_root=root,
        workspace_root=ws_store,
        log_dir=ws_store / "logs",
        rag_dir=ws_store / "rag",
        global_wiki_dir=ws_store / "global_wiki",
    )
    paths.ensure_dirs()
    root.mkdir(parents=True, exist_ok=True)
    registry = ModelsRegistry(
        models={
            "mock-primary": ModelConfig(
                provider="openai_compatible",
                model_id="mock-model",
                base_url="http://127.0.0.1:11434/v1",
            )
        },
        roles={
            r: RoleRouteConfig(primary="mock-primary")
            for r in ("architect", "critic", "coder", "tester", "librarian")
        },
    )
    return AppConfig(paths=paths, safety=SafetySettings(), registry=registry)


def _init_mini_git_repo(repo_dir: Path) -> str:
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / "src" / "demo").mkdir(parents=True, exist_ok=True)
    (repo_dir / "tests").mkdir(parents=True, exist_ok=True)
    (repo_dir / "src" / "demo" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "src" / "demo" / "calc.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a + b\n",
        encoding="utf-8",
    )
    (repo_dir / "tests" / "test_calc.py").write_text(
        "from demo.calc import add\n\n\ndef test_add() -> None:\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )
    (repo_dir / "pyproject.toml").write_text(
        '[project]\nname = "demo"\nversion = "0.1.0"\n\n'
        '[tool.pytest.ini_options]\npythonpath = ["src"]\n',
        encoding="utf-8",
    )
    subprocess.run(["git", "init"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "init"], cwd=repo_dir, check=True, capture_output=True
    )
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return sha


def test_mcp_protocol_framing_and_stdio_roundtrip(tmp_path: Path) -> None:
    cfg = _make_app_config(tmp_path)
    wb = MCPWorkbenchService(cfg, default_workspace=tmp_path, probe_cockpit=False)
    server = AgenticSWEMCPServer(wb)

    # Mix newline-delimited JSON, notification, and LSP Content-Length framing in one stream
    init_req = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2025-03-26"},
        }
    ).encode("utf-8")
    notif = json.dumps(
        {"jsonrpc": "2.0", "method": "notifications/initialized"}
    ).encode("utf-8")
    tools_body = json.dumps(
        {"jsonrpc": "2.0", "id": "req-tools", "method": "tools/list"}
    ).encode("utf-8")
    cl_frame = f"Content-Length: {len(tools_body)}\r\n\r\n".encode("ascii") + tools_body

    stdin_buf = io.BytesIO(init_req + b"\n" + notif + b"\n" + cl_frame)
    stdout_buf = io.BytesIO()

    server.serve_stdio(stdin=stdin_buf, stdout=stdout_buf)

    stdout_buf.seek(0)
    resp1 = read_jsonrpc_message(stdout_buf)
    resp2 = read_jsonrpc_message(stdout_buf)
    eof = read_jsonrpc_message(stdout_buf)

    assert eof is None
    assert resp1 is not None and resp1["id"] == 1
    assert resp1["result"]["protocolVersion"] == "2025-03-26"
    assert resp1["result"]["serverInfo"]["name"] == "agentic-swe"

    # Notification produced no reply, so second message is req-tools
    assert resp2 is not None and resp2["id"] == "req-tools"
    tool_names = [t["name"] for t in resp2["result"]["tools"]]
    assert "swe_get_handoff_context" in tool_names
    assert "swe_query_knowledge" in tool_names
    assert "swe_run_verification_gate" in tool_names
    assert "swe_control_pipeline" in tool_names

    # Verify write helper roundtrip
    out_check = io.BytesIO()
    write_jsonrpc_message(out_check, {"jsonrpc": "2.0", "id": 9, "result": {"pong": True}})
    out_check.seek(0)
    assert read_jsonrpc_message(out_check) == {
        "jsonrpc": "2.0",
        "id": 9,
        "result": {"pong": True},
    }


def test_mcp_handoff_knowledge_and_resources_scrubbed(tmp_path: Path) -> None:
    cfg = _make_app_config(tmp_path)
    repo_dir = tmp_path / "target_repo"
    base_sha = _init_mini_git_repo(repo_dir)

    wb = MCPWorkbenchService(cfg, default_workspace=repo_dir, probe_cockpit=False)
    handle = wb.workspace_memory.for_workspace(repo_dir)

    # Populate project Wiki & Pitfall RAG
    handle.wiki_manager.apply_updates(
        [
            WikiSectionUpdate(
                file_name="architecture.md",
                heading="Adder Spec",
                content="Always preserve integer return types in calc.py.",
                mode="upsert",
            )
        ],
        commit_sha=base_sha,
    )
    handle.rag_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    pitfall = RAGEntry(
        id="pit_001",
        title="Integer overflow edge case",
        content="Ensure negative numbers work in add().",
        tags=["calc", "math"],
        source="events.jsonl",
    )
    handle.rag_jsonl_path.write_text(pitfall.model_dump_json() + "\n", encoding="utf-8")

    # Persist a halted ProjectState with a secret in failure excerpt to verify scrubbing
    fake_secret = "sk-proj-1234567890abcdefghijklmnop"
    node = TaskNode(
        id="node_calc",
        title="Implement add helper",
        description="Ensure add(a, b) handles ints.",
        target_files=["src/demo/calc.py"],
        test_files=["tests/test_calc.py"],
        context_refs=ContextRefs(
            wiki_sections=["architecture.md#Adder Spec"],
            rag_ids=["pit_001"],
        ),
        interface_contracts=[
            InterfaceContract(
                name="add",
                file_path="src/demo/calc.py",
                signature="def add(a: int, b: int) -> int",
            )
        ],
        acceptance_criteria=["pytest passes on tests/test_calc.py"],
        status="failed",
        verification_evidence={"retained_worktree": str(repo_dir / ".worktrees" / "node_calc")},
        last_failure=NodeFailureRecord(
            round_num=2,
            source="integration_gate",
            fingerprint_id="fp_abc123",
            summary=f"AssertionError with leaked token {fake_secret}",
            raw_excerpt=f"E   AssertionError: token={fake_secret}",
        ),
    )
    state = ProjectState(
        goal="Build demo calculator",
        workspace_root=str(repo_dir),
        status="failed",
        baseline_commit_sha=base_sha,
        plan_summary="Single node calculator plan",
        nodes={"node_calc": node},
        execution_order=["node_calc"],
        current_node_id="node_calc",
    )
    state_path = cfg.paths.workspace_root / "runs" / state.run_id / "state.json"
    state.save(state_path)
    wb.workspace_memory.update_live_pointers(
        repo_dir, run_id=state.run_id, state_path=state_path, events_path=None
    )

    server = AgenticSWEMCPServer(wb)

    # 1. Call `swe_get_handoff_context`
    reply = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {"name": "swe_get_handoff_context", "arguments": {}},
        }
    )
    assert reply is not None and "result" in reply
    structured = reply["result"]["structuredContent"]
    assert structured["has_state"] is True
    assert structured["focus_node"]["id"] == "node_calc"
    assert structured["focus_node"]["retained_worktree"].endswith("node_calc")
    # Secret must be scrubbed from failure summary & excerpt
    assert fake_secret not in json.dumps(structured)
    slice_kinds = {s["kind"] for s in structured["focus_node"]["context_slices"]}
    assert "wiki_section" in slice_kinds
    assert "rag_entry" in slice_kinds

    # 2. Read MCP Resources (`swe://projects`, `swe://wiki/section`, `swe://repomap`, `swe://pitfalls`)
    res_projects = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "resources/read",
            "params": {"uri": "swe://projects"},
        }
    )
    assert res_projects is not None
    proj_data = json.loads(res_projects["result"]["contents"][0]["text"])
    assert proj_data["count"] == 1

    res_wiki = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 12,
            "method": "resources/read",
            "params": {"uri": "swe://wiki/section?ref=architecture.md%23Adder%20Spec"},
        }
    )
    assert res_wiki is not None
    assert "integer return types" in res_wiki["result"]["contents"][0]["text"]

    res_map = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 13,
            "method": "resources/read",
            "params": {"uri": "swe://repomap"},
        }
    )
    assert res_map is not None
    assert "calc.py" in res_map["result"]["contents"][0]["text"]


def test_mcp_verification_gate_marks_node_and_state_completed(tmp_path: Path) -> None:
    cfg = _make_app_config(tmp_path)
    repo_dir = tmp_path / "verify_repo"
    base_sha = _init_mini_git_repo(repo_dir)

    wb = MCPWorkbenchService(cfg, default_workspace=repo_dir, probe_cockpit=False)
    node = TaskNode(
        id="node_fix",
        title="Verify external repair",
        description="External AI IDE fixed calc.py.",
        target_files=["src/demo/calc.py"],
        test_files=["tests/test_calc.py"],
        status="failed",
    )
    state = ProjectState(
        goal="Fix calculator",
        workspace_root=str(repo_dir),
        status="failed",
        baseline_commit_sha=base_sha,
        plan_summary="Fix calc",
        nodes={"node_fix": node},
        execution_order=["node_fix"],
        current_node_id="node_fix",
    )
    state_path = cfg.paths.workspace_root / "runs" / state.run_id / "state.json"
    state.save(state_path)
    wb.workspace_memory.update_live_pointers(
        repo_dir, run_id=state.run_id, state_path=state_path, events_path=None
    )

    server = AgenticSWEMCPServer(wb)
    gate_reply = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 20,
            "method": "tools/call",
            "params": {
                "name": "swe_run_verification_gate",
                "arguments": {
                    "workspace_root": str(repo_dir),
                    "node_id": "node_fix",
                    "mark_verified": True,
                },
            },
        }
    )
    assert gate_reply is not None
    gate_data = gate_reply["result"]["structuredContent"]
    assert gate_data["passed"] is True
    assert gate_data["state_updated"] is True

    reloaded = ProjectState.load(state_path)
    assert reloaded.status == "completed"
    assert reloaded.nodes["node_fix"].status == "completed"
    assert reloaded.nodes["node_fix"].verification_evidence["verified_passed"] is True

    sess = wb.workspace_memory.load_session(repo_dir)
    assert any(r.run_id == state.run_id and r.status == "completed" for r in sess.run_records)


def test_cockpit_dashboard_post_mcp_endpoint_and_auth(tmp_path: Path) -> None:
    cfg = _make_app_config(tmp_path)
    billing = BillingService.from_app_config(cfg)
    runtime = CockpitRuntime(app_config=cfg, billing_service=billing)
    app = DashboardApp(billing, runtime=runtime, html_bytes=b"<head></head>", auth_token="sec_tok")

    # 1. Unauthenticated POST /mcp is rejected with 401
    unauth = app.handle(
        "POST",
        "/mcp",
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}).encode("utf-8"),
    )
    assert unauth.status == 401

    # 2. Authenticated notification returns 202 Accepted
    notif_resp = app.handle(
        "POST",
        "/mcp",
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}).encode("utf-8"),
        headers={"X-Cockpit-Token": "sec_tok"},
    )
    assert notif_resp.status == 202
    assert notif_resp.body == b""

    # 3. Authenticated tools/call swe_control_pipeline(status) reads live CockpitRuntime
    status_resp = app.handle(
        "POST",
        "/mcp",
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "swe_control_pipeline",
                    "arguments": {"action": "status"},
                },
            }
        ).encode("utf-8"),
        headers={"Authorization": "Bearer sec_tok"},
    )
    assert status_resp.status == 200
    body = status_resp.json()
    assert body["id"] == 2
    ctrl = body["result"]["structuredContent"]
    assert ctrl["cockpit_online"] is True
    assert ctrl["live_cockpit"]["running"] is False
