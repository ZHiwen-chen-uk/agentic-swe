"""External handoff must certify the right checkout and steer only the intended run."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest

from agentic_swe.core.billing import BillingService
from agentic_swe.core.state import ContractAmendmentRequest, ProjectState, TaskNode
from agentic_swe.dashboard.run_manager import CockpitRuntime
from agentic_swe.dashboard.server import DashboardApp
from agentic_swe.mcp.server import AgenticSWEMCPServer
from agentic_swe.mcp.workbench import MCPWorkbenchService
from agentic_swe.orchestrator.gates import IntegrationGate
from tests.test_mcp_server import _init_mini_git_repo, _make_app_config


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()


@pytest.fixture
def handoff(tmp_path: Path) -> tuple[MCPWorkbenchService, Path, ProjectState, Path]:
    cfg = _make_app_config(tmp_path)
    repo = tmp_path / "demo"
    base = _init_mini_git_repo(repo)
    wb = MCPWorkbenchService(cfg, default_workspace=repo, probe_cockpit=False)
    node = TaskNode(
        id="n",
        title="Fix add",
        description="Repair the calculator",
        status="failed",
        target_files=["src/demo/calc.py"],
        test_files=["tests/test_calc.py"],
    )
    state = ProjectState(
        goal="Fix add",
        workspace_root=str(repo),
        status="escalated",
        baseline_commit_sha=base,
        last_good_commit_sha=base,
        cost_summary={"total_cost_usd": 0.7},
        current_node_id="n",
        execution_order=["n"],
        nodes={"n": node},
    )
    path = cfg.paths.workspace_root / "runs" / state.run_id / "state.json"
    state.save(path)
    wb.workspace_memory.update_live_pointers(
        repo, run_id=state.run_id, state_path=path, events_path=None
    )
    return wb, repo, state, path


@pytest.mark.parametrize(
    "test_name,source,file_count",
    [
        ("test_failing.py", "def test_required():\n    assert False\n", 5),
        ("test_failing.py", "def test_required():\n    assert False\n", 6),
        ("test_skipped.py", "import pytest\n\ndef test_required():\n    pytest.skip()\n", 6),
        ("not_collected.py", "def test_required():\n    assert False\n", 6),
    ],
)
def test_diagnostic_subset_cannot_certify_missing_node_evidence(
    handoff, test_name: str, source: str, file_count: int
) -> None:
    wb, repo, state, path = handoff
    required = f"tests/{test_name}"
    (repo / required).write_text(source, encoding="utf-8")
    for i in range(file_count - 2):  # Existing calc test plus the required test.
        (repo / f"tests/test_{i}.py").write_text("def test_ok(): pass\n", encoding="utf-8")
    _git(repo, "add", "tests")
    _git(repo, "commit", "-m", "Add contractual and unrelated tests")
    state.nodes["n"].test_files.append(required)
    state.nodes["n"].supplemental_test_files.append(required)
    state.save(path)
    options = {"node_id": "n", "scoped_test_files": ["tests/test_calc.py"], "require_tests": False}
    if test_name == "test_failing.py":
        diagnostic = wb.run_verification_gate(**options)
        if file_count > 5:
            assert diagnostic["passed"] and diagnostic["passed_test_count"] == 1
        else:
            assert not diagnostic["passed"] and diagnostic["failed_test_count"] == 1
    result = wb.run_verification_gate(mark_verified=True, **options)
    assert not result["passed"] and not result["state_updated"]
    if test_name != "test_failing.py":
        assert required in result["combined_failure_output"]
    assert ProjectState.load(path) == state


@pytest.mark.parametrize("scenario", ["exact", "second_edit", "different_node", "missing_digest"])
def test_mcp_uses_only_the_approved_test_revision_for_this_node(handoff, scenario):
    wb, repo, state, path = handoff
    rel = "tests/test_calc.py"
    test = repo / rel
    test.write_text(test.read_text().replace("add(2, 3)", "add(3, 2)"))
    digest = "sha256:" + hashlib.sha256(test.read_bytes()).hexdigest()
    state.amendment_requests.append(
        ContractAmendmentRequest(
            node_id="other" if scenario == "different_node" else "n",
            status="approved",
            applied=True,
            target_test_files=[rel],
            applied_file_digests={} if scenario == "missing_digest" else {rel: digest},
            reason="Check reversed arguments",
            proposed_change="Swap inputs",
        )
    )
    state.save(path)
    _git(repo, "commit", "-am", "Apply approved revision")
    if scenario == "second_edit":
        source = repo / "src/demo/calc.py"
        source.write_text(source.read_text().replace("a + b", "a - b"))
        test.write_text(test.read_text().replace("== 5", "== 1"))
        _git(repo, "commit", "-am", "Change the contract again")
    result = wb.run_verification_gate(node_id="n", mark_verified=True)
    assert result["state_updated"] is (scenario == "exact")
    if scenario != "exact":
        assert "without amendment approval" in result["combined_failure_output"]
        assert ProjectState.load(path) == state


def test_mcp_replaces_all_stale_failure_evidence(handoff):
    wb, repo, state, path = handoff
    state.nodes["n"].verification_evidence = {
        "passed": False,
        "failed_test_count": 1,
        "checks": [{"name": "old", "passed": False}],
        "combined_failure_output": "stale failure",
        "recovery_preserved": True,
    }
    state.save(path)
    result = wb.run_verification_gate(node_id="n", mark_verified=True)
    assert result["state_updated"]
    evidence = ProjectState.load(path).nodes["n"].verification_evidence
    assert evidence["verified_passed"] and evidence["passed"]
    assert evidence["failed_test_count"] == 0 and not evidence["combined_failure_output"]
    assert evidence["checks"] and all(check["passed"] for check in evidence["checks"])
    assert "recovery_preserved" not in evidence
    assert evidence["verified_test_files"] == ["tests/test_calc.py"]
    assert evidence["verified_commit_sha"] == _git(repo, "rev-parse", "HEAD")


def test_uncommitted_fix_is_diagnostic_only_then_committed_fix_is_certified(handoff) -> None:
    wb, repo, state, path = handoff
    source = repo / "src/demo/calc.py"
    fixed = source.read_text(encoding="utf-8")
    source.write_text(fixed.replace("a + b", "a - b"), encoding="utf-8")
    _git(repo, "commit", "-am", "Break add")
    source.write_text(fixed, encoding="utf-8")
    assert wb.run_verification_gate(node_id="n")["passed"]
    for _ in range(2):
        result = wb.run_verification_gate(node_id="n", mark_verified=True)
        assert not result["state_updated"] and "Commit" in result["combined_failure_output"]
        assert ProjectState.load(path) == state
        _git(repo, "add", "src/demo/calc.py")
    _git(repo, "commit", "-m", "Repair add")
    head = _git(repo, "rev-parse", "HEAD")
    for ignored in (".agent_logs/log.txt", ".agent_swe/state", "tests/__pycache__/test.pyc"):
        (repo / ignored).parent.mkdir(parents=True, exist_ok=True)
        (repo / ignored).touch()
    events = path.with_name("events.jsonl")
    events.touch()
    result = wb.run_verification_gate(node_id="n", run_id=state.run_id, mark_verified=True)
    assert result["passed"] and result["state_updated"]
    saved = ProjectState.load(path)
    assert saved.status == "completed" and saved.nodes["n"].commit_sha == head
    assert saved.last_good_commit_sha == saved.checkpoints[-1].git_commit_sha == head
    session = wb.workspace_memory.load_session(repo)
    assert session.last_events_path == str(events)
    assert session.run_records[-1].cost_usd == 0.7


def test_untracked_input_cannot_be_certified_even_if_git_ignored(handoff) -> None:
    wb, repo, state, path = handoff
    untracked = repo / "tests/test_external.py"
    untracked.write_text("def test_pass(): pass\n", encoding="utf-8")
    for _ in range(2):
        result = wb.run_verification_gate(node_id="n", mark_verified=True)
        assert not result["state_updated"]
        assert ProjectState.load(path) == state
        (repo / ".git/info/exclude").write_text("tests/test_external.py\n", encoding="utf-8")


def test_wrong_or_unsafe_target_never_verifies_main_checkout(handoff, monkeypatch) -> None:
    wb, _, state, path = handoff
    verify = Mock(side_effect=AssertionError("Unexpected verification of main checkout"))
    monkeypatch.setattr(IntegrationGate, "verify", verify)
    for kwargs in ({"run_id": "stale"}, {"node_id": "other"}):
        assert not wb.run_verification_gate(mark_verified=True, **kwargs)["state_updated"]
    node = state.nodes["n"]
    for status, dep, retained in [
        ("running", [], None),
        ("escalated", ["unfinished"], None),
        ("escalated", [], {"worktree_path": "elsewhere"}),
    ]:
        state.status = status
        node.depends_on = dep
        node.verification_evidence["retained_worktree"] = retained
        state.save(path)
        result = wb.run_verification_gate(mark_verified=True)
        assert not result["passed"] and not result["state_updated"]
        if retained:
            assert "retry_node" in result["combined_failure_output"]
        assert ProjectState.load(path) == state
    verify.assert_not_called()


def test_online_cockpit_owns_its_workspace_even_if_disk_state_is_stale(
    handoff, monkeypatch
) -> None:
    wb, repo, state, path = handoff
    wb.probe_cockpit = True
    online = httpx.Response(200, json={"running": True, "workspace_root": str(repo)})
    monkeypatch.setattr(httpx, "get", Mock(return_value=online))
    result = wb.run_verification_gate(node_id="n", mark_verified=True)
    assert not result["state_updated"] and "active Cockpit" in result["combined_failure_output"]
    assert ProjectState.load(path) == state


@pytest.mark.parametrize("change", ["state", "head"])
def test_changed_identity_during_verification_is_never_overwritten(
    handoff, monkeypatch, change: str
) -> None:
    wb, repo, state, path = handoff
    original = IntegrationGate.verify

    def concurrent_change(gate):
        report = original(gate)
        assert report.passed
        if change == "state":
            state.status = "running"
            state.save(path)
        else:
            _git(repo, "commit", "--allow-empty", "-m", "Another commit")
        return report

    monkeypatch.setattr(IntegrationGate, "verify", concurrent_change)
    result = wb.run_verification_gate(mark_verified=True)
    assert not result["passed"] and not result["state_updated"]
    assert ProjectState.load(path) == state


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(409, json={"error": "already running"}),
        httpx.Response(401, json={"error": "invalid token"}),
        httpx.Response(200, text="broken"),
        httpx.ReadTimeout("no response"),
    ],
)
def test_remote_failure_never_replays_a_mutation_locally(handoff, monkeypatch, response) -> None:
    wb, _, _, path = handoff
    wb.probe_cockpit, wb.cockpit_token = True, "test"
    local = Mock(side_effect=AssertionError("Local fallback would replay a remote request"))
    monkeypatch.setattr(wb, "_ensure_local_runtime", local)
    monkeypatch.setattr(wb, "run_verification_gate", local)
    post = Mock(side_effect=[response, response])
    monkeypatch.setattr(httpx, "post", post)
    before = path.read_bytes()
    with pytest.raises(RuntimeError, match="Cockpit"):
        wb.control_pipeline("start", goal="new work")
    with pytest.raises(RuntimeError, match="Cockpit"):
        wb.control_pipeline("retry_node", node_id="n")
    assert post.call_count == 2
    assert path.read_bytes() == before
    local.assert_not_called()


def test_only_an_unreachable_cockpit_falls_back_to_local_start(tmp_path, monkeypatch) -> None:
    cfg = _make_app_config(tmp_path)
    wb = MCPWorkbenchService(cfg, default_workspace=tmp_path, cockpit_token="")
    local = Mock()
    monkeypatch.setattr(wb, "_ensure_local_runtime", lambda: local)
    monkeypatch.setattr(
        httpx,
        "get",
        Mock(
            side_effect=[
                httpx.Response(200, json={"running": True}),
                httpx.ReadTimeout("unknown status"),
                httpx.ConnectError("offline"),
            ]
        ),
    )
    with pytest.raises(RuntimeError, match="TOKEN"):
        wb.control_pipeline("start", goal="task")
    with pytest.raises(RuntimeError, match="status"):
        wb.control_pipeline("start", goal="task")
    local.start_run.assert_not_called()
    wb.control_pipeline("start", goal="task")
    local.start_run.assert_called_once()


def test_steering_binds_both_identifiers_across_stdio_and_dashboard(handoff, monkeypatch) -> None:
    wb, repo, state, _ = handoff
    cfg = wb.app_config
    billing = BillingService.from_app_config(cfg)
    runtime = CockpitRuntime(app_config=cfg, billing_service=billing)
    runtime._active_workspace = str(repo)
    runtime._active_run_id = state.run_id
    runtime._running = True
    app = DashboardApp(billing, runtime=runtime, auth_token="test")
    live = MCPWorkbenchService(cfg, live_runtime=runtime)
    assert not live.run_verification_gate(repo, mark_verified=True)["state_updated"]
    with pytest.raises(ValueError, match="workspace"):
        live.control_pipeline("abort", workspace_root=repo.parent, run_id=state.run_id)
    with pytest.raises(ValueError, match="run"):
        live.control_pipeline("abort", workspace_root=repo, run_id="previous")
    assert not runtime.steering.is_aborted

    def post(url, *, json: dict, headers, timeout):
        assert json["workspace_root"] == str(repo)
        assert json["run_id"] == state.run_id
        reply = app.handle(
            "POST", "/api/steering", httpx.Request("POST", url, json=json).content, headers=headers
        )
        return httpx.Response(reply.status, json=reply.json())

    wb.probe_cockpit, wb.cockpit_token = True, "test"
    monkeypatch.setattr(httpx, "post", post)
    server = AgenticSWEMCPServer(wb)
    pause = server.call_tool("swe_control_pipeline", {"action": "pause", "run_id": state.run_id})
    assert not pause.isError and runtime.steering.is_paused
    assert wb.control_pipeline("resume")["ok"] and not runtime.steering.is_paused
    runtime._active_run_id = "next"
    with pytest.raises(RuntimeError, match="active run"):
        wb.control_pipeline("abort")
    assert not runtime.steering.is_aborted
    runtime._active_run_id = state.run_id
    runtime._active_workspace = str(repo.parent)
    with pytest.raises(RuntimeError, match="active workspace"):
        wb.control_pipeline("abort")
    assert not runtime.steering.is_aborted
    runtime._running = False
    with pytest.raises(ValueError, match="No active"):
        runtime.apply_steering("abort")


def test_late_hint_and_worker_callbacks_cannot_reach_the_next_run(tmp_path, monkeypatch) -> None:
    cfg = _make_app_config(tmp_path)
    billing = BillingService.from_app_config(cfg)
    runtime = CockpitRuntime(
        app_config=cfg, billing_service=billing, router_factory=lambda *_: Mock()
    )
    pipeline = Mock()
    monkeypatch.setattr("agentic_swe.dashboard.run_manager.ParallelDAGPipeline", pipeline)
    monkeypatch.setattr("agentic_swe.dashboard.run_manager.threading", Mock())
    first, second = tmp_path / "first", tmp_path / "second"
    for repo in (first, second):
        repo.mkdir()
    run = runtime.start_run(goal="first", workspace_root=str(first), force_workspace=True)
    old = runtime.steering
    old_callback = pipeline.call_args.kwargs["approval_callback"]
    original = old.inject_hint
    previous_tracker = runtime._active_cost_tracker
    previous_limit = previous_tracker.budget_usd
    append = runtime.workspace_memory.append_chat_bubble

    def append_during_start(workspace, **kwargs):
        if Path(workspace) == second:
            with pytest.raises(ValueError, match="初始化"):
                runtime.update_budget(add_usd=1.0)
        return append(workspace, **kwargs)

    monkeypatch.setattr(runtime.workspace_memory, "append_chat_bubble", append_during_start)

    def overlap(hint: str):
        runtime._running = False
        runtime.start_run(goal="second", workspace_root=str(second), force_workspace=True)
        original(hint)

    monkeypatch.setattr(old, "inject_hint", overlap)
    runtime.apply_steering(
        "inject_hint", "from first", workspace_root=str(first), run_id=run["run_id"]
    )
    assert old is not runtime.steering
    assert previous_tracker.budget_usd == previous_limit
    assert old.poll(1).hint == "from first" and runtime.steering.poll(1).action == "continue"
    assert runtime.workspace_memory.load_session(first).chat_messages[-1].text == "from first"
    assert all(
        m.text != "from first" for m in runtime.workspace_memory.load_session(second).chat_messages
    )
    callback = Mock(return_value="old")
    monkeypatch.setattr(old, "wait_for_plan_approval", callback)
    monkeypatch.setattr(runtime.steering, "wait_for_plan_approval", Mock(return_value="new"))
    assert old_callback(None) == "old"
