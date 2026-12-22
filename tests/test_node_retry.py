"""Restart interrupted tasks without replaying completed work."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from agentic_swe.agents.base_agent import AgentRunResult
from agentic_swe.agents.critic import CriticAgent, DeliveryReview
from agentic_swe.config import AppConfig
from agentic_swe.core.billing import BillingCalibrationStore, BillingService
from agentic_swe.core.circuit_breaker import LoopCircuitBreaker
from agentic_swe.core.event_bus import EventBus
from agentic_swe.core.llm_router import LLMResponse, ToolCall
from agentic_swe.core.state import ProjectState, TaskNode
from agentic_swe.dashboard.run_manager import CockpitRuntime
from agentic_swe.dashboard.server import DashboardApp
from agentic_swe.orchestrator.gates import IntegrationGateConfig
from agentic_swe.orchestrator.pipeline import PipelineConfig, SerialPipeline
from agentic_swe.orchestrator.recovery_service import RecoveryService
from agentic_swe.tools.executor import LocalExecutor
from tests.test_serial_pipeline import _make_multi_role_router
from tests.test_verification_integrity import _repo


def _state(root: Path, sha: str) -> ProjectState:
    return ProjectState(
        run_id="run_retry",
        goal="three tasks",
        workspace_root=str(root),
        status="escalated",
        baseline_commit_sha=sha,
        last_good_commit_sha=sha,
        nodes={
            "one": TaskNode(
                id="one", title="one", description="done", status="completed", commit_sha=sha
            ),
            "two": TaskNode(
                id="two",
                title="two",
                description="failed",
                status="failed",
                depends_on=["one"],
                fix_rounds=3,
            ),
            "three": TaskNode(id="three", title="three", description="waiting", depends_on=["two"]),
        },
        execution_order=["one", "two", "three"],
    )


@pytest.mark.parametrize("mode, expected", [("repair", "coder"), ("verify", "tester")])
def test_retry_preserves_completed_node_and_continues_remaining_plan(
    tmp_path: Path, monkeypatch, mode: str, expected: str
) -> None:
    root, sha = _repo(tmp_path)
    state = _state(root, sha)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    state_path = run_dir / "state.json"
    state.save(state_path)
    router, adapter, _ = _make_multi_role_router(
        architect_responses=[], coder_responses=[], tester_responses=[]
    )
    pipe = SerialPipeline(
        workspace_root=root,
        router=router,
        run_dir=run_dir,
        config=PipelineConfig(gate=IntegrationGateConfig(preflight_environment=False)),
    )
    calls = []

    def execute_node(**kwargs):
        node = kwargs["node"]
        calls.append((node.id, node.next_role))
        node.status = "completed"
        return None, None

    monkeypatch.setattr(pipe, "_execute_node", execute_node)
    (root / "src/calc.py").write_text("value = 'manual change'\n")
    result = pipe.resume(state_path, retry_node_id="two", retry_mode=mode)
    assert result.status == "completed"
    assert calls == [("two", expected), ("three", "coder")]
    assert result.state.nodes["one"].commit_sha == sha
    assert "manual change" in (root / "src/calc.py").read_text()
    assert all(not calls for calls in adapter.seen_requests.values())


def test_retry_refuses_unmet_dependency_completed_node_and_unrelated_commit(tmp_path: Path) -> None:
    root, sha = _repo(tmp_path)
    state = _state(root, sha)
    router, _, _ = _make_multi_role_router(
        architect_responses=[], coder_responses=[], tester_responses=[]
    )
    pipe = SerialPipeline(workspace_root=root, router=router)
    with pytest.raises(ValueError, match="前置"):
        pipe._prepare_node_retry(state, "three", "repair")
    with pytest.raises(ValueError, match="已完成"):
        pipe._prepare_node_retry(state, "one", "repair")
    (root / "src/calc.py").write_text("other = True\n")
    subprocess.run(["git", "add", "."], cwd=root, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "unrelated user commit"], cwd=root, check=True, capture_output=True
    )
    pipe._prepare_node_retry(state, "two", "verify")
    assert state.nodes["two"].retry_checkpoint_base_sha != sha


def _real_retry_setup(tmp_path: Path, *, coder_responses, tester_responses):
    root, sha = _repo(tmp_path)
    state = _state(root, sha)
    state.nodes.pop("three")
    state.execution_order.remove("three")
    state.nodes["two"].target_files = ["src/calc.py"]
    state.nodes["two"].test_files = ["tests/test_calc.py"]
    state.nodes["two"].locked_test_files = ["tests/test_calc.py"]
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    state_path = run_dir / "state.json"
    state.save(state_path)
    router, adapter, _ = _make_multi_role_router(
        architect_responses=[], coder_responses=coder_responses, tester_responses=tester_responses
    )
    pipe = SerialPipeline(
        workspace_root=root,
        router=router,
        run_dir=run_dir,
        config=PipelineConfig(gate=IntegrationGateConfig(preflight_environment=False)),
    )
    return root, sha, state_path, pipe, adapter


def test_soft_restart_routes_tester_implementation_failure_back_to_coder(tmp_path: Path) -> None:
    root, _, state_path, pipe, adapter = _real_retry_setup(
        tmp_path,
        coder_responses=[
            LLMResponse(content='{"summary":"checked"}'),
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="c",
                        name="search_and_replace",
                        arguments={
                            "path": "src/calc.py",
                            "old_text": "def answer():",
                            "new_text": "new_feature = True\n\ndef answer():",
                        },
                    )
                ]
            ),
            LLMResponse(content='{"summary":"implemented"}'),
        ],
        tester_responses=[
            LLMResponse(
                content=json.dumps(
                    {
                        "passed": False,
                        "summary": "feature missing",
                        "failure_origin": "implementation",
                    }
                )
            ),
            LLMResponse(content=json.dumps({"passed": True, "summary": "verified"})),
        ],
    )
    result = pipe.resume(state_path, retry_node_id="two", retry_mode="repair")
    assert result.status == "completed", result.message
    assert len(adapter.seen_requests["m-coder"]) == 3
    assert "new_feature = True" in (root / "src/calc.py").read_text()
    finished = [
        e for e in EventBus.read_events(result.events_path) if e.event_type == "TESTER_FINISHED"
    ]
    assert [e.data["verified_passed"] for e in finished] == [False, True]


def test_external_fix_failure_waits_without_coder_or_rollback_and_preserves_commits(
    tmp_path: Path,
) -> None:
    root, _, state_path, pipe, adapter = _real_retry_setup(
        tmp_path,
        coder_responses=[],
        tester_responses=[
            LLMResponse(
                content=json.dumps(
                    {
                        "passed": False,
                        "summary": "feature missing",
                        "failure_origin": "implementation",
                    }
                )
            ),
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="tamper",
                        name="search_and_replace",
                        arguments={
                            "path": "tests/test_calc.py",
                            "old_text": ">= 42",
                            "new_text": ">= 0",
                        },
                    )
                ]
            ),
            LLMResponse(content=json.dumps({"passed": True, "summary": "verified"})),
        ],
    )
    path = root / "src/calc.py"
    path.write_text(path.read_text() + "\nexternal_fix = 1\n")
    test_path = root / "tests/test_calc.py"
    test_path.write_text(test_path.read_text().replace("== 42", ">= 42"))
    subprocess.run(["git", "add", "."], cwd=root, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "manual external fix"], cwd=root, check=True, capture_output=True
    )
    user_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
    ).stdout.strip()
    failed = pipe.resume(state_path, retry_node_id="two", retry_mode="verify")
    assert failed.status == "escalated"
    assert "external_fix = 1" in path.read_text()
    assert ">= 42" in test_path.read_text()
    assert not adapter.seen_requests["m-coder"]
    assert not any(
        e.event_type == "ROLLBACK_EXECUTED" for e in EventBus.read_events(failed.events_path)
    )
    path.write_text(path.read_text() + "\nexternal_fix_2 = 2\n")
    passed = pipe.resume(state_path, retry_node_id="two", retry_mode="verify")
    assert passed.status == "completed", passed.message
    assert "external_fix_2 = 2" in path.read_text()
    assert ">= 42" in test_path.read_text()
    assert (
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", user_sha, "HEAD"],
            cwd=root,
            capture_output=True,
            check=False,
        ).returncode
        == 0
    )
    assert not adapter.seen_requests["m-coder"]


def test_soft_retry_stops_without_discarding_work_when_no_progress(tmp_path: Path) -> None:
    root, sha = _repo(tmp_path)
    state = _state(root, sha)
    node = state.nodes["two"]
    node.retry_active = True
    path = root / "src/calc.py"
    path.write_text(path.read_text() + "\npartial_fix = True\n")
    breaker = LoopCircuitBreaker()
    service = RecoveryService()
    bus = EventBus()
    kwargs = {
        "state": state,
        "node": node,
        "breaker": breaker,
        "admin_exec": LocalExecutor(root),
        "event_bus": bus,
        "state_path": tmp_path / "state.json",
        "events_path": tmp_path / "events.jsonl",
        "node_base_sha": sha,
        "source": "test_authoring",
        "raw_error": "unchanged problem",
        "diff_hash": "same",
        "failed_count": 1,
    }
    assert service.handle_round_failure(round_num=1, **kwargs) == (None, None)
    result, feedback = service.handle_round_failure(round_num=2, **kwargs)
    assert result and result.status == "escalated" and feedback is None
    assert "partial_fix = True" in path.read_text()
    assert all(e.event_type != "ROLLBACK_EXECUTED" for e in bus.events)


@pytest.mark.parametrize("change_after_pause", [False, True])
def test_soft_restart_resumes_critic_only_for_unchanged_verified_inputs(
    tmp_path: Path,
    monkeypatch,
    change_after_pause: bool,
) -> None:
    root, _, state_path, pipe, adapter = _real_retry_setup(
        tmp_path,
        coder_responses=[LLMResponse(content='{"summary":"done"}')],
        tester_responses=[
            LLMResponse(content='{"passed":true,"summary":"verified"}'),
            LLMResponse(content='{"passed":true,"summary":"verified again"}'),
        ],
    )
    pipe.config.review_delivery = True
    calls = []

    def review(self, **kwargs):
        calls.append("review")
        if len(calls) == 1:
            return AgentRunResult(status="paused", role="critic", error="paused")
        return AgentRunResult(
            status="completed",
            role="critic",
            parsed=DeliveryReview(approved=True, summary="approved"),
        )

    monkeypatch.setattr(CriticAgent, "review_delivery", review)
    paused = pipe.resume(state_path, retry_node_id="two", retry_mode="repair")
    assert paused.status == "paused"
    assert paused.state.nodes["two"].resume_stage == "critic"
    if change_after_pause:
        path = root / "src/calc.py"
        path.write_text(path.read_text() + "\nmanual_change = True\n")
    result = pipe.resume(state_path, retry_node_id="two", retry_mode="repair")
    assert result.status == "completed", result.message
    assert calls == ["review", "review"]
    assert len(adapter.seen_requests["m-coder"]) == 1
    assert len(adapter.seen_requests["m-tester"]) == (2 if change_after_pause else 1)


def test_dashboard_retry_api_reuses_selected_run_and_executes_remaining_nodes(
    tmp_path: Path, monkeypatch
) -> None:
    root, sha = _repo(tmp_path)
    cfg = AppConfig.load(project_root=Path(__file__).resolve().parents[1])
    cfg.paths.workspace_root = tmp_path / "runtime"
    cfg.paths.log_dir = cfg.paths.workspace_root / "logs"
    cfg.paths.rag_dir = cfg.paths.workspace_root / "rag"
    cfg.paths.global_wiki_dir = cfg.paths.workspace_root / "global_wiki"
    cfg.paths.ensure_dirs()
    state = _state(root, sha)
    state_path = cfg.paths.workspace_root / "runs" / state.run_id / "state.json"
    state_path.parent.mkdir(parents=True)
    state.save(state_path)
    router, _, _ = _make_multi_role_router(
        architect_responses=[], coder_responses=[], tester_responses=[]
    )
    billing = BillingService(
        cfg.registry,
        calibration_store=BillingCalibrationStore(tmp_path / "billing.json"),
        scan_roots=[tmp_path],
    )
    runtime = CockpitRuntime(
        app_config=cfg, billing_service=billing, router_factory=lambda cfg, tracker: router
    )
    runtime._active_workspace = str(root)
    runtime._active_run_id = state.run_id
    runtime._active_state_path = state_path
    runtime._active_events_path = state_path.parent / "events.jsonl"
    runtime.workspace_memory.update_live_pointers(
        root,
        run_id=state.run_id,
        state_path=state_path,
        events_path=runtime._active_events_path,
        last_status=state.status,
    )
    calls = []

    def execute_node(self, **kwargs):
        node = kwargs["node"]
        calls.append((node.id, node.next_role))
        node.status = "completed"
        return None, None

    monkeypatch.setattr(SerialPipeline, "_execute_node", execute_node)
    app = DashboardApp(billing, runtime=runtime)
    invalid = app.handle(
        "POST",
        "/api/runs/retry-node",
        json.dumps({"run_id": state.run_id, "node_id": "three", "mode": "verify"}).encode(),
    )
    assert invalid.status == 400
    assert (
        runtime.workspace_memory.load_session(root).ensure_normalized().last_status == state.status
    )
    assert not runtime.cockpit_status()["running"]

    recorded_while_running = []
    record = runtime.workspace_memory.record_run_outcome

    def record_run(*args, **kwargs):
        recorded_while_running.append(runtime.cockpit_status()["running"])
        return record(*args, **kwargs)

    monkeypatch.setattr(runtime.workspace_memory, "record_run_outcome", record_run)
    response = app.handle(
        "POST",
        "/api/runs/retry-node",
        json.dumps({"run_id": state.run_id, "node_id": "two", "mode": "verify"}).encode(),
    )
    assert response.status == 200, response.json()
    runtime._run_thread.join(timeout=40)
    assert not runtime._run_thread.is_alive()
    assert recorded_while_running == [True]
    assert not runtime.cockpit_status()["running"]
    final = ProjectState.load(state_path)
    assert final.status == "completed"
    assert calls == [("two", "tester"), ("three", "coder")]
    assert final.nodes["one"].commit_sha == sha
