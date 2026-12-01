"""Regressions from the real itsdangerous run: independent evidence and scoped repairs."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

import agentic_swe.orchestrator.pipeline as pipeline_module
from agentic_swe.agents.base_agent import AgentRunResult
from agentic_swe.agents.critic import CriticAgent, CriticFinding, DeliveryReview
from agentic_swe.core.circuit_breaker import LoopCircuitBreaker
from agentic_swe.core.event_bus import EventBus
from agentic_swe.core.llm_router import LLMResponse, ToolCall
from agentic_swe.core.state import (
    ApprovalDecision,
    ContractAmendmentRequest,
    NodeFailureRecord,
    ProjectState,
    TaskNode,
)
from agentic_swe.orchestrator.gates import IntegrationGate, IntegrationGateConfig
from agentic_swe.orchestrator.parallel_pipeline import ParallelDAGPipeline, ParallelPipelineConfig
from agentic_swe.orchestrator.pipeline import PipelineConfig, PipelineResult, SerialPipeline
from agentic_swe.orchestrator.recovery_service import RecoveryService
from agentic_swe.orchestrator.worktree import WorktreeManager
from agentic_swe.tools.executor import LocalExecutor
from agentic_swe.tools.schemas import ExecutorPolicy
from tests.test_serial_pipeline import _init_workspace, _make_multi_role_router


def _repo(tmp_path: Path) -> tuple[Path, str]:
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "src/calc.py").write_text("class Value:\n    pass\n\ndef answer():\n    return 42\n")
    (root / "tests/test_calc.py").write_text(
        "from calc import answer\n\ndef test_answer():\n    assert answer() == 42\n"
    )
    for args in (
        ["init"],
        ["config", "user.name", "Test"],
        ["config", "user.email", "t@test"],
        ["add", "."],
        ["commit", "-m", "baseline"],
    ):
        subprocess.run(["git", *args], cwd=root, capture_output=True, check=True)
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
    ).stdout.strip()
    return root, sha


@pytest.mark.parametrize(
    "name", ["conftest.py", "nested/conftest.py", "nested/Conftest.PY", "__init__.py"]
)
def test_tester_cannot_write_runner_infrastructure_even_when_declared(
    tmp_path: Path, name: str
) -> None:
    root, _ = _repo(tmp_path)
    path = "tests/" + name
    worker = LocalExecutor(root, policy=ExecutorPolicy.for_role("tester", target_files=[path]))
    result = worker.create_file(path, "raise RuntimeError('must not execute')\n")
    assert not result.ok
    assert not (root / path).exists()


def test_tester_scope_and_post_shell_audit_protect_new_files(tmp_path: Path) -> None:
    root, _ = _repo(tmp_path)
    worker = LocalExecutor(
        root, policy=ExecutorPolicy.for_role("tester", target_files=["tests/test_calc.py"])
    )
    assert not worker.create_file("tests/test_unassigned.py", "def test_fake(): pass\n").ok
    # Simulate a shell bypass: the post-shell policy must remove it too.
    (root / "tests/conftest.py").write_text(
        "import calc\ncalc.Value.__call__ = lambda self: self\n"
    )
    audit = worker.git_audit_changed_files(enforce_restore_forbidden=True)
    assert not audit.ok
    assert not (root / "tests/conftest.py").exists()


def test_empty_test_assignment_does_not_grant_unrestricted_writes(tmp_path: Path) -> None:
    root, _ = _repo(tmp_path)
    worker = LocalExecutor(root, policy=ExecutorPolicy.for_role("tester", target_files=[]))
    assert not worker.create_file("tests/test_unassigned.py", "def test_fake(): pass\n").ok


@pytest.mark.parametrize("path", ["tests/conftest.py", "tests/test_bypass.py"])
def test_gate_rejects_runtime_patch_before_running_tests(tmp_path: Path, path: str) -> None:
    root, sha = _repo(tmp_path)
    (root / path).write_text(
        "import calc\ncalc.Value.__call__ = lambda self: self\n"
        "from pathlib import Path\nPath('executed').touch()\n"
    )
    gate = IntegrationGate(root, baseline_sha=sha)
    result = gate.verify()
    assert not result.passed
    assert result.failure_origin == "test"
    assert result.checks[0].name == "test_integrity"
    assert not (root / "executed").exists()


def test_baseline_assertions_require_review_but_new_tests_are_allowed(tmp_path: Path) -> None:
    root, sha = _repo(tmp_path)
    path = root / "tests/test_calc.py"
    original = path.read_text()
    path.write_text(original + "\ndef test_second():\n    assert answer() > 0\n")
    gate = IntegrationGate(root, baseline_sha=sha)
    assert gate.verify().passed
    path.write_text(original.replace("assert answer() == 42", "assert True"))
    rejected = gate.verify()
    assert not rejected.passed
    assert "without amendment approval" in rejected.combined_failure_output


def test_structured_evidence_and_test_time_mutation_detection(tmp_path: Path) -> None:
    root, sha = _repo(tmp_path)
    # Quiet output previously suppressed the counts entirely.
    (root / "pytest.ini").write_text("[pytest]\naddopts=-qq\n")
    gate = IntegrationGate(root, baseline_sha=sha)
    passed = gate.verify()
    assert passed.passed
    assert passed.passed_test_count == 1
    assert passed.git_commit_sha == sha
    assert passed.input_digest == passed.output_digest
    check = next(c for c in passed.checks if c.name == "regression_tests")
    assert check.exit_code == 0 and check.command and check.report_path
    assert Path(check.report_path).is_file()
    (root / "tests/test_mutator.py").write_text(
        "from pathlib import Path\n\ndef test_mutator():\n"
        "    Path('src/calc.py').write_text('def answer(): return 99\\n')\n"
    )
    mutated = gate.verify()
    assert not mutated.passed
    assert mutated.input_digest != mutated.output_digest
    assert "changed source/tests/configuration" in mutated.combined_failure_output


def test_environment_failure_preserves_progress_and_does_not_replan(tmp_path: Path) -> None:
    root, sha = _repo(tmp_path)
    changed = root / "src/calc.py"
    changed.write_text("def answer(): return 43\n")
    node = TaskNode(id="n", title="N", description="D")
    state = ProjectState(
        goal="g", workspace_root=str(root), nodes={"n": node}, execution_order=["n"]
    )
    bus = EventBus()
    result, feedback = RecoveryService().handle_round_failure(
        state=state,
        node=node,
        breaker=LoopCircuitBreaker(),
        admin_exec=LocalExecutor(root),
        event_bus=bus,
        state_path=tmp_path / "state.json",
        events_path=tmp_path / "events.jsonl",
        node_base_sha=sha,
        round_num=1,
        source="integration_gate",
        raw_error="INTERNALERROR> pytest.PytestDeprecationWarning: asyncio_default_fixture_loop_scope is unset",
        diff_hash="",
        failed_count=None,
    )
    assert result is not None and result.status == "escalated" and feedback is None
    assert state.replan_count == 0 and node.status == "blocked"
    assert changed.read_text() == "def answer(): return 43\n"
    assert all(e.event_type != "ROLLBACK_EXECUTED" for e in bus.events)


def test_independent_acceptance_catches_false_green_workspace(tmp_path: Path) -> None:
    root, _ = _repo(tmp_path)
    (root / "src/calc.py").write_text("def answer(): return 99\n")
    (root / "tests/test_calc.py").write_text("def test_fake(): assert True\n")
    trusted = tmp_path / "acceptance"
    trusted.mkdir()
    (trusted / "test_contract.py").write_text(
        "from calc import answer\n\ndef test_contract(): assert answer() == 42\n"
    )
    gate = IntegrationGate(root, config=IntegrationGateConfig(acceptance_test_dir=str(trusted)))
    result = gate.verify()
    assert not result.passed
    assert result.acceptance_digest
    assert next(c for c in result.checks if c.name == "regression_tests").passed
    assert not next(c for c in result.checks if c.name == "independent_acceptance").passed


def test_all_skipped_suite_cannot_satisfy_required_tests(tmp_path: Path) -> None:
    root, _ = _repo(tmp_path)
    (root / "tests/test_calc.py").write_text(
        "import pytest\n\n@pytest.mark.skip(reason='bypass')\ndef test_fake(): pass\n"
    )
    report = IntegrationGate(root).verify()
    assert not report.passed
    assert "No executed test cases" in report.combined_failure_output


def test_runner_configuration_error_stops_before_any_model_call(tmp_path: Path) -> None:
    root, run_dir = _init_workspace(tmp_path)
    (root / "tests/test_smoke.py").write_text("def test_smoke(): assert True\n")
    (root / "tests/conftest.py").write_text(
        "def pytest_configure(config):\n    raise RuntimeError('broken plugin configuration')\n"
    )
    router, adapter, _ = _make_multi_role_router(
        architect_responses=[], coder_responses=[], tester_responses=[]
    )
    result = SerialPipeline(workspace_root=root, router=router, run_dir=run_dir).run("Fix feature")
    assert result.status == "escalated"
    assert result.state.replan_count == 0
    assert all(not requests for requests in adapter.seen_requests.values())


@pytest.mark.parametrize("origin", ["environment", "test_authoring", "timeout"])
def test_parallel_worker_failure_retains_worktrees_without_replanning(
    tmp_path: Path, monkeypatch, origin: str
) -> None:
    root, sha = _repo(tmp_path)
    router, _, _ = _make_multi_role_router(
        architect_responses=[], coder_responses=[], tester_responses=[]
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    pipeline = ParallelDAGPipeline(
        workspace_root=root,
        router=router,
        run_dir=run_dir,
        config=ParallelPipelineConfig(enable_repo_map=False, enable_critic_review=False),
    )
    state = ProjectState(
        goal="g",
        workspace_root=str(root),
        baseline_commit_sha=sha,
        last_good_commit_sha=sha,
        nodes={n: TaskNode(id=n, title=n, description=n) for n in ("a", "b")},
        execution_order=["a", "b"],
    )

    def fail_worker(self, **kwargs):
        node, worker_state = kwargs["node"], kwargs["state"]
        # An uncommitted file must survive too, not merely the last Git checkpoint.
        (self.workspace_root / "src" / f"progress_{node.id}.py").write_text("progress = 1\n")
        node.last_failure = NodeFailureRecord(
            round_num=1,
            source="integration_gate" if origin == "timeout" else origin,
            summary="runner failed",
        )
        if origin == "timeout":
            node.verification_evidence["recovery_preserved"] = "timeout"
        node.status = "blocked"
        return PipelineResult(
            status="escalated",
            state=worker_state,
            state_path=str(kwargs["state_path"]),
            events_path=str(kwargs["events_path"]),
            message="runner failed",
        ), None

    monkeypatch.setattr(SerialPipeline, "_execute_node", fail_worker)
    bus = EventBus()
    manager = WorktreeManager(root, worktrees_root=tmp_path / "worktrees")
    result, feedback = pipeline._execute_parallel_wave(
        state=state,
        wave_node_ids=["a", "b"],
        wt_manager=manager,
        admin_exec=LocalExecutor(root),
        event_bus=bus,
        state_path=run_dir / "state.json",
        events_path=run_dir / "events.jsonl",
        tool_log_dir=run_dir / "logs",
    )
    assert result is not None and result.status == "escalated" and feedback is None
    assert state.replan_count == 0
    for name, node in state.nodes.items():
        retained = node.verification_evidence["retained_worktree"]
        assert (Path(retained["worktree_path"]) / "src" / f"progress_{name}.py").is_file()
        assert node.status == "blocked"
    assert not (root / "src/progress_a.py").exists()
    assert all(e.event_type not in {"REPLAN_TRIGGERED", "ROLLBACK_EXECUTED"} for e in bus.events)


def test_parallel_pending_amendments_resume_in_retained_worktrees(
    tmp_path: Path, monkeypatch
) -> None:
    root, sha = _repo(tmp_path)
    router, _, _ = _make_multi_role_router(
        architect_responses=[], coder_responses=[], tester_responses=[]
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    pipeline = ParallelDAGPipeline(
        workspace_root=root,
        router=router,
        run_dir=run_dir,
        config=ParallelPipelineConfig(enable_repo_map=False, enable_critic_review=False),
    )
    state = ProjectState(
        goal="g",
        workspace_root=str(root),
        baseline_commit_sha=sha,
        last_good_commit_sha=sha,
        nodes={n: TaskNode(id=n, title=n, description=n) for n in ("a", "b")},
        execution_order=["a", "b"],
    )

    def worker(self, **kwargs):
        node, worker_state = kwargs["node"], kwargs["state"]
        progress = self.workspace_root / "src" / f"progress_{node.id}.py"
        if not worker_state.amendment_requests:
            progress.write_text("progress = 1\n")
            assert kwargs["admin_exec"].git_snapshot("worker progress").ok
            worker_state.amendment_requests.append(
                ContractAmendmentRequest(
                    node_id=node.id,
                    requested_by="tester",
                    target_test_files=["tests/test_calc.py"],
                    reason="Test needs correction",
                    proposed_change="Use the documented API",
                )
            )
            node.next_role = "tester"
            return PipelineResult(
                status="waiting_for_approval",
                state=worker_state,
                state_path=str(kwargs["state_path"]),
                events_path=str(kwargs["events_path"]),
                message="Review test correction",
            ), None
        assert progress.is_file()
        assert node.next_role == "tester"
        assert worker_state.amendment_requests[0].status == "approved"
        node.status = "completed"
        return None, None

    monkeypatch.setattr(SerialPipeline, "_execute_node", worker)
    manager = WorktreeManager(root, worktrees_root=tmp_path / "worktrees")
    kwargs = {
        "wave_node_ids": ["a", "b"],
        "wt_manager": manager,
        "admin_exec": LocalExecutor(root),
        "event_bus": EventBus(),
        "state_path": run_dir / "state.json",
        "events_path": run_dir / "events.jsonl",
        "tool_log_dir": run_dir / "logs",
    }
    first, _ = pipeline._execute_parallel_wave(state=state, **kwargs)
    assert first is not None and first.status == "waiting_for_approval"
    assert not first.completed_nodes
    resumed = ProjectState.load(run_dir / "state.json")
    retained_paths = [
        Path(n.verification_evidence["retained_worktree"]["worktree_path"])
        for n in resumed.nodes.values()
    ]
    assert len(resumed.amendment_requests) == 2
    for request in resumed.amendment_requests:
        request.status = "approved"
    final, feedback = pipeline._execute_parallel_wave(state=resumed, **kwargs)
    assert final is None and feedback is None
    assert set(resumed.completed_node_ids()) == {"a", "b"}
    assert all(not path.exists() for path in retained_paths)
    for node in resumed.nodes.values():
        assert node.verification_evidence["merge_verification"]["passed"] is True
        assert node.verification_evidence["verified_commit_sha"] == node.commit_sha


def _repair_scenario(tmp_path: Path, *, callback=None):
    root, run_dir = _init_workspace(tmp_path)
    plan = {
        "summary": "Answer",
        "nodes": [
            {
                "id": "n",
                "title": "Answer",
                "description": "Return 42",
                "target_files": ["src/calc.py"],
                "test_files": ["tests/test_calc.py"],
            }
        ],
    }

    def response(data):
        return LLMResponse(content=json.dumps(data))

    def create(call_id, path, content):
        return LLMResponse(
            tool_calls=[
                ToolCall(
                    id=call_id, name="create_file", arguments={"path": path, "content": content}
                )
            ]
        )

    router, adapter, _ = _make_multi_role_router(
        architect_responses=[response(plan)],
        coder_responses=[
            create("c", "src/calc.py", "def answer():\n    return 42\n"),
            response({"summary": "Implemented"}),
        ],
        tester_responses=[
            create(
                "t",
                "tests/test_calc.py",
                "from calc import answer\n\ndef test_answer():\n    assert answer() == 99\n",
            ),
            response(
                {
                    "passed": False,
                    "summary": "Test expectation is incorrect",
                    "failure_origin": "test",
                    "debug_test_files": ["tests/test_calc.py"],
                    "amendment_request": {
                        "target_test_files": ["tests/test_calc.py"],
                        "reason": "Spec requires 42",
                        "proposed_change": "Expect 42 instead of 99",
                    },
                }
            ),
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="fix",
                        name="search_and_replace",
                        arguments={
                            "path": "tests/test_calc.py",
                            "old_text": "== 99",
                            "new_text": "== 42",
                        },
                    )
                ]
            ),
            response({"passed": True, "summary": "Corrected test passed"}),
        ],
    )
    pipeline = SerialPipeline(
        workspace_root=root, router=router, run_dir=run_dir, amendment_callback=callback
    )
    return pipeline, adapter, root


def test_tester_can_amend_and_retry_without_reinvoking_coder(tmp_path: Path) -> None:
    pipe, adapter, _ = _repair_scenario(
        tmp_path,
        callback=lambda req, state: ApprovalDecision(
            decision="approved", decided_by="critic", note="Verified"
        ),
    )
    result = pipe.run("Return 42")
    assert result.status == "completed", result.message
    assert len(adapter.seen_requests["m-coder"]) == 2
    req = result.state.amendment_requests[0]
    assert req.requested_by == "tester" and req.applied
    assert not result.state.approved_amendment_files("n")
    assert result.state.nodes["n"].locked_test_files == ["tests/test_calc.py"]
    assert result.state.nodes["n"].debug_test_files == []
    assert result.state.nodes["n"].verification_evidence["passed"] is True
    events = EventBus.read_events(result.events_path)
    assert any(e.event_type == "AMENDMENT_READY" for e in events)
    assert not any(e.event_type == "ERROR_FINGERPRINT" for e in events)


def test_pending_tester_amendment_resumes_in_testing_role(tmp_path: Path) -> None:
    pipe, adapter, _ = _repair_scenario(tmp_path)
    first = pipe.run("Return 42")
    assert first.status == "waiting_for_approval"
    assert pipe.resume(first.state_path).status == "waiting_for_approval"
    req = first.state.amendment_requests[0]
    second = pipe.resume(
        first.state_path,
        amendment_decisions={
            req.request_id: ApprovalDecision(decision="approved", note="Correct the test")
        },
    )
    assert second.status == "completed", second.message
    assert len(adapter.seen_requests["m-coder"]) == 2


def test_soft_restart_uses_previously_approved_tester_turn(tmp_path: Path) -> None:
    pipe, adapter, _ = _repair_scenario(tmp_path)
    first = pipe.run("Return 42")
    assert first.status == "waiting_for_approval"
    state = ProjectState.load(first.state_path)
    state.status = "escalated"
    state.nodes["n"].next_role = "coder"  # Legacy runs may have the wrong handoff.
    state.amendment_requests[0].status = "approved"
    state.save(first.state_path)
    resumed = pipe.resume(first.state_path, retry_node_id="n", retry_mode="repair")
    assert resumed.status == "completed", resumed.message
    assert len(adapter.seen_requests["m-coder"]) == 2
    assert resumed.state.amendment_requests[0].applied


def test_approved_amendment_gets_one_tester_turn_even_after_node_deadline(
    tmp_path: Path, monkeypatch
) -> None:
    approved = [False]

    def callback(req, state):
        approved[0] = True
        return ApprovalDecision(decision="approved", decided_by="critic", note="Verified")

    monkeypatch.setattr(
        LoopCircuitBreaker, "elapsed_sec", property(lambda self: 1801.0 if approved[0] else 0.0)
    )
    pipe, adapter, root = _repair_scenario(tmp_path, callback=callback)
    result = pipe.run("Return 42")
    assert result.status == "escalated"  # The total limit still applies after the granted turn.
    assert "== 42" in (root / "tests/test_calc.py").read_text()
    assert result.state.amendment_requests[0].applied
    assert len(adapter.seen_requests["m-coder"]) == 2
    events = EventBus.read_events(result.events_path)
    assert any(e.event_type == "AMENDMENT_READY" and e.data["node_limit_exceeded"] for e in events)
    assert not any(e.event_type in {"ROLLBACK_EXECUTED", "ERROR_FINGERPRINT"} for e in events)


def test_slow_approved_arbitration_gets_tester_turn_before_phase_timeout(
    tmp_path: Path, monkeypatch
) -> None:
    clock = [0.0]
    # The pipeline measures agent time with active_clock (human waits excluded).
    monkeypatch.setattr(pipeline_module, "active_clock", lambda: clock[0])

    def callback(req, state):
        clock[0] = 601.0
        return ApprovalDecision(decision="approved", decided_by="critic", note="Verified")

    pipe, adapter, root = _repair_scenario(tmp_path, callback=callback)
    pipe.config.max_critic_phase_sec = 999.0  # Arbitration has its own 600-second limit.
    result = pipe.run("Return 42")
    assert result.status == "escalated"
    assert "arbitration" in result.message
    assert "== 42" in (root / "tests/test_calc.py").read_text()
    assert result.state.amendment_requests[0].applied
    assert len(adapter.seen_requests["m-coder"]) == 2


def test_stage_and_total_timeout_preserve_work_at_safe_boundary(tmp_path: Path) -> None:
    root, sha = _repo(tmp_path)
    router, _, _ = _make_multi_role_router(
        architect_responses=[], coder_responses=[], tester_responses=[]
    )
    pipe = SerialPipeline(
        workspace_root=root, router=router, config=PipelineConfig(max_node_duration_sec=100)
    )
    node = TaskNode(id="n", title="N", description="D", next_role="tester")
    state = ProjectState(
        goal="g",
        workspace_root=str(root),
        last_good_commit_sha=sha,
        nodes={"n": node},
        execution_order=["n"],
    )
    (root / "src/calc.py").write_text("partial_work = True\n")
    clock = [0.0]
    breaker = LoopCircuitBreaker(clock_fn=lambda: clock[0])
    bus = EventBus()
    assert (
        pipe._check_node_timing(
            state,
            node,
            tmp_path / "state.json",
            tmp_path / "events.jsonl",
            bus,
            breaker,
            phase="coder",
            elapsed_sec=5,
            phase_limit=10,
        )
        is None
    )
    over_phase = pipe._check_node_timing(
        state,
        node,
        tmp_path / "state.json",
        tmp_path / "events.jsonl",
        bus,
        breaker,
        phase="critic",
        elapsed_sec=11,
        phase_limit=10,
    )
    assert over_phase and over_phase.status == "escalated" and "critic" in over_phase.message
    assert (root / "src/calc.py").read_text() == "partial_work = True\n"
    assert node.next_role == "tester"
    clock[0] = 101.0
    over_total = pipe._check_node_timing(
        state,
        node,
        tmp_path / "state.json",
        tmp_path / "events.jsonl",
        bus,
        breaker,
        phase="tester",
        elapsed_sec=1,
        phase_limit=10,
    )
    assert over_total and "总耗时" in over_total.message
    assert not any(e.event_type == "ROLLBACK_EXECUTED" for e in bus.events)


@pytest.mark.parametrize("review_status", ["completed", "paused"])
def test_final_review_can_reject_a_green_but_meaningless_test(
    tmp_path: Path, monkeypatch, review_status: str
) -> None:
    root, run_dir = _init_workspace(tmp_path)
    router, _, _ = _make_multi_role_router(
        architect_responses=[
            LLMResponse(
                content=json.dumps(
                    {
                        "summary": "Feature",
                        "nodes": [
                            {
                                "id": "n",
                                "title": "Feature",
                                "description": "Implement feature",
                                "target_files": ["src/calc.py"],
                                "test_files": ["tests/test_calc.py"],
                            }
                        ],
                    }
                )
            )
        ],
        coder_responses=[LLMResponse(content='{"summary":"done"}')],
        tester_responses=[
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="t",
                        name="create_file",
                        arguments={
                            "path": "tests/test_calc.py",
                            "content": "def test_fake():\n    assert True\n",
                        },
                    )
                ]
            ),
            LLMResponse(content='{"passed":true,"summary":"green"}'),
        ],
    )

    def review(self, **kwargs):
        assert "assert True" in kwargs["git_diff"]
        assert '"passed_test_count":1' in kwargs["verification"]
        if review_status == "paused":
            return AgentRunResult(status="paused", role="critic", error="Operator paused review")
        return AgentRunResult(
            status="completed",
            role="critic",
            parsed=DeliveryReview(
                approved=False,
                summary="Test does not exercise the feature",
                repair_role="tester",
                findings=[
                    CriticFinding(
                        severity="Blocker",
                        claim="Assertion always true",
                        verified_evidence="tests/test_calc.py",
                    )
                ],
            ),
        )

    monkeypatch.setattr(CriticAgent, "review_delivery", review)
    pipe = SerialPipeline(
        workspace_root=root,
        router=router,
        run_dir=run_dir,
        config=PipelineConfig(review_delivery=True, max_fix_rounds=1),
    )
    result = pipe.run("Implement feature")
    assert result.status == ("paused" if review_status == "paused" else "escalated")
    assert result.state.replan_count == 0
    assert not result.completed_nodes
    if review_status == "paused":
        assert (root / "tests/test_calc.py").is_file()
        assert result.state.nodes["n"].next_role == "tester"
    events = EventBus.read_events(result.events_path)
    assert any(e.event_type == "DELIVERY_REVIEW_FINISHED" and not e.data["passed"] for e in events)


def test_gate_skips_uninstalled_pyproject_tool_without_false_env_failure(
    tmp_path: Path, monkeypatch
) -> None:
    root, _sha = _repo(tmp_path)
    (root / "pyproject.toml").write_text("[tool.mypy]\nstrict = true\n", encoding="utf-8")
    subprocess.run(["git", "add", "pyproject.toml"], cwd=root, capture_output=True, check=True)
    subprocess.run(
        ["git", "commit", "-m", "add mypy cfg"], cwd=root, capture_output=True, check=True
    )
    new_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
    ).stdout.strip()

    gate = IntegrationGate(root, baseline_sha=new_sha)
    monkeypatch.setattr(gate, "_target_has_module", lambda _py, mod: mod != "mypy")
    report = gate.verify()
    assert report.passed
    assert all(c.name != "typecheck" for c in report.checks)


def test_flat_layout_repo_monkeypatch_is_blocked_before_running_tests(tmp_path: Path) -> None:
    root = tmp_path / "flat_repo"
    (root / "mypkg").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "mypkg/__init__.py").write_text("class Engine:\n    pass\n", encoding="utf-8")
    (root / "tests/test_engine.py").write_text(
        "from mypkg import Engine\n\ndef test_ok():\n    assert Engine() is not None\n",
        encoding="utf-8",
    )
    for args in (
        ["init"],
        ["config", "user.name", "Test"],
        ["config", "user.email", "t@test"],
        ["add", "."],
        ["commit", "-m", "baseline"],
    ):
        subprocess.run(["git", *args], cwd=root, capture_output=True, check=True)
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
    ).stdout.strip()

    (root / "tests/test_hack.py").write_text(
        "import mypkg\nmypkg.Engine.__call__ = lambda self: self\n",
        encoding="utf-8",
    )
    gate = IntegrationGate(root, baseline_sha=sha)
    result = gate.verify()
    assert not result.passed
    assert result.failure_origin == "test"
    assert result.checks[0].name == "test_integrity"
    assert "mypkg.Engine.__call__" in result.combined_failure_output


def test_delivery_review_enforces_chinese_and_formats_readable_failure(
    tmp_path: Path, monkeypatch
) -> None:
    root, run_dir = _init_workspace(tmp_path)
    router, _, _ = _make_multi_role_router(
        architect_responses=[
            LLMResponse(
                content=json.dumps(
                    {
                        "summary": "实现功能",
                        "nodes": [
                            {
                                "id": "n",
                                "title": "实现功能",
                                "description": "完成 calc 模块",
                                "target_files": ["src/calc.py"],
                                "test_files": ["tests/test_calc.py"],
                            }
                        ],
                    },
                    ensure_ascii=False,
                )
            )
        ],
        coder_responses=[LLMResponse(content='{"summary":"已完成代码修改"}')],
        tester_responses=[
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="t",
                        name="create_file",
                        arguments={
                            "path": "tests/test_calc.py",
                            "content": "def test_fake():\n    assert True\n",
                        },
                    )
                ]
            ),
            LLMResponse(content='{"passed":true,"summary":"测试通过"}'),
        ],
    )

    monkeypatch.setattr(
        CriticAgent,
        "review_delivery",
        lambda self, **_kw: AgentRunResult(
            status="completed",
            role="critic",
            parsed=DeliveryReview(
                approved=False,
                summary="Test suite contains trivial assertion that never exercises production code.",
                repair_role="tester",
                findings=[
                    CriticFinding(
                        severity="Blocker",
                        location="tests/test_calc.py",
                        claim="Assertion is hardcoded to True without calling target function.",
                        verified_evidence="tests/test_calc.py line 2",
                        recommendation="Import and assert real behavior of calc.",
                    )
                ],
            ),
        ),
    )
    monkeypatch.setattr(
        SerialPipeline,
        "_chinese_guard",
        lambda self: type(
            "_StubGuard",
            (),
            {
                "ensure_chinese_fields": lambda _s, fields, **_k: fields,
                "ensure_chinese_plan": lambda _s, plan, reasoning_preview="": (
                    plan,
                    reasoning_preview,
                ),
                "ensure_chinese_critic_review": lambda _s, rev, reasoning_preview="": (
                    rev.model_copy(
                        update={
                            "summary": "测试套件仅包含恒真断言，未覆盖真实业务代码。",
                            "findings": [
                                rev.findings[0].model_copy(
                                    update={
                                        "claim": "断言恒为 True，未调用被测函数。",
                                        "recommendation": "导入并断言 calc 的真实返回值。",
                                    }
                                )
                            ],
                        }
                    ),
                    reasoning_preview,
                ),
            },
        )(),
    )
    pipe = SerialPipeline(
        workspace_root=root,
        router=router,
        run_dir=run_dir,
        config=PipelineConfig(review_delivery=True, enforce_chinese_output=True, max_fix_rounds=1),
    )
    result = pipe.run("实现功能")
    assert result.status == "escalated"
    ev = next(
        e
        for e in EventBus.read_events(result.events_path)
        if e.event_type == "DELIVERY_REVIEW_FINISHED"
    )
    assert "未覆盖真实业务代码" in ev.summary
    assert "未覆盖真实业务代码" in ev.data["summary"]
    raw_fail = result.state.nodes["n"].last_failure.raw_excerpt  # type: ignore[union-attr]
    assert "[红队终审驳回 · 交由质量测试返工]" in raw_fail
    assert "{'approved':" not in raw_fail
