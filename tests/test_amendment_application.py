"""An approval is used only when its named files actually change."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentic_swe.core.event_bus import EventBus
from agentic_swe.core.llm_router import LLMResponse, ToolCall
from agentic_swe.core.state import ContractAmendmentRequest, ProjectState, TaskNode
from agentic_swe.orchestrator.gates import IntegrationGateConfig
from agentic_swe.orchestrator.pipeline import PipelineConfig, SerialPipeline
from tests.test_serial_pipeline import _make_multi_role_router
from tests.test_verification_integrity import _repo


def _prepared(root: Path, sha: str) -> ProjectState:
    node = TaskNode(
        id="n",
        title="n",
        description="Add test",
        status="blocked",
        next_role="tester",
        test_files=["tests/test_calc.py"],
        locked_test_files=["tests/test_calc.py"],
    )
    req = ContractAmendmentRequest(
        node_id="n",
        requested_by="tester",
        status="approved",
        target_test_files=["tests/test_calc.py"],
        reason="Add coverage",
        proposed_change="Add a test",
    )
    return ProjectState(
        goal="g",
        workspace_root=str(root),
        status="escalated",
        baseline_commit_sha=sha,
        last_good_commit_sha=sha,
        nodes={"n": node},
        execution_order=["n"],
        amendment_requests=[req],
    )


def test_empty_approved_turn_stays_unlocked_and_cannot_falsely_pass(tmp_path: Path) -> None:
    root, sha = _repo(tmp_path)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    state = _prepared(root, sha)
    state_path = run_dir / "state.json"
    state.save(state_path)
    router, adapter, _ = _make_multi_role_router(
        architect_responses=[],
        coder_responses=[],
        tester_responses=[
            LLMResponse(content=json.dumps({"passed": True, "summary": "I added the tests"})),
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="edit",
                        name="search_and_replace",
                        arguments={
                            "path": "tests/test_calc.py",
                            "old_text": "    assert answer() == 42\n",
                            "new_text": "    assert answer() == 42\n\ndef test_second():\n    assert answer() > 0\n",
                        },
                    )
                ]
            ),
            LLMResponse(content=json.dumps({"passed": True, "summary": "Actually added the test"})),
        ],
    )
    pipe = SerialPipeline(
        workspace_root=root,
        router=router,
        run_dir=run_dir,
        config=PipelineConfig(gate=IntegrationGateConfig(preflight_environment=False)),
    )
    result = pipe.resume(state_path, retry_node_id="n", retry_mode="repair")
    assert result.status == "completed", result.message
    assert not adapter.seen_requests["m-coder"]
    assert "test_second" in (root / "tests/test_calc.py").read_text()
    req = result.state.amendment_requests[0]
    assert req.applied and req.applied_file_digests["tests/test_calc.py"].startswith("sha256:")
    events = EventBus.read_events(result.events_path)
    assert any(e.event_type == "AMENDMENT_NOT_APPLIED" for e in events)
    finished = [e for e in events if e.event_type == "TESTER_FINISHED"]
    assert [e.data["verified_passed"] for e in finished] == [False, True]
    assert finished[0].data["reported_passed"] is True


def test_multi_file_approval_remains_open_until_all_target_files_change(tmp_path: Path) -> None:
    root, sha = _repo(tmp_path)
    (root / "tests/test_other.py").write_text("def test_other():\n    assert 1 == 1\n")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    state = _prepared(root, sha)
    node = state.nodes["n"]
    node.test_files.append("tests/test_other.py")
    node.locked_test_files.append("tests/test_other.py")
    state.amendment_requests[0].target_test_files.append("tests/test_other.py")
    state_path = run_dir / "state.json"
    state.save(state_path)

    def edit(call_id, path, old, new):
        return LLMResponse(
            tool_calls=[
                ToolCall(
                    id=call_id,
                    name="search_and_replace",
                    arguments={
                        "path": path,
                        "old_text": old,
                        "new_text": new,
                    },
                )
            ]
        )

    router, adapter, _ = _make_multi_role_router(
        architect_responses=[],
        coder_responses=[],
        tester_responses=[
            edit("first", "tests/test_calc.py", "assert answer() == 42", "assert answer() > 0"),
            LLMResponse(content='{"passed":true,"summary":"one done"}'),
            edit("second", "tests/test_other.py", "assert 1 == 1", "assert 2 == 2"),
            LLMResponse(content='{"passed":true,"summary":"both done"}'),
        ],
    )
    pipe = SerialPipeline(
        workspace_root=root,
        router=router,
        run_dir=run_dir,
        config=PipelineConfig(gate=IntegrationGateConfig(preflight_environment=False)),
    )
    result = pipe.resume(state_path, retry_node_id="n", retry_mode="repair")
    assert result.status == "completed", result.message
    assert not adapter.seen_requests["m-coder"]
    req = result.state.amendment_requests[0]
    assert req.applied and set(req.applied_file_digests) == set(req.target_test_files)
    assert any(
        e.event_type == "AMENDMENT_NOT_APPLIED" for e in EventBus.read_events(result.events_path)
    )


@pytest.mark.parametrize(
    "scenario, should_restore", [("empty", True), ("used_tool", False), ("modified", False)]
)
def test_recover_legacy_approval_only_with_proof_of_no_tool_and_unchanged_file(
    tmp_path: Path,
    scenario: str,
    should_restore: bool,
) -> None:
    root, sha = _repo(tmp_path)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    state = _prepared(root, sha)
    req = state.amendment_requests[0]
    req.applied = True
    node = state.nodes["n"]
    node.next_role = "coder"
    if scenario == "modified":
        (root / "tests/test_calc.py").write_text("def test_modified(): assert True\n")
    bus = EventBus(run_id=state.run_id, events_path=run_dir / "events.jsonl")
    bus.emit("CONTRACT_AMENDMENT_RESOLVED", node_id="n", data=req.model_dump())
    bus.emit("TESTER_STARTED", node_id="n", role="tester")
    bus.emit(
        "AGENT_STEP",
        node_id="n",
        role="tester",
        data={"tools_called": ["read_file(x)"] if scenario == "used_tool" else []},
    )
    bus.emit("TESTER_FINISHED", node_id="n", role="tester", data={"tool_traces": []})
    router, _, _ = _make_multi_role_router(
        architect_responses=[], coder_responses=[], tester_responses=[]
    )
    pipe = SerialPipeline(workspace_root=root, router=router, run_dir=run_dir)
    pipe._prepare_node_retry(state, "n", "repair")
    assert req.applied is (not should_restore)
    assert req.restored_from_empty_turn is should_restore
    assert node.next_role == ("tester" if should_restore else "coder")
