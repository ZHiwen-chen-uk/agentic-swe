"""Resume an interrupted DAG without unlocking its existing contract tests."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

from agentic_swe.core.event_bus import EventBus
from agentic_swe.core.llm_router import LLMResponse, ToolCall
from agentic_swe.core.state import NodeFailureRecord, ProjectState, TaskNode
from agentic_swe.orchestrator.gates import IntegrationGateConfig
from agentic_swe.orchestrator.pipeline import PipelineConfig, SerialPipeline
from tests.test_serial_pipeline import _make_multi_role_router
from tests.test_verification_integrity import _repo


def test_resume_coverage_repair_then_run_remaining_node(tmp_path: Path) -> None:
    root, sha = _repo(tmp_path)
    # Exercise the scoped-pytest branch used by larger projects.
    for index in range(5):
        (root / f"tests/test_extra_{index}.py").write_text("# Existing test module.\n")
    subprocess.run(["git", "add", "tests"], cwd=root, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "more test modules"], cwd=root, check=True, capture_output=True
    )
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True
    ).stdout.strip()
    original = (root / "tests/test_calc.py").read_bytes()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    first = TaskNode(
        id="first", title="first", description="done", status="completed", commit_sha=sha
    )
    failure = NodeFailureRecord(
        round_num=1,
        source="test_authoring",
        summary="Missing coverage",
        raw_excerpt="Add a test of answer without altering the locked test.",
    )
    second = TaskNode(
        id="second",
        title="second",
        description="Cover answer",
        depends_on=["first"],
        status="blocked",
        next_role="tester",
        resume_stage="tester",
        test_files=["tests/test_calc.py"],
        locked_test_files=["tests/test_calc.py"],
        last_failure=failure,
    )
    third = TaskNode(
        id="third",
        title="third",
        description="Implement and test double",
        depends_on=["second"],
        target_files=["src/double.py"],
        test_files=["tests/test_double.py"],
    )
    state = ProjectState(
        goal="three tasks",
        workspace_root=str(root),
        status="escalated",
        baseline_commit_sha=sha,
        last_good_commit_sha=sha,
        plan_approved=True,
        nodes={n.id: n for n in (first, second, third)},
        execution_order=["first", "second", "third"],
    )
    state_path = run_dir / "state.json"
    state.save(state_path)
    name = hashlib.sha256(b"second").hexdigest()[:12]
    supplemental = f"tests/test_swe_{name}_coverage_1.py"

    def create(call_id: str, path: str, content: str) -> LLMResponse:
        return LLMResponse(
            tool_calls=[
                ToolCall(
                    id=call_id, name="create_file", arguments={"path": path, "content": content}
                )
            ]
        )

    def report(data: dict) -> LLMResponse:
        return LLMResponse(content=json.dumps(data))

    router, adapter, _ = _make_multi_role_router(
        architect_responses=[],
        coder_responses=[
            create("third-code", "src/double.py", "def double(x):\n    return 2 * x\n"),
            report({"summary": "implemented"}),
        ],
        tester_responses=[
            create(
                "coverage",
                supplemental,
                "from calc import answer\n\ndef test_answer_positive():\n    assert answer() > 0\n",
            ),
            report({"passed": True, "summary": "added coverage"}),
            create(
                "third-test",
                "tests/test_double.py",
                "from double import double\n\ndef test_double():\n    assert double(4) == 8\n",
            ),
            report({"passed": True, "summary": "third tested"}),
        ],
    )
    pipe = SerialPipeline(
        workspace_root=root,
        router=router,
        run_dir=run_dir,
        config=PipelineConfig(
            review_delivery=False,
            scoped_node_tests=True,
            gate=IntegrationGateConfig(preflight_environment=False),
        ),
    )
    result = pipe.resume(state_path, retry_node_id="second", retry_mode="repair")
    assert result.status == "completed", result.message
    assert all(result.state.nodes[n].status == "completed" for n in ("first", "second", "third"))
    assert result.state.nodes["first"].commit_sha == sha
    assert (root / "tests/test_calc.py").read_bytes() == original
    assert result.state.nodes["second"].supplemental_test_files == [supplemental]
    assert supplemental in result.state.nodes["second"].locked_test_files
    assert result.state.nodes["second"].verification_evidence["passed_test_count"] == 2
    checks = result.state.nodes["second"].verification_evidence["checks"]
    command = next(c["command"] for c in checks if c["name"] == "regression_tests")
    assert supplemental in command and "tests/test_calc.py" in command
    assert len(adapter.seen_requests["m-coder"]) == 2
    events = EventBus.read_events(result.events_path)
    assert [e.node_id for e in events if e.event_type == "NODE_COMPLETED"] == ["second", "third"]
    assert any(
        e.event_type == "SUPPLEMENTAL_TEST_ASSIGNED" and e.data["path"] == supplemental
        for e in events
    )
    gate = next(
        e for e in events if e.event_type == "INTEGRATION_GATE_PASSED" and e.node_id == "second"
    )
    assert "regression_tests" in gate.data["checks"]
