"""Regressions for the 1.1a interrupted serializer run."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from agentic_swe.core.circuit_breaker import CircuitBreakerConfig, LoopCircuitBreaker
from agentic_swe.core.event_bus import EventBus
from agentic_swe.core.llm_router import LLMResponse, ToolCall
from agentic_swe.core.state import ProjectState, TaskNode
from agentic_swe.orchestrator.gates import IntegrationGate
from agentic_swe.orchestrator.pipeline import SerialPipeline
from agentic_swe.orchestrator.recovery_service import RecoveryService
from agentic_swe.orchestrator.verification import repair_long_test_assertions
from agentic_swe.tools.executor import LocalExecutor
from tests.test_serial_pipeline import _init_workspace, _make_multi_role_router
from tests.test_verification_integrity import _repo


def _diagnostic(path: str, line: int, code: str = "E501") -> str:
    return f"{code} Line too long\n   --> {path}:{line}:89\nFound 1 error.\n"


def test_format_repair_preserves_ast_and_refuses_unauthorized_or_mixed_changes(
    tmp_path: Path,
) -> None:
    root, _ = _repo(tmp_path)
    file = root / "tests/test_calc.py"
    source = "def test_answer():\n    assert " + "'x' * 65 == 'x' * 65\n"
    file.write_text(source, encoding="utf-8")
    diagnostic = _diagnostic("tests/test_calc.py", 2)
    assert not repair_long_test_assertions(root, diagnostic, set())
    assert not repair_long_test_assertions(
        root, diagnostic + _diagnostic("src/calc.py", 1, "F401"), {"tests/test_calc.py"}
    )
    assert file.read_text() == source
    assert repair_long_test_assertions(root, diagnostic, {"tests/test_calc.py"}) == [
        "tests/test_calc.py"
    ]
    assert ast.dump(ast.parse(file.read_text())) == ast.dump(ast.parse(source))
    assert "assert (" in file.read_text()


def test_gate_classifies_real_test_lint_error_as_test_failure(tmp_path: Path) -> None:
    root, sha = _repo(tmp_path)
    (root / "pyproject.toml").write_text(
        '[tool.ruff]\nline-length=60\n[tool.ruff.lint]\nselect=["E501"]\n'
    )
    (root / "tests/test_extra.py").write_text(
        "def test_long():\n    assert '" + "x" * 52 + "' == '" + "x" * 52 + "'\n"
    )
    report = IntegrationGate(root, baseline_sha=sha).verify()
    assert not report.passed
    assert report.failure_origin == "test"
    assert [c.name for c in report.checks if not c.passed] == ["linter"]


def test_timeout_preserves_uncommitted_work_and_skips_rollback(tmp_path: Path) -> None:
    root, sha = _repo(tmp_path)
    changed = root / "src/calc.py"
    changed.write_text("value = 99\n")
    node = TaskNode(id="n", title="N", description="D")
    state = ProjectState(
        goal="g", workspace_root=str(root), nodes={"n": node}, execution_order=["n"]
    )
    breaker = LoopCircuitBreaker(CircuitBreakerConfig(max_node_duration_sec=0.001))
    breaker._started_at -= 1
    bus = EventBus()
    result, feedback = RecoveryService().handle_round_failure(
        state=state,
        node=node,
        breaker=breaker,
        admin_exec=LocalExecutor(root),
        event_bus=bus,
        state_path=tmp_path / "state.json",
        events_path=tmp_path / "events.jsonl",
        node_base_sha=sha,
        round_num=1,
        source="integration_gate",
        raw_error="E501 Line too long",
        diff_hash="x",
        failed_count=0,
    )
    assert result and result.status == "escalated" and feedback is None
    assert changed.read_text() == "value = 99\n"
    assert node.verification_evidence["recovery_preserved"] == "timeout"
    assert all(e.event_type != "ROLLBACK_EXECUTED" for e in bus.events)


def test_pipeline_repairs_locked_test_long_line_and_rechecks_without_coder_retry(
    tmp_path: Path,
) -> None:
    root, run_dir = _init_workspace(tmp_path)
    (root / "pyproject.toml").write_text(
        '[tool.ruff]\nline-length=88\n[tool.ruff.lint]\nselect=["E501"]\n'
    )
    plan = {
        "summary": "feature",
        "nodes": [
            {
                "id": "n",
                "title": "N",
                "description": "D",
                "target_files": ["src/calc.py"],
                "test_files": ["tests/test_calc.py"],
            }
        ],
    }
    long_assert = "    assert " + "'" + "x" * 35 + "' == '" + "x" * 35 + "'\n"
    assert len(long_assert.rstrip("\n")) == 89
    router, adapter, _ = _make_multi_role_router(
        architect_responses=[LLMResponse(content=json.dumps(plan))],
        coder_responses=[LLMResponse(content='{"summary":"done"}')],
        tester_responses=[
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="t",
                        name="create_file",
                        arguments={
                            "path": "tests/test_calc.py",
                            "content": "def test_long():\n" + long_assert,
                        },
                    )
                ]
            ),
            LLMResponse(content='{"passed":true,"summary":"tests passed"}'),
        ],
    )
    result = SerialPipeline(workspace_root=root, router=router, run_dir=run_dir).run("Add test")
    assert result.status == "completed", result.message
    assert len(adapter.seen_requests["m-coder"]) == 1
    assert "assert (" in (root / "tests/test_calc.py").read_text()
    assert any(
        e.event_type == "TEST_FORMAT_REPAIRED" for e in EventBus.read_events(result.events_path)
    )
    assert result.state.nodes["n"].verification_evidence["passed"] is True
