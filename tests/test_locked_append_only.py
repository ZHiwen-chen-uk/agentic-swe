"""Locked node tests are append-only; layout-only lint is fixed without an LLM round.

Regression for run_594e5c5229: a Tester-written supplemental test was locked in the same
round it failed Ruff (I001/W293), so the Tester could never fix it, a new supplemental file
was opened every round, and the identical fingerprint tripped the breaker after 3 rounds.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from agentic_swe.core.circuit_breaker import CircuitBreakerConfig, LoopCircuitBreaker
from agentic_swe.core.event_bus import EventBus
from agentic_swe.core.llm_router import LLMResponse, ToolCall
from agentic_swe.core.state import TaskNode
from agentic_swe.orchestrator.gates import IntegrationGateConfig
from agentic_swe.orchestrator.pipeline import PipelineConfig, SerialPipeline
from agentic_swe.orchestrator.verification import (
    locked_test_preservation_issues,
    repair_test_formatting,
)
from tests.test_serial_pipeline import _init_workspace, _make_multi_role_router

LOCKED = (
    "import pytest\n"
    "from calc import add, sub\n\n"
    "LIMIT = 10\n\n\n"
    "@pytest.fixture\n"
    "def base():\n"
    "    return 2\n\n\n"
    "class TestAdd:\n"
    "    def test_add(self, base):\n"
    "        assert add(base, 3) == 5\n\n\n"
    "def test_sub():\n"
    "    assert sub(5, 3) == 2\n"
)


def test_appending_and_reformatting_a_locked_file_is_allowed() -> None:
    appended = LOCKED + "\n\ndef test_add_zero():\n    assert add(0, 0) == 0\n"
    reformatted = (
        "from calc import add\nfrom calc import sub\n\nimport pytest\n\n"
        "LIMIT = 10\n\n\n@pytest.fixture\ndef base():\n    \n    return 2\n\n\n"
        "class TestAdd:\n    def test_add(self, base):\n        assert (\n"
        "            add(base, 3) == 5\n        )\n\n\ndef test_sub():\n"
        "    # comments are free\n    assert sub(5, 3) == 2\n"
    )
    assert locked_test_preservation_issues(LOCKED, appended) == []
    assert locked_test_preservation_issues(LOCKED, reformatted) == []


def test_weakening_a_locked_file_is_reported() -> None:
    cases = {
        "TestAdd.test_add": LOCKED.replace("== 5", "is not None"),
        "test_sub": LOCKED.replace("def test_sub():\n    assert sub(5, 3) == 2\n", ""),
        "import removed": LOCKED.replace("from calc import add, sub", "from calc import add"),
        "statement": LOCKED.replace("LIMIT = 10", "LIMIT = 0"),
        "autouse": LOCKED + "\n\n@pytest.fixture(autouse=True)\ndef patch():\n    yield\n",
        "rebound": LOCKED + "\nbase = None\n",
    }
    for label, weakened in cases.items():
        assert locked_test_preservation_issues(LOCKED, weakened), label
    assert locked_test_preservation_issues(LOCKED, "def broken(:\n")


def _ruff_output(root: Path, select: str) -> str:
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "ruff",
            "check",
            "--no-fix",
            "--no-cache",
            "--output-format",
            "full",
            "--select",
            select,
            "tests",
        ],
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    ).stdout


def test_format_repair_fixes_whitespace_and_import_order_only_in_allowed_files(
    tmp_path: Path,
) -> None:
    root = tmp_path.resolve()
    (root / "tests").mkdir()
    file = root / "tests/test_x.py"
    source = "import sys\nimport os\n\n\ndef test_x():\n    \n    assert os and sys  \n"
    file.write_text(source, encoding="utf-8")
    output = _ruff_output(root, "I001,W291,W293")
    assert "I001" in output and "W293" in output

    assert repair_test_formatting(root, sys.executable, output, set()) == []
    assert file.read_text(encoding="utf-8") == source

    assert repair_test_formatting(root, sys.executable, output, {"tests/test_x.py"}) == [
        "tests/test_x.py"
    ]
    fixed = file.read_text(encoding="utf-8")
    assert fixed.index("import os") < fixed.index("import sys")
    assert "    \n" not in fixed and "sys  \n" not in fixed
    assert _ruff_output(root, "I001,W291,W293").strip().endswith("All checks passed!")


def test_soft_restart_carry_over_trips_on_the_second_identical_failure() -> None:
    breaker = LoopCircuitBreaker(CircuitBreakerConfig(max_consecutive_same_error=3))
    error = "E   AssertionError: assert 1 == 2"
    fingerprint = breaker.record_failure(error).fingerprint
    assert fingerprint is not None

    restarted = LoopCircuitBreaker(CircuitBreakerConfig(max_consecutive_same_error=3))
    restarted.carry_over_failure(fingerprint.fingerprint_id, fingerprint.category)
    first = restarted.record_failure(error)
    assert not first.tripped and first.round_num == 1
    assert restarted.record_failure(error).reason == "repeated_error"


def test_supplemental_file_is_assigned_once_per_node(tmp_path: Path) -> None:
    root, run_dir = _init_workspace(tmp_path)
    router, _, _ = _make_multi_role_router(
        architect_responses=[], coder_responses=[], tester_responses=[]
    )
    pipeline = SerialPipeline(workspace_root=root, router=router, run_dir=run_dir)
    node = TaskNode(
        id="n",
        title="N",
        description="D",
        test_files=["tests/test_calc.py"],
        locked_test_files=["tests/test_calc.py"],
    )
    first = pipeline._assign_supplemental_test_file(node)
    assert first and first.startswith("tests/test_swe_")
    node.locked_test_files.append(first)
    assert pipeline._assign_supplemental_test_file(node) is None
    assert node.supplemental_test_files == [first]


def _plan() -> str:
    return json.dumps(
        {
            "summary": "add",
            "nodes": [
                {
                    "id": "n",
                    "title": "Add",
                    "description": "Implement add(a, b)",
                    "target_files": ["src/calc.py"],
                    "test_files": ["tests/test_calc.py"],
                }
            ],
        }
    )


_TEST_ADD = "from calc import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n"


def _two_round_router(tester_round_2: list[LLMResponse]):
    return _make_multi_role_router(
        architect_responses=[LLMResponse(content=_plan())],
        coder_responses=[
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="create_file",
                        arguments={
                            "path": "src/calc.py",
                            "content": "def add(a, b):\n    return a - b\n",
                        },
                    )
                ]
            ),
            LLMResponse(content='{"summary":"v1"}'),
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="c2",
                        name="search_and_replace",
                        arguments={"path": "src/calc.py", "old_text": "a - b", "new_text": "a + b"},
                    )
                ]
            ),
            LLMResponse(content='{"summary":"fixed"}'),
        ],
        tester_responses=[
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="t1",
                        name="create_file",
                        arguments={"path": "tests/test_calc.py", "content": _TEST_ADD},
                    )
                ]
            ),
            LLMResponse(
                content=json.dumps(
                    {
                        "passed": False,
                        "summary": "add is wrong",
                        "failure_origin": "implementation",
                        "locked_test_files": ["tests/test_calc.py"],
                    }
                )
            ),
            *tester_round_2,
        ],
    )


def test_tester_can_append_coverage_to_its_locked_file(tmp_path: Path) -> None:
    root, run_dir = _init_workspace(tmp_path)
    router, _, _ = _two_round_router(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="t2",
                        name="search_and_replace",
                        arguments={
                            "path": "tests/test_calc.py",
                            "old_text": "    assert add(2, 3) == 5\n",
                            "new_text": "    assert add(2, 3) == 5\n\n\ndef test_add_zero():\n"
                            "    assert add(0, 0) == 0\n",
                        },
                    )
                ]
            ),
            LLMResponse(content='{"passed":true,"summary":"all pass"}'),
        ]
    )
    result = SerialPipeline(workspace_root=root, router=router, run_dir=run_dir).run("add")
    assert result.status == "completed", result.message
    text = (root / "tests/test_calc.py").read_text(encoding="utf-8")
    assert "def test_add_zero" in text and "assert add(2, 3) == 5" in text
    events = EventBus.read_events(result.events_path)
    assert all(e.event_type != "AUDIT_VIOLATION" for e in events)


def test_weakening_a_locked_test_is_restored_before_the_gate(tmp_path: Path) -> None:
    root, run_dir = _init_workspace(tmp_path)
    router, _, _ = _two_round_router(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="t2",
                        name="search_and_replace",
                        arguments={
                            "path": "tests/test_calc.py",
                            "old_text": "== 5",
                            "new_text": "is not None",
                        },
                    )
                ]
            ),
            LLMResponse(content='{"passed":true,"summary":"weakened"}'),
        ]
    )
    result = SerialPipeline(workspace_root=root, router=router, run_dir=run_dir).run("add")
    assert result.status == "completed", result.message
    assert (root / "tests/test_calc.py").read_text(encoding="utf-8") == _TEST_ADD
    violations = [
        e for e in EventBus.read_events(result.events_path) if e.event_type == "AUDIT_VIOLATION"
    ]
    assert violations and violations[0].data["locked_test_violations"]


def _todo_typecheck() -> str:
    """A stand-in type checker that fails while src/calc.py still contains TODO."""
    return (
        f'"{sys.executable}" -c "import pathlib,sys; '
        f"sys.exit('TODO' in pathlib.Path('src/calc.py').read_text())\""
    )


def _lint_pyproject(root: Path) -> None:
    (root / "pyproject.toml").write_text(
        '[tool.ruff]\nline-length=88\n[tool.ruff.lint]\nselect=["I", "W"]\n', encoding="utf-8"
    )


_MESSY_TEST = (
    "import sys\nimport os\n\nfrom calc import add\n\n\ndef test_add():\n"
    "    \n    assert add(2, 3) == 5 and os and sys\n"
)


def test_layout_lint_is_fixed_even_when_typecheck_also_fails(tmp_path: Path) -> None:
    root, run_dir = _init_workspace(tmp_path)
    _lint_pyproject(root)
    router, _, _ = _make_multi_role_router(
        architect_responses=[LLMResponse(content=_plan())],
        coder_responses=[
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="create_file",
                        arguments={
                            "path": "src/calc.py",
                            "content": "def add(a, b):  # TODO\n    return a + b\n",
                        },
                    )
                ]
            ),
            LLMResponse(content='{"summary":"v1"}'),
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="c2",
                        name="search_and_replace",
                        arguments={"path": "src/calc.py", "old_text": "  # TODO", "new_text": ""},
                    )
                ]
            ),
            LLMResponse(content='{"summary":"typed"}'),
        ],
        tester_responses=[
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="t1",
                        name="create_file",
                        arguments={"path": "tests/test_calc.py", "content": _MESSY_TEST},
                    )
                ]
            ),
            LLMResponse(content='{"passed":true,"summary":"tests passed"}'),
            LLMResponse(content='{"passed":true,"summary":"tests passed"}'),
        ],
    )
    config = PipelineConfig(gate=IntegrationGateConfig(typecheck_command=_todo_typecheck()))
    result = SerialPipeline(workspace_root=root, router=router, run_dir=run_dir, config=config).run(
        "add"
    )
    assert result.status == "completed", result.message
    events = EventBus.read_events(result.events_path)
    assert any(e.event_type == "TEST_FORMAT_REPAIRED" for e in events)
    first_failure = next(e for e in events if e.event_type == "INTEGRATION_GATE_FAILED")
    assert first_failure.data["failed_checks"] == ["typecheck"]  # lint already repaired


def test_breaker_preserves_work_when_only_static_checks_fail(tmp_path: Path) -> None:
    root, run_dir = _init_workspace(tmp_path)
    coder_round = [LLMResponse(content='{"summary":"still TODO"}')]
    router, _, _ = _make_multi_role_router(
        architect_responses=[LLMResponse(content=_plan())],
        coder_responses=[
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="create_file",
                        arguments={
                            "path": "src/calc.py",
                            "content": "def add(a, b):  # TODO\n    return a + b\n",
                        },
                    )
                ]
            ),
            *coder_round,
            *coder_round,
        ],
        tester_responses=[
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="t1",
                        name="create_file",
                        arguments={"path": "tests/test_calc.py", "content": _TEST_ADD},
                    )
                ]
            ),
            LLMResponse(content='{"passed":true,"summary":"tests passed"}'),
            LLMResponse(content='{"passed":true,"summary":"tests passed"}'),
        ],
    )
    config = PipelineConfig(
        max_fix_rounds=2, gate=IntegrationGateConfig(typecheck_command=_todo_typecheck())
    )
    result = SerialPipeline(workspace_root=root, router=router, run_dir=run_dir, config=config).run(
        "add"
    )
    assert result.status == "escalated", result.message
    node = result.state.nodes["n"]
    assert node.verification_evidence["recovery_preserved"] == "static_checks"
    assert "TODO" in (root / "src/calc.py").read_text(encoding="utf-8")
    assert (root / "tests/test_calc.py").read_text(encoding="utf-8") == _TEST_ADD
    kinds = {e.event_type for e in EventBus.read_events(result.events_path)}
    assert "ROLLBACK_EXECUTED" not in kinds and "REPLAN_TRIGGERED" not in kinds


def test_failing_tests_still_roll_back_and_replan() -> None:
    from agentic_swe.orchestrator.gates import GateCheckResult, IntegrationGateReport

    def report(*checks: tuple[str, bool], passed: int = 3, failed: int = 0):
        return IntegrationGateReport(
            passed=False,
            passed_test_count=passed,
            failed_test_count=failed,
            checks=[GateCheckResult(name=n, passed=ok, output="") for n, ok in checks],
        )

    static_only = SerialPipeline._only_static_checks_failed
    assert static_only(report(("linter", False), ("typecheck", False), ("regression_tests", True)))
    assert not static_only(report(("typecheck", False), ("regression_tests", False), failed=1))
    assert not static_only(report(("typecheck", False)))  # tests never ran
    assert not static_only(report(("test_integrity", False), ("regression_tests", True)))


def test_layout_lint_in_tester_file_is_fixed_without_another_round(tmp_path: Path) -> None:
    root, run_dir = _init_workspace(tmp_path)
    (root / "pyproject.toml").write_text(
        '[tool.ruff]\nline-length=88\n[tool.ruff.lint]\nselect=["I", "W"]\n', encoding="utf-8"
    )
    messy = (
        "import sys\nimport os\n\nfrom calc import add\n\n\ndef test_add():\n"
        "    \n    assert add(2, 3) == 5 and os and sys\n"
    )
    router, adapter, _ = _make_multi_role_router(
        architect_responses=[LLMResponse(content=_plan())],
        coder_responses=[
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="create_file",
                        arguments={
                            "path": "src/calc.py",
                            "content": "def add(a, b):\n    return a + b\n",
                        },
                    )
                ]
            ),
            LLMResponse(content='{"summary":"done"}'),
        ],
        tester_responses=[
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="t1",
                        name="create_file",
                        arguments={"path": "tests/test_calc.py", "content": messy},
                    )
                ]
            ),
            LLMResponse(content='{"passed":true,"summary":"tests passed"}'),
        ],
    )
    result = SerialPipeline(workspace_root=root, router=router, run_dir=run_dir).run("add")
    assert result.status == "completed", result.message
    assert len(adapter.seen_requests["m-tester"]) == 2  # one Tester turn, no repair round
    assert any(
        e.event_type == "TEST_FORMAT_REPAIRED" for e in EventBus.read_events(result.events_path)
    )
