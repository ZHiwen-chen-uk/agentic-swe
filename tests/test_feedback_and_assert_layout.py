"""Failure feedback keeps the decisive line; over-long asserts are re-laid out safely.

Regression for run_594e5c5229 (timed node): the Coder's feedback was the gate output cut at
4000 characters, which ended inside the first pytest traceback, so the actual
``TypeError: ... unexpected keyword argument 'max_age'`` never reached it in 5 rounds. A test
assert that was already wrapped in parentheses also stayed over the line limit.
"""

from __future__ import annotations

import ast
from pathlib import Path

from agentic_swe.orchestrator.gates import GateCheckResult, IntegrationGateReport
from agentic_swe.orchestrator.pipeline import gate_feedback
from agentic_swe.orchestrator.verification import failure_digest, repair_long_test_assertions

TRACEBACK = (
    "self = <tests.test_timed.TestTimedSerializer object at 0x01>\n"
    "    def test_x(self):\n"
    + "        noise = 1\n"
    * 60
    + ">       assert s.loads_with_key_index(signed) == (value, 0)\n"
    "src\\pkg\\timed.py:228: in loads_with_key_index\n"
    "    base64d, key_index = signer.verify_with_key_index(s, max_age=max_age)\n"
    "E   TypeError: Signer.verify_with_key_index() got an unexpected keyword argument 'max_age'\n"
    "src\\pkg\\timed.py:228: TypeError\n"
)
PYTEST = (
    "....F" * 40
    + "\n=================================== FAILURES ===\n"
    + "".join(f"_____ test_{i} _____\n{TRACEBACK}" for i in range(20))
    + "=========================== short test summary info ===\n"
    + "".join(f"FAILED tests/test_timed.py::test_{i} - TypeError: boom\n" for i in range(20))
    + "========================= 20 failed, 300 passed in 1.78s =========================\n"
)
MYPY = (
    'src\\pkg\\timed.py:223: error: Unexpected keyword argument "max_age" for\n'
    '"verify_with_key_index" of "Signer"  [call-arg]\n'
    "        base64d, key_index = signer.verify_with_key_index(s, max_age=max_age)\n"
    "                             ^~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~\n"
    "Found 1 error in 1 file (checked 8 source files)\n"
)
RUFF = (
    "E501 Line too long (92 > 88)\n   --> tests\\test_timed.py:154:89\n"
    "F401 [*] `os` imported but unused\n  --> src\\pkg\\timed.py:3:8\n"
    "Found 2 errors.\n"
)


def _checks() -> list[GateCheckResult]:
    return [
        GateCheckResult(
            name="linter",
            passed=False,
            output="x" * 5000 + "\n" + RUFF,
            error="Command exited with code 1.",
            log_path="lint.log",
        ),
        GateCheckResult(name="typecheck", passed=False, output=MYPY, error="exit 1"),
        GateCheckResult(
            name="regression_tests",
            passed=False,
            output=PYTEST,
            error="exit 1",
            log_path="pytest.log",
        ),
        GateCheckResult(name="python_ast", passed=True, output="ok"),
    ]


def test_digest_surfaces_the_decisive_error_within_budget() -> None:
    assert len("\n\n".join(c.output for c in _checks())) > 20_000  # the old head-cut case
    digest = failure_digest(_checks())
    assert len(digest) <= 3600
    assert digest.startswith("[regression_tests]")  # behavior first
    assert (
        "20 x TypeError: Signer.verify_with_key_index() got an unexpected keyword argument"
        in digest
    )
    assert "src\\pkg\\timed.py:228: TypeError  (x20)" in digest
    assert 'Unexpected keyword argument "max_age" for "verify_with_key_index"' in digest
    assert "(full log: pytest.log)" in digest
    src_lint, _, test_lint = digest.partition("[linter:tests]")
    assert "src/pkg/timed.py:3 F401" in src_lint
    assert "tests/test_timed.py:154 E501" in test_lint and "Coder must not edit tests/" in test_lint
    assert "[python_ast]" not in digest


def test_gate_feedback_falls_back_to_combined_output() -> None:
    report = IntegrationGateReport(passed=False, combined_failure_output="integrity: boom")
    assert gate_feedback(report) == "integrity: boom"
    assert gate_feedback(IntegrationGateReport(passed=False, checks=_checks())).startswith(
        "[regression_tests]"
    )


def test_tester_tool_gap_after_green_gate_stops_instead_of_reworking_code(tmp_path: Path) -> None:
    """run_594e5c5229 round 3: gate green, Tester could not run pyright, the Coder was sent
    back anyway and broke the passing code in rounds 4-5."""
    import json

    from agentic_swe.core.event_bus import EventBus
    from agentic_swe.core.llm_router import LLMResponse, ToolCall
    from agentic_swe.orchestrator.pipeline import SerialPipeline
    from tests.test_serial_pipeline import _init_workspace, _make_multi_role_router

    root, run_dir = _init_workspace(tmp_path)
    plan = {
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
    router, adapter, _ = _make_multi_role_router(
        architect_responses=[LLMResponse(content=json.dumps(plan))],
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
                        arguments={
                            "path": "tests/test_calc.py",
                            "content": "from calc import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n",
                        },
                    )
                ]
            ),
            LLMResponse(
                content=json.dumps(
                    {
                        "passed": False,
                        "summary": "pytest ok, static check unavailable",
                        "failure_output": "'pyright' 不是内部或外部命令，也不是可运行的程序或批处理文件。",
                    }
                )
            ),
        ],
    )
    result = SerialPipeline(workspace_root=root, router=router, run_dir=run_dir).run("add")
    # pyright is not declared by this project, so the user is asked (no console: parked).
    assert result.status == "waiting_for_approval", result.message
    assert len(adapter.seen_requests["m-coder"]) == 2  # exactly one Coder turn
    node = result.state.nodes["n"]
    assert node.next_role == "tester"
    [dep] = result.state.pending_dependency_requests()
    assert dep.package == "pyright" and dep.requested_by == "tester" and dep.purpose == "tool"
    assert "pyright" in result.state.escalation_summary
    assert "return a + b" in (root / "src" / "calc.py").read_text(encoding="utf-8")
    kinds = {e.event_type for e in EventBus.read_events(result.events_path)}
    assert "ROLLBACK_EXECUTED" not in kinds and "REPLAN_TRIGGERED" not in kinds


def _e501(rel: str, line: int, length: int = 92, limit: int = 88) -> str:
    return f"E501 Line too long ({length} > {limit})\n   --> {rel}:{line}:89\nFound 1 error.\n"


def _repo(tmp_path: Path, body: str) -> tuple[Path, Path]:
    root = tmp_path.resolve()
    (root / "tests").mkdir()
    file = root / "tests" / "test_t.py"
    file.write_text(body, encoding="utf-8")
    return root, file


def test_already_wrapped_assert_is_split_at_its_operator(tmp_path: Path) -> None:
    long_call = "serializer.loads_with_key_index(signed, return_timestamp=True)"
    body = (
        "def test_t(serializer, signed, value, ts):\n"
        "    if True:\n"
        "        assert (\n"
        f"            {long_call} == (value, ts, 0)\n"
        "        )\n"
    )
    root, file = _repo(tmp_path, body)
    assert repair_long_test_assertions(root, _e501("tests/test_t.py", 4), {"tests/test_t.py"})
    text = file.read_text(encoding="utf-8")
    assert f"            {long_call}\n            == (value, ts, 0)\n        )\n" in text
    assert all(len(line) <= 88 for line in text.splitlines())
    assert ast.dump(ast.parse(text)) == ast.dump(ast.parse(body))


def test_relayout_keeps_assert_messages_and_uses_the_reported_limit(tmp_path: Path) -> None:
    body = (
        "def test_t(a_long_name, another_long_name):\n"
        "    assert a_long_name == another_long_name, 'mismatch'\n"
    )
    root, file = _repo(tmp_path, body)
    diag = _e501("tests/test_t.py", 2, length=61, limit=40)
    assert repair_long_test_assertions(root, diag, {"tests/test_t.py"})
    text = file.read_text(encoding="utf-8")
    assert text.endswith("    ), 'mismatch'\n")
    assert all(len(line) <= 40 for line in text.splitlines()[1:])  # the repaired assert
    assert ast.dump(ast.parse(text)) == ast.dump(ast.parse(body))


def test_relayout_refuses_lines_with_comments_or_unsplittable_asserts(tmp_path: Path) -> None:
    with_comment = "def test_t(a, b):\n    assert a == b  # keep this note\n"
    root, file = _repo(tmp_path, with_comment)
    assert not repair_long_test_assertions(
        root, _e501("tests/test_t.py", 2, 70, 30), {"tests/test_t.py"}
    )
    assert file.read_text(encoding="utf-8") == with_comment

    file.write_text("def test_t(xs):\n    assert all(x for x in xs)\n", encoding="utf-8")
    assert not repair_long_test_assertions(
        root, _e501("tests/test_t.py", 2, 40, 10), {"tests/test_t.py"}
    )
