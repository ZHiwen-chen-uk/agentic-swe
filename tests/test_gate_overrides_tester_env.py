"""Benchmark mode: a green gate outranks a Tester that only failed to run the suite itself.

Regression for SWE-bench smoke run django__django-11099: the Tester ran Django's tests under
bare pytest (ImproperlyConfigured), the gate ran the project's own runner and passed, and the
node was still stopped as an environment failure.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentic_swe.core.event_bus import EventBus
from agentic_swe.core.llm_router import LLMResponse, ToolCall
from agentic_swe.orchestrator.pipeline import PipelineConfig, SerialPipeline
from tests.test_serial_pipeline import _init_workspace, _make_multi_role_router

ENV_REPORT = {
    "passed": False,
    "failure_origin": "environment",
    "summary": "could not collect tests",
    "failure_output": "django.core.exceptions.ImproperlyConfigured: Requested setting "
    "INSTALLED_APPS, but settings are not configured.",
}


def _run(tmp_path: Path, *, override: bool, report: dict[str, object]):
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
            LLMResponse(content=json.dumps(report)),
        ],
    )
    cfg = PipelineConfig(gate_overrides_tester_environment=override)
    result = SerialPipeline(workspace_root=root, router=router, config=cfg, run_dir=run_dir).run(
        "add"
    )
    return result, adapter


def test_green_gate_overrides_tester_environment_error(tmp_path: Path) -> None:
    result, adapter = _run(tmp_path, override=True, report=ENV_REPORT)
    assert result.status == "completed", result.message
    assert len(adapter.seen_requests["m-coder"]) == 2  # one Coder turn, no rework
    events = EventBus.read_events(result.events_path)
    assert any(
        e.event_type == "VERIFICATION_MISMATCH" and (e.data or {}).get("gate_overrides_tester")
        for e in events
    )


def test_without_override_the_environment_error_still_stops(tmp_path: Path) -> None:
    result, _ = _run(tmp_path, override=False, report=ENV_REPORT)
    assert result.status != "completed"


def test_override_never_hides_a_product_failure(tmp_path: Path) -> None:
    report = {
        "passed": False,
        "failure_origin": "implementation",
        "summary": "add(2, 3) returned 6",
        "failure_output": "AssertionError: assert 6 == 5",
    }
    # Not accepted: the node goes back to the Coder, whose scripted turns are used up.
    with pytest.raises(
        AssertionError, match="No remaining scripted responses for model alias 'm-coder'"
    ):
        _run(tmp_path, override=True, report=report)


def test_override_leaves_missing_tools_to_the_dependency_flow(tmp_path: Path) -> None:
    report = {
        "passed": False,
        "failure_origin": "environment",
        "summary": "static check unavailable",
        "failure_output": "'pyright' 不是内部或外部命令，也不是可运行的程序或批处理文件。",
    }
    result, _ = _run(tmp_path, override=True, report=report)
    assert result.status == "waiting_for_approval"
