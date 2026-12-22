"""Plan-time check: acceptance criteria may only require evidence the gate can produce.

Regression for run_594e5c5229: the plan required "mypy --strict and pyright pass", the gate
never ran pyright, and six final reviews rejected for the missing evidence ($6 of $8).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

import agentic_swe.orchestrator.dependency_service as dep_mod
from agentic_swe.core.event_bus import EventBus
from agentic_swe.core.llm_router import LLMResponse, ToolCall
from agentic_swe.core.state import TaskNode
from agentic_swe.orchestrator.dependency_service import DependencyService
from agentic_swe.orchestrator.evidence import criteria_tools, unverifiable_criteria
from agentic_swe.orchestrator.gates import IntegrationGate, IntegrationGateConfig
from agentic_swe.orchestrator.pipeline import SerialPipeline
from agentic_swe.tools.bootstrapper import BootstrapResult
from agentic_swe.tools.executor import LocalExecutor
from agentic_swe.tools.schemas import ToolResult
from tests.test_serial_pipeline import _init_workspace, _make_multi_role_router

STRICT = "新增 overload 必须使 `mypy --strict src` 和 `pyright` 全部通过。"
BEHAVIOR = "`add(2, 3)` 返回 `5`。"


def _node(*criteria: str) -> TaskNode:
    return TaskNode(id="n", title="N", description="D", acceptance_criteria=list(criteria))


def test_criteria_naming_unavailable_tools_are_reported() -> None:
    assert criteria_tools([STRICT]) == {"mypy", "pyright"}
    assert criteria_tools(["build with mypyc", "use pytest-xdist"]) == set()
    [error] = unverifiable_criteria([_node(STRICT, BEHAVIOR)], {"pytest", "mypy"})
    assert "`pyright`" in error and "`mypy`" not in error.split("但")[0]
    assert "门禁可提供证据的工具：mypy, pytest" in error
    assert unverifiable_criteria([_node(STRICT, BEHAVIOR)], {"pytest", "mypy", "pyright"}) == []
    assert unverifiable_criteria([_node(BEHAVIOR)], set()) == []


def test_gate_reports_the_tools_it_will_run(tmp_path: Path) -> None:
    (tmp_path / "tests").mkdir()
    assert IntegrationGate(tmp_path).verification_tools() == {"pytest"}
    py = f'"{sys.executable}"'
    gate = IntegrationGate(
        tmp_path,
        config=IntegrationGateConfig(
            typecheck_command=f"{py} -m mypy src",
            pyright_command=f"{py} -m pyright",
            linter_command=f"{py} -m ruff check .",
        ),
    )
    assert gate.verification_tools() == {"pytest", "mypy", "pyright", "ruff"}
    no_pytest = IntegrationGate(tmp_path, config=IntegrationGateConfig(test_command="make check"))
    assert "pytest" not in no_pytest.verification_tools()


def _plan(criteria: list[str]) -> str:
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
                    "acceptance_criteria": criteria,
                }
            ],
        }
    )


_CODER = [
    LLMResponse(
        tool_calls=[
            ToolCall(
                id="c1",
                name="create_file",
                arguments={"path": "src/calc.py", "content": "def add(a, b):\n    return a + b\n"},
            )
        ]
    ),
    LLMResponse(content='{"summary":"done"}'),
]
_TESTER = [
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
    LLMResponse(content='{"passed":true,"summary":"green"}'),
]


def test_unprovable_plan_is_sent_back_to_the_architect(tmp_path: Path) -> None:
    root, run_dir = _init_workspace(tmp_path)
    router, adapter, _ = _make_multi_role_router(
        architect_responses=[
            LLMResponse(content=_plan([BEHAVIOR, STRICT])),
            LLMResponse(content=_plan([BEHAVIOR])),
        ],
        coder_responses=_CODER,
        tester_responses=_TESTER,
    )
    result = SerialPipeline(workspace_root=root, router=router, run_dir=run_dir).run("add")
    assert result.status == "completed", result.message
    assert result.state.nodes["n"].acceptance_criteria == [BEHAVIOR]

    first, second = adapter.seen_requests["m-arch"][:2]
    first_text = "\n".join(m.content or "" for m in first.messages)
    assert "Deterministic Verification Available In This Workspace" in first_text
    assert "The integration gate runs: `pytest`." in first_text
    second_text = "\n".join(m.content or "" for m in second.messages)
    assert "`pyright`" in second_text and "门禁不会运行" in second_text

    failed = [
        e
        for e in EventBus.read_events(result.events_path)
        if e.event_type == "DAG_VALIDATION_FAILED"
    ]
    assert failed and any("pyright" in err for err in failed[0].data["errors"])


def test_declared_tool_is_installed_so_the_plan_stays_valid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, run_dir = _init_workspace(tmp_path)
    (root / "pyproject.toml").write_text(
        '[project]\nname = "demo"\n\n[dependency-groups]\ntyping = ["pyright"]\n\n[tool.pyright]\n',
        encoding="utf-8",
    )
    installed: list[str] = []

    def install(self, specs, *, timeout_sec=600.0):
        installed.extend(specs)
        return BootstrapResult(ok=True, venv_path="v", python_exe="p", pip_exe="p")

    monkeypatch.setattr(dep_mod.EnvironmentBootstrapper, "install_packages", install)
    monkeypatch.setattr(DependencyService, "_venv", lambda self: tmp_path)
    monkeypatch.setattr(
        dep_mod,
        "missing_distributions",
        lambda py, names, cwd: [n for n in names if n == "pyright" and not installed],
    )
    monkeypatch.setattr(
        IntegrationGate,
        "_target_has_module",
        lambda self, py, mod: mod == "pyright" and bool(installed),
    )
    # Fake only the installed tool. The real gate must still identify the tested Git revision.
    run_shell = LocalExecutor.run_shell

    def with_pyright(self, command, **kwargs):
        if command.endswith(" -m pyright"):
            assert installed == ["pyright"]
            return ToolResult(ok=True, tool="run_shell", exit_code=0)
        return run_shell(self, command, **kwargs)

    monkeypatch.setattr(LocalExecutor, "run_shell", with_pyright)

    router, adapter, _ = _make_multi_role_router(
        architect_responses=[LLMResponse(content=_plan([BEHAVIOR, "`pyright` 无错误。"]))],
        coder_responses=_CODER,
        tester_responses=_TESTER,
    )
    result = SerialPipeline(workspace_root=root, router=router, run_dir=run_dir).run("add")
    assert result.status == "completed", result.message
    assert installed == ["pyright"]
    assert len(adapter.seen_requests["m-arch"]) == 1  # accepted on the first draft
    kinds = [e.event_type for e in EventBus.read_events(result.events_path)]
    assert "DAG_VALIDATION_FAILED" not in kinds
    assert kinds.index("ENVIRONMENT_REPAIRED") < kinds.index("DAG_VALIDATED")
    evidence = result.state.nodes["n"].verification_evidence
    assert evidence["git_commit_sha"] and evidence["verified_test_files"] == ["tests/test_calc.py"]
    assert any(c["name"] == "pyright" and c["passed"] for c in evidence["checks"])
