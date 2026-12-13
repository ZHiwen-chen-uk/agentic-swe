"""Declared dependencies install automatically; anything else waits for the user.

Mirrors a coding agent's permission layer: the project's own declarations act as allow
rules, every other package is a prompt the user answers (approve -> install and continue,
reject -> the agent works without it).
"""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pytest

import agentic_swe.orchestrator.dependency_service as dep_mod
from agentic_swe.core.event_bus import EventBus
from agentic_swe.core.llm_router import LLMResponse, ToolCall
from agentic_swe.core.state import ApprovalDecision, ProjectState, TaskNode
from agentic_swe.core.steering import SteeringController
from agentic_swe.orchestrator.dependency_service import DependencyService, dependency_notes
from agentic_swe.orchestrator.gates import IntegrationGateConfig
from agentic_swe.orchestrator.pipeline import SerialPipeline
from agentic_swe.tools.bootstrapper import BootstrapResult
from agentic_swe.tools.dev_dependencies import (
    add_runtime_dependency,
    declared_dev_requirements,
    declared_runtime_requirements,
    is_safe_package_name,
    package_for,
)
from tests.test_serial_pipeline import _init_workspace, _make_multi_role_router

PYPROJECT = """\
[project]
name = "demo"
# runtime deps
dependencies = [
    "requests>=2",
]

[project.optional-dependencies]
dev = ["pytest>=8", "ruff"]

[dependency-groups]
typing = ["mypy", "pyright>=1.1"]
"""


def test_declarations_are_read_from_extras_groups_and_requirement_files(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(PYPROJECT, encoding="utf-8")
    (tmp_path / "requirements-dev.txt").write_text(
        "# tools\nFreezeGun==1.4\n-e .\n", encoding="utf-8"
    )
    dev = declared_dev_requirements(tmp_path)
    assert dev["pyright"] == "pyright>=1.1" and dev["freezegun"] == "FreezeGun==1.4"
    assert {"pytest", "ruff", "mypy"} <= set(dev)
    assert declared_runtime_requirements(tmp_path) == {"requests": "requests>=2"}
    assert package_for("yaml") == "PyYAML" and package_for("pyright") == "pyright"
    for bad in ("requests==2", "git+https://x", "../pkg", "-r evil.txt", ""):
        assert not is_safe_package_name(bad)


def test_runtime_dependency_is_appended_in_place(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(PYPROJECT, encoding="utf-8")
    assert add_runtime_dependency(tmp_path, "attrs")
    text = (tmp_path / "pyproject.toml").read_text(encoding="utf-8")
    assert "# runtime deps" in text  # layout and comments preserved
    assert tomllib.loads(text)["project"]["dependencies"] == ["requests>=2", "attrs"]
    assert add_runtime_dependency(tmp_path, "attrs")  # idempotent
    assert text == (tmp_path / "pyproject.toml").read_text(encoding="utf-8")

    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "x"\ndependencies = []\n', encoding="utf-8"
    )
    assert add_runtime_dependency(tmp_path, "attrs")
    inline = '[project]\nname = "x"\ndependencies = ["a"]\n'
    (tmp_path / "pyproject.toml").write_text(inline, encoding="utf-8")
    assert not add_runtime_dependency(tmp_path, "attrs")  # unclear layout: left untouched
    assert (tmp_path / "pyproject.toml").read_text(encoding="utf-8") == inline


@pytest.fixture
def fake_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict:
    """A target venv exists; installs succeed and are recorded instead of hitting PyPI."""
    calls: dict = {"installed": [], "missing": set()}

    def install(self, specs, *, timeout_sec=600.0):
        calls["installed"].extend(specs)
        return BootstrapResult(
            ok=True, venv_path="v", python_exe="p", pip_exe="p", installed_specs=list(specs)
        )

    monkeypatch.setattr(dep_mod.EnvironmentBootstrapper, "install_packages", install)
    monkeypatch.setattr(DependencyService, "_venv", lambda self: tmp_path)
    monkeypatch.setattr(
        dep_mod,
        "missing_distributions",
        lambda py, names, cwd: sorted(set(names) & calls["missing"]),
    )
    return calls


def _service(root: Path, callback=None) -> DependencyService:
    return DependencyService(
        root,
        gate_config=IntegrationGateConfig(),
        venv_path=None,
        auto_install_declared=True,
        approval_callback=callback,
    )


def _state(root: Path) -> tuple[ProjectState, TaskNode]:
    node = TaskNode(id="n", title="N", description="D")
    return ProjectState(
        goal="g", workspace_root=str(root), nodes={"n": node}, execution_order=["n"]
    ), node


def test_request_policy_declared_undeclared_unsafe(tmp_path: Path, fake_env: dict) -> None:
    (tmp_path / "pyproject.toml").write_text(PYPROJECT, encoding="utf-8")
    state, node = _state(tmp_path)
    bus = EventBus()

    declared = _service(tmp_path).request(
        state,
        node,
        package="pyright",
        reason="r",
        purpose="tool",
        requested_by="tester",
        event_bus=bus,
    )
    assert declared.status == "installed" and declared.declared_in_project
    assert fake_env["installed"] == ["pyright>=1.1"]  # the project's own requirement

    unsafe = _service(tmp_path).request(
        state,
        node,
        package="x==1; rm",
        reason="r",
        purpose="tool",
        requested_by="coder",
        event_bus=bus,
    )
    assert unsafe.status == "rejected" and unsafe.decided_by == "scope_guard"

    parked = _service(tmp_path).request(
        state,
        node,
        package="httpx",
        reason="r",
        purpose="runtime",
        requested_by="coder",
        event_bus=bus,
    )
    assert parked.status == "pending" and state.pending_dependency_requests() == [parked]

    asked: list[str] = []

    def approve(req, st):
        asked.append(req.package)
        return ApprovalDecision(decision="approved", note="ok", decided_by="human")

    approved = _service(tmp_path, approve).request(
        state,
        node,
        package="attrs",
        reason="r",
        purpose="runtime",
        requested_by="coder",
        event_bus=bus,
    )
    assert asked == ["attrs"] and approved.status == "installed"
    deps = tomllib.loads((tmp_path / "pyproject.toml").read_text(encoding="utf-8"))
    assert "attrs" in deps["project"]["dependencies"]

    rejected = _service(
        tmp_path,
        lambda r, s: ApprovalDecision(decision="rejected", note="use stdlib", decided_by="human"),
    ).request(
        state,
        node,
        package="arrow",
        reason="r",
        purpose="runtime",
        requested_by="coder",
        event_bus=bus,
    )
    assert rejected.status == "rejected" and "arrow" not in fake_env["installed"]
    notes = dependency_notes(state, "n")
    assert "`attrs` is installed and declared in pyproject" in notes
    assert "`arrow` was REJECTED (use stdlib)" in notes


def test_steering_blocks_like_a_permission_prompt() -> None:
    import threading

    from agentic_swe.core.state import DependencyRequest

    steering = SteeringController()
    req = DependencyRequest(node_id="n", package="attrs", reason="r")
    out: list = []
    worker = threading.Thread(
        target=lambda: out.append(
            steering.wait_for_dependency_approval(
                req, ProjectState(goal="g", workspace_root="."), timeout_sec=10
            )
        )
    )
    worker.start()
    for _ in range(100):
        if steering.status_snapshot()["pending_dependencies"]:
            break
        threading.Event().wait(0.02)
    assert steering.status_snapshot()["pending_dependencies"][0]["package"] == "attrs"
    assert steering.submit_dependency_approval(
        req.request_id, ApprovalDecision(decision="approved", decided_by="human")
    )
    worker.join(5)
    assert out[0].decision == "approved"
    assert steering.status_snapshot()["pending_dependencies"] == []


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
_WRITE_TEST = LLMResponse(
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
)
_NO_PYRIGHT = LLMResponse(
    content=json.dumps(
        {
            "passed": False,
            "summary": "static check unavailable",
            "failure_origin": "environment",
            "failure_output": "bash: pyright: command not found",
        }
    )
)
_PASS = LLMResponse(content='{"passed":true,"summary":"all checks pass"}')


def test_declared_tool_is_installed_up_front(tmp_path: Path, fake_env: dict) -> None:
    root, run_dir = _init_workspace(tmp_path)
    (root / "pyproject.toml").write_text(PYPROJECT, encoding="utf-8")
    fake_env["missing"] = {"pyright"}
    router, _, _ = _make_multi_role_router(
        architect_responses=[LLMResponse(content=_plan())],
        coder_responses=_CODER,
        tester_responses=[_WRITE_TEST, _PASS],
    )
    result = SerialPipeline(workspace_root=root, router=router, run_dir=run_dir).run("add")
    assert result.status == "completed", result.message
    assert "pyright>=1.1" in fake_env["installed"]
    events = EventBus.read_events(result.events_path)
    kinds = [e.event_type for e in events]
    # Installed before any Tester ran, so no tool-gap round happened at all.
    assert kinds.index("ENVIRONMENT_REPAIRED") < kinds.index("TESTER_STARTED")
    assert "DEPENDENCY_REQUESTED" not in kinds


def test_declared_tool_gap_mid_run_reinstalls_and_reruns_only_the_tester(
    tmp_path: Path, fake_env: dict
) -> None:
    root, run_dir = _init_workspace(tmp_path)
    (root / "pyproject.toml").write_text(PYPROJECT, encoding="utf-8")
    router, adapter, _ = _make_multi_role_router(
        architect_responses=[LLMResponse(content=_plan())],
        coder_responses=_CODER,
        tester_responses=[_WRITE_TEST, _NO_PYRIGHT, _PASS],
    )
    result = SerialPipeline(workspace_root=root, router=router, run_dir=run_dir).run("add")
    assert result.status == "completed", result.message
    assert len(adapter.seen_requests["m-coder"]) == 2  # one Coder turn, no repair round
    assert fake_env["installed"] == ["pyright>=1.1"]
    assert all(
        e.event_type != "ERROR_FINGERPRINT" for e in EventBus.read_events(result.events_path)
    )


def test_undeclared_tool_parks_then_resumes_after_approval(tmp_path: Path, fake_env: dict) -> None:
    root, run_dir = _init_workspace(tmp_path)
    router, adapter, _ = _make_multi_role_router(
        architect_responses=[LLMResponse(content=_plan())],
        coder_responses=_CODER,
        tester_responses=[_WRITE_TEST, _NO_PYRIGHT, _PASS],
    )
    pipeline = SerialPipeline(workspace_root=root, router=router, run_dir=run_dir)
    parked = pipeline.run("add")
    assert parked.status == "waiting_for_approval", parked.message
    [dep] = parked.state.pending_dependency_requests()
    assert fake_env["installed"] == []

    resumed = pipeline.resume(
        parked.state_path,
        dependency_decisions={
            dep.request_id: ApprovalDecision(decision="approved", note="ok", decided_by="human")
        },
    )
    assert resumed.status == "completed", resumed.message
    assert fake_env["installed"] == ["pyright"]
    assert len(adapter.seen_requests["m-coder"]) == 2  # the Coder was never sent back


def test_coder_dependency_request_goes_through_the_user(tmp_path: Path, fake_env: dict) -> None:
    root, run_dir = _init_workspace(tmp_path)
    (root / "pyproject.toml").write_text(
        '[project]\nname = "demo"\ndependencies = []\n', encoding="utf-8"
    )
    asked: list[str] = []

    def approve(req, st):
        asked.append(f"{req.requested_by}:{req.package}:{req.purpose}")
        return ApprovalDecision(decision="approved", note="fine", decided_by="human")

    coder = [
        _CODER[0],
        LLMResponse(
            content=json.dumps(
                {
                    "summary": "done",
                    "dependency_request": {
                        "package": "attrs",
                        "reason": "replaces a hand-written dataclass validator",
                    },
                }
            )
        ),
    ]
    router, _, _ = _make_multi_role_router(
        architect_responses=[LLMResponse(content=_plan())],
        coder_responses=coder,
        tester_responses=[_WRITE_TEST, _PASS],
    )
    result = SerialPipeline(
        workspace_root=root, router=router, run_dir=run_dir, dependency_callback=approve
    ).run("add")
    assert result.status == "completed", result.message
    assert asked == ["coder:attrs:runtime"] and fake_env["installed"] == ["attrs"]
    deps = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    assert deps["project"]["dependencies"] == ["attrs"]
