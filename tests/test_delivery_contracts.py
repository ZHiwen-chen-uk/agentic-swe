"""A delivery must bind a complete test result to the version the user receives."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from agentic_swe.core.event_bus import EventBus
from agentic_swe.core.llm_router import LLMResponse, ToolCall
from agentic_swe.core.state import ProjectState
from agentic_swe.orchestrator.gates import IntegrationGate, IntegrationGateConfig
from agentic_swe.orchestrator.pipeline import PipelineConfig, SerialPipeline
from agentic_swe.tools.executor import LocalExecutor
from agentic_swe.tools.schemas import ExecutorPolicy
from tests.test_debate_and_topology import _init_calc_repo, _make_router
from tests.test_node_retry import _real_retry_setup


def _git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


def test_checkpoint_publication_never_replaces_a_concurrent_commit(tmp_path, monkeypatch):
    _init_calc_repo(tmp_path)
    base = _git(tmp_path, "rev-parse", "HEAD")
    (tmp_path / "src/calc.py").write_text("def add(a, b): return a + b\n")
    _git(tmp_path, "commit", "-am", "verified snapshot")
    verified = _git(tmp_path, "rev-parse", "HEAD")
    admin = LocalExecutor(tmp_path, policy=ExecutorPolicy.for_role("coder"))
    original = admin._run_git

    def concurrent_update(args):
        if args[0] == "update-ref":
            _git(tmp_path, "commit", "--allow-empty", "-m", "concurrent user commit")
        return original(args)

    monkeypatch.setattr(admin, "_run_git", concurrent_update)
    result = admin.git_squash_checkpoint(base, verified_head=verified)
    assert not result.ok
    assert _git(tmp_path, "log", "-1", "--format=%s") == "concurrent user commit"
    assert _git(tmp_path, "rev-parse", "HEAD^") == verified


@pytest.mark.parametrize("scenario", ["late_edit", "late_commit", "skipped", "dataclass"])
def test_l0_requires_unchanged_verified_inputs_and_covered_internal_fix(tmp_path, scenario):
    repo = tmp_path / "repo"
    _init_calc_repo(repo, broken_impl=True)
    source = repo / "src/calc.py"
    original = source.read_text()
    changed = original.replace("a - b", "a + b")
    if scenario == "dataclass":
        declaration = "from dataclasses import dataclass\n\n@dataclass\nclass Point:\n    x: int\n"
        source.write_text(declaration + original)
        changed = declaration + "    y: int\n" + changed
    if scenario == "skipped":
        (repo / "tests/test_calc.py").write_text(
            "import pytest\nfrom calc import add\n\n@pytest.mark.skip(reason='unavailable')\n"
            "def test_add():\n    assert add(2, 3) == 5\n"
        )
        (repo / "tests/test_smoke.py").write_text("def test_smoke(): pass\n")
        changed = original.replace("a - b", "b - a")
    _git(repo, "add", ".")
    _git(repo, "commit", "--allow-empty", "-m", "before fix")
    calls = []

    def handle(alias, req):
        calls.append(alias)
        if alias == "m-tester":
            return LLMResponse(content='{"passed":true,"summary":"Checked add"}')
        assert alias == "m-coder"
        if not any(m.role == "tool" for m in req.messages):
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="write",
                        name="overwrite_file",
                        arguments={"path": "src/calc.py", "content": changed, "reason": "fix add"},
                    )
                ]
            )
        return LLMResponse(content='{"summary":"fixed add"}')

    run_dir = tmp_path / "run"
    bus = EventBus(run_id="r", events_path=run_dir / "events.jsonl")
    heads = []

    def late_save(event):
        if event.event_type == "INTEGRATION_GATE_PASSED" and scenario.startswith("late_"):
            if scenario == "late_edit":
                source.write_text(original)
            else:
                _git(repo, "commit", "--allow-empty", "-m", "user change")
            heads.append(_git(repo, "rev-parse", "HEAD"))

    bus.subscribe(late_save)
    pipe = SerialPipeline(
        workspace_root=repo,
        router=_make_router(handle)[0],
        event_bus=bus,
        run_dir=run_dir,
        config=PipelineConfig(
            topology_mode="auto", enable_triage_llm=False, max_fix_rounds=1, max_replans=0
        ),
    )
    result = pipe.run("Fix bug in src/calc.py where add subtracts instead of adding", run_id="r")
    node = result.state.nodes["node_l0_direct"]
    assert not node.verification_evidence.get("l0_tester_skipped")
    if scenario.startswith("late_"):
        assert heads == [_git(repo, "rev-parse", "HEAD")]
        assert result.status == "escalated" and not node.commit_sha
        if scenario == "late_edit":
            assert source.read_text() == original
            assert "a + b" in _git(repo, "show", "HEAD:src/calc.py")
    else:
        assert "m-tester" in calls
        assert (result.status == "completed") is (scenario == "dataclass")


@pytest.mark.parametrize("required", ["tests/test_contract.py", "tests/not_collected.py"])
def test_manual_retry_requires_execution_in_every_declared_test_file(tmp_path: Path, required):
    repo, _, path, pipe, _ = _real_retry_setup(
        tmp_path,
        coder_responses=[],
        tester_responses=[LLMResponse(content='{"passed":true,"summary":"ok"}')],
    )
    (repo / required).write_text("import pytest\n\ndef test_check(): pytest.skip()\n")
    state = ProjectState.load(path)
    node = state.nodes["two"]
    node.test_files.append(required)
    node.locked_test_files.append(required)
    state.save(path)
    result = pipe.resume(path, retry_node_id="two", retry_mode="verify")
    assert result.status == "escalated"
    assert required in result.message
    assert not result.state.nodes["two"].commit_sha
    assert (repo / required).exists()


@pytest.mark.parametrize("structured", [False, True])
def test_custom_runner_must_prove_which_contract_ran(tmp_path: Path, structured: bool):
    _init_calc_repo(tmp_path)
    command = "python -m pytest -q --rootdir=."
    if structured:
        command += ' --junitxml="{junit_path}" -o junit_family=xunit1 {required_tests}'
    config = IntegrationGateConfig(test_command=command, required_test_files=["tests/test_calc.py"])
    result = IntegrationGate(tmp_path, config=config).verify()
    assert result.passed is structured, result.combined_failure_output
    assert result.verified_test_files == (config.required_test_files if structured else [])
    if not structured:
        assert "structured report" in result.combined_failure_output
