"""Tests for ProjectState blackboard, EventBus JSONL + scrubbing, and Git primitives."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from agentic_swe.config import ModelConfig, ModelPricing
from agentic_swe.core.cost_tracker import CostTracker, TokenUsage
from agentic_swe.core.event_bus import EventBus, PipelineEvent
from agentic_swe.core.state import (
    ContractAmendmentRequest,
    ProjectState,
    TaskNode,
)
from agentic_swe.tools.executor import LocalExecutor
from agentic_swe.tools.schemas import ExecutorPolicy


def _init_git_repo(repo_dir: Path) -> None:
    subprocess.run(["git", "init"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.name", "Test"], cwd=str(repo_dir), check=True, capture_output=True
    )
    subprocess.run(
        ["git", "config", "user.email", "t@local"],
        cwd=str(repo_dir),
        check=True,
        capture_output=True,
    )
    (repo_dir / "src").mkdir(exist_ok=True)
    (repo_dir / "tests").mkdir(exist_ok=True)
    (repo_dir / "src" / "base.py").write_text("X = 1\n", encoding="utf-8")
    (repo_dir / "tests" / "test_contract.py").write_text("assert True\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "init"], cwd=str(repo_dir), check=True, capture_output=True
    )


def test_project_state_atomic_persistence_checkpoints_and_replan_merge(tmp_path: Path) -> None:
    state = ProjectState(run_id="run-01", goal="Build calculator", workspace_root=str(tmp_path))
    ckpt0 = state.record_checkpoint(git_commit_sha="aaa111", label="baseline")
    assert state.baseline_commit_sha == "aaa111"
    assert state.last_good_commit_sha == "aaa111"
    assert len(state.checkpoints) == 1
    assert ckpt0.git_commit_sha == "aaa111"

    n1 = TaskNode(id="n1", title="Core", description="Core ops", target_files=["src/core.py"])
    n2 = TaskNode(
        id="n2",
        title="CLI",
        description="CLI wrapper",
        depends_on=["n1"],
        target_files=["src/cli.py"],
    )
    state.apply_plan(summary="Plan v1", nodes=[n1, n2], execution_order=["n1", "n2"])
    state.nodes["n1"].status = "completed"
    state.nodes["n1"].commit_sha = "bbb222"
    state.record_checkpoint(git_commit_sha="bbb222", label="node:n1", node_id="n1")

    state.amendment_requests.append(
        ContractAmendmentRequest(
            node_id="n2",
            target_test_files=["tests/test_cli.py"],
            reason="Wrong flag expectation",
            proposed_change="Expect --verbose",
            status="approved",
        )
    )

    state_file = tmp_path / "state.json"
    state.save(state_file)

    restored = ProjectState.load(state_file)
    assert restored.run_id == "run-01"
    assert restored.last_good_commit_sha == "bbb222"
    assert restored.completed_node_ids() == ["n1"]
    assert restored.approved_amendment_files("n2") == {"tests/test_cli.py"}

    # Replan preserves already completed node n1 while replacing pending/failed n2 with n2_alt
    n2_alt = TaskNode(
        id="n2_alt",
        title="CLI v2",
        description="Simpler CLI",
        depends_on=["n1"],
        target_files=["src/cli.py"],
    )
    restored.apply_plan(
        summary="Plan v2",
        nodes=[n2_alt],
        execution_order=["n2_alt"],
        keep_completed=True,
    )
    assert restored.execution_order == ["n1", "n2_alt"]
    assert restored.nodes["n1"].status == "completed"
    assert "n2" not in restored.nodes
    assert "n2_alt" in restored.nodes


def test_event_bus_jsonl_scrubbing_subscribers_and_cost_bridge(tmp_path: Path) -> None:
    events_file = tmp_path / "events.jsonl"
    bus = EventBus(run_id="run-ev", events_path=events_file)

    received: list[PipelineEvent] = []
    unsub = bus.subscribe(received.append)

    # Faulty subscriber must not crash emission
    def _bad_listener(_ev: PipelineEvent) -> None:
        raise RuntimeError("broken websocket")

    bus.subscribe(_bad_listener)

    bus.emit(
        "PIPELINE_STARTED",
        summary="Leaked key sk-ant-secretvalue123456789012345 must be redacted",
        data={"nested": {"token": "OPENAI_API_KEY=sk-proj-abc12345678901234567890"}},
    )

    # Bridge CostTracker to EventBus
    tracker = CostTracker(run_id="run-ev", on_record=bus.emit_cost_record)
    model = ModelConfig(
        alias="claude-sonnet",
        provider="anthropic",
        model_id="claude-sonnet-4",
        pricing_per_1m=ModelPricing(input=3.0, output=15.0),
    )
    tracker.record(
        role="coder",
        model=model,
        usage=TokenUsage(input_tokens=1_000, output_tokens=500),
        latency_ms=250,
        node_id="n1",
    )

    unsub()
    bus.emit("PIPELINE_COMPLETED", summary="done")

    assert len(received) == 2
    replayed = EventBus.read_events(events_file)
    assert [e.event_type for e in replayed] == [
        "PIPELINE_STARTED",
        "COST_TICK",
        "PIPELINE_COMPLETED",
    ]
    assert "sk-ant-secretvalue" not in replayed[0].summary
    assert "[REDACTED:ANTHROPIC_KEY]" in replayed[0].summary
    assert "sk-proj-abc123" not in str(replayed[0].data)
    assert replayed[1].role == "coder"
    assert replayed[1].node_id == "n1"
    assert replayed[1].cost_usd is not None and replayed[1].cost_usd > 0


def test_executor_write_denylist_git_diff_and_squash_checkpoint(tmp_path: Path) -> None:
    _init_git_repo(tmp_path)

    # 1. Tester write_denylist blocks direct writes AND shell tampering on locked contract tests
    tester = LocalExecutor(
        tmp_path,
        policy=ExecutorPolicy.for_role("tester", write_denylist=["tests/test_contract.py"]),
    )
    assert not tester.search_and_replace("tests/test_contract.py", "True", "False").ok
    assert tester.create_file("tests/test_debug.py", "def test_dbg():\n    assert 1 == 1\n").ok

    tamper_cmd = (
        f"\"{sys.executable}\" -c \"open('tests/test_contract.py', 'w').write('WEAKENED')\""
    )
    assert tester.run_shell(tamper_cmd).ok
    audit = tester.git_audit_changed_files(enforce_restore_forbidden=True)
    assert not audit.ok
    assert "tests/test_contract.py" in (audit.error or "")
    assert (tmp_path / "tests" / "test_contract.py").read_text(encoding="utf-8") == "assert True\n"
    # Debug test remains intact!
    assert (tmp_path / "tests" / "test_debug.py").is_file()

    # 2. git_diff includes both tracked edits and untracked files; git_squash_checkpoint collapses WIPs
    coder = LocalExecutor(tmp_path, policy=ExecutorPolicy.for_role("coder"))
    base_sha = coder.git_snapshot("base").metadata["commit_sha"]
    count_before = int(
        subprocess.run(
            ["git", "rev-list", "--count", "HEAD"],
            cwd=str(tmp_path),
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    )

    assert coder.search_and_replace("src/base.py", "X = 1", "X = 2").ok
    assert coder.create_file("src/new_mod.py", "def hi():\n    return 'hi'\n").ok
    diff_res = coder.git_diff(base_ref=base_sha, paths=["src"])
    assert diff_res.ok
    assert "X = 2" in diff_res.output
    assert "src/new_mod.py" in diff_res.output

    # Make two WIP commits then squash them into one clean checkpoint on base_sha
    assert coder.git_snapshot("[wip] round 1").ok
    assert coder.search_and_replace("src/base.py", "X = 2", "X = 3").ok
    assert coder.git_snapshot("[wip] round 2").ok

    squash = coder.git_squash_checkpoint(base_sha, "checkpoint(n1): final")
    assert squash.ok
    assert squash.metadata["created_new_commit"] is True

    count_after = int(
        subprocess.run(
            ["git", "rev-list", "--count", "HEAD"],
            cwd=str(tmp_path),
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    )
    assert count_after == count_before + 1
    assert "X = 3" in (tmp_path / "src" / "base.py").read_text(encoding="utf-8")
