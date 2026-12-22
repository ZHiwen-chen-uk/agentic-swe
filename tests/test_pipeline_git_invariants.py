"""Check Git side effects using real temporary repositories and offline agents."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from agentic_swe.core.event_bus import EventBus
from agentic_swe.core.llm_router import LLMResponse
from agentic_swe.core.state import ApprovalDecision, ProjectState, TaskNode
from agentic_swe.orchestrator.gates import IntegrationGate, IntegrationGateReport
from agentic_swe.orchestrator.parallel_pipeline import ParallelDAGPipeline, ParallelPipelineConfig
from agentic_swe.orchestrator.pipeline import PipelineConfig, PipelineResult, SerialPipeline
from agentic_swe.orchestrator.worktree import WorktreeManager
from agentic_swe.tools.executor import LocalExecutor
from tests.test_debate_and_topology import _init_calc_repo, _make_router


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.rstrip()


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("git_repo", [False, True])
def test_audit_preserves_local_files_and_index(tmp_path, monkeypatch, parallel, git_repo):
    repo = tmp_path / "repo"
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    if git_repo:
        _init_calc_repo(repo)
        src = repo / "src/calc.py"
        src.write_text("staged = True\n")
        _git(repo, "add", "src/calc.py")
        src.write_text("unstaged = True\n")
    else:
        repo.mkdir()
    (repo / "draft.txt").write_text("local draft\n")

    def snapshot():
        if not git_repo:
            return {p.name: p.read_bytes() for p in repo.iterdir()}
        return (
            _git(repo, "rev-parse", "HEAD"),
            _git(repo, "diff", "--cached"),
            _git(repo, "diff"),
            _git(repo, "status", "--porcelain", "-uall"),
            (repo / "draft.txt").read_bytes(),
        )

    before = snapshot()
    router, _ = _make_router(lambda *_: LLMResponse(content="Audit done."))
    pipe = (
        ParallelDAGPipeline(
            workspace_root=repo,
            router=router,
            config=ParallelPipelineConfig(read_only_audit=True, enable_repo_map=False),
        )
        if parallel
        else SerialPipeline(
            workspace_root=repo, router=router, config=PipelineConfig(read_only_audit=True)
        )
    )
    result = pipe.run("Review the current files")
    assert result.status == "completed"
    assert not Path(result.state_path).is_relative_to(repo)
    assert not result.state.checkpoints
    assert not any(
        e.event_type == "CHECKPOINT_SAVED" for e in EventBus.read_events(result.events_path)
    )
    assert snapshot() == before


@pytest.mark.parametrize("passed_count", [None, 0])
def test_l0_requires_positive_test_evidence(tmp_path, monkeypatch, passed_count):
    repo = tmp_path / "repo"
    _init_calc_repo(repo)
    router, _ = _make_router(lambda *_: pytest.fail("unexpected model call"))
    pipe = SerialPipeline(
        workspace_root=repo, router=router, config=PipelineConfig(topology_mode="L0")
    )
    node = TaskNode(
        id="n",
        title="n",
        description="n",
        target_files=["src/calc.py"],
        test_files=["tests/test_calc.py"],
    )
    run = SimpleNamespace(
        state=ProjectState(
            goal="g", workspace_root=str(repo), active_tier="L0", topology_mode="L0"
        ),
        node=node,
        node_base_sha=_git(repo, "rev-parse", "HEAD"),
    )
    gate_calls = []

    def gate(context):
        gate_calls.append(context)
        return IntegrationGateReport(passed=True, passed_test_count=passed_count)

    monkeypatch.setattr(pipe, "_run_gate_with_repairs", gate)
    assert pipe._maybe_fast_track_l0_gate(run) is None
    assert gate_calls == [run]
    assert not node.verification_evidence.get("l0_tester_skipped")


@pytest.fixture
def wave(tmp_path):
    repo = tmp_path / "repo"
    _init_calc_repo(repo)
    base = _git(repo, "rev-parse", "HEAD")
    run = repo / ".agent_swe" / "run"
    path = run / "state.json"
    router, _ = _make_router(lambda *_: LLMResponse(content='{"passed":true,"summary":"ok"}'))
    pipe = ParallelDAGPipeline(
        workspace_root=repo,
        router=router,
        config=ParallelPipelineConfig(
            enable_repo_map=False, review_delivery=False, auto_install_declared_deps=False
        ),
    )
    state = ProjectState(
        run_id="run",
        status="running",
        goal="two edits",
        workspace_root=str(repo),
        plan_approved=True,
        baseline_commit_sha=base,
        last_good_commit_sha=base,
        nodes={
            n: TaskNode(id=n, title=n, description=n, target_files=[f"src/{n}.py"])
            for n in ("a", "b")
        },
        execution_order=["a", "b"],
    )
    manager = WorktreeManager(repo, worktrees_root=run / "worktrees")
    bus = EventBus()

    def execute():
        result, _ = pipe._execute_parallel_wave(
            state=state,
            wave_node_ids=state.execution_order,
            wt_manager=manager,
            admin_exec=LocalExecutor(repo),
            event_bus=bus,
            state_path=path,
            events_path=run / "events.jsonl",
            tool_log_dir=run / "logs",
        )
        return result

    return SimpleNamespace(
        repo=repo,
        base=base,
        pipe=pipe,
        state=state,
        path=path,
        manager=manager,
        bus=bus,
        execute=execute,
    )


def _finish_worker(self, **kwargs):
    node = kwargs["node"]
    (self.workspace_root / f"src/{node.id}.py").write_text("value = 1\n")
    snapshot = kwargs["admin_exec"].git_snapshot(f"checkpoint({node.id})")
    assert snapshot.ok
    node.commit_sha = snapshot.metadata["commit_sha"]
    node.status = "completed"
    return None, None


@pytest.mark.parametrize("user_change", [None, "commit", "staged"])
def test_merge_environment_failure_preserves_workers_and_protects_main(
    wave, monkeypatch, user_change
):
    repo, base, pipe, path = wave.repo, wave.base, wave.pipe, wave.path

    def unavailable(gate):
        assert gate.workspace_root == repo and (repo / "src/a.py").exists()
        if user_change:
            (repo / "user.txt").write_text("preserve this\n")
            _git(repo, "add", "user.txt")
            if user_change == "commit":
                _git(repo, "commit", "-m", "user edit")
        return IntegrationGateReport(
            passed=False, failure_origin="environment", combined_failure_output="runner down"
        )

    with monkeypatch.context() as patch:
        patch.setattr(SerialPipeline, "_execute_node", _finish_worker)
        patch.setattr(IntegrationGate, "verify", unavailable)
        result = wave.execute()
    assert result.status == "escalated"
    saved = ProjectState.load(path)
    assert saved.last_good_commit_sha == base
    assert not saved.completed_node_ids()
    for n, node in saved.nodes.items():
        wt = Path(node.verification_evidence["retained_worktree"]["worktree_path"])
        assert (wt / f"src/{n}.py").is_file()
    if user_change:
        assert (repo / "user.txt").read_text() == "preserve this\n"
        if user_change == "commit":
            assert _git(repo, "log", "-1", "--format=%s") == "user edit"
        else:
            assert _git(repo, "diff", "--cached", "--name-only") == "user.txt"
        with pytest.raises(ValueError):
            pipe._prepare_node_retry(saved, "a", "verify")
        return

    assert _git(repo, "rev-parse", "HEAD") == base
    assert not _git(repo, "status", "--porcelain", "--", ".", ":(exclude).agent_swe")
    pipe._prepare_node_retry(saved, "a", "repair")
    resumed = pipe.resume(path, retry_node_id="a", retry_mode="verify")
    assert resumed.status == "completed", resumed.message
    assert resumed.state.last_good_commit_sha == _git(repo, "rev-parse", "HEAD")
    for n, node in resumed.state.nodes.items():
        report = node.verification_evidence["merge_verification"]
        assert report["passed"] and report["git_commit_sha"] == node.commit_sha
        assert "retained_worktree" not in node.verification_evidence
        assert (repo / f"src/{n}.py").is_file()


def test_worker_failure_before_merge_never_rolls_back_main(wave, monkeypatch):
    repo = wave.repo
    before = []

    def snapshot():
        return (
            _git(repo, "rev-parse", "HEAD"),
            _git(repo, "diff", "--cached"),
            _git(repo, "diff"),
            _git(repo, "status", "--porcelain", "-uall", "--", ".", ":(exclude).agent_swe"),
            (repo / "draft.txt").read_bytes(),
        )

    def worker(self, **kwargs):
        node = kwargs["node"]
        if node.id == "b":
            return _finish_worker(self, **kwargs)
        (repo / "user.txt").write_text("commit\n")
        _git(repo, "add", "user.txt")
        _git(repo, "commit", "-m", "user edit")
        (repo / "user.txt").write_text("staged\n")
        _git(repo, "add", "user.txt")
        (repo / "user.txt").write_text("unstaged\n")
        (repo / "draft.txt").write_text("untracked\n")
        before.append(snapshot())
        node.status = "failed"
        return PipelineResult(
            status="escalated",
            state=kwargs["state"],
            state_path=str(kwargs["state_path"]),
            events_path=str(kwargs["events_path"]),
            message="breaker tripped",
        ), None

    monkeypatch.setattr(SerialPipeline, "_execute_node", worker)
    assert wave.execute().status == "escalated"
    assert before == [snapshot()]
    assert not any(
        e.event_type in {"ROLLBACK_EXECUTED", "WORKTREE_MERGED"} for e in wave.bus.events
    )


def test_worker_exception_preserves_all_unmerged_nodes_and_allows_resume(wave, monkeypatch):
    def worker(self, **kwargs):
        node = kwargs["node"]
        (self.workspace_root / f"src/{node.id}.py").write_text("value = 42\n")
        node.last_coder_summary = f"edited {node.id}"
        if node.id == "b":
            raise OSError("worker unavailable")
        node.status = "completed"
        return None, None

    with monkeypatch.context() as patch:
        patch.setattr(SerialPipeline, "_execute_node", worker)
        assert wave.execute().status == "escalated"
    saved = ProjectState.load(wave.path)
    assert saved.status == "escalated" and not saved.completed_node_ids()
    assert "worker unavailable" in saved.nodes["b"].last_failure.summary
    for nid, node in saved.nodes.items():
        assert node.status == "blocked" and node.last_coder_summary == f"edited {nid}"
        handle = node.verification_evidence["retained_worktree"]
        wt = Path(handle["worktree_path"])
        assert _git(wt, "branch", "--show-current") == handle["branch_name"]
        assert (wt / f"src/{nid}.py").read_text() == "value = 42\n"
        assert not (wave.repo / f"src/{nid}.py").exists()
    resumed = wave.pipe.resume(wave.path, retry_node_id="b", retry_mode="verify")
    assert resumed.status == "completed", resumed.message
    for nid in saved.nodes:
        assert (wave.repo / f"src/{nid}.py").read_text() == "value = 42\n"


def test_failed_regression_only_undoes_its_merge_and_preserves_untracked(wave, monkeypatch):
    def fail(gate):
        assert (wave.repo / "src/a.py").is_file()
        (wave.repo / "draft.txt").write_text("keep this\n")
        return IntegrationGateReport(
            passed=False, failure_origin="implementation", combined_failure_output="broken"
        )

    monkeypatch.setattr(SerialPipeline, "_execute_node", _finish_worker)
    monkeypatch.setattr(IntegrationGate, "verify", fail)
    wave.execute()
    assert wave.state.status == "replanning"
    assert _git(wave.repo, "rev-parse", "HEAD") == wave.base
    assert (wave.repo / "draft.txt").read_text() == "keep this\n"
    assert not (wave.repo / "src/a.py").exists()


def test_worktree_cleanup_and_creation_never_replace_a_local_draft(wave):
    args = {"run_id": "run", "node_id": "a", "base_sha": wave.base}
    handle = wave.manager.create_worktree(**args)
    draft = Path(handle.worktree_path) / "draft.txt"
    draft.write_text("keep me\n")
    wave.manager.remove_worktree(handle)
    with pytest.raises(RuntimeError):
        wave.manager.create_worktree(**args)
    assert draft.read_text() == "keep me\n"
    assert _git(draft.parent, "branch", "--show-current") == handle.branch_name


@pytest.mark.parametrize("changed_again", [False, True])
def test_manual_test_approval_is_bound_to_contents_through_merge(wave, monkeypatch, changed_again):
    state, pipe = wave.state, wave.pipe
    state.nodes.pop("b")
    state.execution_order = ["a"]
    state.status = "escalated"
    node = state.nodes["a"]
    node.status = "blocked"
    node.target_files = ["src/calc.py"]
    node.test_files = ["tests/test_calc.py"]
    handle = wave.manager.create_worktree(run_id="run", node_id="a", base_sha=wave.base)
    node.verification_evidence["retained_worktree"] = handle.model_dump()
    state.save(wave.path)
    test = Path(handle.worktree_path) / node.test_files[0]
    test.write_text(test.read_text().replace("add(2, 3) == 5", "add(5, 4) == 9"))
    if changed_again:
        original = WorktreeManager.merge_branch

        def change_before_merge(self, *args, **kwargs):
            test.write_text(test.read_text().replace("add(5, 4) == 9", "add(4, 4) == 8"))
            _git(test.parent, "commit", "-am", "another edit")
            return original(self, *args, **kwargs)

        monkeypatch.setattr(WorktreeManager, "merge_branch", change_before_merge)

    result = pipe.resume(wave.path, retry_node_id="a", retry_mode="verify")
    saved = ProjectState.load(wave.path).nodes["a"]
    evidence = saved.verification_evidence
    assert evidence["passed"]
    assert not pipe.config.gate.required_test_files
    if changed_again:
        assert result.status == "escalated" and saved.status == "blocked"
        assert not evidence["merge_verification"]["passed"]
        assert test.exists() and "add(4, 4) == 8" in test.read_text()
        assert _git(wave.repo, "rev-parse", "HEAD") == wave.base
    else:
        assert result.status == "completed", result.message
        assert evidence["merge_verification"]["passed_test_count"] == 1
        assert not saved.external_test_digests
        assert "add(5, 4) == 9" in (wave.repo / node.test_files[0]).read_text()


def test_approval_resume_preserves_user_commit(wave):
    state, repo = wave.state, wave.repo
    state.status, state.plan_approved = "waiting_for_approval", False
    state.nodes.pop("b")
    state.execution_order = ["a"]
    state.nodes["a"].target_files = ["src/calc.py"]
    state.nodes["a"].test_files = ["tests/test_calc.py"]
    state.save(wave.path)
    (repo / "user.txt").write_text("committed during approval\n")
    _git(repo, "add", "user.txt")
    _git(repo, "commit", "-m", "user work during approval")
    user_commit = _git(repo, "rev-parse", "HEAD")
    router, _ = _make_router(lambda *_: LLMResponse(content='{"passed":true,"summary":"checked"}'))
    pipe = SerialPipeline(
        workspace_root=repo, router=router, config=PipelineConfig(require_plan_approval=True)
    )
    result = pipe.resume(wave.path, plan_approval=ApprovalDecision(decision="approved"))
    assert result.status == "completed", result.message
    _git(repo, "merge-base", "--is-ancestor", user_commit, "HEAD")
    assert result.state.last_good_commit_sha == _git(repo, "rev-parse", "HEAD")
