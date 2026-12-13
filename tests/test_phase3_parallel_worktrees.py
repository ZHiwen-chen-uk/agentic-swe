"""End-to-end tests for Phase 3 WorktreeManager, Critic Debate, Parallel DAG, and Librarian."""

from __future__ import annotations

import json
import subprocess
import threading
from pathlib import Path

from agentic_swe.config import ModelConfig, ModelsRegistry
from agentic_swe.core.cost_tracker import CostTracker
from agentic_swe.core.event_bus import EventBus
from agentic_swe.core.llm_router import (
    BaseLLMAdapter,
    LLMRequest,
    LLMResponse,
    LLMRouter,
    ToolCall,
)
from agentic_swe.knowledge.wiki_manager import WikiManager
from agentic_swe.orchestrator.parallel_pipeline import ParallelDAGPipeline, ParallelPipelineConfig
from agentic_swe.orchestrator.worktree import WorktreeManager


class _ThreadSafePromptRouterAdapter(BaseLLMAdapter):
    """Thread-safe scripted adapter dispatching responses by role + optional keyword match."""

    def __init__(self, handler) -> None:
        self._handler = handler
        self._lock = threading.Lock()
        self.calls: list[tuple[str, str]] = []

    def complete(
        self, model: ModelConfig, request: LLMRequest, *, timeout_sec: float
    ) -> LLMResponse:
        task_text = request.messages[1].content if len(request.messages) > 1 else ""
        with self._lock:
            self.calls.append((model.alias, task_text[:120]))
            return self._handler(model.alias, request)


def _make_phase3_router(handler) -> tuple[LLMRouter, _ThreadSafePromptRouterAdapter]:
    registry = ModelsRegistry.model_validate(
        {
            "models": {
                "m-arch": {"provider": "gemini", "model_id": "arch"},
                "m-critic": {"provider": "anthropic", "model_id": "critic"},
                "m-coder": {"provider": "anthropic", "model_id": "coder"},
                "m-tester": {"provider": "openai", "model_id": "tester"},
                "m-lib": {"provider": "gemini", "model_id": "lib"},
            },
            "roles": {
                "architect": {"primary": "m-arch"},
                "critic": {"primary": "m-critic"},
                "coder": {"primary": "m-coder"},
                "tester": {"primary": "m-tester"},
                "librarian": {"primary": "m-lib"},
            },
        }
    )
    adapter = _ThreadSafePromptRouterAdapter(handler)
    tracker = CostTracker(run_id="p3-e2e", budget_usd=10.0)
    router = LLMRouter(
        registry=registry,
        cost_tracker=tracker,
        adapters={"gemini": adapter, "anthropic": adapter, "openai": adapter},
    )
    return router, adapter


def _init_git_repo(repo_dir: Path) -> str:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.name", "T"], cwd=str(repo_dir), check=True, capture_output=True
    )
    subprocess.run(
        ["git", "config", "user.email", "t@t"], cwd=str(repo_dir), check=True, capture_output=True
    )
    (repo_dir / "src").mkdir(exist_ok=True)
    (repo_dir / "tests").mkdir(exist_ok=True)
    (repo_dir / "src" / "shared.py").write_text("VAL = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "init"], cwd=str(repo_dir), check=True, capture_output=True
    )
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=str(repo_dir), capture_output=True, text=True, check=True
    ).stdout.strip()


def test_worktree_manager_isolation_merge_conflict_and_cleanup(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    base_sha = _init_git_repo(repo)
    wm = WorktreeManager(repo, worktrees_root=tmp_path / "worktrees")

    # 1. Clean isolated branch + merge
    h1 = wm.create_worktree(run_id="r1", node_id="n_alpha", base_sha=base_sha)
    wt1 = Path(h1.worktree_path)
    assert wt1.is_dir()
    (wt1 / "src" / "alpha.py").write_text("ALPHA = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=str(wt1), check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "add alpha"], cwd=str(wt1), check=True, capture_output=True
    )
    # Main repo does NOT have alpha.py yet!
    assert not (repo / "src" / "alpha.py").exists()

    m1 = wm.merge_branch(h1.branch_name, message="merge alpha")
    assert m1.ok is True
    assert (repo / "src" / "alpha.py").is_file()
    wm.remove_worktree(h1)
    assert not wt1.exists()

    # 2. Merge conflict detection cleanly aborts merge without leaving dirty state
    h2 = wm.create_worktree(run_id="r1", node_id="n_conf1", base_sha=base_sha)
    wt2 = Path(h2.worktree_path)
    (wt2 / "src" / "shared.py").write_text("VAL = 999\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=str(wt2), check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "wt2 edit"], cwd=str(wt2), check=True, capture_output=True
    )

    # Competing edit on main repo
    (repo / "src" / "shared.py").write_text("VAL = 222\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "main edit"], cwd=str(repo), check=True, capture_output=True
    )

    m_conf = wm.merge_branch(h2.branch_name, message="should conflict")
    assert m_conf.ok is False
    assert m_conf.conflict is True
    assert "src/shared.py" in m_conf.conflict_files
    # Main repo remains clean at VAL = 222!
    assert (repo / "src" / "shared.py").read_text(encoding="utf-8") == "VAL = 222\n"
    wm.remove_worktree(h2)


def test_parallel_dag_with_critic_debate_worktrees_and_librarian(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    run_dir = tmp_path / "run_artifacts"
    wiki_mgr = WikiManager(
        project_wiki_dir=tmp_path / "project_wiki",
        global_wiki_dir=tmp_path / "global_wiki",
    )
    rag_path = tmp_path / "rag" / "pitfalls.jsonl"

    plan_v1 = {
        "summary": "Initial plan before Critic review",
        "nodes": [
            {
                "id": "node_alpha",
                "title": "Alpha",
                "description": "Implement alpha()",
                "target_files": ["src/alpha.py"],
                "test_files": ["tests/test_alpha.py"],
            },
            {
                "id": "node_beta",
                "title": "Beta",
                "description": "Implement beta()",
                "target_files": ["src/beta.py"],
                "test_files": ["tests/test_beta.py"],
            },
        ],
    }
    plan_v2 = {
        "summary": "Revised plan addressing Critic Blocker",
        "nodes": [
            {
                "id": "node_alpha",
                "title": "Alpha v2",
                "description": "Implement alpha() returning 10",
                "target_files": ["src/alpha.py"],
                "test_files": ["tests/test_alpha.py"],
            },
            {
                "id": "node_beta",
                "title": "Beta v2",
                "description": "Implement beta() returning 20",
                "target_files": ["src/beta.py"],
                "test_files": ["tests/test_beta.py"],
            },
        ],
    }

    arch_calls = [0]
    critic_calls = [0]
    node_coder_step: dict[str, int] = {"node_alpha": 0, "node_beta": 0}
    node_tester_step: dict[str, int] = {"node_alpha": 0, "node_beta": 0}

    def _handler(alias: str, req: LLMRequest) -> LLMResponse:
        prompt = req.messages[1].content
        if alias == "m-arch":
            arch_calls[0] += 1
            if arch_calls[0] == 1:
                return LLMResponse(content=json.dumps(plan_v1))
            assert "Red-Team Critic Blocker Findings" in prompt
            return LLMResponse(content=json.dumps(plan_v2))

        if alias == "m-critic":
            critic_calls[0] += 1
            if critic_calls[0] == 1:
                return LLMResponse(
                    content=json.dumps(
                        {
                            "approved": False,
                            "summary": "Missing explicit return value spec",
                            "findings": [
                                {
                                    "severity": "Blocker",
                                    "node_id": "node_alpha",
                                    "location": "src/alpha.py",
                                    "claim": "Specify exact return value",
                                    "verified_evidence": "Checked plan description",
                                    "recommendation": "State alpha()==10 and beta()==20",
                                }
                            ],
                        }
                    )
                )
            return LLMResponse(
                content=json.dumps(
                    {
                        "approved": True,
                        "summary": "Looks solid, one minor style note",
                        "findings": [
                            {
                                "severity": "Minor",
                                "node_id": "node_beta",
                                "claim": "Add docstring",
                            }
                        ],
                    }
                )
            )

        if alias == "m-coder":
            nid = "node_alpha" if "node_alpha" in prompt else "node_beta"
            node_coder_step[nid] += 1
            if node_coder_step[nid] == 1:
                if nid == "node_alpha":
                    return LLMResponse(
                        tool_calls=[
                            ToolCall(
                                id="ca1",
                                name="create_file",
                                arguments={
                                    "path": "src/alpha.py",
                                    "content": "def alpha() -> int:\n    return 10\n",
                                },
                            )
                        ]
                    )
                return LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id="cb1",
                            name="create_file",
                            arguments={
                                "path": "src/beta.py",
                                "content": "def beta() -> int:\n    return 20\n",
                            },
                        )
                    ]
                )
            return LLMResponse(content=json.dumps({"summary": f"Implemented {nid}"}))

        if alias == "m-tester":
            nid = "node_alpha" if "node_alpha" in prompt else "node_beta"
            node_tester_step[nid] += 1
            if node_tester_step[nid] == 1:
                if nid == "node_alpha":
                    return LLMResponse(
                        tool_calls=[
                            ToolCall(
                                id="ta1",
                                name="create_file",
                                arguments={
                                    "path": "tests/test_alpha.py",
                                    "content": "from alpha import alpha\n\ndef test_alpha():\n    assert alpha() == 10\n",
                                },
                            )
                        ]
                    )
                return LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id="tb1",
                            name="create_file",
                            arguments={
                                "path": "tests/test_beta.py",
                                "content": "from beta import beta\n\ndef test_beta():\n    assert beta() == 20\n",
                            },
                        )
                    ]
                )
            return LLMResponse(content=json.dumps({"passed": True, "summary": f"{nid} passed"}))

        if alias == "m-lib":
            return LLMResponse(
                content=json.dumps(
                    {
                        "summary": "Distilled alpha and beta modules",
                        "wiki_updates": [
                            {
                                "file_name": "modules.md",
                                "heading": "Alpha & Beta",
                                "content": "Parallel modules merged via git worktree.",
                            }
                        ],
                        "rag_entries": [],
                        "preference_proposals": [],
                    }
                )
            )
        raise AssertionError(f"Unexpected model alias: {alias}")

    router, _ = _make_phase3_router(_handler)
    pipeline = ParallelDAGPipeline(
        workspace_root=repo,
        router=router,
        run_dir=run_dir,
        wiki_manager=wiki_mgr,
        rag_jsonl_path=rag_path,
        config=ParallelPipelineConfig(
            enable_critic_review=True,
            max_debate_rounds=2,
            enable_parallel_worktrees=True,
            max_parallel_workers=2,
            enable_librarian=True,
            wait_for_librarian=True,
        ),
    )

    res = pipeline.run("Build alpha and beta in parallel")
    assert res.status == "completed"
    assert set(res.completed_nodes) == {"node_alpha", "node_beta"}
    assert len(res.state.debate_history) == 2
    assert res.state.debate_history[0].approved is False
    assert res.state.debate_history[1].approved is True

    # Both parallel branches merged cleanly into main repo!
    assert (repo / "src" / "alpha.py").is_file()
    assert (repo / "src" / "beta.py").is_file()
    assert (repo / "tests" / "test_alpha.py").is_file()
    assert (repo / "tests" / "test_beta.py").is_file()

    # Worktrees cleaned up cleanly
    wt_root = run_dir / "worktrees"
    assert not wt_root.exists() or list(wt_root.iterdir()) == []

    # Librarian distilled project Wiki stamped with final commit_sha
    assert (tmp_path / "project_wiki" / "modules.md").is_file()
    assert res.state.last_good_commit_sha in (tmp_path / "project_wiki" / "modules.md").read_text(
        encoding="utf-8"
    )

    ev_types = [e.event_type for e in EventBus.read_events(res.events_path)]
    assert "CRITIC_REVIEW_FINISHED" in ev_types
    assert ev_types.count("WORKTREE_CREATED") == 2
    assert ev_types.count("WORKTREE_MERGED") == 2
    assert "LIBRARIAN_DISTILLED" in ev_types


def test_critic_debate_unresolved_blockers_escalates_to_human(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    plan_json = json.dumps(
        {
            "summary": "Stubborn plan",
            "nodes": [
                {
                    "id": "n1",
                    "title": "N1",
                    "description": "Stubborn",
                    "target_files": ["src/n1.py"],
                    "test_files": ["tests/test_n1.py"],
                }
            ],
        }
    )

    def _handler(alias: str, _req: LLMRequest) -> LLMResponse:
        if alias == "m-arch":
            return LLMResponse(content=plan_json)
        if alias == "m-critic":
            return LLMResponse(
                content=json.dumps(
                    {
                        "approved": False,
                        "summary": "Still blocked",
                        "findings": [
                            {
                                "severity": "Blocker",
                                "node_id": "n1",
                                "claim": "Unresolved architectural conflict",
                                "verified_evidence": "Checked repo",
                            }
                        ],
                    }
                )
            )
        raise AssertionError(f"Unexpected call to {alias}")

    router, _ = _make_phase3_router(_handler)
    pipeline = ParallelDAGPipeline(
        workspace_root=repo,
        router=router,
        run_dir=tmp_path / "run",
        config=ParallelPipelineConfig(enable_critic_review=True, max_debate_rounds=2),
    )
    res = pipeline.run("Debate divergence test")
    assert res.status == "waiting_for_approval"
    assert len(res.state.debate_history) == 2
    assert "Unresolved architectural conflict" in (res.state.escalation_summary or "")
    ev_types = [e.event_type for e in EventBus.read_events(res.events_path)]
    assert "DEBATE_ESCALATED" in ev_types
    assert "WAIT_FOR_APPROVAL" in ev_types
