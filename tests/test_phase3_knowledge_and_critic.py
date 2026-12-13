"""Tests for Phase 3 RepoMapBuilder, WikiManager, LibrarianAgent, and CriticAgent."""

from __future__ import annotations

import json
from pathlib import Path

from agentic_swe.agents.architect import ArchitectPlan, TaskNodeSpec
from agentic_swe.agents.critic import CriticAgent, CriticReview
from agentic_swe.agents.librarian import LibrarianAgent
from agentic_swe.config import ModelConfig, ModelsRegistry
from agentic_swe.core.llm_router import (
    BaseLLMAdapter,
    LLMRequest,
    LLMResponse,
    LLMRouter,
    ToolCall,
)
from agentic_swe.core.state import ContextRefs, ContractAmendmentRequest, TaskNode
from agentic_swe.knowledge.context_packer import ContextPacker, JsonlRAGStore
from agentic_swe.knowledge.repo_map import RepoMapBuilder
from agentic_swe.knowledge.wiki_manager import WikiManager, WikiSectionUpdate
from agentic_swe.tools.executor import LocalExecutor
from agentic_swe.tools.schemas import ExecutorPolicy


class _ScriptedAdapter(BaseLLMAdapter):
    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)

    def complete(
        self, model: ModelConfig, request: LLMRequest, *, timeout_sec: float
    ) -> LLMResponse:
        return self._responses.pop(0)


def _make_router(role: str, responses: list[LLMResponse]) -> LLMRouter:
    registry = ModelsRegistry.model_validate(
        {
            "models": {"m1": {"provider": "openai", "model_id": "mock"}},
            "roles": {role: {"primary": "m1"}},
        }
    )
    return LLMRouter(registry=registry, adapters={"openai": _ScriptedAdapter(responses)})


def test_repo_map_multilanguage_hop_pruning_and_context_packer_integration(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "utils.py").write_text(
        "def normalize(x: str) -> str:\n    '''Normalize input.'''\n    return x.strip()\n\n"
        "def _internal_secret() -> None:\n    pass\n",
        encoding="utf-8",
    )
    (tmp_path / "src" / "service.py").write_text(
        "from utils import normalize\n\n"
        "class UserService:\n    '''Service layer.'''\n"
        "    def get_name(self, raw: str) -> str:\n        return normalize(raw)\n"
        "    def _private_cache(self) -> None:\n        pass\n",
        encoding="utf-8",
    )
    (tmp_path / "src" / "api.py").write_text(
        "from service import UserService\n\n"
        "def handle_request(raw: str) -> str:\n    return UserService().get_name(raw)\n",
        encoding="utf-8",
    )
    (tmp_path / "src" / "unrelated.py").write_text(
        "def island() -> int:\n    return 0\n", encoding="utf-8"
    )
    (tmp_path / "src" / "frontend.ts").write_text(
        "export interface TaskCard { id: string; }\nexport function renderCard(t: TaskCard) { return t.id; }\n",
        encoding="utf-8",
    )
    (tmp_path / ".env").write_text("OPENAI_API_KEY=sk-proj-secret12345678901234", encoding="utf-8")

    builder = RepoMapBuilder(tmp_path)

    # 1. Global Architect map covers Python + TypeScript and hides private symbols & .env
    arch_map = builder.build_for_role("architect")
    assert "src/api.py" in arch_map.included_files
    assert "src/frontend.ts" in arch_map.included_files
    assert "export interface TaskCard" in arch_map.content
    assert "_private_cache" not in arch_map.content
    assert ".env" not in arch_map.content

    # 2. Coder 1-hop map centered on src/api.py pulls src/service.py (1 hop) but excludes unrelated.py
    coder_1hop = builder.build_for_role("coder", seed_files=["src/api.py"], max_hops=1)
    assert "src/api.py" in coder_1hop.included_files
    assert "src/service.py" in coder_1hop.included_files
    assert "src/unrelated.py" not in coder_1hop.included_files

    # 3. Coder 2-hop map reaches src/utils.py (api -> service -> utils)
    coder_2hop = builder.build_for_role("coder", seed_files=["src/api.py"], max_hops=2)
    assert "src/utils.py" in coder_2hop.included_files
    assert "src/unrelated.py" not in coder_2hop.included_files

    # 4. ContextPacker embeds repo_map verbatim slice cleanly
    packer = ContextPacker(tmp_path)
    node = TaskNode(
        id="n1",
        title="API",
        description="Update API",
        target_files=["src/api.py"],
        context_refs=ContextRefs(),
    )
    pkt = packer.pack_for_node(role="coder", node=node, include_repo_map=True)
    assert any(s.kind == "repo_map" for s in pkt.slices)
    assert "UserService" in pkt.render_prompt_block()


def test_wiki_manager_staleness_and_async_librarian_human_preference_gate(tmp_path: Path) -> None:
    proj_wiki = tmp_path / "project_wiki"
    glob_wiki = tmp_path / "global_wiki"
    rag_file = tmp_path / "rag" / "pitfalls.jsonl"
    wm = WikiManager(project_wiki_dir=proj_wiki, global_wiki_dir=glob_wiki)

    # Seed initial wiki doc with commit_sha_1
    wm.apply_updates(
        [WikiSectionUpdate(file_name="architecture.md", heading="Overview", content="v1 design")],
        commit_sha="sha1111111",
        source_nodes=["n1"],
    )
    files_fresh = wm.list_project_wiki_files(current_commit_sha="sha1111111")
    assert len(files_fresh) == 1
    assert files_fresh[0].is_stale is False

    # Commit drifts -> flagged stale!
    files_stale = wm.list_project_wiki_files(current_commit_sha="sha2222222")
    assert files_stale[0].is_stale is True
    assert "commit drift" in files_stale[0].stale_reason

    # Async Librarian distills diff -> updates project Wiki, writes RAG, queues preference proposal
    digest_json = json.dumps(
        {
            "summary": "Documented calc module & Windows CRLF lesson",
            "wiki_updates": [
                {
                    "file_name": "architecture.md",
                    "heading": "Math Module",
                    "content": "Uses pure typed helpers in src/calc.py.",
                    "mode": "upsert",
                }
            ],
            "rag_entries": [
                {
                    "id": "rag-crlf-01",
                    "title": "Preserve CRLF on Windows",
                    "content": "Always use search_and_replace to retain original EOL.",
                    "tags": ["windows", "eol"],
                }
            ],
            "preference_proposals": [
                {
                    "category": "typing",
                    "rule": "Always include explicit return type annotations.",
                    "evidence": "Human steering hint in run_1",
                }
            ],
        }
    )
    router = _make_router("librarian", [LLMResponse(content=digest_json)])
    ex = LocalExecutor(
        tmp_path, policy=ExecutorPolicy(role="librarian", write_allowlist=[], allow_shell=False)
    )
    lib = LibrarianAgent(
        router=router,
        executor=ex,
        wiki_manager=wm,
        rag_jsonl_path=rag_file,
        workspace_root=tmp_path,
    )

    fut = lib.distill_async(
        run_id="run_1",
        goal="Add calc",
        commit_sha="sha2222222",
        git_diff="+def add(a: int, b: int) -> int: return a + b",
        events_summary="[NODE_COMPLETED] n1",
        completed_nodes=["n1"],
    )
    outcome = fut.result(timeout=15)
    lib.shutdown()

    assert outcome.status == "completed"
    assert outcome.updated_wiki_files == ["architecture.md"]
    assert outcome.added_rag_ids == ["rag-crlf-01"]
    assert len(outcome.queued_proposal_ids) == 1

    # Verify Overview section preserved AND Math Module upserted with new commit_sha!
    arch_text = (proj_wiki / "architecture.md").read_text(encoding="utf-8")
    assert "v1 design" in arch_text
    assert "Uses pure typed helpers" in arch_text
    assert "sha2222222" in arch_text

    # Verify RAG entry persisted and retrievable via JsonlRAGStore
    rag_store = JsonlRAGStore(rag_file)
    assert rag_store.get_by_id("rag-crlf-01") is not None

    # Verify user_preferences.md was NOT mutated before human confirmation!
    assert wm.read_user_preferences() == ""
    prop_id = outcome.queued_proposal_ids[0]
    wm.resolve_preference_proposal(prop_id, approved=True, decided_by="ember")
    assert "explicit return type annotations" in wm.read_user_preferences()


def test_critic_agent_readonly_fact_check_and_amendment_arbitration(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "calc.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8"
    )

    # Critic uses read_file to inspect src/calc.py before issuing a Blocker finding
    router = _make_router(
        "critic",
        [
            LLMResponse(
                tool_calls=[ToolCall(id="r1", name="read_file", arguments={"path": "src/calc.py"})]
            ),
            LLMResponse(
                content=json.dumps(
                    {
                        "approved": False,
                        "summary": "Contract signature mismatch",
                        "findings": [
                            {
                                "severity": "Blocker",
                                "node_id": "n1",
                                "location": "src/calc.py",
                                "claim": "Existing add() takes 2 args, plan assumes 3 args.",
                                "verified_evidence": "read_file src/calc.py line 1: def add(a: int, b: int) -> int",
                                "recommendation": "Keep 2-arg signature or add default arg.",
                            },
                            {
                                "severity": "Minor",
                                "node_id": "n1",
                                "location": "src/calc.py",
                                "claim": "Consider docstring",
                                "verified_evidence": "No docstring on add",
                                "recommendation": "Add concise docstring",
                            },
                        ],
                    }
                )
            ),
            # Second call: arbitration verdict
            LLMResponse(
                content=json.dumps(
                    {
                        "decision": "approved",
                        "reason": "Test asserts 2+2==99 which is wrong",
                        "verified_evidence": "Spec requires arithmetic sum",
                    }
                )
            ),
        ],
    )

    ex = LocalExecutor(tmp_path, policy=ExecutorPolicy.for_role("critic"))
    assert {t.name for t in ex.get_tool_definitions()} == {
        "read_file",
        "list_dir",
        "ripgrep_search",
    }

    critic = CriticAgent(router=router, executor=ex)
    plan = ArchitectPlan(
        summary="Update calc",
        nodes=[
            TaskNodeSpec(
                id="n1", title="Calc", description="Change add", target_files=["src/calc.py"]
            )
        ],
    )
    res = critic.review_plan(goal="Update calc", plan=plan)
    assert res.status == "completed"
    assert isinstance(res.parsed, CriticReview)
    assert res.parsed.has_blockers is True
    assert len(res.parsed.blockers) == 1

    arb = critic.arbitrate_amendment(
        request=ContractAmendmentRequest(
            node_id="n1",
            target_test_files=["tests/test_calc.py"],
            reason="Wrong constant 99",
            proposed_change="Change 99 to 4",
        ),
        node=plan.nodes[0].to_task_node(),
    )
    assert arb.status == "completed"
    assert arb.parsed.decision == "approved"
