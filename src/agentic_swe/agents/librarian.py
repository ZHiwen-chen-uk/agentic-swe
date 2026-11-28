"""Async LibrarianAgent: sole writer of project Wiki and cold RAG experience entries.

Reads ONLY verified `git diff` and compact `events.jsonl` summaries after acceptance merge:
- Distills stable architecture notes & conventions into project Wiki stamped with `commit_sha`.
- Distills resolved bug/pitfall lessons into persistent JSONL RAG store.
- Submits any personal style inferences as human-gated `PreferenceProposal` records.
"""

from __future__ import annotations

import json
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

from pydantic import BaseModel, Field

from agentic_swe.agents.base_agent import BaseAgent
from agentic_swe.core.llm_router import LLMRouter
from agentic_swe.knowledge.context_packer import RAGEntry
from agentic_swe.knowledge.wiki_manager import (
    WikiManager,
    WikiSectionUpdate,
    compute_dependencies_hash,
)
from agentic_swe.tools.executor import BaseExecutor

LIBRARIAN_SYSTEM_PROMPT = """\
You are the Librarian Agent, the sole knowledge curator for this multi-agent SWE system.

Rules:
- You are invoked ONLY after changes have passed tests and been merged into a verified Git checkpoint.
- Read the verified `git diff` and `events.jsonl` summary carefully.
- Distill ONLY durable, high-signal engineering knowledge:
  1. `wiki_updates`: concise updates to project Wiki sections (e.g. `architecture.md`, `conventions.md`, `pitfalls.md`).
  2. `rag_entries`: concrete failure-and-fix pitfalls worth retrieving when similar errors recur.
  3. `preference_proposals`: optional user coding preferences inferred from human hints/approvals
     (these are queued for explicit human confirmation and never overwrite preferences directly).
- Keep entries concise, factual, and grounded strictly in the verified diff and event log.
- Return ONLY a valid JSON object matching `LibrarianDigest`.
"""


class RAGEntryDraft(BaseModel):
    """Structured pitfall/lesson emitted by Librarian for JSONL RAG ingestion."""

    id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    content: str = Field(..., min_length=1)
    tags: list[str] = Field(default_factory=list)


class PreferenceProposalDraft(BaseModel):
    """Draft global user preference awaiting human confirmation."""

    category: str = "coding_style"
    rule: str = Field(..., min_length=1)
    evidence: str = ""


class LibrarianDigest(BaseModel):
    """Structured output returned by LibrarianAgent."""

    summary: str = Field(..., min_length=1)
    wiki_updates: list[WikiSectionUpdate] = Field(default_factory=list)
    rag_entries: list[RAGEntryDraft] = Field(default_factory=list)
    preference_proposals: list[PreferenceProposalDraft] = Field(default_factory=list)


class LibrarianRunOutcome(BaseModel):
    """Deterministic result of running Librarian distillation and persistence."""

    status: str
    summary: str = ""
    updated_wiki_files: list[str] = Field(default_factory=list)
    added_rag_ids: list[str] = Field(default_factory=list)
    queued_proposal_ids: list[str] = Field(default_factory=list)
    commit_sha: str | None = None
    error: str | None = None


class LibrarianAgent:
    """Post-acceptance knowledge distiller supporting synchronous and async execution."""

    def __init__(
        self,
        *,
        router: LLMRouter,
        executor: BaseExecutor,
        wiki_manager: WikiManager,
        rag_jsonl_path: str | Path | None = None,
        workspace_root: str | Path | None = None,
        max_steps: int = 8,
        system_prompt: str = LIBRARIAN_SYSTEM_PROMPT,
        global_rules_prompt: str = "",
        model_override: str | None = None,
    ) -> None:
        rules = global_rules_prompt.strip()
        effective_prompt = (
            f"{system_prompt.rstrip()}\n\n{rules}" if rules else system_prompt
        )
        self._agent = BaseAgent(
            role="librarian",
            system_prompt=effective_prompt,
            router=router,
            executor=executor,
            max_steps=max_steps,
            audit_after_shell=False,
            model_override=model_override,
        )
        self.wiki_manager = wiki_manager
        self.rag_jsonl_path = Path(rag_jsonl_path).resolve() if rag_jsonl_path is not None else None
        self.workspace_root = Path(workspace_root).resolve() if workspace_root is not None else None
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="librarian")

    def _append_rag_entries(
        self, drafts: list[RAGEntryDraft], *, commit_sha: str | None, source: str
    ) -> list[str]:
        if not drafts or self.rag_jsonl_path is None:
            return []
        self.rag_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        added: list[str] = []
        with self.rag_jsonl_path.open("a", encoding="utf-8") as fh:
            for d in drafts:
                entry = RAGEntry(
                    id=d.id,
                    title=d.title,
                    content=d.content,
                    tags=list(d.tags),
                    source=source,
                    commit_sha=commit_sha,
                )
                fh.write(json.dumps(entry.model_dump(), ensure_ascii=False) + "\n")
                added.append(entry.id)
        return added

    def distill(
        self,
        *,
        run_id: str,
        goal: str,
        commit_sha: str,
        git_diff: str,
        events_summary: str,
        completed_nodes: list[str] | None = None,
    ) -> LibrarianRunOutcome:
        """Distill verified diff + events into stamped project Wiki, RAG JSONL, and proposals."""
        prompt = (
            f"# Post-Acceptance Knowledge Distillation (run={run_id})\n"
            f"- Goal: {goal}\n"
            f"- Verified Commit SHA: `{commit_sha}`\n"
            f"- Completed Nodes: {completed_nodes or []}\n\n"
            f"## Verified Git Diff\n```diff\n{git_diff[:12_000]}\n```\n\n"
            f"## Pipeline Events Summary\n```\n{events_summary[:8_000]}\n```\n\n"
            "Return ONLY valid JSON conforming strictly to `LibrarianDigest`."
        )

        res = self._agent.run(
            prompt,
            node_id="librarian_distill",
            output_model=LibrarianDigest,
            max_validation_retries=2,
        )
        if res.status != "completed" or not isinstance(res.parsed, LibrarianDigest):
            return LibrarianRunOutcome(
                status=res.status,
                commit_sha=commit_sha,
                error=res.error or f"Librarian exited with status={res.status}",
            )

        digest: LibrarianDigest = res.parsed
        deps_hash = (
            compute_dependencies_hash(self.workspace_root)
            if self.workspace_root is not None
            else ""
        )
        updated_files = self.wiki_manager.apply_updates(
            digest.wiki_updates,
            commit_sha=commit_sha,
            source_nodes=completed_nodes,
            dependencies_hash=deps_hash,
        )
        added_rag = self._append_rag_entries(
            digest.rag_entries,
            commit_sha=commit_sha,
            source=f"run:{run_id}",
        )
        queued_props: list[str] = []
        for draft in digest.preference_proposals:
            prop = self.wiki_manager.propose_preference(
                category=draft.category,
                rule=draft.rule,
                evidence=draft.evidence,
                source_run_id=run_id,
            )
            queued_props.append(prop.proposal_id)

        return LibrarianRunOutcome(
            status="completed",
            summary=digest.summary,
            updated_wiki_files=updated_files,
            added_rag_ids=added_rag,
            queued_proposal_ids=queued_props,
            commit_sha=commit_sha,
        )

    def distill_async(
        self,
        *,
        run_id: str,
        goal: str,
        commit_sha: str,
        git_diff: str,
        events_summary: str,
        completed_nodes: list[str] | None = None,
    ) -> Future[LibrarianRunOutcome]:
        """Run post-acceptance distillation asynchronously in a background worker thread."""
        return self._pool.submit(
            self.distill,
            run_id=run_id,
            goal=goal,
            commit_sha=commit_sha,
            git_diff=git_diff,
            events_summary=events_summary,
            completed_nodes=completed_nodes,
        )

    def shutdown(self, *, wait: bool = True) -> None:
        self._pool.shutdown(wait=wait)
