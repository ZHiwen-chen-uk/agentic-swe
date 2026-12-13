"""Read-only ArchitectAgent responsible for emitting a strongly-typed task DAG."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, Field

from agentic_swe.agents.base_agent import AgentRunResult, BaseAgent, SteeringSignal
from agentic_swe.core.llm_router import LLMRouter
from agentic_swe.core.state import (
    ContextRefs,
    DispositionAction,
    InterfaceContract,
    RebuttalReason,
    TaskNode,
)
from agentic_swe.tools.executor import BaseExecutor

ARCHITECT_SYSTEM_PROMPT = """\
You are the Architect Agent in a multi-agent software engineering system.
You have READ-ONLY access to the repository (no file writes, no shell execution).

Your job:
1. Inspect the repository layout and relevant source/documentation files with read tools.
2. Decompose the user's goal into a minimal, clean, acyclic task dependency graph (DAG).
3. For every task node, specify:
   - `id`: short unique identifier (e.g. "node_core_parser")
   - `title` and `description`: crisp implementation scope
   - `depends_on`: upstream node IDs that must finish before this node starts
   - `target_files`: exact relative file paths strictly under `src/` that Coder may create/edit
   - `test_files`: exact relative file paths strictly under `tests/` that Tester should create/run
   - `must_reuse`: existing or upstream symbols (`path::Symbol`) Coder MUST reuse instead of duplicating
   - `context_refs`: reference IDs ONLY (`wiki_sections`, `rag_ids`, `reuse_symbols`, `file_slices`);
     NEVER paraphrase reference documents — the orchestrator slices verbatim text from these IDs
   - `interface_contracts`: explicit signatures and invariants of the PUBLIC surface only
     (public functions, classes and methods callers or tests use). Do not contract private
     helpers (`_name`) or internal call structure; leave implementation choices to the Coder.
     When changing an existing method's signature or overriding one, state type-checker
     compatibility (e.g. overload/override rules) as an invariant instead of dictating code.
   - `acceptance_criteria`: concrete, testable verification points

Hard constraints:
- Never create circular dependencies.
- Never assign files outside `src/` to `target_files`, and never assign files outside `tests/` to `test_files`.
- Never assign overlapping `target_files` to two nodes unless one depends on the other.
- When replanning after a failure, address the root cause reported in the circuit-breaker evidence.
- Return ONLY a valid JSON object matching the `ArchitectPlan` schema.
"""


class TaskNodeSpec(BaseModel):
    """Schema emitted by Architect for each task node (free of orchestrator runtime fields)."""

    id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    depends_on: list[str] = Field(default_factory=list)
    target_files: list[str] = Field(default_factory=list)
    test_files: list[str] = Field(default_factory=list)
    must_reuse: list[str] = Field(default_factory=list)
    context_refs: ContextRefs = Field(default_factory=ContextRefs)
    interface_contracts: list[InterfaceContract] = Field(default_factory=list)
    acceptance_criteria: list[str] = Field(default_factory=list)
    execution_notes: list[str] = Field(default_factory=list)
    touches_public_api: bool = False
    risk_tagged: bool = False

    def to_task_node(self) -> TaskNode:
        return TaskNode(
            id=self.id,
            title=self.title,
            description=self.description,
            depends_on=list(self.depends_on),
            target_files=list(self.target_files),
            test_files=list(self.test_files),
            must_reuse=list(self.must_reuse),
            context_refs=self.context_refs.model_copy(deep=True),
            interface_contracts=[c.model_copy(deep=True) for c in self.interface_contracts],
            acceptance_criteria=list(self.acceptance_criteria),
            execution_notes=list(self.execution_notes),
            touches_public_api=self.touches_public_api,
            risk_tagged=self.risk_tagged,
        )


class ArchitectPlan(BaseModel):
    """Structured DAG plan produced by ArchitectAgent."""

    summary: str = Field(..., min_length=1)
    nodes: list[TaskNodeSpec] = Field(..., min_length=1)


class BlockerDisposition(BaseModel):
    """Explicit anti-capitulation stance emitted by Architect for a single Critic Blocker."""

    finding_id: str
    disposition: DispositionAction
    rebuttal_reason: RebuttalReason = "none"
    rationale: str = ""
    cited_evidence: str = ""
    execution_note: str = ""


class PlanRevision(BaseModel):
    """Node-level incremental patch + structured dispositions (avoids full-plan rewrites)."""

    dispositions: list[BlockerDisposition] = Field(default_factory=list)
    summary: str | None = None
    upsert_nodes: list[TaskNodeSpec] = Field(default_factory=list)
    remove_node_ids: list[str] = Field(default_factory=list)
    # Optional backward-compatible fallback when a mock/legacy model returns a full `nodes` list:
    nodes: list[TaskNodeSpec] | None = None


def apply_plan_revision(base_plan: ArchitectPlan, revision: PlanRevision) -> ArchitectPlan:
    """Deterministically merge a node-level `PlanRevision` onto `base_plan` without drifting untouched nodes."""
    if revision.nodes is not None and not revision.upsert_nodes and not revision.remove_node_ids:
        return ArchitectPlan(
            summary=(revision.summary or base_plan.summary).strip() or base_plan.summary,
            nodes=[n.model_copy(deep=True) for n in revision.nodes],
        )

    removed = set(revision.remove_node_ids)
    upserts = {n.id: n.model_copy(deep=True) for n in revision.upsert_nodes}
    merged: list[TaskNodeSpec] = []
    seen: set[str] = set()

    for orig in base_plan.nodes:
        if orig.id in removed:
            continue
        if orig.id in upserts:
            merged.append(upserts[orig.id])
            seen.add(orig.id)
        else:
            merged.append(orig.model_copy(deep=True))
            seen.add(orig.id)

    for nid, spec in upserts.items():
        if nid not in seen and nid not in removed:
            merged.append(spec)
            seen.add(nid)

    if not merged:
        merged = [n.model_copy(deep=True) for n in base_plan.nodes]

    return ArchitectPlan(
        summary=(revision.summary or base_plan.summary).strip() or base_plan.summary,
        nodes=merged,
    )


def build_architect_task_prompt(
    *,
    goal: str,
    repo_overview: str = "",
    repo_map: str = "",
    wiki_index: list[str] | None = None,
    mcp_resource_index: list[str] | None = None,
    project_memory: str = "",
    completed_nodes: list[TaskNode] | None = None,
    replan_feedback: str = "",
    critic_feedback: str = "",
    validation_errors: list[str] | None = None,
    verification_tools: list[str] | None = None,
) -> str:
    """Build Layer 2 (Task Snapshot) prompt for Architect without mutating Static Prefix."""
    sections: list[str] = [f"# Engineering Goal\n{goal.strip()}"]

    if verification_tools is not None:
        tools = ", ".join(f"`{t}`" for t in sorted(verification_tools)) or "(none)"
        sections.append(
            "## Deterministic Verification Available In This Workspace\n"
            f"The integration gate runs: {tools}. Acceptance criteria may require only these "
            "tools; express everything else as concrete behavior the node's tests can assert. "
            "A criterion naming any other checker (e.g. a type checker that is not listed) can "
            "never be proven and the plan will be rejected."
        )

    if repo_overview:
        sections.append(f"## Repository Overview\n```\n{repo_overview.strip()}\n```")

    if repo_map:
        sections.append(f"## Global AST Repo Map\n```\n{repo_map.strip()}\n```")

    if wiki_index:
        sections.append(
            "## Available Wiki Section IDs (pass in `context_refs.wiki_sections`)\n"
            + "\n".join(f"- {item}" for item in wiki_index)
        )

    if mcp_resource_index:
        sections.append(
            "## Available External MCP Resource IDs (pass `server::uri` in `context_refs.mcp_resources`)\n"
            + "\n".join(f"- {item}" for item in mcp_resource_index)
        )

    if project_memory.strip():
        sections.append(
            "## Retained Workspace Memory (This Project Only)\n" + project_memory.strip()
        )

    if completed_nodes:
        done_lines = [
            f"- `{n.id}` ({n.title}) -> files={n.target_files}, commit={n.commit_sha or 'N/A'}"
            for n in completed_nodes
        ]
        sections.append(
            "## Already Completed Nodes (preserved at last good Git checkpoint)\n"
            + "\n".join(done_lines)
        )

    if replan_feedback:
        sections.append(
            f"## REPLAN Context (Previous Attempt Tripped Circuit Breaker)\n{replan_feedback.strip()}"
        )

    if critic_feedback:
        sections.append(
            "## Red-Team Critic Blocker Findings — Candidate Claims (Verify Critically, Guard Against Scope Creep)\n"
            "Treat each claim below as a hypothesis to verify against the repository and the "
            "Engineering Goal above. Fix genuine public-contract, file-boundary, or compatibility "
            "defects with minimal changes, but DO NOT capitulate to out-of-scope feature requests, "
            "unlisted verification tools, or internal implementation dictation:\n"
            f"{critic_feedback.strip()}"
        )

    if validation_errors:
        sections.append(
            "## Previous Plan Failed Deterministic Validation (Fix ALL Errors)\n"
            + "\n".join(f"- {err}" for err in validation_errors)
        )

    sections.append(
        "## Output Requirement\n"
        "Use read tools as needed to verify existing files/symbols, then emit ONLY valid JSON "
        "conforming strictly to `ArchitectPlan`."
    )
    return "\n\n".join(sections)


ARCHITECT_AUDIT_SYSTEM_PROMPT = """\
You are the Architect Agent operating in READ-ONLY AUDIT & CONSULTATION MODE.
You have READ-ONLY access to the repository (no writes, no shell execution).

Your job:
1. Inspect the relevant source files directly with `read_file`, `list_dir`, and `ripgrep_search` so every claim is backed by real file paths and line evidence.
2. Answer the user's architectural review, self-audit, or consultation request directly in clear, well-structured Markdown (with headings, bullet points, pros/cons, concrete improvement proposals, and underlying principles).
3. Do NOT output raw JSON wrappers and do NOT fabricate code edits — your response will be displayed directly to the user for review before any code changes are approved.
"""


class ArchitectAgent:
    """Thin role wrapper around BaseAgent enforcing read-only planning & DAG output."""

    def __init__(
        self,
        *,
        router: LLMRouter,
        executor: BaseExecutor,
        max_steps: int = 15,
        system_prompt: str = ARCHITECT_SYSTEM_PROMPT,
        global_rules_prompt: str = "",
        model_override: str | None = None,
    ) -> None:
        self._global_rules_prompt = global_rules_prompt.strip()
        effective_prompt = (
            f"{system_prompt.rstrip()}\n\n{self._global_rules_prompt}"
            if self._global_rules_prompt
            else system_prompt
        )
        self._agent = BaseAgent(
            role="architect",
            system_prompt=effective_prompt,
            router=router,
            executor=executor,
            max_steps=max_steps,
            audit_after_shell=False,
            model_override=model_override,
        )

    def plan(
        self,
        *,
        goal: str,
        repo_overview: str = "",
        repo_map: str = "",
        wiki_index: list[str] | None = None,
        mcp_resource_index: list[str] | None = None,
        project_memory: str = "",
        completed_nodes: list[TaskNode] | None = None,
        replan_feedback: str = "",
        critic_feedback: str = "",
        validation_errors: list[str] | None = None,
        verification_tools: list[str] | None = None,
        max_validation_retries: int = 2,
        steering_callback: Callable[[int], SteeringSignal | None] | None = None,
        step_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> AgentRunResult[ArchitectPlan]:
        prompt = build_architect_task_prompt(
            goal=goal,
            repo_overview=repo_overview,
            repo_map=repo_map,
            wiki_index=wiki_index,
            mcp_resource_index=mcp_resource_index,
            project_memory=project_memory,
            completed_nodes=completed_nodes,
            replan_feedback=replan_feedback,
            critic_feedback=critic_feedback,
            validation_errors=validation_errors,
            verification_tools=verification_tools,
        )
        if "简体中文" in self._global_rules_prompt:
            prompt += (
                "\n\n【工作台语言硬约束】请务必使用简体中文填写 `summary`、各节点的 `title`、"
                "`description`、`acceptance_criteria` 与 `interface_contracts[].description`"
                "（代码标识符、文件路径、函数签名原样保留）。"
            )
        return self._agent.run(
            prompt,
            node_id="architect_plan",
            output_model=ArchitectPlan,
            max_validation_retries=max_validation_retries,
            steering_callback=steering_callback,
            step_callback=step_callback,
        )

    def revise_plan(
        self,
        *,
        goal: str,
        current_plan: ArchitectPlan,
        blockers: list[Any],
        cached_explorations: str = "",
        verification_tools: list[str] | None = None,
        validation_errors: list[str] | None = None,
        arbiter_directive: str = "",
        max_steps_override: int | None = 4,
        max_validation_retries: int = 2,
        steering_callback: Callable[[int], SteeringSignal | None] | None = None,
        step_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> AgentRunResult[PlanRevision]:
        """Evaluate Critic Blocker hypotheses critically and emit minimal node-level `PlanRevision`."""
        revision_sys_prompt = (
            "You are the Architect Agent performing an incremental, anti-capitulation plan review.\n"
            "You have READ-ONLY access to the repository.\n\n"
            "Symmetric Evaluation Mandate (CRITICAL):\n"
            "- You are penalized EQUALLY for ignoring a genuine fatal contract defect AND for "
            "capitulating to scope creep, unnecessary complexity, or implementation micro-management.\n"
            "- The User's Engineering Goal is the STRICT scope ceiling. Reject any demand that adds "
            "features, tools, or refactors beyond the Engineering Goal and existing test compatibility.\n"
            "- For EVERY Critic Blocker `finding_id`, output a `BlockerDisposition` in `dispositions`:\n"
            "  * `accept_patch`: Verified fatal flaw in public contract, file ownership, or dependency. "
            "Emit ONLY the modified/added node(s) in `upsert_nodes` (untouched nodes are preserved automatically).\n"
            "  * `accept_note`: Useful implementation/edge-case reminder that does NOT require changing "
            "public contracts or acceptance criteria. Provide a concise `execution_note` for Coder/Tester.\n"
            "  * `rebut`: False positive, out-of-scope demand (`scope_creep`), single-file detail already "
            "caught by deterministic gate (`gate_covered`), or internal code dictation (`implementation_detail`). "
            "Cite concrete `path:line` or Goal text in `cited_evidence`.\n"
            "- NEVER stuff local variable assignments, control-flow pseudocode, or private helper names "
            "into `interface_contracts`. State observable input/output/exception invariants only.\n"
            "- Return ONLY valid JSON matching `PlanRevision`."
        )
        if self._global_rules_prompt:
            revision_sys_prompt = f"{revision_sys_prompt}\n\n{self._global_rules_prompt}"

        sections: list[str] = [
            f"# Engineering Goal (Immutable Scope Ceiling)\n{goal.strip()}",
            f"## Current Validated ArchitectPlan\n```json\n{current_plan.model_dump_json(indent=2)}\n```",
        ]
        if verification_tools is not None:
            tools_str = ", ".join(f"`{t}`" for t in sorted(verification_tools)) or "(none)"
            sections.append(
                f"## Deterministic Gate Tools\nActive checks: {tools_str}. Never add unlisted tools to criteria."
            )
        if cached_explorations.strip():
            sections.append(
                "## Cached Source Slices (already read — avoid redundant `read_file` calls)\n"
                + cached_explorations.strip()
            )
        blocker_lines: list[str] = []
        for idx, b in enumerate(blockers, start=1):
            fid = getattr(b, "finding_id", "") or f"B{idx}"
            nid = getattr(b, "node_id", None) or "global"
            cat = getattr(b, "category", "other")
            loc = getattr(b, "location", "")
            claim = getattr(b, "claim", "")
            ce = getattr(b, "counterexample", "")
            ev = getattr(b, "verified_evidence", "")
            blocker_lines.append(
                f"- `finding_id`: `{fid}` | node=`{nid}` | category=`{cat}` | location=`{loc}`\n"
                f"  Claim: {claim}\n"
                + (f"  Counterexample: {ce}\n" if ce else "")
                + f"  Critic Evidence: {ev}"
            )
        sections.append(
            "## Red-Team Critic Blocker Findings — Candidate Claims to Dispose (`accept_patch` / `accept_note` / `rebut`)\n"
            + "\n".join(blocker_lines)
        )
        if arbiter_directive.strip():
            sections.append(
                "## Neutral Arbiter Binding Ruling (Apply Minimal Contract Patch Only)\n"
                + arbiter_directive.strip()
            )
        if validation_errors:
            sections.append(
                "## Previous Revision Failed Deterministic Checks (Fix ALL)\n"
                + "\n".join(f"- {e}" for e in validation_errors)
            )
        sections.append(
            "## Output Requirement\n"
            "Emit ONLY valid JSON matching `PlanRevision` (`dispositions` + `upsert_nodes` ONLY for changed nodes)."
        )
        prompt = "\n\n".join(sections)
        if "简体中文" in self._global_rules_prompt:
            prompt += (
                "\n\n【工作台语言硬约束】请使用简体中文填写 `rationale`、`execution_note` 及修改节点的描述字段"
                "（代码标识符、文件路径、函数签名原样保留）。"
            )

        rev_agent = BaseAgent(
            role="architect",
            system_prompt=revision_sys_prompt,
            router=self._agent.router,
            executor=self._agent.executor,
            max_steps=max_steps_override
            if max_steps_override is not None
            else min(4, self._agent.max_steps),
            audit_after_shell=False,
            model_override=self._agent.model_override,
        )
        return rev_agent.run(
            prompt,
            node_id="architect_plan_revision",
            output_model=PlanRevision,
            max_validation_retries=max_validation_retries,
            steering_callback=steering_callback,
            step_callback=step_callback,
        )

    def audit(
        self,
        *,
        goal: str,
        repo_overview: str = "",
        repo_map: str = "",
        wiki_index: list[str] | None = None,
        project_memory: str = "",
        steering_callback: Callable[[int], SteeringSignal | None] | None = None,
        step_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> AgentRunResult[BaseModel]:
        """Run a read-only architecture audit / consultation returning Markdown directly."""
        sections: list[str] = [f"# Read-Only Audit Request\n{goal.strip()}"]
        if repo_overview:
            sections.append(f"## Repository Overview\n```\n{repo_overview.strip()}\n```")
        if repo_map:
            sections.append(f"## Global AST Repo Map\n```\n{repo_map.strip()}\n```")
        if wiki_index:
            sections.append(
                "## Available Wiki Sections\n" + "\n".join(f"- {item}" for item in wiki_index)
            )
        if project_memory.strip():
            sections.append(
                "## Retained Workspace Memory (This Project Only)\n" + project_memory.strip()
            )
        sections.append(
            "## Output Requirement\n"
            "Inspect key files using read tools, then return a clear, structured Markdown report directly."
            + (
                "\n【工作台语言硬约束】整篇报告的所有解释、结论与建议必须使用简体中文编写"
                "（代码符号、文件路径、行号与原始报错保留原文）。"
                if "简体中文" in self._global_rules_prompt
                else ""
            )
        )
        audit_prompt = (
            f"{ARCHITECT_AUDIT_SYSTEM_PROMPT.rstrip()}\n\n{self._global_rules_prompt}"
            if self._global_rules_prompt
            else ARCHITECT_AUDIT_SYSTEM_PROMPT
        )
        audit_agent = BaseAgent(
            role="architect",
            system_prompt=audit_prompt,
            router=self._agent.router,
            executor=self._agent.executor,
            max_steps=self._agent.max_steps,
            audit_after_shell=False,
            model_override=self._agent.model_override,
        )
        return audit_agent.run(
            "\n\n".join(sections),
            node_id="architect_audit",
            output_model=None,
            steering_callback=steering_callback,
            step_callback=step_callback,
        )
