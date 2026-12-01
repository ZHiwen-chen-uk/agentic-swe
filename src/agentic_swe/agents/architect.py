"""Read-only ArchitectAgent responsible for emitting a strongly-typed task DAG."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, Field

from agentic_swe.agents.base_agent import AgentRunResult, BaseAgent, SteeringSignal
from agentic_swe.core.llm_router import LLMRouter
from agentic_swe.core.state import ContextRefs, InterfaceContract, TaskNode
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
        )


class ArchitectPlan(BaseModel):
    """Structured DAG plan produced by ArchitectAgent."""

    summary: str = Field(..., min_length=1)
    nodes: list[TaskNodeSpec] = Field(..., min_length=1)


def build_architect_task_prompt(
    *,
    goal: str,
    repo_overview: str = "",
    repo_map: str = "",
    wiki_index: list[str] | None = None,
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
        sections.append(f"## REPLAN Context (Previous Attempt Tripped Circuit Breaker)\n{replan_feedback.strip()}")

    if critic_feedback:
        sections.append(f"## Red-Team Critic Blocker Findings (MUST ADDRESS)\n{critic_feedback.strip()}")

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
