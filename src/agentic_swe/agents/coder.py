"""CoderAgent strictly scoped to node target_files under src/ with amendment protocol."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, Field

from agentic_swe.agents.base_agent import AgentRunResult, BaseAgent, SteeringSignal
from agentic_swe.core.llm_router import LLMRouter
from agentic_swe.core.state import ContractAmendmentRequest, DependencyDraft, TaskNode
from agentic_swe.knowledge.context_packer import ContextPacket
from agentic_swe.tools.executor import BaseExecutor

CODER_SYSTEM_PROMPT = """\
You are the Coder Agent in a multi-agent software engineering system.

Permissions & Hard Rules:
- You may ONLY create or edit files explicitly listed in your node's `target_files` (strictly under `src/`).
- You are STRICTLY FORBIDDEN from modifying any file under `tests/` (direct writes and shell tampering are audited and reverted).
- Implement every `interface_contract` signature and invariant faithfully.
- A test-amendment reviewer note does not change the node's interface contracts; if they
  conflict, report the discrepancy and do not silently omit a required interface.
- Reuse every symbol listed in `must_reuse` rather than duplicating logic.
- Prefer `search_and_replace` for surgical edits; use `create_file` for brand-new target files.
- If you discover a genuine bug in a locked contract test or an impossible contract requirement,
  DO NOT hack around it or touch `tests/` — instead fill `amendment_request` in your JSON report
  with the target test file(s), root-cause reason, and proposed change.
- Never install packages yourself (no `pip install` in the shell). Packages the project already
  declares are installed by the orchestrator. If a well-established third-party library would
  clearly avoid re-implementing non-trivial functionality, fill `dependency_request`
  (`package`: bare PyPI name, `reason`: what it replaces and why it is worth a new dependency).
  The user approves or rejects it; until approved, do not import it. Prefer the standard library
  and existing project dependencies.
- Return ONLY a valid JSON object conforming strictly to `CoderReport`.
"""


class ContractAmendmentDraft(BaseModel):
    """Structured appeal embedded in CoderReport when locked tests/contracts need amendment."""

    target_test_files: list[str] = Field(..., min_length=1)
    reason: str = Field(..., min_length=1)
    proposed_change: str = Field(..., min_length=1)

    def to_request(self, node_id: str, *, requested_by: str = "coder") -> ContractAmendmentRequest:
        return ContractAmendmentRequest(
            node_id=node_id,
            requested_by=requested_by,
            target_test_files=list(self.target_test_files),
            reason=self.reason,
            proposed_change=self.proposed_change,
        )


class CoderReport(BaseModel):
    """Structured completion handoff emitted by CoderAgent after editing src/."""

    summary: str = Field(..., min_length=1)
    modified_files: list[str] = Field(default_factory=list)
    notes: str = ""
    amendment_request: ContractAmendmentDraft | None = None
    dependency_request: DependencyDraft | None = None


def build_coder_task_prompt(
    *,
    node: TaskNode,
    context_packet: ContextPacket,
    round_num: int,
    git_diff: str = "",
    failure_feedback: str = "",
    amendment_notes: str = "",
) -> str:
    """Project a clean, private-session-free Task Snapshot from ProjectState for Coder."""
    sections: list[str] = [
        f"# Task Node: `{node.id}` — {node.title} (Fix Round {round_num})",
        f"## Objective\n{node.description}",
        "## Permitted Target Files (STRICT LOCK)\n"
        + ("\n".join(f"- `{p}`" for p in node.target_files) or "- (none)"),
    ]

    if node.must_reuse:
        sections.append("## Must Reuse Symbols\n" + "\n".join(f"- `{s}`" for s in node.must_reuse))

    if node.interface_contracts:
        contract_lines: list[str] = []
        for c in node.interface_contracts:
            inv = "; ".join(c.invariants) if c.invariants else "none"
            contract_lines.append(
                f"- `{c.file_path}` :: `{c.name}`\n  Signature: `{c.signature}`\n"
                f"  Description: {c.description or 'N/A'}\n  Invariants: {inv}"
            )
        sections.append("## Interface Contracts\n" + "\n".join(contract_lines))

    if node.acceptance_criteria:
        sections.append(
            "## Acceptance Criteria\n" + "\n".join(f"- {ac}" for ac in node.acceptance_criteria)
        )

    if node.execution_notes:
        sections.append(
            "## Implementation & Edge-Case Notes (Advisory — Do NOT override Interface Contracts or expand scope)\n"
            + "\n".join(f"- {note}" for note in node.execution_notes)
        )

    sections.append(context_packet.render_prompt_block())

    if amendment_notes:
        sections.append(f"## Contract Amendment Updates\n{amendment_notes.strip()}")

    if failure_feedback:
        sections.append(f"## Previous Verification Failure (MUST FIX)\n{failure_feedback.strip()}")

    if git_diff:
        sections.append(f"## Current Node Git Diff\n```diff\n{git_diff.strip()}\n```")

    sections.append(
        "## Output Requirement\n"
        "After making edits, return ONLY a valid JSON object matching `CoderReport`."
    )
    return "\n\n".join(sections)


class CoderAgent:
    """Role wrapper around BaseAgent for implementation turns inside Coder <-> Tester loop."""

    def __init__(
        self,
        *,
        router: LLMRouter,
        executor: BaseExecutor,
        max_steps: int = 20,
        system_prompt: str = CODER_SYSTEM_PROMPT,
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
            role="coder",
            system_prompt=effective_prompt,
            router=router,
            executor=executor,
            max_steps=max_steps,
            audit_after_shell=True,
            model_override=model_override,
        )

    def implement(
        self,
        *,
        node: TaskNode,
        context_packet: ContextPacket,
        round_num: int = 1,
        git_diff: str = "",
        failure_feedback: str = "",
        amendment_notes: str = "",
        max_validation_retries: int = 2,
        steering_callback: Callable[[int], SteeringSignal | None] | None = None,
        step_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> AgentRunResult[CoderReport]:
        prompt = build_coder_task_prompt(
            node=node,
            context_packet=context_packet,
            round_num=round_num,
            git_diff=git_diff,
            failure_feedback=failure_feedback,
            amendment_notes=amendment_notes,
        )
        if "简体中文" in self._global_rules_prompt:
            prompt += (
                "\n\n【工作台语言硬约束】请务必使用简体中文填写 `summary`、`notes` 及申诉说明"
                "（代码标识符与文件路径原样保留）。"
            )
        return self._agent.run(
            prompt,
            node_id=node.id,
            output_model=CoderReport,
            max_validation_retries=max_validation_retries,
            steering_callback=steering_callback,
            step_callback=step_callback,
        )
