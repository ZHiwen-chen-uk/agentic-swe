"""TesterAgent strictly scoped to tests/ with contract-test locking discipline."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, Field

from agentic_swe.agents.base_agent import AgentRunResult, BaseAgent, SteeringSignal
from agentic_swe.agents.coder import ContractAmendmentDraft
from agentic_swe.core.llm_router import LLMRouter
from agentic_swe.core.state import TaskNode
from agentic_swe.knowledge.context_packer import ContextPacket
from agentic_swe.tools.executor import BaseExecutor

TESTER_SYSTEM_PROMPT = """\
You are the Tester Agent in a multi-agent software engineering system.

Permissions & Hard Rules:
- You may ONLY create or edit the task's explicitly listed test files under `tests/`.
- Never edit conftest.py, package __init__.py, pytest configuration or test plugins.
- Never globally replace production classes/methods to make a test pass. Follow the real public API.
- A test must fail when the behavior it claims to verify is removed. Check observable side effects
  (e.g. a later fallback was never called), not only the final exception.
- Test-amendment reviewer notes do not change the node's interface contracts or acceptance
  criteria. If a note conflicts with them, report the conflict instead of omitting coverage.
- Distinguish two test tiers:
  1. `locked_test_files`: contract & acceptance tests verifying the interface contracts and acceptance criteria.
     Once locked, NEVER weaken assertions or delete failing checks to make tests pass.
     Locked node files are append-only: you may add new tests/fixtures and fix layout
     (whitespace, line wrapping, import order). Changing or removing an existing test, fixture,
     import or module-level statement, or adding an autouse fixture, is reverted automatically.
  2. `debug_test_files`: optional implementation-phase diagnostic tests.
- Labeling a declared task test as debug does NOT unlock it or change its contract status.
- Always run the real test suite via `run_shell` (e.g. pytest) and report exact real results.
- Never report `passed: true` unless the tests actually exited with code 0; the orchestrator runs an
  independent deterministic verification gate after your turn.
- If a locked test is incorrect, return `amendment_request` with evidence and a specific correction.
  Always include the actual affected paths in `target_test_files`.
  Do not work around it in another file. Set `failure_origin` to `test` for test defects,
  `environment` for runner/dependency problems, or `implementation` for product bugs.
- Missing coverage alone does not make an existing test incorrect. Add independent tests to
  the assigned supplemental test file; do not request permission to change a correct test.
- Fix lint failures in locked tests directly when the fix only changes layout. Request an
  amendment only when an existing test's logic itself must change; report the verification
  as failed until every required check passes.
- An approved amendment grants a scoped editing turn: actually edit its named test file
  with a tool and verify it. A report alone cannot apply the amendment.
- Never install packages yourself. If a tool the criteria require is missing (e.g. "command not
  found" / "No module named"), report `passed: false`, `failure_origin: "environment"` and the
  exact error in `failure_output`; the orchestrator installs project-declared tools itself and
  asks the user about anything else.
- Return ONLY a valid JSON object conforming strictly to `TesterReport`.
"""


class TesterReport(BaseModel):
    """Structured verification report emitted by TesterAgent."""

    passed: bool
    summary: str = Field(..., min_length=1)
    command: str = ""
    exit_code: int | None = None
    passed_count: int = Field(default=0, ge=0)
    failed_count: int = Field(default=0, ge=0)
    failed_tests: list[str] = Field(default_factory=list)
    failure_output: str = ""
    locked_test_files: list[str] = Field(default_factory=list)
    debug_test_files: list[str] = Field(default_factory=list)
    failure_origin: Literal["unknown", "implementation", "test", "environment"] = "unknown"
    amendment_request: ContractAmendmentDraft | None = None


def build_tester_task_prompt(
    *,
    node: TaskNode,
    context_packet: ContextPacket,
    round_num: int,
    coder_summary: str = "",
    coder_diff: str = "",
    locked_test_files: list[str] | None = None,
    amendment_notes: str = "",
    failure_feedback: str = "",
) -> str:
    """Project clean contract + diff + interface slices from ProjectState to Tester."""
    sections: list[str] = [
        f"# Verification Task: `{node.id}` — {node.title} (Round {round_num})",
        f"## Node Description\n{node.description}",
    ]

    if node.test_files:
        sections.append(
            "## Expected Test Files\n" + "\n".join(f"- `{p}`" for p in node.test_files)
        )

    if locked_test_files:
        sections.append(
            "## Locked Contract Tests (APPEND-ONLY — keep every existing test unchanged; "
            "you may add tests and fix formatting)\n"
            + "\n".join(f"- `{p}`" for p in locked_test_files)
        )

    supplemental = [p for p in node.supplemental_test_files if p not in (locked_test_files or [])]
    if supplemental:
        sections.append(
            "## Supplemental Coverage Files (writable)\n"
            "If the review identifies missing coverage, add tests here or append them to a "
            "locked file. Keep all existing tests unchanged and run the new tests. A correct existing test "
            "does not need an amendment merely because it lacks coverage.\n"
            + "\n".join(f"- `{p}`" for p in supplemental)
        )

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
        sections.append(f"## Approved Contract Amendments\n{amendment_notes.strip()}")
    if failure_feedback:
        sections.append(
            "## Previous Verification Failure (historical)\n"
            "Inspect the current files and rerun the relevant check before relying on this error; "
            "a rollback or external fix may have changed the workspace.\n" + failure_feedback
        )

    if coder_summary:
        sections.append(f"## Coder Handoff Summary\n{coder_summary.strip()}")

    if coder_diff:
        sections.append(f"## Coder Git Diff (under src/)\n```diff\n{coder_diff.strip()}\n```")

    sections.append(
        "## Output Requirement\n"
        "Write/verify tests under `tests/`, execute tests with `run_shell`, and return ONLY a "
        "valid JSON object conforming strictly to `TesterReport`."
    )
    return "\n\n".join(sections)


class TesterAgent:
    """Role wrapper around BaseAgent for test authoring & execution turns."""

    def __init__(
        self,
        *,
        router: LLMRouter,
        executor: BaseExecutor,
        max_steps: int = 15,
        system_prompt: str = TESTER_SYSTEM_PROMPT,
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
            role="tester",
            system_prompt=effective_prompt,
            router=router,
            executor=executor,
            max_steps=max_steps,
            audit_after_shell=True,
            model_override=model_override,
        )

    def verify(
        self,
        *,
        node: TaskNode,
        context_packet: ContextPacket,
        round_num: int = 1,
        coder_summary: str = "",
        coder_diff: str = "",
        locked_test_files: list[str] | None = None,
        amendment_notes: str = "",
        failure_feedback: str = "",
        max_validation_retries: int = 2,
        steering_callback: Callable[[int], SteeringSignal | None] | None = None,
        step_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> AgentRunResult[TesterReport]:
        prompt = build_tester_task_prompt(
            node=node,
            context_packet=context_packet,
            round_num=round_num,
            coder_summary=coder_summary,
            coder_diff=coder_diff,
            locked_test_files=locked_test_files,
            amendment_notes=amendment_notes,
            failure_feedback=failure_feedback,
        )
        if "简体中文" in self._global_rules_prompt:
            prompt += (
                "\n\n【工作台语言硬约束】请务必使用简体中文填写 `summary` 校验结论"
                "（`failure_output` 中的原始 pytest 报错与代码标识符可保留原文）。"
            )
        return self._agent.run(
            prompt,
            node_id=node.id,
            output_model=TesterReport,
            max_validation_retries=max_validation_retries,
            steering_callback=steering_callback,
            step_callback=step_callback,
        )
