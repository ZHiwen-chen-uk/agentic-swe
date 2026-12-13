"""Read-only Red-Team CriticAgent for fact-checked plan review and amendment arbitration.

Implements ARCHITECTURE_v2.md §2.2 Decision Defense Line #3:
- Uses strictly read-only repository tools (`read_file`, `list_dir`, `ripgrep_search`)
  to verify claims against real source files (never invents issues without evidence).
- Classifies findings into `Blocker / Major / Minor`; ONLY `Blocker` findings reject a plan.
- Arbitrates Coder's `ContractAmendmentRequest` against real contract & test code.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, Field

from agentic_swe.agents.architect import ArchitectPlan
from agentic_swe.agents.base_agent import AgentRunResult, BaseAgent, SteeringSignal
from agentic_swe.core.llm_router import LLMRouter
from agentic_swe.core.state import ContractAmendmentRequest, TaskNode
from agentic_swe.tools.executor import BaseExecutor

CriticSeverity = Literal["Blocker", "Major", "Minor"]

BlockerCategory = Literal[
    "cross_node_contract_conflict",
    "public_api_breaking_change",
    "wrong_file_or_symbol",
    "goal_contradiction",
    "security_or_boundary_flaw",
    "other",
]

ALLOWED_BLOCKER_CATEGORIES: frozenset[str] = frozenset(
    {
        "cross_node_contract_conflict",
        "public_api_breaking_change",
        "wrong_file_or_symbol",
        "goal_contradiction",
        "security_or_boundary_flaw",
    }
)

CRITIC_SYSTEM_PROMPT = """\
You are the Red-Team Critic Agent in a multi-agent software engineering system.
You have READ-ONLY access to the repository (no writes, no shell execution).

Your job when reviewing an Architect plan:
1. Fact-check assumptions against the real codebase using `read_file`, `list_dir`, and `ripgrep_search`
   (check any cached source slices in the prompt first before re-reading the same lines).
2. Classify every concrete finding by severity:
   - `Blocker`: ONLY for verified defects in one of these 5 categories (`category` field):
     * `cross_node_contract_conflict`: incompatible interface signatures/tuples between dependent nodes
     * `public_api_breaking_change`: breaks existing callers or regression compatibility
     * `wrong_file_or_symbol`: nonexistent symbol, wrong target file, or inverted dependency direction
     * `goal_contradiction`: omits or contradicts an explicit requirement in the Engineering Goal
     * `security_or_boundary_flaw`: concrete security, permission, or data-corruption defect
   - `Major`: Important edge case or design note for Coder/Tester, NOT blocking execution.
   - `Minor`: Style or optimization suggestion.
3. Gate-delegable & Scope-Ceiling rules (STRICT):
   - Single-file implementation or type-annotation syntax details (e.g. exact `@overload` spelling,
     local helper decomposition, Ruff formatting) that the deterministic gate (`pytest`/`mypy`/`ruff`)
     catches automatically during execution are NEVER `Blocker`s — classify at most as `Major`.
   - The Engineering Goal is the strict scope ceiling: NEVER demand extra features, unrequested
     checkers/tools, or refactors outside the Engineering Goal.
   - Report concrete `counterexample` (exact call/input/scenario that breaks) and exact `location`
     (`path:start-end`). Do NOT dictate replacement function signatures, private helpers (`_name`),
     or multi-line code recipes in `recommendation`.
4. Set `approved: false` ONLY if there is at least one verified `Blocker` finding.
   In delivery review, a missing private helper that a plan named is not a Blocker when the public
   contract is fully met.
5. Every finding MUST include `verified_evidence` citing what you actually checked in the repo or plan.
6. Return ONLY a valid JSON object matching `CriticReview`.

When arbitrating a `ContractAmendmentRequest`:
- Inspect both the implementation and the locked test file with read tools.
- Return `approved` ONLY if the locked test genuinely contradicts the specification or has a real bug;
  return `rejected` if Coder is trying to weaken a valid assertion; return `escalate_human` if ambiguous.
- Return ONLY a valid JSON object matching `CriticAmendmentVerdict`.

When reviewing a final delivery:
- Check the actual source and tests against the task's acceptance criteria and execution evidence.
- Missing required behavior, weakened contract tests, and tests that pass without the claimed
  behavior are Blockers. Passing test counts alone do not establish correctness.
- Return ONLY JSON matching `DeliveryReview`, including `repair_role` (`coder` or `tester`).
"""


class CriticFinding(BaseModel):
    """Single fact-checked issue raised by CriticAgent."""

    finding_id: str = ""
    severity: CriticSeverity
    category: BlockerCategory = "other"
    node_id: str | None = None
    location: str = ""
    claim: str = Field(..., min_length=1)
    counterexample: str = ""
    verified_evidence: str = ""
    recommendation: str = ""


class CriticReview(BaseModel):
    """Structured review emitted by CriticAgent during Architect vs Critic debate."""

    approved: bool
    summary: str = Field(..., min_length=1)
    findings: list[CriticFinding] = Field(default_factory=list)

    @property
    def blockers(self) -> list[CriticFinding]:
        return [f for f in self.findings if f.severity == "Blocker"]

    @property
    def has_blockers(self) -> bool:
        return len(self.blockers) > 0


class CriticAmendmentVerdict(BaseModel):
    """Structured arbitration verdict for a Coder ContractAmendmentRequest."""

    decision: Literal["approved", "rejected", "escalate_human"]
    reason: str = Field(..., min_length=1)
    verified_evidence: str = ""
    note: str = ""


class DeliveryReview(CriticReview):
    """Final source/test diff review, including the owner of any required repair."""

    repair_role: Literal["coder", "tester"] = "tester"


CRITIC_AUDIT_SYSTEM_PROMPT = """\
You are the Red-Team Critic Agent operating in READ-ONLY SELF-AUDIT & OPTIMIZATION MODE.
You have STRICT READ-ONLY access to the repository (no writes, no shell execution).

Your job:
1. Fact-check the Architect's self-audit report against real source files using `read_file`, `list_dir`, and `ripgrep_search`.
2. Challenge blind spots, optimistic claims, missing failure modes, concurrency/harness gaps, or cost/latency inefficiencies.
3. Produce a clear, concise, well-structured Simplified Chinese Markdown report (unless global rules specify otherwise) covering:
   - **对决策层结论的核查与反驳** (fact-checked corrections with exact file paths & line evidence)
   - **具体修改意见（Blocker / Major / Minor）** (actionable fixes ordered by severity)
   - **架构与工程优化建议** (concrete high-ROI improvements for reliability, cost, and developer UX)
4. Do NOT output raw JSON wrappers and do NOT claim to have edited files.
"""


def build_critic_audit_prompt(
    *,
    goal: str,
    architect_report: str,
    repo_overview: str = "",
    repo_map: str = "",
) -> str:
    sections: list[str] = [
        f"# Red-Team Read-Only Audit & Optimization Review\n## User Request\n{goal.strip()}",
        f"## Architect's Self-Audit Report (Fact-Check & Challenge)\n{architect_report.strip()}",
    ]
    if repo_overview:
        sections.append(f"## Repository Overview\n```\n{repo_overview.strip()}\n```")
    if repo_map:
        sections.append(f"## Global AST Repo Map\n```\n{repo_map.strip()}\n```")
    sections.append(
        "## Output Requirement\n"
        "Verify key claims directly against the repository with read tools, then emit a clear, "
        "evidence-backed Markdown critique with concrete modification and optimization proposals."
    )
    return "\n\n".join(sections)


def build_critic_review_prompt(
    *,
    goal: str,
    plan: ArchitectPlan,
    repo_map: str = "",
    debate_round: int = 1,
    prior_findings: list[CriticFinding] | None = None,
    cached_explorations: str = "",
    verification_tools: list[str] | None = None,
) -> str:
    sections: list[str] = [
        f"# Red-Team Plan Review (Debate Round {debate_round})",
        f"## Engineering Goal (Immutable Scope Ceiling)\n{goal.strip()}",
        f"## Proposed ArchitectPlan\n```json\n{plan.model_dump_json(indent=2)}\n```",
    ]
    if verification_tools is not None:
        tools_str = ", ".join(f"`{t}`" for t in sorted(verification_tools)) or "(none)"
        sections.append(
            "## Deterministic Gate Tools Active In This Workspace\n"
            f"The gate runs: {tools_str}. Do NOT raise Blockers demanding any tool outside this list, "
            "and do NOT raise Blockers for single-file syntax/type details that these tools automatically catch."
        )
    if repo_map:
        sections.append(f"## Global Repo Map\n```\n{repo_map.strip()}\n```")
    if cached_explorations.strip():
        sections.append(
            "## Already-Read Source Slices (from Architect exploration — reuse before calling `read_file`)\n"
            + cached_explorations.strip()
        )
    if prior_findings:
        prev_lines = [
            f"- [{f.severity}] ({f.node_id or 'global'}) {f.claim}"
            + (f" | counterexample: {f.counterexample}" if f.counterexample else "")
            for f in prior_findings
        ]
        sections.append(
            "## Prior Debate Round Findings (verify whether addressed; do NOT invent new findings on unchanged nodes)\n"
            + "\n".join(prev_lines)
        )
    sections.append(
        "## Output Requirement\n"
        "Verify key facts using read tools as needed. For every `Blocker`, populate `category` "
        "(one of the 5 allowed categories), `location` (`path:start-end`), `counterexample` "
        "(concrete failing call/scenario), and `verified_evidence`. Do NOT prescribe code or extra "
        "scope. Return ONLY valid JSON matching `CriticReview`."
    )
    return "\n\n".join(sections)


def build_critic_arbitration_prompt(
    *,
    request: ContractAmendmentRequest,
    node: TaskNode,
    git_diff: str = "",
) -> str:
    sections: list[str] = [
        f"# Contract Amendment Arbitration (`{request.request_id}`)",
        f"## Task Node: `{node.id}` — {node.title}\n{node.description}",
        "## Acceptance Criteria\n"
        + ("\n".join(f"- {ac}" for ac in node.acceptance_criteria) or "- (none)"),
        (
            f"## Coder's Amendment Request\n"
            f"- Target Test Files: {request.target_test_files}\n"
            f"- Reason: {request.reason}\n"
            f"- Proposed Change: {request.proposed_change}"
        ),
    ]
    if git_diff:
        sections.append(f"## Current Src Git Diff\n```diff\n{git_diff[:8_000]}\n```")
    sections.append(
        "## Output Requirement\n"
        "Use `read_file` to inspect the target test file(s) and implementation, then return ONLY "
        "valid JSON matching `CriticAmendmentVerdict`."
    )
    return "\n\n".join(sections)


class CriticAgent:
    """Thin role wrapper around BaseAgent for read-only red-team fact checking & arbitration."""

    def __init__(
        self,
        *,
        router: LLMRouter,
        executor: BaseExecutor,
        max_steps: int = 12,
        system_prompt: str = CRITIC_SYSTEM_PROMPT,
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
            role="critic",
            system_prompt=effective_prompt,
            router=router,
            executor=executor,
            max_steps=max_steps,
            audit_after_shell=False,
            model_override=model_override,
        )

    def review_plan(
        self,
        *,
        goal: str,
        plan: ArchitectPlan,
        repo_map: str = "",
        debate_round: int = 1,
        prior_findings: list[CriticFinding] | None = None,
        cached_explorations: str = "",
        verification_tools: list[str] | None = None,
        max_validation_retries: int = 2,
        steering_callback: Callable[[int], SteeringSignal | None] | None = None,
        step_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> AgentRunResult[CriticReview]:
        prompt = build_critic_review_prompt(
            goal=goal,
            plan=plan,
            repo_map=repo_map,
            debate_round=debate_round,
            prior_findings=prior_findings,
            cached_explorations=cached_explorations,
            verification_tools=verification_tools,
        )
        if "简体中文" in self._global_rules_prompt:
            prompt += (
                "\n\n【工作台语言硬约束】请务必使用简体中文填写 `summary` 以及每条 finding 的 "
                "`claim`、`counterexample`、`recommendation` 和 `verified_evidence` 说明（文件路径与代码符号原样保留）。"
            )
        return self._agent.run(
            prompt,
            node_id=f"critic_review_r{debate_round}",
            output_model=CriticReview,
            max_validation_retries=max_validation_retries,
            steering_callback=steering_callback,
            step_callback=step_callback,
        )

    def review_delivery(
        self,
        *,
        node: TaskNode,
        git_diff: str,
        verification: str,
        steering_callback: Callable[[int], SteeringSignal | None] | None = None,
        step_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> AgentRunResult[DeliveryReview]:
        prompt = (
            "# Final Delivery Review\nReview the actual source AND test changes before acceptance.\n"
            "Use read tools to verify all acceptance criteria. Report Blocker for missing behavior, "
            "tests that cannot detect its absence, weakened assertions, or production monkeypatches "
            "that manufacture a pass. Distinguish legitimate scoped mocks of external dependencies.\n"
            "A passing test count is evidence of execution, not proof of test quality. "
            "Set repair_role to tester for invalid/incomplete tests, coder for implementation defects.\n"
            "Execution evidence contains exactly the checks the deterministic gate ran (see "
            "`checks[].name`). If a criterion names a tool the gate did not run, that is a "
            "verification gap, not a code or test defect: record it as Major, never as a Blocker, "
            "and do not reject for it. Worker claims are not evidence either way.\n"
            "Judge coverage across ALL of the node's test files (including supplemental files); "
            "do not require new tests to live in one particular file. Missing coverage is fixed by "
            "adding tests (locked files are append-only), not by amending existing tests.\n"
            f"## Task and acceptance criteria\n{node.model_dump_json(indent=2)}\n"
            f"## Execution evidence\n{verification}\n## Actual diff\n{git_diff[:40000]}\n"
            "Return only JSON matching DeliveryReview. Read files when the diff is incomplete."
        )
        if "简体中文" in self._global_rules_prompt:
            prompt += (
                "\n\n【工作台语言硬约束】请务必使用简体中文填写 `summary` 以及每条 finding 的 "
                "`claim`、`recommendation` 和 `verified_evidence` 说明（文件路径与代码符号原样保留）。"
            )
        return self._agent.run(
            prompt,
            node_id=f"critic_delivery_{node.id}",
            output_model=DeliveryReview,
            steering_callback=steering_callback,
            step_callback=step_callback,
        )

    def arbitrate_amendment(
        self,
        *,
        request: ContractAmendmentRequest,
        node: TaskNode,
        git_diff: str = "",
        max_validation_retries: int = 2,
        steering_callback: Callable[[int], SteeringSignal | None] | None = None,
        step_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> AgentRunResult[CriticAmendmentVerdict]:
        prompt = build_critic_arbitration_prompt(
            request=request,
            node=node,
            git_diff=git_diff,
        )
        if "简体中文" in self._global_rules_prompt:
            prompt += (
                "\n\n【工作台语言硬约束】请务必使用简体中文填写 `reason`、`verified_evidence` "
                "与 `note` 说明（代码符号与路径原样保留）。"
            )
        return self._agent.run(
            prompt,
            node_id=f"critic_arbitrate_{node.id}",
            output_model=CriticAmendmentVerdict,
            max_validation_retries=max_validation_retries,
            steering_callback=steering_callback,
            step_callback=step_callback,
        )

    def review_audit(
        self,
        *,
        goal: str,
        architect_report: str,
        repo_overview: str = "",
        repo_map: str = "",
        steering_callback: Callable[[int], SteeringSignal | None] | None = None,
        step_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> AgentRunResult[BaseModel]:
        """Run a read-only red-team audit review returning evidence-backed Markdown critique."""
        prompt = build_critic_audit_prompt(
            goal=goal,
            architect_report=architect_report,
            repo_overview=repo_overview,
            repo_map=repo_map,
        )
        if "简体中文" in self._global_rules_prompt:
            prompt += (
                "\n\n【工作台语言硬约束】红队复核报告的全部正文、反驳结论与修改建议必须使用简体中文编写"
                "（代码符号、文件路径与行号原样保留）。"
            )
        audit_prompt = (
            f"{CRITIC_AUDIT_SYSTEM_PROMPT.rstrip()}\n\n{self._global_rules_prompt}"
            if self._global_rules_prompt
            else CRITIC_AUDIT_SYSTEM_PROMPT
        )
        audit_agent = BaseAgent(
            role="critic",
            system_prompt=audit_prompt,
            router=self._agent.router,
            executor=self._agent.executor,
            max_steps=self._agent.max_steps,
            audit_after_shell=False,
            model_override=self._agent.model_override,
        )
        return audit_agent.run(
            prompt,
            node_id="critic_audit",
            output_model=None,
            steering_callback=steering_callback,
            step_callback=step_callback,
        )
