"""Phase 2 minimal serial multi-agent pipeline: Architect -> Coder <-> Tester.

Orchestrates:
- Shared blackboard `ProjectState` persisted atomically to `state.json`
- Structured event sourcing to `events.jsonl` via `EventBus`
- Verbatim `ContextRefs` slicing via `ContextPacker`
- Deterministic DAG validation & optional `WAIT_FOR_APPROVAL` human gate
- Bounded `Coder <-> Tester` micro-loop with per-turn Git WIP isolation & post-turn audit
- Independent deterministic `IntegrationGate` (AST + optional lint/typecheck + pytest)
- Normalized error fingerprinting & sliding-window `LoopCircuitBreaker`
- Atomic squashed Git checkpoints per passing node & hard Git rollback on trip/replan
- Contract amendment appeal protocol (`ContractAmendmentRequest`)
"""

from __future__ import annotations

import ast
import hashlib
import os
import subprocess
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from agentic_swe.agents.architect import ArchitectPlan
from agentic_swe.agents.base_agent import AgentRunResult, SteeringSignal
from agentic_swe.agents.coder import CoderAgent, CoderReport
from agentic_swe.agents.critic import CriticAgent, DeliveryReview
from agentic_swe.agents.tester import TesterAgent, TesterReport
from agentic_swe.config import OrchestratorSettings
from agentic_swe.core.chinese_guard import (
    ChineseOutputGuard,
    localize_role_name,
    localize_status_label,
)
from agentic_swe.core.circuit_breaker import (
    CircuitBreakerConfig,
    LoopCircuitBreaker,
    compute_diff_hash,
)
from agentic_swe.core.cli_workers import CLISubscriptionManager, CLITurnResult
from agentic_swe.core.cost_tracker import BudgetExceededError, CostRecord
from agentic_swe.core.event_bus import EventBus
from agentic_swe.core.human_wait import active_clock
from agentic_swe.core.llm_router import LLMRouter
from agentic_swe.core.state import (
    ApprovalDecision,
    ContractAmendmentRequest,
    DependencyRequest,
    NodeFailureRecord,
    PipelineStatus,
    ProjectState,
    ReplanRecord,
    TaskNode,
    TopologyMode,
)
from agentic_swe.knowledge.context_packer import ContextPacker
from agentic_swe.orchestrator.audit_service import ReadOnlyAuditService
from agentic_swe.orchestrator.dependency_service import (
    DependencyApprovalCallback,
    DependencyService,
    dependency_notes,
)
from agentic_swe.orchestrator.evidence import unverifiable_criteria
from agentic_swe.orchestrator.gates import (
    IntegrationGate,
    IntegrationGateConfig,
    IntegrationGateReport,
)
from agentic_swe.orchestrator.lifecycle import (
    AwaitingHuman,
    Checkpointed,
    CoderTurnFinished,
    CoderTurnStarted,
    DeliveryRejected,
    DependencyDeclined,
    FastTrackGateFailed,
    Requeued,
    ReverifyRequired,
    ReviewStarted,
    SoftRestarted,
    Started,
    StoppedPreservingWork,
    TesterTurnStarted,
    VerificationFailed,
    advance,
)
from agentic_swe.orchestrator.planning_service import PlanningService, build_plan_allocation
from agentic_swe.orchestrator.recovery_service import RecoveryService
from agentic_swe.orchestrator.run_context import ExecutorBackend, RunContext, build_role_executor
from agentic_swe.orchestrator.topology import (
    TopologyProfile,
    annotate_plan_node_risk_metadata,
    assess_task_difficulty,
    build_l0_single_node_plan,
    escalate_state_topology,
    has_public_signature_addition_or_change,
    select_fast_model_override,
    should_review_node_delivery,
)
from agentic_swe.orchestrator.validators import validate_task_dag
from agentic_swe.orchestrator.verification import (
    approved_verification_files,
    environment_failure,
    failure_digest,
    locked_test_preservation_issues,
    manifest_digest,
    missing_command,
    repair_test_formatting,
    required_tests,
    workspace_manifest,
)
from agentic_swe.tools.executor import LocalExecutor
from agentic_swe.tools.layout import ProjectLayout
from agentic_swe.tools.schemas import ExecutorPolicy, ToolResult, is_test_infrastructure
from agentic_swe.tools.scrubber import build_safe_shell_env, win_subprocess_kwargs

PlanApprovalCallback = Callable[[ProjectState], ApprovalDecision]
AmendmentApprovalCallback = Callable[[ContractAmendmentRequest, ProjectState], ApprovalDecision]
SteeringCallback = Callable[[int], SteeringSignal | None]


class PipelineConfig(BaseModel):
    """Runtime parameters controlling macro/micro loops, gates, and context budgets."""

    max_fix_rounds: int = Field(default=5, ge=1)
    max_replans: int = Field(default=2, ge=0)
    max_plan_validation_retries: int = Field(default=2, ge=0)
    max_consecutive_same_error: int = Field(default=3, ge=2)
    oscillation_window: int = Field(default=6, ge=3)
    max_no_progress_rounds: int = Field(default=2, ge=2)
    max_node_duration_sec: float = Field(default=1800.0, gt=0.0)
    max_coder_phase_sec: float = Field(default=600.0, gt=0.0)
    max_tester_phase_sec: float = Field(default=600.0, gt=0.0)
    max_critic_phase_sec: float = Field(default=600.0, gt=0.0)
    max_arbitration_phase_sec: float = Field(default=600.0, gt=0.0)
    architect_max_steps: int = Field(default=15, ge=1)
    coder_max_steps: int = Field(default=20, ge=1)
    tester_max_steps: int = Field(default=15, ge=1)
    require_plan_approval: bool = False
    coder_context_budget_chars: int = Field(default=24_000, gt=500)
    tester_context_budget_chars: int = Field(default=16_000, gt=500)
    auto_init_git: bool = True
    # Install packages the target project itself declares (dev extras / dependency groups /
    # requirements files) when they are missing. Anything undeclared always asks the user.
    auto_install_declared_deps: bool = True
    # Benchmark mode: agent shells may not reach the network (no upstream fixes or packages).
    # Blocked attempts are audited to <tool_logs>/network_audit.jsonl.
    deny_network: bool = False
    shell_timeout_sec: float = Field(default=60.0, gt=0.0)
    shell_allowlist_mode: bool = False
    executor_backend: ExecutorBackend = "local"
    docker_image: str = "python:3.12-slim"
    read_only_audit: bool = False
    scoped_node_tests: bool = False
    global_rules_prompt: str = ""
    project_memory_prompt: str = ""
    enforce_chinese_output: bool = False
    review_delivery: bool = False
    topology_mode: TopologyMode = "off"
    enable_triage_llm: bool = True
    max_planning_budget_ratio: float = Field(default=0.25, ge=0.0, le=1.0)
    # Unattended runs: when the gate passed, a Tester failure that is only its own environment
    # error (wrong test runner, unconfigured settings) does not stop the node. Off by default:
    # interactively, the user is better placed to fix the environment.
    gate_overrides_tester_environment: bool = False
    gate: IntegrationGateConfig = Field(default_factory=IntegrationGateConfig)

    @classmethod
    def from_settings(
        cls,
        settings: OrchestratorSettings,
        *,
        gate: IntegrationGateConfig | None = None,
        shell_timeout_sec: float = 60.0,
    ) -> PipelineConfig:
        return cls(
            max_fix_rounds=settings.max_fix_rounds,
            max_replans=settings.max_replans,
            max_plan_validation_retries=settings.max_plan_validation_retries,
            max_consecutive_same_error=settings.max_consecutive_same_error,
            oscillation_window=settings.oscillation_window,
            max_no_progress_rounds=settings.max_no_progress_rounds,
            max_node_duration_sec=settings.max_node_duration_sec,
            max_coder_phase_sec=settings.max_coder_phase_sec,
            max_tester_phase_sec=settings.max_tester_phase_sec,
            max_critic_phase_sec=settings.max_critic_phase_sec,
            max_arbitration_phase_sec=settings.max_arbitration_phase_sec,
            require_plan_approval=settings.require_plan_approval,
            coder_context_budget_chars=settings.coder_context_budget_chars,
            tester_context_budget_chars=settings.tester_context_budget_chars,
            shell_timeout_sec=shell_timeout_sec,
            gate=gate or IntegrationGateConfig(timeout_sec=shell_timeout_sec),
        )


class PipelineResult(BaseModel):
    """Structured final outcome returned by SerialPipeline.run / resume."""

    status: PipelineStatus
    state: ProjectState
    state_path: str
    events_path: str
    completed_nodes: list[str] = Field(default_factory=list)
    message: str = ""


def gate_feedback(report: IntegrationGateReport) -> str:
    """What the next worker is told about a failed gate (structured, never head-truncated)."""
    return failure_digest(report.checks) or report.combined_failure_output[:3600]


_NEXT_ROUND: Literal["next_round"] = "next_round"
_MIN_CLI_TURN_SEC = 60.0
"""Below this much remaining coder time a CLI session is not started (it would be killed)."""
_PhaseResult = tuple["PipelineResult | None", "str | None"] | Literal["next_round"] | None
"""A phase either stops the node (terminal result / replan feedback), restarts the round
loop (``_NEXT_ROUND``), or returns ``None`` to hand over to the next phase."""


@dataclass
class _NodeRun:
    """Everything one node execution shares across its Coder, Tester and verify phases."""

    state: ProjectState
    node: TaskNode
    admin_exec: LocalExecutor
    event_bus: EventBus
    state_path: Path
    events_path: Path
    tool_log_dir: Path
    node_base_sha: str
    breaker: LoopCircuitBreaker
    gate: IntegrationGate
    py_env: dict[str, str]
    coder_model_override: str | None
    tester_model_override: str | None
    coder_worker_id: str | None
    tester_worker_id: str | None
    preferred_cli_seat_id: str | None
    round_num: int
    amendment_notes_for_coder: str = ""
    amendment_notes_for_tester: str = ""
    amendment_attempts: int = 0
    deferred_arbitration_sec: float | None = None
    tried_packages: set[str] = field(default_factory=set)


@dataclass
class _TesterTurn:
    """What the verify phase needs from the Tester turn that preceded it."""

    tester_res: AgentRunResult[Any]
    tester_report: TesterReport | None
    tester_audit: ToolResult
    tester_audit_violation: bool
    locked_issues: list[str]
    unapplied_requests: list[ContractAmendmentRequest]
    coder_diff_for_tester: str


@dataclass
class _CoderDispatch:
    """Who coded this round and how (API agent result or CLI seat outcome)."""

    coder_res: AgentRunResult[Any] | None
    cli_outcome: CLITurnResult | None
    active_coder_wid: str
    active_coder_model: str | None
    coder_started: float


class SerialPipeline:
    """Minimal Phase 2 serial orchestrator: Architect -> Coder <-> Tester."""

    def __init__(
        self,
        *,
        workspace_root: str | Path,
        router: LLMRouter,
        config: PipelineConfig | None = None,
        context_packer: ContextPacker | None = None,
        run_dir: str | Path | None = None,
        venv_path: str | Path | None = None,
        event_bus: EventBus | None = None,
        approval_callback: PlanApprovalCallback | None = None,
        amendment_callback: AmendmentApprovalCallback | None = None,
        steering_callback: SteeringCallback | None = None,
        cli_worker_manager: CLISubscriptionManager | None = None,
        dependency_callback: DependencyApprovalCallback | None = None,
        mcp_bridge: Any = None,
    ) -> None:
        self.dependency_callback = dependency_callback
        self.workspace_root = Path(workspace_root).resolve()
        if not self.workspace_root.exists():
            raise FileNotFoundError(f"Workspace root does not exist: {self.workspace_root}")
        self.router = router
        self.config = config or PipelineConfig()
        self.layout = ProjectLayout.detect(self.workspace_root)
        layout_note = self.layout.describe()
        if not self.layout.is_default and layout_note not in self.config.global_rules_prompt:
            rules = "\n\n".join(p for p in (self.config.global_rules_prompt, layout_note) if p)
            self.config = self.config.model_copy(update={"global_rules_prompt": rules})
        self.context_packer = context_packer or ContextPacker(
            self.workspace_root, mcp_bridge=mcp_bridge
        )
        self.mcp_bridge = mcp_bridge if mcp_bridge is not None else self.context_packer.mcp_bridge
        if self.context_packer.mcp_bridge is None and self.mcp_bridge is not None:
            self.context_packer.mcp_bridge = self.mcp_bridge
        self._explicit_run_dir = Path(run_dir).resolve() if run_dir is not None else None
        self.venv_path = Path(venv_path).resolve() if venv_path is not None else None
        self._explicit_event_bus = event_bus
        self._pending_merge = False
        self.approval_callback = approval_callback
        self.amendment_callback = amendment_callback
        self.steering_callback = steering_callback
        self.cli_worker_manager = cli_worker_manager

    # === Workspace & Git Transaction Helpers ===

    def _pythonpath_env(self) -> dict[str, str]:
        paths = [str(self.workspace_root)]
        src_dir = self.workspace_root / "src"
        if src_dir.is_dir():
            paths.insert(0, str(src_dir))
        return {"PYTHONPATH": os.pathsep.join(paths)}

    def _run_git(self, args: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args],
            cwd=str(self.workspace_root),
            env=build_safe_shell_env(),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=False,
            **win_subprocess_kwargs(),
        )

    @staticmethod
    def _build_plan_allocation(plan: ArchitectPlan) -> tuple[list[dict[str, Any]], str]:
        """Synthesize a plain-language task breakdown for UI inspection without altering JSON contracts."""
        return build_plan_allocation(plan)

    def _chinese_guard(self) -> ChineseOutputGuard:
        return ChineseOutputGuard(
            self.router,
            enabled=self.config.enforce_chinese_output,
        )

    @staticmethod
    def _make_step_emitter(
        event_bus: EventBus,
        *,
        role: str,
        worker_id: str | None = None,
        node_id: str | None = None,
    ) -> Callable[[dict[str, Any]], None]:
        role_zh = localize_role_name(role)

        def _emit(info: dict[str, Any]) -> None:
            step = info.get("step")
            max_steps = info.get("max_steps")
            action = str(info.get("action_summary") or "").strip()
            event_bus.emit(
                "AGENT_STEP",
                node_id=node_id or info.get("node_id"),
                role=role,
                summary=f"[{role_zh}] 第 {step}/{max_steps} 步：{action}"[:180],
                data={
                    **info,
                    "worker_id": worker_id or f"station_{role}",
                },
            )

        return _emit

    def _make_audit_service(self, *, critic_max_steps: int = 12) -> ReadOnlyAuditService:
        return ReadOnlyAuditService(
            workspace_root=self.workspace_root,
            router=self.router,
            context_packer=self.context_packer,
            architect_max_steps=self.config.architect_max_steps,
            critic_max_steps=critic_max_steps,
            shell_timeout_sec=self.config.shell_timeout_sec,
            global_rules_prompt=self.config.global_rules_prompt,
            project_memory_prompt=self.config.project_memory_prompt,
            enforce_chinese_output=self.config.enforce_chinese_output,
            steering_callback=self.steering_callback,
            sync_cost_fn=self._sync_cost_summary,
            step_emitter_factory=self._make_step_emitter,
        )

    def _run_read_only_audit(
        self,
        *,
        state: ProjectState,
        admin_exec: LocalExecutor,
        event_bus: EventBus,
        state_path: Path,
        events_path: Path,
        repo_map: str = "",
    ) -> PipelineResult:
        """Execute a pure read-only Architect analysis/consultation without modifying repository files."""
        return self._make_audit_service().run_single_audit(
            state=state,
            admin_exec=admin_exec,
            event_bus=event_bus,
            state_path=state_path,
            events_path=events_path,
            repo_map=repo_map,
        )

    def _execute_audit(
        self,
        state: ProjectState,
        run_dir: Path,
        event_bus: EventBus,
        *,
        resumed: bool,
    ) -> PipelineResult:
        """Audit the current files without initializing Git or snapshotting local edits."""
        event_bus.emit(
            "PIPELINE_RESUMED" if resumed else "PIPELINE_STARTED",
            summary=f"{'恢复' if resumed else '启动'}只读分析「{state.run_id}」：{state.goal[:140]}",
            data={"read_only_audit": True},
        )
        return self._run_read_only_audit(
            state=state,
            admin_exec=self._make_admin_executor(run_dir / "tool_logs"),
            event_bus=event_bus,
            state_path=run_dir / "state.json",
            events_path=run_dir / "events.jsonl",
        )

    def _make_role_executor(
        self,
        *,
        policy: ExecutorPolicy,
        tool_log_dir: Path,
        extra_env: dict[str, str] | None = None,
    ) -> LocalExecutor:
        """Create LocalExecutor or container-hardened DockerExecutor according to PipelineConfig."""
        if self.config.deny_network and not policy.deny_network:
            policy = policy.model_copy(update={"deny_network": True})
        return build_role_executor(
            self.workspace_root,
            policy=policy,
            backend=self.config.executor_backend,
            docker_image=self.config.docker_image,
            log_dir=tool_log_dir,
            venv_path=self.venv_path,
            extra_env=extra_env if extra_env is not None else self._pythonpath_env(),
            mcp_bridge=self.mcp_bridge,
        )

    def _make_admin_executor(self, tool_log_dir: Path) -> LocalExecutor:
        return LocalExecutor(
            self.workspace_root,
            policy=ExecutorPolicy.for_role(
                "architect",
                shell_timeout_sec=self.config.shell_timeout_sec,
                shell_allowlist_mode=self.config.shell_allowlist_mode,
            ),
            log_dir=tool_log_dir,
            venv_path=self.venv_path,
            extra_env=self._pythonpath_env(),
            mcp_bridge=self.mcp_bridge,
        )

    def _build_run_context(
        self,
        *,
        state: ProjectState,
        run_dir: Path,
        event_bus: EventBus,
    ) -> RunContext:
        tool_log_dir = run_dir / "tool_logs"
        tool_log_dir.mkdir(parents=True, exist_ok=True)
        admin_exec = self._make_admin_executor(tool_log_dir)
        baseline_sha = self._ensure_git_baseline(state, admin_exec)
        return RunContext(
            run_id=state.run_id,
            workspace_root=self.workspace_root,
            run_dir=run_dir,
            state_path=run_dir / "state.json",
            events_path=run_dir / "events.jsonl",
            tool_log_dir=tool_log_dir,
            state=state,
            event_bus=event_bus,
            admin_exec=admin_exec,
            baseline_sha=baseline_sha,
        )

    def _ensure_git_baseline(self, state: ProjectState, admin_exec: LocalExecutor) -> str:
        """Ensure workspace is a valid Git repository with a clean baseline commit SHA."""
        is_repo = self._run_git(["rev-parse", "--is-inside-work-tree"])
        top = self._run_git(["rev-parse", "--show-toplevel"])
        owns_repo = (
            top.returncode == 0 and Path(top.stdout.strip()).resolve() == self.workspace_root
        )
        if is_repo.returncode != 0 or not owns_repo:
            if not self.config.auto_init_git:
                raise RuntimeError(
                    f"Workspace '{self.workspace_root}' is not a Git repository root and auto_init_git=False."
                )
            from agentic_swe.knowledge.workspace_memory import inspect_workspace_directory

            insp = inspect_workspace_directory(self.workspace_root)
            if insp.kind == "parent_of_projects":
                raise RuntimeError(insp.message)
            init_proc = self._run_git(["init"])
            if init_proc.returncode != 0:
                raise RuntimeError(f"git init failed: {init_proc.stderr.strip()}")

        head_check = self._run_git(["rev-parse", "--verify", "HEAD"])
        if head_check.returncode != 0:
            self._run_git(["add", "-A", "--", ".", ":(exclude).agent_logs", ":(exclude).agent_swe"])
            commit_proc = self._run_git(
                [
                    *admin_exec._git_identity_args(),
                    "commit",
                    "--allow-empty",
                    "-m",
                    "agentic-swe initial baseline",
                ]
            )
            if commit_proc.returncode != 0:
                raise RuntimeError(f"Initial git commit failed: {commit_proc.stderr.strip()}")

        snap = admin_exec.git_snapshot("agentic-swe pipeline baseline")
        if not snap.ok:
            raise RuntimeError(f"Failed to capture baseline git snapshot: {snap.error}")
        sha = str(snap.metadata["commit_sha"])
        if state.baseline_commit_sha is None:
            state.record_checkpoint(git_commit_sha=sha, label="baseline")
        elif state.last_good_commit_sha is None:
            state.last_good_commit_sha = sha
        return sha

    def _execution_base(self, state: ProjectState, admin_exec: LocalExecutor) -> str:
        """Keep commits made during approval below any future squash or rollback."""
        checkpoint = state.last_good_commit_sha
        if not checkpoint:
            return self._ensure_git_baseline(state, admin_exec)
        head = self._run_git(["rev-parse", "--verify", "HEAD"])
        sha = head.stdout.strip()
        if head.returncode or not sha:
            raise ValueError("无法读取当前 Git 版本。")
        if (
            sha != checkpoint
            and self._run_git(["merge-base", "--is-ancestor", checkpoint, sha]).returncode
        ):
            raise ValueError("当前 Git 分支已偏离原运行检查点，请先处理其他提交再继续。")
        # Never promote this HEAD to last_good until it has actually passed the gate.
        return sha

    def _sync_cost_summary(self, state: ProjectState) -> None:
        if self.router.cost_tracker is not None:
            state.cost_summary = self.router.cost_tracker.summary()

    def _attach_cost_bridge(self, event_bus: EventBus) -> Callable[[], None]:
        """Forward CostTracker ticks to EventBus for the duration of a pipeline execution."""
        tracker = self.router.cost_tracker
        if tracker is None:
            return lambda: None
        prev_hook = tracker._on_record

        def _bridged(rec: CostRecord) -> None:
            if prev_hook is not None:
                prev_hook(rec)
            event_bus.emit_cost_record(rec)

        tracker._on_record = _bridged

        def _detach() -> None:
            tracker._on_record = prev_hook

        return _detach

    # === Public Entrypoints ===

    def run(self, goal: str, *, run_id: str | None = None) -> PipelineResult:
        """Start a brand-new serial pipeline run for the given engineering goal."""
        state = ProjectState(
            goal=goal,
            workspace_root=str(self.workspace_root),
            max_replans=self.config.max_replans,
        )
        if run_id is not None:
            state.run_id = run_id

        if self._explicit_run_dir is not None:
            run_dir = self._explicit_run_dir
        elif self.config.read_only_audit:
            # Keep state/events available through PipelineResult outside the audited tree.
            run_dir = Path(tempfile.mkdtemp(prefix="agentic-swe-audit-"))
        else:
            run_dir = (self.workspace_root / ".agent_swe" / state.run_id).resolve()
        run_dir.mkdir(parents=True, exist_ok=True)
        preflight = self._preflight_environment(state, run_dir)
        if preflight is not None:
            return preflight
        return self._execute(state=state, run_dir=run_dir, resumed=False)

    def resume(
        self,
        state_path: str | Path,
        *,
        plan_approval: ApprovalDecision | None = None,
        amendment_decisions: dict[str, ApprovalDecision] | None = None,
        dependency_decisions: dict[str, ApprovalDecision] | None = None,
        retry_node_id: str | None = None,
        retry_mode: Literal["repair", "verify"] = "repair",
    ) -> PipelineResult:
        """Resume a paused or waiting_for_approval pipeline from state.json."""
        spath = Path(state_path).resolve()
        state = ProjectState.load(spath)
        if Path(state.workspace_root).resolve() != self.workspace_root:
            raise ValueError("运行记录与当前工作区不一致。")
        run_dir = self._explicit_run_dir if self._explicit_run_dir is not None else spath.parent

        if self.config.read_only_audit:
            if state.nodes or retry_node_id is not None or dependency_decisions:
                raise ValueError("只读分析无法恢复代码交付任务或处理依赖安装。")
            return self._execute(state=state, run_dir=run_dir, resumed=True)

        if retry_node_id is not None:
            self._prepare_node_retry(state, retry_node_id, retry_mode)
            state.save(spath)
        elif state.last_good_commit_sha:
            # Validate ancestry before dependency installation or a baseline snapshot.
            self._execution_base(state, self._make_admin_executor(run_dir / "tool_logs"))

        if plan_approval is not None and not state.plan_approved:
            if plan_approval.decision == "approved":
                state.plan_approved = True
            elif plan_approval.decision == "rejected":
                state.status = "aborted"
                state.escalation_summary = f"Plan rejected on resume: {plan_approval.note}"
                state.save(spath)
                events_path = run_dir / "events.jsonl"
                bus = self._explicit_event_bus or EventBus(
                    run_id=state.run_id, events_path=events_path
                )
                bus.emit(
                    "APPROVAL_DECISION",
                    summary=f"Plan rejected by {plan_approval.decided_by}: {plan_approval.note}",
                    data=plan_approval.model_dump(),
                )
                bus.emit("PIPELINE_ABORTED", summary=state.escalation_summary)
                return PipelineResult(
                    status=state.status,
                    state=state,
                    state_path=str(spath),
                    events_path=str(events_path),
                    completed_nodes=state.completed_node_ids(),
                    message=state.escalation_summary,
                )

        if amendment_decisions:
            for req in state.amendment_requests:
                if req.request_id in amendment_decisions and req.status == "pending":
                    dec = amendment_decisions[req.request_id]
                    if dec.decision in ("approved", "rejected"):
                        req.status = dec.decision
                        req.decision_note = dec.note
                        req.decided_by = dec.decided_by

        if dependency_decisions:
            bus = self._explicit_event_bus or EventBus(
                run_id=state.run_id, events_path=run_dir / "events.jsonl"
            )
            service = self._dependency_service()
            declared_any = False
            for dep in state.pending_dependency_requests():
                dec = dependency_decisions.get(dep.request_id)
                if dec is not None and dec.decision in ("approved", "rejected"):
                    service.apply_decision(dep, dec, event_bus=bus)
                    declared_any |= dep.purpose == "runtime" and dep.declared_in_project
                    if dep.status != "installed" and dep.requested_by == "coder":
                        # The Coder must now work without the package.
                        advance(state.nodes[dep.node_id], DependencyDeclined())
            if declared_any:
                self._make_admin_executor(run_dir / "tool_logs").git_snapshot(
                    "[wip] approved dependency declared in pyproject.toml"
                )

        if state.pending_amendments() or state.pending_dependency_requests():
            state.status = "waiting_for_approval"
            state.save(spath)
            return PipelineResult(
                status=state.status,
                state=state,
                state_path=str(spath),
                events_path=str(run_dir / "events.jsonl"),
                completed_nodes=state.completed_node_ids(),
                message="仍有测试修订或依赖安装在等待审批，尚未恢复执行。",
            )

        preflight = self._preflight_environment(state, run_dir)
        if preflight is not None:
            return preflight
        return self._execute(state=state, run_dir=run_dir, resumed=True)

    def _prepare_node_retry(self, state: ProjectState, node_id: str, mode: str) -> None:
        """Restart an existing plan from one ready node without invalidating completed nodes."""
        if Path(state.workspace_root).resolve() != self.workspace_root:
            raise ValueError("运行记录与当前工作区不一致。")
        if state.status not in {"escalated", "aborted", "paused"}:
            raise ValueError("只有已中断、失败或暂停的任务可以从节点继续。")
        if state.pending_amendments() or state.pending_dependency_requests():
            raise ValueError("存在待审批的测试修订或依赖安装，请先处理审批。")
        node = state.nodes.get(node_id)
        if node is None or node_id not in state.execution_order:
            raise ValueError("未找到所选任务节点。")
        if node.status == "completed":
            raise ValueError("该节点已完成，请选择未完成的节点。")
        missing = [
            dep
            for dep in node.depends_on
            if dep not in state.nodes or state.nodes[dep].status != "completed"
        ]
        if missing:
            raise ValueError(f"请先完成前置任务：{', '.join(missing)}")
        if mode not in {"repair", "verify"}:
            raise ValueError("无效的继续执行方式。")
        if not state.last_good_commit_sha:
            raise ValueError("运行记录缺少已验证的 Git 检查点，无法安全续跑。")
        retained = node.verification_evidence.get("retained_worktree")
        if retained:
            # The standalone runner stores its own logs and worktrees inside the repo.
            dirty = self._run_git(["status", "--porcelain", "--untracked-files=all"])
            if dirty.returncode or any(
                not line.startswith(f"?? .agent_swe/{state.run_id}/")
                for line in dirty.stdout.splitlines()
            ):
                raise ValueError(
                    "该节点使用保留的并行工作区；请在该工作区修复，并先处理主工作区未提交的改动。"
                )
        head = self._run_git(["rev-parse", "--verify", "HEAD"])
        if head.returncode:
            raise ValueError("无法确定当前 Git 版本，无法安全续跑。")
        ancestor = self._run_git(
            ["merge-base", "--is-ancestor", state.last_good_commit_sha, "HEAD"]
        )
        if ancestor.returncode or (retained and head.stdout.strip() != state.last_good_commit_sha):
            raise ValueError("当前 Git 分支已偏离原运行检查点，请先处理其他提交再继续。")
        if mode == "repair":
            self._restore_empty_legacy_approvals(state, node)
        for item in state.nodes.values():
            if item is not node and item.status not in ("completed", "skipped"):
                advance(item, Requeued())
        node.fix_rounds = 0
        # Preserve the recorded handoff; an unused approval always goes to Tester.
        advance(
            node,
            SoftRestarted(
                verify=mode == "verify",
                approved_amendment=bool(state.approved_amendment_files(node_id)),
            ),
        )
        node.external_test_digests = {}
        if mode == "verify":
            test_root = self.workspace_root
            if retained:
                run_dir = self._explicit_run_dir
                if run_dir is None:
                    runs = self.workspace_root / ".agent_swe"
                    run_dir = (runs / state.run_id).resolve()
                    if run_dir.parent != runs:
                        raise ValueError("运行目录无效。")
                test_root = Path(retained["worktree_path"]).resolve()
                if not test_root.is_relative_to(run_dir / "worktrees"):
                    raise ValueError("保留的并行工作区路径无效。")
            for raw in node.test_files:
                rel = raw.replace("\\", "/")
                path = (test_root / rel).resolve()
                if (
                    self.layout.is_test(rel)
                    and path.is_relative_to(test_root)
                    and not is_test_infrastructure(rel)
                    and path.is_file()
                ):
                    node.external_test_digests[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
        node.retry_checkpoint_base_sha = None if retained else head.stdout.strip()
        state.execution_order.remove(node_id)
        state.execution_order.insert(0, node_id)
        state.status = "running"
        state.current_node_id = node_id
        state.escalation_summary = ""
        state.plan_approved = True

    def _restore_empty_legacy_approvals(self, state: ProjectState, node: TaskNode) -> None:
        """Recover old consumed grants only when logs prove the granted turn used no tools."""
        if self._explicit_run_dir is None or node.verification_evidence.get("retained_worktree"):
            return
        try:
            events = EventBus.read_events(self._explicit_run_dir / "events.jsonl")
        except (OSError, ValueError):
            return
        for req in state.amendment_requests:
            if (
                req.node_id != node.id
                or req.status != "approved"
                or not req.applied
                or req.applied_file_digests
                or req.restored_from_empty_turn
                or not req.target_test_files
            ):
                continue
            files = [p.replace("\\", "/") for p in req.target_test_files]
            if any(
                p not in node.test_files
                or not self.layout.is_test(p)
                or is_test_infrastructure(p)
                or not (self.workspace_root / p).resolve().is_relative_to(self.workspace_root)
                for p in files
            ):
                continue
            resolved = next(
                (
                    i
                    for i, e in enumerate(events)
                    if e.event_type == "CONTRACT_AMENDMENT_RESOLVED"
                    and e.data.get("request_id") == req.request_id
                    and e.data.get("status") == "approved"
                ),
                None,
            )
            if resolved is None:
                continue
            started = next(
                (
                    i
                    for i in range(resolved + 1, len(events))
                    if events[i].event_type == "TESTER_STARTED" and events[i].node_id == node.id
                ),
                None,
            )
            if started is None:
                continue
            ended = next(
                (
                    i
                    for i in range(started + 1, len(events))
                    if events[i].node_id == node.id
                    and events[i].event_type in {"TESTER_FINISHED", "TESTER_STARTED", "NODE_FAILED"}
                ),
                None,
            )
            if ended is None or events[ended].event_type != "TESTER_FINISHED":
                continue
            steps = [
                e
                for e in events[started + 1 : ended]
                if e.event_type == "AGENT_STEP" and e.node_id == node.id and e.role == "tester"
            ]
            if (
                not steps
                or any(e.data.get("tools_called") != [] for e in steps)
                or events[ended].data.get("tool_traces") != []
            ):
                continue
            baseline = state.last_good_commit_sha or ""
            if any(
                self._run_git(["cat-file", "-e", f"{baseline}:{p}"]).returncode != 0
                or self._run_git(["diff", "--quiet", baseline, "--", p]).returncode != 0
                for p in files
            ):
                continue
            req.applied = False
            req.restored_from_empty_turn = True

    def _gate_verification_tools(self) -> list[str]:
        """Tools whose results the gate produces as evidence in this workspace."""
        gate = IntegrationGate(
            self.workspace_root, config=self.config.gate, venv_path=self.venv_path
        )
        return sorted(gate.verification_tools())

    def _plan_evidence_gaps(self, plan: ArchitectPlan, event_bus: EventBus) -> list[str]:
        """Criteria the gate cannot prove; project-declared tools they name are installed first."""
        gaps = unverifiable_criteria(plan.nodes, set(self._gate_verification_tools()))
        if gaps:
            texts = [c for node in plan.nodes for c in node.acceptance_criteria]
            if self._dependency_service().install_declared_tools(texts, event_bus=event_bus):
                gaps = unverifiable_criteria(plan.nodes, set(self._gate_verification_tools()))
        return gaps

    def _dependency_service(self) -> DependencyService:
        return DependencyService(
            self.workspace_root,
            gate_config=self.config.gate,
            venv_path=self.venv_path,
            auto_install_declared=self.config.auto_install_declared_deps,
            approval_callback=self.dependency_callback,
        )

    def _pause_for_dependency(
        self,
        state: ProjectState,
        node: TaskNode,
        req: DependencyRequest,
        event_bus: EventBus,
        state_path: Path,
        events_path: Path,
    ) -> PipelineResult:
        """Park the run until the user decides on an undeclared package (work is kept)."""
        advance(node, AwaitingHuman("dependency"))
        state.status = "waiting_for_approval"
        state.escalation_summary = (
            f"等待批准安装未声明的依赖「{req.package}」（{req.requested_by} 申请：{req.reason[:300]}）。"
            "批准后会安装并从暂停处继续；拒绝后 Agent 将改用其他方案。"
        )
        self._sync_cost_summary(state)
        state.save(state_path)
        event_bus.emit(
            "WAIT_FOR_APPROVAL",
            node_id=node.id,
            role=req.requested_by,
            summary=state.escalation_summary,
            data={"dependency_request": req.model_dump()},
        )
        return PipelineResult(
            status=state.status,
            state=state,
            state_path=str(state_path),
            events_path=str(events_path),
            completed_nodes=state.completed_node_ids(),
            message=state.escalation_summary,
        )

    def _preflight_environment(self, state: ProjectState, run_dir: Path) -> PipelineResult | None:
        """Validate the runner before the first planning/model call, preserving the workspace."""
        if self.config.read_only_audit or not self.config.gate.preflight_environment:
            return None
        events_path, state_path = run_dir / "events.jsonl", run_dir / "state.json"
        bus = self._explicit_event_bus or EventBus(run_id=state.run_id, events_path=events_path)
        # Missing tools the project itself declares are installed before anything runs.
        self._dependency_service().install_declared_tools(
            [
                state.goal,
                *(
                    t
                    for n in state.nodes.values()
                    if n.status != "completed"
                    for t in (n.description, *n.acceptance_criteria)
                ),
            ],
            event_bus=bus,
        )
        gate = IntegrationGate(
            self.workspace_root,
            config=self.config.gate,
            venv_path=self.venv_path,
            log_dir=run_dir / "tool_logs",
        )
        check = gate.preflight()
        bus.emit(
            "ENVIRONMENT_PREFLIGHT",
            summary="测试环境预检通过" if check.passed else "测试环境预检失败",
            data=check.model_dump(),
            log_path=check.log_path,
        )
        if check.passed:
            return None
        state.status = "escalated"
        state.escalation_summary = (
            "测试环境预检失败，尚未调用规划或编码模型。\n"
            + (check.output or check.error or "")[-1200:]
        )
        state.save(state_path)
        bus.emit(
            "PIPELINE_ESCALATED",
            summary=state.escalation_summary,
            data={"failure_origin": "environment"},
            log_path=check.log_path,
        )
        return PipelineResult(
            status=state.status,
            state=state,
            state_path=str(state_path),
            events_path=str(events_path),
            completed_nodes=state.completed_node_ids(),
            message=state.escalation_summary,
        )

    # === Core Execution State Machine ===

    def _execute(
        self,
        *,
        state: ProjectState,
        run_dir: Path,
        resumed: bool,
    ) -> PipelineResult:
        state_path = run_dir / "state.json"
        events_path = run_dir / "events.jsonl"
        tool_log_dir = run_dir / "tool_logs"
        tool_log_dir.mkdir(parents=True, exist_ok=True)

        event_bus = self._explicit_event_bus or EventBus(
            run_id=state.run_id, events_path=events_path
        )
        detach_cost = self._attach_cost_bridge(event_bus)

        try:
            if self.config.read_only_audit:
                return self._execute_audit(state, run_dir, event_bus, resumed=resumed)

            ctx = self._build_run_context(state=state, run_dir=run_dir, event_bus=event_bus)
            admin_exec = ctx.admin_exec
            baseline_sha = ctx.baseline_sha

            if resumed:
                event_bus.emit(
                    "PIPELINE_RESUMED",
                    summary=f"已恢复流水线「{state.run_id}」（当前状态：{localize_status_label(state.status)}）。",
                    data={"last_good_commit_sha": state.last_good_commit_sha},
                )
            else:
                event_bus.emit(
                    "PIPELINE_STARTED",
                    summary=f"启动多 Agent 流水线「{state.run_id}」：{state.goal[:140]}",
                    data={"baseline_commit_sha": baseline_sha},
                )
                event_bus.emit(
                    "CHECKPOINT_SAVED",
                    summary=f"已绑定本地 Git 基线检查点：{baseline_sha[:10]}",
                    data={"git_commit_sha": baseline_sha, "label": "baseline"},
                )

            state.save(state_path)

            replan_feedback = ""
            if state.replan_history:
                last_rp = state.replan_history[-1]
                replan_feedback = (
                    f"Replan #{last_rp.replan_index} after node '{last_rp.triggered_by_node_id}' "
                    f"({last_rp.breaker_reason}): {last_rp.evidence}"
                )

            while True:
                self._ensure_topology_selected(state, event_bus, state_path)
                # Phase A: Planning (skip if resuming with an already validated plan)
                need_plan = (not state.execution_order) or (state.status == "replanning")
                if need_plan:
                    plan_outcome = self._run_architect_and_validate(
                        state=state,
                        admin_exec=admin_exec,
                        event_bus=event_bus,
                        state_path=state_path,
                        replan_feedback=replan_feedback,
                    )
                    if plan_outcome is not None:
                        return plan_outcome

                # Phase B: Human Approval Gate (WAIT_FOR_APPROVAL)
                if self.config.require_plan_approval and not state.plan_approved:
                    decision = (
                        self.approval_callback(state)
                        if self.approval_callback is not None
                        else ApprovalDecision(decision="pending", note="Awaiting human approval.")
                    )
                    if decision.decision == "pending":
                        state.status = "waiting_for_approval"
                        self._sync_cost_summary(state)
                        state.save(state_path)
                        event_bus.emit(
                            "WAIT_FOR_APPROVAL",
                            summary="方案已通过校验，正在等待人工审批确认。",
                            data={
                                "plan_summary": state.plan_summary,
                                "execution_order": state.execution_order,
                            },
                        )
                        return PipelineResult(
                            status="waiting_for_approval",
                            state=state,
                            state_path=str(state_path),
                            events_path=str(events_path),
                            completed_nodes=state.completed_node_ids(),
                            message=decision.note or "等待方案审批。",
                        )
                    if decision.decision == "rejected":
                        event_bus.emit(
                            "APPROVAL_DECISION",
                            summary=f"方案已被 {decision.decided_by} 驳回：{decision.note}",
                            data=decision.model_dump(),
                        )
                        if state.replan_count < state.max_replans:
                            state.replan_count += 1
                            rollback_sha = state.last_good_commit_sha or baseline_sha
                            state.replan_history.append(
                                ReplanRecord(
                                    replan_index=state.replan_count,
                                    reason="人工审批环节驳回当前方案。",
                                    rollback_to_sha=rollback_sha,
                                    evidence=decision.note,
                                )
                            )
                            replan_feedback = (
                                f"Human reviewer rejected previous plan: {decision.note}"
                            )
                            state.status = "replanning"
                            state.save(state_path)
                            event_bus.emit(
                                "REPLAN_TRIGGERED",
                                summary=f"方案被驳回，触发第 {state.replan_count} 次重新规划。",
                                data={"note": decision.note},
                            )
                            continue
                        state.status = "aborted"
                        state.escalation_summary = f"方案被驳回且重规划次数已用尽：{decision.note}"
                        self._sync_cost_summary(state)
                        state.save(state_path)
                        event_bus.emit("PIPELINE_ABORTED", summary=state.escalation_summary)
                        return PipelineResult(
                            status="aborted",
                            state=state,
                            state_path=str(state_path),
                            events_path=str(events_path),
                            completed_nodes=state.completed_node_ids(),
                            message=state.escalation_summary,
                        )
                    # Approved!
                    state.plan_approved = True
                    event_bus.emit(
                        "APPROVAL_DECISION",
                        summary=f"方案已由 {decision.decided_by} 批准放行。",
                        data=decision.model_dump(),
                    )
                    state.save(state_path)

                # Phase C: Serial DAG Node Execution
                state.status = "running"
                state.save(state_path)

                triggered_replan = False
                for node_id in list(state.execution_order):
                    node = state.nodes[node_id]
                    if node.status == "completed":
                        continue

                    node_outcome, next_replan_feedback = self._execute_node(
                        state=state,
                        node=node,
                        admin_exec=admin_exec,
                        event_bus=event_bus,
                        state_path=state_path,
                        events_path=events_path,
                        tool_log_dir=tool_log_dir,
                    )
                    if node_outcome is not None:
                        return node_outcome
                    if next_replan_feedback is not None:
                        self._maybe_escalate_topology(
                            state,
                            event_bus,
                            state_path,
                            trigger="circuit_breaker_replan",
                            reason=next_replan_feedback,
                            node_id=node_id,
                        )
                        replan_feedback = next_replan_feedback
                        triggered_replan = True
                        break

                if triggered_replan:
                    continue

                # All nodes completed!
                state.current_node_id = None
                state.status = "completed"
                self._sync_cost_summary(state)
                state.save(state_path)
                event_bus.emit(
                    "PIPELINE_COMPLETED",
                    summary=(
                        f"全部 {len(state.completed_node_ids())} 个 DAG 任务节点已通过验收并落盘检查点"
                        f"（HEAD={state.last_good_commit_sha}）。"
                    ),
                    data={
                        "completed_nodes": state.completed_node_ids(),
                        "last_good_commit_sha": state.last_good_commit_sha,
                        "cost_summary": state.cost_summary,
                    },
                )
                return PipelineResult(
                    status="completed",
                    state=state,
                    state_path=str(state_path),
                    events_path=str(events_path),
                    completed_nodes=state.completed_node_ids(),
                    message="Pipeline completed successfully.",
                )
        finally:
            detach_cost()

    # === Topology Selection & Dynamic Escalation Helpers ===

    def _active_topology_profile(self, state: ProjectState | None) -> TopologyProfile | None:
        if state is None or state.active_tier is None:
            return None
        return TopologyProfile.for_tier(
            state.active_tier,
            assessment=state.difficulty_assessment,
        )

    def _ensure_topology_selected(
        self,
        state: ProjectState,
        event_bus: EventBus,
        state_path: Path,
    ) -> TopologyProfile | None:
        if self.config.topology_mode == "off":
            return self._active_topology_profile(state)
        if state.active_tier is not None:
            return self._active_topology_profile(state)
        if state.execution_order and state.status != "replanning":
            # Resuming an already-planned run: preserve its existing plan without re-triaging.
            return self._active_topology_profile(state)

        assessment = assess_task_difficulty(
            goal=state.goal,
            workspace_root=self.workspace_root,
            router=self.router,
            mode=self.config.topology_mode,
            enable_llm_triage=self.config.enable_triage_llm,
            layout=self.layout,
            project_memory_prompt=self.config.project_memory_prompt,
        )
        state.topology_mode = self.config.topology_mode
        state.difficulty_assessment = assessment
        state.active_tier = assessment.tier
        self._sync_cost_summary(state)
        state.save(state_path)
        event_bus.emit(
            "TOPOLOGY_SELECTED",
            summary=(
                f"难度分级完成：选定拓扑档位 {assessment.tier}"
                f"（安全下限={assessment.deterministic_floor}，原因：{assessment.rationale[:120]}）。"
            ),
            data=assessment.model_dump(),
        )
        return self._active_topology_profile(state)

    def _maybe_escalate_topology(
        self,
        state: ProjectState,
        event_bus: EventBus,
        state_path: Path,
        *,
        trigger: str,
        reason: str,
        node_id: str | None = None,
    ) -> TopologyProfile | None:
        rec = escalate_state_topology(
            state,
            trigger=trigger,
            reason=reason,
            node_id=node_id,
        )
        if rec is None:
            return self._active_topology_profile(state)
        state.save(state_path)
        event_bus.emit(
            "TOPOLOGY_ESCALATED",
            node_id=node_id,
            summary=f"运行时受阻自动升档：{rec.from_tier} ➔ {rec.to_tier}（触发源：{trigger}）。",
            data=rec.model_dump(),
        )
        return self._active_topology_profile(state)

    def _planning_budget_exceeded(
        self, profile: TopologyProfile | None
    ) -> tuple[bool, float, float]:
        tracker = self.router.cost_tracker
        if tracker is None or tracker.budget_usd is None or tracker.budget_usd <= 0:
            return False, 0.0, 0.0
        ratio = (
            profile.max_planning_budget_ratio
            if profile is not None
            else self.config.max_planning_budget_ratio
        )
        if ratio <= 0.0:
            return False, tracker.planning_cost_usd, 0.0
        cap = round(tracker.budget_usd * ratio, 6)
        spent = tracker.planning_cost_usd
        return spent >= cap, spent, cap

    def _try_apply_l0_direct_plan(
        self,
        *,
        state: ProjectState,
        event_bus: EventBus,
        state_path: Path,
    ) -> bool:
        if state.difficulty_assessment is None:
            return False
        plan = build_l0_single_node_plan(
            state.goal,
            state.difficulty_assessment,
            self.workspace_root,
        )
        if plan is None:
            return False
        completed_map = {
            nid: state.nodes[nid] for nid in state.completed_node_ids() if nid in state.nodes
        }
        dag_res = validate_task_dag(
            plan,
            workspace_root=self.workspace_root,
            existing_completed_nodes=completed_map,
        )
        if not dag_res.valid:
            return False
        gaps = self._plan_evidence_gaps(plan, event_bus)
        if gaps:
            return False
        if self.config.enforce_chinese_output:
            plan, _ = self._chinese_guard().ensure_chinese_plan(plan)
        alloc_items, alloc_text = self._build_plan_allocation(plan)
        event_bus.emit(
            "ARCHITECT_PLAN_CREATED",
            role="architect",
            summary=f"[L0 极速直通] 确定性生成单节点方案：{plan.summary[:100]}",
            data={
                "node_ids": [n.id for n in plan.nodes],
                "summary": plan.summary,
                "allocation": alloc_items,
                "allocation_text": alloc_text,
                "l0_direct": True,
                "worker_id": "station_architect",
            },
        )
        state.apply_plan(
            summary=plan.summary,
            nodes=[spec.to_task_node() for spec in plan.nodes],
            execution_order=dag_res.execution_order,
            keep_completed=True,
        )
        state.plan_approved = False
        self._sync_cost_summary(state)
        state.save(state_path)
        event_bus.emit(
            "DAG_VALIDATED",
            role="architect",
            summary=f"DAG 依赖校验通过：执行顺序={state.execution_order}",
            data={"execution_order": state.execution_order, "l0_direct": True},
        )
        return True

    # === Phase A: Architect Planning + Deterministic DAG Validation ===

    def _run_architect_and_validate(
        self,
        *,
        state: ProjectState,
        admin_exec: LocalExecutor,
        event_bus: EventBus,
        state_path: Path,
        replan_feedback: str,
    ) -> PipelineResult | None:
        profile = self._active_topology_profile(state)
        if profile is not None and profile.skip_architect and state.replan_count == 0:
            if self._try_apply_l0_direct_plan(
                state=state, event_bus=event_bus, state_path=state_path
            ):
                return None
            profile = self._maybe_escalate_topology(
                state,
                event_bus,
                state_path,
                trigger="l0_localization_ambiguous",
                reason="L0 无法唯一定位目标文件，自动升级至 L1 调用轻量规划。",
            )

        arch_steps = (
            min(self.config.architect_max_steps, profile.architect_max_steps)
            if (profile is not None and profile.architect_max_steps > 0)
            else self.config.architect_max_steps
        )
        arch_override = (
            select_fast_model_override(self.router, for_role="architect")
            if (profile is not None and profile.architect_prefer_fast_model)
            else None
        )
        planner = PlanningService(
            workspace_root=self.workspace_root,
            router=self.router,
            context_packer=self.context_packer,
            architect_max_steps=arch_steps,
            max_plan_validation_retries=self.config.max_plan_validation_retries,
            global_rules_prompt=self.config.global_rules_prompt,
            project_memory_prompt=self.config.project_memory_prompt,
            enforce_chinese_output=self.config.enforce_chinese_output,
            steering_callback=self.steering_callback,
            sync_cost_fn=self._sync_cost_summary,
            step_emitter_factory=self._make_step_emitter,
            verification_tools=self._gate_verification_tools(),
            evidence_check=self._plan_evidence_gaps,
            architect_model_override=arch_override,
        )
        res = planner.run_architect_and_validate(
            state=state,
            admin_exec=admin_exec,
            event_bus=event_bus,
            state_path=state_path,
            replan_feedback=replan_feedback,
        )
        if res is None and state.difficulty_assessment is not None:
            for node in state.nodes.values():
                if node.status == "completed":
                    continue
                tagged = annotate_plan_node_risk_metadata(
                    ArchitectPlan(
                        summary=state.plan_summary or state.goal,
                        nodes=[
                            # Project current node spec fields for tagging
                            self._node_to_spec_for_tagging(node)
                        ],
                    ),
                    state.difficulty_assessment,
                ).nodes[0]
                node.touches_public_api = tagged.touches_public_api
                node.risk_tagged = tagged.risk_tagged
            state.save(state_path)
        return res

    @staticmethod
    def _node_to_spec_for_tagging(node: TaskNode) -> Any:
        from agentic_swe.agents.architect import TaskNodeSpec

        return TaskNodeSpec(
            id=node.id,
            title=node.title,
            description=node.description,
            depends_on=list(node.depends_on),
            target_files=list(node.target_files),
            test_files=list(node.test_files),
            must_reuse=list(node.must_reuse),
            context_refs=node.context_refs,
            interface_contracts=list(node.interface_contracts),
            acceptance_criteria=list(node.acceptance_criteria),
            execution_notes=list(node.execution_notes),
            touches_public_api=node.touches_public_api,
            risk_tagged=node.risk_tagged,
        )

    def _commit_verified_checkpoint(
        self, admin: LocalExecutor, node: TaskNode, base_sha: str, report: IntegrationGateReport
    ) -> ToolResult:
        """Only publish the Git tree that produced the successful gate report."""
        manifest = workspace_manifest(self.workspace_root)
        tracked = self._run_git(["ls-files", "-z"])
        if (
            not report.passed
            or not report.git_commit_sha
            or not report.input_digest
            or report.input_digest != report.output_digest
            or manifest_digest(manifest) != report.output_digest
            or tracked.returncode
            or manifest.keys() - set(tracked.stdout.split("\0"))
        ):
            return ToolResult(
                ok=False,
                tool="git_squash_checkpoint",
                error="Verification inputs changed or are not tracked. Re-run verification.",
            )
        return admin.git_squash_checkpoint(
            base_sha=node.retry_checkpoint_base_sha or base_sha,
            message=f"checkpoint({node.id}): {node.title}",
            verified_head=report.git_commit_sha,
        )

    def _maybe_fast_track_l0_gate(self, run: _NodeRun) -> _PhaseResult:
        """Skip Tester only for a covered internal change with unchanged public signatures."""
        state = run.state
        node = run.node
        profile = self._active_topology_profile(state)
        if profile is None or not profile.skip_tester_on_covered_internal_fix:
            return None
        if node.touches_public_api or node.risk_tagged:
            return None
        if node.external_repair_validation or state.approved_amendment_files(node.id):
            return None
        has_existing_test = any(
            (self.workspace_root / tf.replace("\\", "/")).is_file() for tf in node.test_files
        )
        if not has_existing_test:
            return None

        before_sources: dict[str, str] = {}
        after_sources: dict[str, str] = {}
        for raw_tf in node.target_files:
            rel = raw_tf.replace("\\", "/")
            fpath = self.workspace_root / rel
            if fpath.is_file():
                try:
                    after_sources[rel] = fpath.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    return None
            cat = self._run_git(["show", f"{run.node_base_sha}:{rel}"])
            if cat.returncode == 0:
                before_sources[rel] = cat.stdout

        if has_public_signature_addition_or_change(
            before_sources=before_sources, after_sources=after_sources
        ):
            return None

        gate_report = self._run_gate_with_repairs(run)
        if gate_report.missing_test_files or (
            gate_report.passed and (gate_report.passed_test_count or 0) <= 0
        ):
            # Unrelated or skipped tests cannot justify skipping Tester.
            return None

        node.verification_evidence = gate_report.model_dump()
        if gate_report.passed:
            run.event_bus.emit(
                "INTEGRATION_GATE_PASSED",
                node_id=node.id,
                summary=(
                    f"[L0 直通门禁] 确定性门禁通过（通过既有测试 {gate_report.passed_test_count} 个，"
                    "纯内部修改无需额外唤醒 Tester）。"
                ),
                data={"checks": [c.name for c in gate_report.checks], "l0_fast_track": True},
            )
            ckpt_res = self._commit_verified_checkpoint(
                run.admin_exec, node, run.node_base_sha, gate_report
            )
            if not ckpt_res.ok:
                return (
                    self._stop_node_preserving_work(
                        state,
                        node,
                        run.state_path,
                        run.events_path,
                        run.event_bus,
                        reason=f"Git checkpoint commit failed: {ckpt_res.error}",
                        category="test_authoring",
                    ),
                    None,
                )
            ckpt_sha = str(ckpt_res.metadata["commit_sha"])
            state.record_checkpoint(
                git_commit_sha=ckpt_sha, label=f"node:{node.id}", node_id=node.id
            )
            advance(node, Checkpointed())
            node.retry_checkpoint_base_sha = None
            node.commit_sha = ckpt_sha
            node.verification_evidence["verified_commit_sha"] = ckpt_sha
            node.verification_evidence["l0_tester_skipped"] = True
            node.last_failure = None
            self._sync_cost_summary(state)
            state.save(run.state_path)
            run.event_bus.emit(
                "CHECKPOINT_SAVED",
                node_id=node.id,
                summary=f"已提交 L0 节点验证检查点：{ckpt_sha[:10]}",
                data={"git_commit_sha": ckpt_sha, "label": f"node:{node.id}"},
            )
            run.event_bus.emit(
                "NODE_COMPLETED",
                node_id=node.id,
                summary=f"任务节点「{node.id}」通过 L0 直通门禁完成验收。",
                data={"commit_sha": ckpt_sha, "rounds": run.round_num, "l0_tester_skipped": True},
            )
            return None

        run.event_bus.emit(
            "INTEGRATION_GATE_FAILED",
            node_id=node.id,
            summary=f"节点「{node.id}」L0 直通门禁未通过，反馈回核心开发修复。",
            data={
                "failed_checks": [c.name for c in gate_report.checks if not c.passed],
                "failed_test_count": gate_report.failed_test_count,
            },
        )
        advance(node, FastTrackGateFailed())
        raw_err = gate_feedback(gate_report)
        node.last_tester_summary = "验证未通过：" + raw_err[:600]
        terminal, replan_fb = self._handle_round_failure(
            state=state,
            node=node,
            breaker=run.breaker,
            admin_exec=run.admin_exec,
            event_bus=run.event_bus,
            state_path=run.state_path,
            events_path=run.events_path,
            node_base_sha=run.node_base_sha,
            round_num=run.round_num,
            source="integration_gate",
            raw_error=raw_err,
            diff_hash=manifest_digest(workspace_manifest(self.workspace_root)),
            failed_count=gate_report.failed_test_count,
            preserve_work=self._only_static_checks_failed(gate_report),
        )
        if terminal is not None or replan_fb is not None:
            return terminal, replan_fb
        return _NEXT_ROUND

    def _run_api_coder_turn(
        self,
        *,
        node: TaskNode,
        coder_executor: LocalExecutor,
        coder_context: Any,
        round_num: int,
        current_src_diff: str,
        failure_feedback: str,
        amendment_notes: str,
        event_bus: EventBus,
        coder_worker_id: str | None,
        coder_model_override: str | None,
    ) -> AgentRunResult:
        event_bus.emit(
            "CODER_STARTED",
            node_id=node.id,
            role="coder",
            summary=f"核心开发第 {round_num} 轮开始编码：{node.target_files}",
            data={
                "worker_id": coder_worker_id or "station_coder",
                "model_alias": coder_model_override,
                "cli_mode": False,
            },
        )

        coder = CoderAgent(
            router=self.router,
            executor=coder_executor,
            max_steps=self.config.coder_max_steps,
            global_rules_prompt=self.config.global_rules_prompt,
            model_override=coder_model_override,
        )
        return coder.implement(
            node=node,
            context_packet=coder_context,
            round_num=round_num,
            git_diff=current_src_diff,
            failure_feedback=failure_feedback,
            amendment_notes=amendment_notes,
            steering_callback=self.steering_callback,
            step_callback=self._make_step_emitter(
                event_bus,
                role="coder",
                worker_id=coder_worker_id or "station_coder",
                node_id=node.id,
            ),
        )

    def _run_vip_cli_chain(
        self,
        *,
        state: ProjectState,
        node: TaskNode,
        coder_executor: LocalExecutor,
        coder_context: Any,
        admin_exec: LocalExecutor,
        event_bus: EventBus,
        state_path: Path,
        events_path: Path,
        node_base_sha: str,
        turn_base_sha: str,
        round_num: int,
        current_src_diff: str,
        failure_feedback: str,
        amendment_notes: str,
        coder_worker_id: str | None,
        coder_model_override: str | None,
        preferred_cli_seat_id: str | None,
        has_api_fallback: bool,
        deadline: float | None = None,
    ) -> tuple[CLITurnResult | None, PipelineResult | None]:
        """Try VIP CLI seats in order; ``deadline`` (monotonic) caps every seat's hard limit."""
        if self.cli_worker_manager is None:
            return None, None
        cli_candidates = self.cli_worker_manager.get_candidate_seats(
            preferred_seat_id=preferred_cli_seat_id
        )
        if not cli_candidates:
            return None, None

        cli_prompt = self.cli_worker_manager.build_coding_prompt(
            goal=state.goal,
            node_id=node.id,
            node_title=node.title,
            node_description=node.description,
            target_files=node.target_files,
            test_files=node.test_files,
            acceptance_criteria=node.acceptance_criteria,
            context_text=coder_context.render_prompt_block(),
            round_num=round_num,
            git_diff=current_src_diff,
            failure_feedback=failure_feedback,
            amendment_notes=amendment_notes,
            global_rules_prompt=self.config.global_rules_prompt,
        )

        def _check_aborted() -> bool:
            if self.steering_callback is None:
                return False
            sig = self.steering_callback(round_num)
            return sig is not None and sig.action == "abort"

        for idx, seat in enumerate(cli_candidates):
            if self.steering_callback is not None:
                sig = self.steering_callback(round_num)
                if sig is not None and sig.action in ("pause", "abort"):
                    return None, self._abort_or_escalate_node(
                        state=state,
                        node=node,
                        admin_exec=admin_exec,
                        event_bus=event_bus,
                        state_path=state_path,
                        events_path=events_path,
                        rollback_sha=node_base_sha,
                        role="coder",
                        agent_status="paused" if sig.action == "pause" else "aborted",
                        reason=sig.hint or f"Operator {sig.action} before CLI turn.",
                    )

            if self.router.cost_tracker is not None:
                try:
                    self.router.cost_tracker.check_budget()
                except BudgetExceededError as exc:
                    return None, self._abort_or_escalate_node(
                        state=state,
                        node=node,
                        admin_exec=admin_exec,
                        event_bus=event_bus,
                        state_path=state_path,
                        events_path=events_path,
                        rollback_sha=node_base_sha,
                        role="coder",
                        agent_status="budget_exceeded",
                        reason=str(exc),
                    )
            seat_id = seat["seat_id"]
            seat_title = seat["title"]
            # Rounded: (start + budget) - now can exceed the budget by float error when the
            # clock reading is large.
            turn_limit = None if deadline is None else round(deadline - active_clock(), 3)
            if turn_limit is not None and turn_limit < _MIN_CLI_TURN_SEC:
                # Not enough node/phase time left for a CLI session; don't start one only
                # to have it killed. The API coder (if any) or the phase timer takes over.
                if has_api_fallback:
                    event_bus.emit(
                        "WORKER_FAILOVER",
                        node_id=node.id,
                        role="coder",
                        summary=(
                            f"剩余编码时间约 {max(0, int(turn_limit))} 秒，不足以启动会员 CLI，"
                            f"直接交由 {coder_model_override or 'API Coder'}。"
                        ),
                        data={
                            "from_worker_id": seat_id,
                            "to_worker_id": coder_worker_id or "station_coder",
                            "failure_kind": "insufficient_time",
                            "remaining_sec": round(max(0.0, turn_limit), 1),
                        },
                    )
                return None, None
            event_bus.emit(
                "CODER_STARTED",
                node_id=node.id,
                role="coder",
                summary=f"会员 CLI [{seat_title}] 第 {round_num} 轮开始编码：{node.target_files}",
                data={
                    "worker_id": seat_id,
                    "model_alias": seat_title,
                    "cli_mode": True,
                    "provider_name": seat.get("provider_name", ""),
                },
            )
            outcome = self.cli_worker_manager.execute_coding_turn(
                seat_id=seat_id,
                worktree_path=self.workspace_root,
                node_id=node.id,
                prompt=cli_prompt,
                abort_check=_check_aborted,
                hard_timeout_sec=turn_limit,
            )
            if outcome.ok:
                # Guard against silent no-op CLI turns (e.g. CLI exits 0 after printing text without editing src/).
                # Check ONLY permitted paths here so Layer-4 audit still detects & reports forbidden test edits.
                diff_paths = (
                    list(node.target_files) if node.target_files else list(self.layout.source_roots)
                )
                turn_diff = coder_executor.git_diff(
                    base_ref=turn_base_sha,
                    paths=diff_paths,
                    include_untracked=True,
                )
                if not turn_diff.ok or turn_diff.metadata.get("has_diff"):
                    return outcome, None
                raw_hint = (
                    outcome.summary or outcome.stdout_excerpt or outcome.stderr_excerpt
                ).strip()
                empty_reason = (
                    f"{seat_title} 返回成功但未对允许目录 {diff_paths} 产生任何代码改动"
                    + (f"（摘要: {raw_hint[:140]}）" if raw_hint else "")
                )
                cd_until = self.cli_worker_manager.mark_empty_diff_failure(
                    seat_id=seat_id,
                    node_id=node.id,
                    duration_ms=outcome.duration_ms,
                    detail=empty_reason,
                    cooldown_sec=120,
                )
                outcome = outcome.model_copy(
                    update={
                        "ok": False,
                        "failure_kind": "empty_diff",
                        "error": empty_reason,
                        "cooldown_applied_sec": 120,
                        "cooldown_until": cd_until,
                    }
                )

            if outcome.failure_kind in ("timeout", "idle_timeout"):
                kept = self._usable_partial_cli_work(coder_executor, node, turn_base_sha)
                if kept:
                    # Minutes of CLI work are worth more than a restart from scratch: keep the
                    # syntax-valid in-scope edits and let Tester + gate judge them as usual.
                    event_bus.emit(
                        "CLI_PARTIAL_WORK_KEPT",
                        node_id=node.id,
                        role="coder",
                        summary=(
                            f"{seat_title} 超时停止，已保留其在允许范围内、语法有效的改动"
                            f"（{len(kept)} 个文件），交由质量测试验证。"
                        ),
                        data={
                            "worker_id": seat_id,
                            "title": seat_title,
                            "failure_kind": outcome.failure_kind,
                            "files": kept,
                            "cooldown_sec": outcome.cooldown_applied_sec,
                            "cooldown_until": outcome.cooldown_until,
                            "duration_ms": outcome.duration_ms,
                        },
                    )
                    return outcome.model_copy(
                        update={
                            "ok": True,
                            "summary": (
                                f"[{seat_title} 超时，保留部分改动：{', '.join(kept)}] "
                                + (outcome.summary or "")
                            ).strip(),
                        }
                    ), None

            # Layer 3: Atomically discard any partial dirty edits made by failed CLI
            coder_executor.git_rollback(turn_base_sha)

            if outcome.failure_kind == "aborted":
                return None, self._abort_or_escalate_node(
                    state=state,
                    node=node,
                    admin_exec=admin_exec,
                    event_bus=event_bus,
                    state_path=state_path,
                    events_path=events_path,
                    rollback_sha=node_base_sha,
                    role="coder",
                    agent_status="aborted",
                    reason=outcome.error or "Operator aborted during CLI turn.",
                )

            event_bus.emit(
                "CLI_WORKER_COOLDOWN",
                node_id=node.id,
                role="coder",
                summary=(f"{seat_title} 触发保护冷却 ({outcome.failure_kind}): {outcome.error}"),
                data={
                    "worker_id": seat_id,
                    "title": seat_title,
                    "failure_kind": outcome.failure_kind,
                    "cooldown_sec": outcome.cooldown_applied_sec,
                    "cooldown_until": outcome.cooldown_until,
                    "reason": outcome.error,
                },
            )
            next_seat = cli_candidates[idx + 1] if (idx + 1) < len(cli_candidates) else None
            if next_seat is not None or has_api_fallback:
                to_wid = (
                    next_seat["seat_id"]
                    if next_seat is not None
                    else (coder_worker_id or "station_coder")
                )
                to_label = (
                    next_seat["title"]
                    if next_seat is not None
                    else (coder_model_override or "API Coder")
                )
                event_bus.emit(
                    "WORKER_FAILOVER",
                    node_id=node.id,
                    role="coder",
                    summary=(f"零卡死自动接力: {seat_title} → {to_label} (Worktree 已原子回滚)"),
                    data={
                        "from_worker_id": seat_id,
                        "to_worker_id": to_wid,
                        "to_label": to_label,
                        "failure_kind": outcome.failure_kind,
                        "reason": outcome.error,
                    },
                )
        return None, None

    # === Phase C: Single DAG Node Micro-Loop (Coder <-> Tester + Gate + Breaker) ===

    def _execute_node(
        self,
        *,
        state: ProjectState,
        node: TaskNode,
        admin_exec: LocalExecutor,
        event_bus: EventBus,
        state_path: Path,
        events_path: Path,
        tool_log_dir: Path,
        coder_model_override: str | None = None,
        tester_model_override: str | None = None,
        coder_worker_id: str | None = None,
        tester_worker_id: str | None = None,
        preferred_cli_seat_id: str | None = None,
    ) -> tuple[PipelineResult | None, str | None]:
        """Run bounded Coder <-> Tester loop for a single node.

        Returns `(terminal_result, replan_feedback)`:
        - `(None, None)` -> node completed cleanly and checkpoint committed
        - `(None, feedback_str)` -> breaker tripped, rolled back, and REPLAN triggered
        - `(PipelineResult, None)` -> pipeline paused, waiting_for_approval, aborted, or escalated
        """
        node_base_sha = self._execution_base(state, admin_exec)
        state.current_node_id = node.id
        advance(node, Started())
        state.save(state_path)

        event_bus.emit(
            "NODE_STARTED",
            node_id=node.id,
            summary=f"开始执行任务节点「{node.id}」：{node.title}",
            data={
                "target_files": node.target_files,
                "test_files": node.test_files,
                "base_sha": node_base_sha,
            },
        )
        self._dependency_service().install_declared_tools(
            [node.title, node.description, *node.acceptance_criteria],
            event_bus=event_bus,
            node_id=node.id,
        )

        for req in state.amendment_requests:
            if req.node_id == node.id and req.restored_from_empty_turn and not req.applied:
                event_bus.emit(
                    "AMENDMENT_RESTORED",
                    node_id=node.id,
                    role="tester",
                    summary="已根据历史记录恢复未实际执行的测试修订批准。",
                    data={"request_id": req.request_id, "target_test_files": req.target_test_files},
                )

        breaker = LoopCircuitBreaker(
            CircuitBreakerConfig(
                max_fix_rounds=self.config.max_fix_rounds,
                max_consecutive_same_error=self.config.max_consecutive_same_error,
                oscillation_window=self.config.oscillation_window,
                max_no_progress_rounds=self.config.max_no_progress_rounds,
                max_node_duration_sec=self.config.max_node_duration_sec,
            ),
            clock_fn=active_clock,  # time spent waiting for a human never counts
        )
        if (
            node.retry_active
            and not node.external_repair_validation
            and node.last_failure is not None
            and node.last_failure.fingerprint_id
        ):
            # A soft restart that hits the very same failure again should stop early.
            breaker.carry_over_failure(node.last_failure.fingerprint_id, node.last_failure.category)
        gate = IntegrationGate(
            self.workspace_root,
            config=self.config.gate,
            log_dir=tool_log_dir,
            venv_path=self.venv_path,
            baseline_sha=state.last_good_commit_sha or node_base_sha,
        )
        py_env = self._pythonpath_env()

        amendment_notes_for_coder = ""
        amendment_notes_for_tester = ""
        # Restore any already-resolved amendment notes when resuming
        for req in state.amendment_requests:
            if req.node_id == node.id and req.status == "approved":
                note_line = (
                    f"- Approved amendment `{req.request_id}` for {req.target_test_files}: "
                    f"{req.proposed_change} (note: {req.decision_note})\n"
                )
                if not req.applied:
                    amendment_notes_for_tester += note_line
                amendment_notes_for_coder += note_line
            elif req.node_id == node.id and req.status == "rejected":
                amendment_notes_for_coder += (
                    f"- Rejected amendment `{req.request_id}`: {req.decision_note}\n"
                )
        dep_notes = dependency_notes(state, node.id)
        amendment_notes_for_coder += dep_notes
        amendment_notes_for_tester += dep_notes

        run = _NodeRun(
            state=state,
            node=node,
            admin_exec=admin_exec,
            event_bus=event_bus,
            state_path=state_path,
            events_path=events_path,
            tool_log_dir=tool_log_dir,
            node_base_sha=node_base_sha,
            breaker=breaker,
            gate=gate,
            py_env=py_env,
            coder_model_override=coder_model_override,
            tester_model_override=tester_model_override,
            coder_worker_id=coder_worker_id,
            tester_worker_id=tester_worker_id,
            preferred_cli_seat_id=preferred_cli_seat_id,
            round_num=node.fix_rounds,
            amendment_notes_for_coder=amendment_notes_for_coder,
            amendment_notes_for_tester=amendment_notes_for_tester,
        )
        if node.resume_stage == "critic" and not node.external_repair_validation:
            terminal, feedback, done = self._resume_delivery_review(
                state=state,
                node=node,
                breaker=breaker,
                admin_exec=admin_exec,
                event_bus=event_bus,
                state_path=state_path,
                events_path=events_path,
                node_base_sha=node_base_sha,
            )
            if terminal is not None or feedback is not None or done:
                return terminal, feedback
        while True:
            run.round_num += 1
            node.fix_rounds = run.round_num
            if node.next_role != "tester":
                coder_outcome = self._coder_phase(run)
                if coder_outcome == _NEXT_ROUND:
                    continue
                if coder_outcome is not None:
                    return coder_outcome
                l0_outcome = self._maybe_fast_track_l0_gate(run)
                if l0_outcome == _NEXT_ROUND:
                    continue
                if l0_outcome is not None:
                    return l0_outcome
                if node.status == "completed":
                    return None, None
            turn = self._tester_phase(run)
            if turn == _NEXT_ROUND:
                continue
            if not isinstance(turn, _TesterTurn):
                if turn is None:  # pragma: no cover - the Tester phase always decides
                    raise RuntimeError("Tester phase returned no outcome.")
                return turn
            verify_outcome = self._verify_phase(run, turn)
            if verify_outcome == _NEXT_ROUND:
                continue
            if verify_outcome is not None:
                return verify_outcome

    def _dispatch_coder_turn(
        self,
        run: _NodeRun,
        *,
        coder_executor: LocalExecutor,
        coder_context: Any,
        current_src_diff: str,
        failure_feedback: str,
    ) -> _CoderDispatch | tuple[PipelineResult | None, str | None]:
        """Route one Coder turn by priority (CLI-first or API-first) with zero-stall failover."""
        state = run.state
        node = run.node
        admin_exec = run.admin_exec
        event_bus = run.event_bus
        state_path = run.state_path
        events_path = run.events_path
        node_base_sha = run.node_base_sha
        round_num = run.round_num
        coder_model_override = run.coder_model_override
        coder_worker_id = run.coder_worker_id
        preferred_cli_seat_id = run.preferred_cli_seat_id
        coder_res = None
        cli_outcome: CLITurnResult | None = None
        active_coder_wid = coder_worker_id or "station_coder"
        active_coder_model = coder_model_override

        head_proc = self._run_git(["rev-parse", "HEAD"])
        turn_base_sha = (
            head_proc.stdout.strip()
            if head_proc.returncode == 0 and head_proc.stdout.strip()
            else node_base_sha
        )
        routing_mode = (
            self.cli_worker_manager.get_routing_mode()
            if self.cli_worker_manager is not None
            else "api_first"
        )
        coder_started = active_clock()
        # A CLI session may use at most what is left of the coder phase and of the node.
        cli_deadline = coder_started + min(
            self.config.max_coder_phase_sec,
            max(0.0, self.config.max_node_duration_sec - run.breaker.elapsed_sec),
        )

        # 5-Layer Zero-Stall Dispatch respecting user-selected routing priority:
        # - cli_first: VIP CLIs -> backup VIP CLIs -> API CoderAgent
        # - api_first: API CoderAgent -> (on provider failure) backup VIP CLIs
        if routing_mode == "cli_first" and self.cli_worker_manager is not None:
            cli_outcome, cli_term = self._run_vip_cli_chain(
                state=state,
                node=node,
                coder_executor=coder_executor,
                coder_context=coder_context,
                admin_exec=admin_exec,
                event_bus=event_bus,
                state_path=state_path,
                events_path=events_path,
                node_base_sha=node_base_sha,
                turn_base_sha=turn_base_sha,
                round_num=round_num,
                current_src_diff=current_src_diff,
                failure_feedback=failure_feedback,
                amendment_notes=run.amendment_notes_for_coder,
                coder_worker_id=coder_worker_id,
                coder_model_override=coder_model_override,
                preferred_cli_seat_id=preferred_cli_seat_id,
                has_api_fallback=True,
                deadline=cli_deadline,
            )
            if cli_term is not None:
                return cli_term, None
            if cli_outcome is not None:
                active_coder_wid = cli_outcome.seat_id
                active_coder_model = cli_outcome.title
            else:
                coder_res = self._run_api_coder_turn(
                    node=node,
                    coder_executor=coder_executor,
                    coder_context=coder_context,
                    round_num=round_num,
                    current_src_diff=current_src_diff,
                    failure_feedback=failure_feedback,
                    amendment_notes=run.amendment_notes_for_coder,
                    event_bus=event_bus,
                    coder_worker_id=coder_worker_id,
                    coder_model_override=coder_model_override,
                )
        else:
            coder_res = self._run_api_coder_turn(
                node=node,
                coder_executor=coder_executor,
                coder_context=coder_context,
                round_num=round_num,
                current_src_diff=current_src_diff,
                failure_feedback=failure_feedback,
                amendment_notes=run.amendment_notes_for_coder,
                event_bus=event_bus,
                coder_worker_id=coder_worker_id,
                coder_model_override=coder_model_override,
            )
            if self.cli_worker_manager is not None and coder_res.status not in (
                "completed",
                "paused",
                "aborted",
                "budget_exceeded",
            ):
                backup_clis = self.cli_worker_manager.get_candidate_seats(
                    preferred_seat_id=preferred_cli_seat_id
                )
                if backup_clis:
                    coder_executor.git_rollback(turn_base_sha)
                    event_bus.emit(
                        "WORKER_FAILOVER",
                        node_id=node.id,
                        role="coder",
                        summary=(
                            f"API 编码异常 ({coder_res.status})，零卡死接力至会员 CLI: "
                            f"{backup_clis[0]['title']}"
                        ),
                        data={
                            "from_worker_id": coder_worker_id or "station_coder",
                            "to_worker_id": backup_clis[0]["seat_id"],
                            "to_label": backup_clis[0]["title"],
                            "failure_kind": coder_res.status,
                            "reason": coder_res.error or coder_res.status,
                        },
                    )
                    cli_outcome, cli_term = self._run_vip_cli_chain(
                        state=state,
                        node=node,
                        coder_executor=coder_executor,
                        coder_context=coder_context,
                        admin_exec=admin_exec,
                        event_bus=event_bus,
                        state_path=state_path,
                        events_path=events_path,
                        node_base_sha=node_base_sha,
                        turn_base_sha=turn_base_sha,
                        round_num=round_num,
                        current_src_diff=current_src_diff,
                        failure_feedback=failure_feedback,
                        amendment_notes=run.amendment_notes_for_coder,
                        coder_worker_id=coder_worker_id,
                        coder_model_override=coder_model_override,
                        preferred_cli_seat_id=preferred_cli_seat_id,
                        has_api_fallback=False,
                        deadline=cli_deadline,
                    )
                    if cli_term is not None:
                        return cli_term, None
                    if cli_outcome is not None:
                        active_coder_wid = cli_outcome.seat_id
                        active_coder_model = cli_outcome.title
                        coder_res = None
        return _CoderDispatch(
            coder_res=coder_res,
            cli_outcome=cli_outcome,
            active_coder_wid=active_coder_wid,
            active_coder_model=active_coder_model,
            coder_started=coder_started,
        )

    def _coder_phase(self, run: _NodeRun) -> _PhaseResult:
        """One Coder turn (CLI or API), audit, WIP snapshot and Coder-raised amendments."""
        state = run.state
        node = run.node
        admin_exec = run.admin_exec
        event_bus = run.event_bus
        state_path = run.state_path
        events_path = run.events_path
        tool_log_dir = run.tool_log_dir
        node_base_sha = run.node_base_sha
        breaker = run.breaker
        py_env = run.py_env
        round_num = run.round_num
        advance(node, CoderTurnStarted())
        state.save(state_path)
        timing_stop = self._check_node_timing(
            state,
            node,
            state_path,
            events_path,
            event_bus,
            breaker,
            phase="coder",
            elapsed_sec=0.0,
            phase_limit=self.config.max_coder_phase_sec,
        )
        if timing_stop is not None:
            return timing_stop, None
        # ------------------------------------------------------------------
        # 1. CODER TURN (write-locked to src/ + node.target_files)
        # ------------------------------------------------------------------
        last_error_text = node.last_failure.raw_excerpt if node.last_failure else ""
        coder_context = self.context_packer.pack_for_node(
            role="coder",
            node=node,
            error_query=last_error_text or None,
            budget_chars=self.config.coder_context_budget_chars,
        )
        event_bus.emit(
            "CONTEXT_PACKED",
            node_id=node.id,
            role="coder",
            summary=(
                f"已为核心开发打包 {len(coder_context.slices)} 段精准上下文切片"
                f"（共 {coder_context.total_chars} 字符）。"
            ),
            data={
                "slice_refs": [f"{s.kind}:{s.ref_id}" for s in coder_context.slices],
                "unresolved": coder_context.unresolved_refs,
            },
        )

        coder_executor = self._make_role_executor(
            policy=ExecutorPolicy.for_role(
                "coder",
                target_files=node.target_files,
                shell_timeout_sec=self.config.shell_timeout_sec,
                shell_allowlist_mode=self.config.shell_allowlist_mode,
            ),
            tool_log_dir=tool_log_dir,
            extra_env=py_env,
        )
        current_src_diff = ""
        if round_num > 1:
            diff_res = coder_executor.git_diff(
                base_ref=node_base_sha, paths=list(self.layout.source_roots)
            )
            if diff_res.ok:
                current_src_diff = diff_res.output

        failure_feedback = ""
        if node.last_failure is not None:
            failure_feedback = (
                f"Source: {node.last_failure.source}\n"
                f"Fingerprint: {node.last_failure.fingerprint_id or 'N/A'} "
                f"({node.last_failure.category})\n"
                f"Summary: {node.last_failure.summary}\n"
                f"Details:\n{node.last_failure.raw_excerpt}"
            )

        dispatch = self._dispatch_coder_turn(
            run,
            coder_executor=coder_executor,
            coder_context=coder_context,
            current_src_diff=current_src_diff,
            failure_feedback=failure_feedback,
        )
        if not isinstance(dispatch, _CoderDispatch):
            return dispatch
        coder_res, cli_outcome = dispatch.coder_res, dispatch.cli_outcome
        active_coder_wid = dispatch.active_coder_wid
        active_coder_model = dispatch.active_coder_model
        coder_started = dispatch.coder_started

        # Layer 4: Deterministic post-Coder file audit (catches any bypass outside src/ or target_files)
        coder_audit = coder_executor.git_audit_changed_files(enforce_restore_forbidden=True)
        out_of_scope_blocked = bool(
            coder_res is not None
            and any(
                not t.ok and "outside node target_files" in (t.error or "")
                for t in coder_res.tool_traces
            )
        )
        if not coder_audit.ok and coder_audit.metadata.get("violations"):
            event_bus.emit(
                "AUDIT_VIOLATION",
                node_id=node.id,
                role="coder",
                summary=coder_audit.error or "核心开发尝试修改越权文件，已自动拦截还原。",
                data=coder_audit.metadata,
            )
            violated = [str(v) for v in (coder_audit.metadata.get("violations") or [])]
            if any(
                self.layout.is_source(v.replace("\\", "/"))
                and v.replace("\\", "/") not in node.target_files
                for v in violated
            ):
                out_of_scope_blocked = True
        if out_of_scope_blocked:
            self._maybe_escalate_topology(
                state,
                event_bus,
                state_path,
                trigger="out_of_scope_file_touch",
                reason=f"Coder attempted edit outside node target_files ({node.target_files}).",
                node_id=node.id,
            )

        if coder_res is not None and coder_res.status in (
            "budget_exceeded",
            "paused",
            "aborted",
            "llm_error",
        ):
            return (
                self._abort_or_escalate_node(
                    state=state,
                    node=node,
                    admin_exec=admin_exec,
                    event_bus=event_bus,
                    state_path=state_path,
                    events_path=events_path,
                    rollback_sha=node_base_sha,
                    role="coder",
                    agent_status=coder_res.status,
                    reason=coder_res.error or f"Coder exited with {coder_res.status}.",
                ),
                None,
            )

        # Commit Coder's permitted edits as a WIP snapshot so Tester's audit preserves src/
        coder_wip = coder_executor.git_snapshot(f"[wip] {node.id} r{round_num} coder")
        if not coder_wip.ok:
            return (
                self._abort_or_escalate_node(
                    state=state,
                    node=node,
                    admin_exec=admin_exec,
                    event_bus=event_bus,
                    state_path=state_path,
                    events_path=events_path,
                    rollback_sha=node_base_sha,
                    role="coder",
                    agent_status="budget_exceeded",
                    reason=f"Git WIP snapshot failed after Coder turn: {coder_wip.error}",
                ),
                None,
            )

        if cli_outcome is not None or (coder_res is not None and coder_res.status == "completed"):
            advance(node, CoderTurnFinished(produced_work=True))
            state.save(state_path)
        timing_stop = self._check_node_timing(
            state,
            node,
            state_path,
            events_path,
            event_bus,
            breaker,
            phase="coder",
            elapsed_sec=active_clock() - coder_started,
            phase_limit=self.config.max_coder_phase_sec,
        )
        if timing_stop is not None:
            return timing_stop, None

        coder_report = (
            coder_res.parsed
            if (coder_res is not None and isinstance(coder_res.parsed, CoderReport))
            else None
        )
        if cli_outcome is not None:
            node.last_coder_summary = cli_outcome.summary[:400]
            finished_status = "completed"
            finished_steps = 1
            finished_tools = 1
            finished_tokens = (
                {
                    "input": cli_outcome.input_tokens,
                    "output": cli_outcome.output_tokens,
                    "cache": cli_outcome.cache_tokens,
                }
                if (
                    cli_outcome.input_tokens
                    or cli_outcome.output_tokens
                    or cli_outcome.cache_tokens
                )
                else None
            )
        else:
            assert coder_res is not None
            node.last_coder_summary = (
                coder_report.summary if coder_report is not None else coder_res.content[:400]
            )
            finished_status = coder_res.status
            finished_steps = coder_res.steps
            finished_tools = coder_res.tool_calls_count
            finished_tokens = None

        coder_reasoning_preview = (
            "\n\n".join(coder_res.reasoning_trace[-3:])[:2000] if coder_res is not None else ""
        )
        if self.config.enforce_chinese_output:
            localized_coder = self._chinese_guard().ensure_chinese_fields(
                {
                    "summary": node.last_coder_summary,
                    "reasoning": coder_reasoning_preview,
                },
                node_id=node.id,
            )
            node.last_coder_summary = localized_coder.get("summary", node.last_coder_summary)
            coder_reasoning_preview = localized_coder.get("reasoning", coder_reasoning_preview)

        event_bus.emit(
            "CODER_FINISHED",
            node_id=node.id,
            role="coder",
            summary=(
                f"核心开发第 {round_num} 轮完成（{localize_status_label(finished_status)}）："
                f"{node.last_coder_summary[:120]}"
            ),
            tokens=finished_tokens,
            data={
                "status": finished_status,
                "steps": finished_steps,
                "tool_calls": finished_tools,
                "worker_id": active_coder_wid,
                "model_alias": active_coder_model,
                "cli_mode": cli_outcome is not None,
                "output_summary": node.last_coder_summary,
                "modified_files": (
                    list(coder_report.modified_files)
                    if coder_report is not None
                    else list(coder_audit.metadata.get("changed") or [])
                ),
                "reasoning_preview": coder_reasoning_preview,
                "tool_traces": (
                    [t.model_dump() for t in coder_res.tool_traces[-10:]]
                    if coder_res is not None
                    else []
                ),
            },
        )

        # Both coding and testing workers use the same reviewed amendment protocol.
        if coder_report is not None and coder_report.amendment_request is not None:
            amend_req = coder_report.amendment_request.to_request(node.id)
            arbitration_started = active_clock()
            pending = self._resolve_contract_amendment(
                amend_req,
                state=state,
                node=node,
                event_bus=event_bus,
                state_path=state_path,
                events_path=events_path,
            )
            if pending is not None:
                return pending, None
            arbitration_elapsed = active_clock() - arbitration_started
            if (
                amend_req.status == "approved"
                and arbitration_elapsed > self.config.max_arbitration_phase_sec
            ):
                run.deferred_arbitration_sec = arbitration_elapsed
            elif amend_req.status != "approved":
                timing_stop = self._check_node_timing(
                    state,
                    node,
                    state_path,
                    events_path,
                    event_bus,
                    breaker,
                    phase="arbitration",
                    elapsed_sec=arbitration_elapsed,
                    phase_limit=self.config.max_arbitration_phase_sec,
                )
                if timing_stop is not None:
                    return timing_stop, None
            note = (
                f"- {amend_req.status}: {amend_req.proposed_change} ({amend_req.decision_note})\n"
            )
            run.amendment_notes_for_tester += note
            run.amendment_notes_for_coder += note

        # A new third-party package is the user's call (declared ones install automatically).
        if coder_report is not None and coder_report.dependency_request is not None:
            draft = coder_report.dependency_request
            dep = self._dependency_service().request(
                state,
                node,
                package=draft.package,
                reason=draft.reason,
                purpose=draft.purpose,
                requested_by="coder",
                event_bus=event_bus,
            )
            if dep.status == "pending":
                # The Coder's edits stand; Tester verifies once the user decides.
                return self._pause_for_dependency(
                    state, node, dep, event_bus, state_path, events_path
                ), None
            if dep.status == "installed" and dep.purpose == "runtime" and dep.declared_in_project:
                # The orchestrator edited pyproject.toml; record it so role audits keep it.
                run.admin_exec.git_snapshot(f"[wip] {node.id} dependency {dep.package}")
            note = dependency_notes(state, node.id)
            run.amendment_notes_for_coder += note
            run.amendment_notes_for_tester += note

        # If Coder failed before producing valid output (e.g. max_steps / validation_failed)
        if coder_res is not None and coder_res.status != "completed":
            raw_err = coder_res.error or f"Coder failed with status={coder_res.status}"
            src_diff_res = admin_exec.git_diff(
                base_ref=node_base_sha, paths=list(self.layout.source_roots)
            )
            d_hash = compute_diff_hash(src_diff_res.output if src_diff_res.ok else "")
            terminal, replan_fb = self._handle_round_failure(
                state=state,
                node=node,
                breaker=breaker,
                admin_exec=admin_exec,
                event_bus=event_bus,
                state_path=state_path,
                events_path=events_path,
                node_base_sha=node_base_sha,
                round_num=round_num,
                source="coder",
                raw_error=raw_err,
                diff_hash=d_hash,
                failed_count=None,
            )
            if terminal is not None or replan_fb is not None:
                return terminal, replan_fb
            return _NEXT_ROUND
        return None

    def _tester_phase(self, run: _NodeRun) -> _TesterTurn | _PhaseResult:
        """One Tester turn: append-only lock checks, amendment use and Tester appeals."""
        state = run.state
        node = run.node
        admin_exec = run.admin_exec
        event_bus = run.event_bus
        state_path = run.state_path
        events_path = run.events_path
        tool_log_dir = run.tool_log_dir
        node_base_sha = run.node_base_sha
        breaker = run.breaker
        py_env = run.py_env
        round_num = run.round_num
        tester_model_override = run.tester_model_override
        tester_worker_id = run.tester_worker_id
        # ------------------------------------------------------------------
        # 2. TESTER TURN (write-locked to tests/ + locked contract denylist)
        # ------------------------------------------------------------------
        approved_unlocked = state.approved_amendment_files(node.id)
        if (
            not node.external_repair_validation
            and not approved_unlocked
            and node.last_failure
            and node.last_failure.source == "test_authoring"
        ):
            supplemental = self._assign_supplemental_test_file(node)
            if supplemental:
                event_bus.emit(
                    "SUPPLEMENTAL_TEST_ASSIGNED",
                    node_id=node.id,
                    role="tester",
                    summary=f"已分配补充测试文件：{supplemental}；原有锁定测试保持不变。",
                    data={"path": supplemental},
                )
        approved_before = {
            req.request_id: self._amendment_file_digests(req.target_test_files)
            for req in state.amendment_requests
            if req.node_id == node.id and req.status == "approved" and not req.applied
        }
        for req in state.amendment_requests:
            if req.request_id in approved_before and not req.approved_initial_digests:
                req.approved_initial_digests = dict(approved_before[req.request_id])
        advance(node, TesterTurnStarted())
        state.save(state_path)
        if not approved_unlocked:
            timing_stop = self._check_node_timing(
                state,
                node,
                state_path,
                events_path,
                event_bus,
                breaker,
                phase="tester",
                elapsed_sec=0.0,
                phase_limit=self.config.max_tester_phase_sec,
            )
            if timing_stop is not None:
                return timing_stop, None
        effective_locked_tests = [
            p
            for p in sorted(set(node.locked_test_files) | set(node.external_test_digests))
            if p not in approved_unlocked
        ]
        # Locked node tests are append-only: the Tester may add tests and fix layout, but
        # every locked test body must survive (checked deterministically after the turn).
        # Externally validated tests stay fully read-only.
        hard_locked_tests = [p for p in effective_locked_tests if p in node.external_test_digests]
        locked_snapshots = self._locked_test_snapshots(
            [p for p in effective_locked_tests if p not in node.external_test_digests]
        )

        tester_context = self.context_packer.pack_for_node(
            role="tester",
            node=node,
            budget_chars=self.config.tester_context_budget_chars,
        )
        event_bus.emit(
            "CONTEXT_PACKED",
            node_id=node.id,
            role="tester",
            summary=(
                f"已为质量测试打包 {len(tester_context.slices)} 段接口级上下文切片"
                f"（共 {tester_context.total_chars} 字符）。"
            ),
            data={
                "slice_refs": [f"{s.kind}:{s.ref_id}" for s in tester_context.slices],
                "unresolved": tester_context.unresolved_refs,
            },
        )

        tester_executor = self._make_role_executor(
            policy=ExecutorPolicy.for_role(
                "tester",
                target_files=list(
                    dict.fromkeys([*node.test_files, *approved_unlocked, *locked_snapshots])
                ),
                write_denylist=hard_locked_tests,
                shell_timeout_sec=self.config.shell_timeout_sec,
                shell_allowlist_mode=self.config.shell_allowlist_mode,
            ),
            tool_log_dir=tool_log_dir,
            extra_env=py_env,
        )
        diff_for_tester_res = tester_executor.git_diff(
            base_ref=node_base_sha, paths=list(self.layout.source_roots)
        )
        coder_diff_for_tester = diff_for_tester_res.output if diff_for_tester_res.ok else ""

        event_bus.emit(
            "TESTER_STARTED",
            node_id=node.id,
            role="tester",
            summary=f"质量测试第 {round_num} 轮开始校验（锁定测试={effective_locked_tests}）。",
            data={
                "worker_id": tester_worker_id or "station_tester",
                "model_alias": tester_model_override,
            },
        )
        profile = self._active_topology_profile(state)
        eff_tester_steps = (
            min(self.config.tester_max_steps, profile.tester_max_steps)
            if (profile is not None and profile.tester_max_steps > 0)
            else self.config.tester_max_steps
        )
        tester = TesterAgent(
            router=self.router,
            executor=tester_executor,
            max_steps=eff_tester_steps,
            global_rules_prompt=self.config.global_rules_prompt,
            model_override=tester_model_override,
        )
        tester_started = active_clock()
        tester_res = tester.verify(
            node=node,
            context_packet=tester_context,
            round_num=round_num,
            coder_summary=(
                ""
                if node.external_repair_validation and round_num == 1
                else node.last_coder_summary
            ),
            coder_diff=coder_diff_for_tester,
            locked_test_files=effective_locked_tests,
            amendment_notes=run.amendment_notes_for_tester,
            failure_feedback=(
                node.last_failure.raw_excerpt
                if node.last_failure and not (node.external_repair_validation and round_num == 1)
                else ""
            ),
            steering_callback=self.steering_callback,
            step_callback=self._make_step_emitter(
                event_bus,
                role="tester",
                worker_id=tester_worker_id or "station_tester",
                node_id=node.id,
            ),
        )

        # Deterministic post-Tester file audit (blocks src/ edits & locked test tampering!)
        tester_audit = tester_executor.git_audit_changed_files(enforce_restore_forbidden=True)
        tester_audit_violation = bool(
            not tester_audit.ok and tester_audit.metadata.get("violations")
        )
        if tester_audit_violation:
            event_bus.emit(
                "AUDIT_VIOLATION",
                node_id=node.id,
                role="tester",
                summary=tester_audit.error or "质量测试尝试修改越权或已锁定文件，已自动拦截还原。",
                data=tester_audit.metadata,
            )
        # Like inline shell auditing, weakening is reverted before the gate runs, so the
        # gate judges the locked tests; the violation is reported but does not reroute repair.
        locked_issues = self._enforce_locked_test_preservation(locked_snapshots)
        if locked_issues:
            event_bus.emit(
                "AUDIT_VIOLATION",
                node_id=node.id,
                role="tester",
                summary="质量测试改动了已锁定测试的既有内容，相关文件已还原；锁定文件只允许追加新测试或调整格式。",
                data={"locked_test_violations": locked_issues},
            )

        if tester_res.status in ("budget_exceeded", "paused", "aborted", "llm_error"):
            if node.external_repair_validation and tester_res.status != "paused":
                return self._stop_external_validation(
                    state,
                    node,
                    state_path,
                    events_path,
                    event_bus,
                    round_num,
                    tester_res.error or f"Tester exited with {tester_res.status}.",
                ), None
            return (
                self._abort_or_escalate_node(
                    state=state,
                    node=node,
                    admin_exec=admin_exec,
                    event_bus=event_bus,
                    state_path=state_path,
                    events_path=events_path,
                    rollback_sha=node_base_sha,
                    role="tester",
                    agent_status=tester_res.status,
                    reason=tester_res.error or f"Tester exited with {tester_res.status}.",
                ),
                None,
            )

        tester_report = tester_res.parsed if isinstance(tester_res.parsed, TesterReport) else None
        node.last_tester_summary = (
            tester_report.summary if tester_report is not None else tester_res.content[:400]
        )

        # Record locked vs debug test tiers so future rounds enforce contract locking
        self._update_node_test_tiers(node, tester_report)

        unapplied_requests = []
        for req in state.amendment_requests:
            before = approved_before.get(req.request_id)
            if before is None:
                continue
            after = self._amendment_file_digests(req.target_test_files)
            initial = req.approved_initial_digests
            changed = self._applied_amendment_digests(initial, after)
            if changed and not tester_audit_violation:
                req.applied = True
                req.applied_file_digests = changed
            else:
                unapplied_requests.append(req)
                event_bus.emit(
                    "AMENDMENT_NOT_APPLIED",
                    node_id=node.id,
                    role="tester",
                    summary="已批准的测试文件尚未全部完成实际修改，批准保留，不能仅凭报告验收。",
                    data={"request_id": req.request_id, "target_test_files": req.target_test_files},
                )

        # Commit Tester's permitted tests/ edits as WIP so next Coder round cannot tamper with them
        tester_wip = tester_executor.git_snapshot(f"[wip] {node.id} r{round_num} tester")
        if not tester_wip.ok:
            return (
                self._abort_or_escalate_node(
                    state=state,
                    node=node,
                    admin_exec=admin_exec,
                    event_bus=event_bus,
                    state_path=state_path,
                    events_path=events_path,
                    rollback_sha=node_base_sha,
                    role="tester",
                    agent_status="budget_exceeded",
                    reason=f"Git WIP snapshot failed after Tester turn: {tester_wip.error}",
                ),
                None,
            )

        timing_stop = self._check_node_timing(
            state,
            node,
            state_path,
            events_path,
            event_bus,
            breaker,
            phase="tester",
            elapsed_sec=active_clock() - tester_started,
            phase_limit=self.config.max_tester_phase_sec,
        )
        if timing_stop is not None:
            return timing_stop, None
        if run.deferred_arbitration_sec is not None:
            timing_stop = self._check_node_timing(
                state,
                node,
                state_path,
                events_path,
                event_bus,
                breaker,
                phase="arbitration",
                elapsed_sec=run.deferred_arbitration_sec,
                phase_limit=self.config.max_arbitration_phase_sec,
            )
            if timing_stop is not None:
                return timing_stop, None
            run.deferred_arbitration_sec = None

        if tester_report is not None and tester_report.amendment_request is not None:
            if node.external_repair_validation:
                draft = tester_report.amendment_request
                return self._stop_external_validation(
                    state,
                    node,
                    state_path,
                    events_path,
                    event_bus,
                    round_num,
                    f"测试需要进一步修订：{draft.reason}\n{draft.proposed_change}",
                ), None
            run.amendment_attempts += 1
            if run.amendment_attempts > self.config.max_fix_rounds:
                return self._stop_node_preserving_work(
                    state,
                    node,
                    state_path,
                    events_path,
                    event_bus,
                    reason="测试修订申请次数已达上限，已保留现场供检查。",
                    category="test_authoring",
                ), None
            request = tester_report.amendment_request.to_request(node.id, requested_by="tester")
            arbitration_started = active_clock()
            pending = self._resolve_contract_amendment(
                request,
                state=state,
                node=node,
                event_bus=event_bus,
                state_path=state_path,
                events_path=events_path,
            )
            if pending is not None:
                return pending, None
            arbitration_elapsed = active_clock() - arbitration_started
            run.amendment_notes_for_tester += (
                f"- {request.status}: {request.proposed_change} ({request.decision_note})\n"
            )
            if request.status == "approved":
                # Approval is progress, not a failed repair. Its one unlocked
                # Tester turn is honored even if arbitration consumed the budget.
                if arbitration_elapsed > self.config.max_arbitration_phase_sec:
                    run.deferred_arbitration_sec = arbitration_elapsed
                event_bus.emit(
                    "AMENDMENT_READY",
                    node_id=node.id,
                    role="tester",
                    summary="测试修订已获批，将直接交由 Tester 执行。",
                    data={
                        "request_id": request.request_id,
                        "arbitration_elapsed_sec": round(arbitration_elapsed, 3),
                        "arbitration_limit_exceeded": arbitration_elapsed
                        > self.config.max_arbitration_phase_sec,
                        "node_limit_exceeded": breaker.elapsed_sec
                        > self.config.max_node_duration_sec,
                    },
                )
                state.save(state_path)
                return _NEXT_ROUND
            timing_stop = self._check_node_timing(
                state,
                node,
                state_path,
                events_path,
                event_bus,
                breaker,
                phase="arbitration",
                elapsed_sec=arbitration_elapsed,
                phase_limit=self.config.max_arbitration_phase_sec,
            )
            if timing_stop is not None:
                return timing_stop, None
            # Count amendment iterations too, so an agent cannot loop forever on appeals.
            terminal, feedback = self._handle_round_failure(
                state=state,
                node=node,
                breaker=breaker,
                admin_exec=admin_exec,
                event_bus=event_bus,
                state_path=state_path,
                events_path=events_path,
                node_base_sha=node_base_sha,
                round_num=round_num,
                source="test_authoring",
                raw_error=f"Test amendment {request.status}: {request.reason}; {request.decision_note}",
                diff_hash=manifest_digest(workspace_manifest(self.workspace_root)),
                failed_count=None,
            )
            if terminal is not None or feedback is not None:
                return terminal, feedback
            return _NEXT_ROUND
        return _TesterTurn(
            tester_res=tester_res,
            tester_report=tester_report,
            tester_audit=tester_audit,
            tester_audit_violation=tester_audit_violation,
            locked_issues=locked_issues,
            unapplied_requests=unapplied_requests,
            coder_diff_for_tester=coder_diff_for_tester,
        )

    def _verify_phase(self, run: _NodeRun, turn: _TesterTurn) -> _PhaseResult:
        """Deterministic gate, delivery review, checkpoint, or failure bookkeeping."""
        state = run.state
        node = run.node
        admin_exec = run.admin_exec
        event_bus = run.event_bus
        state_path = run.state_path
        events_path = run.events_path
        node_base_sha = run.node_base_sha
        breaker = run.breaker
        round_num = run.round_num
        tester_model_override = run.tester_model_override
        tester_worker_id = run.tester_worker_id
        tester_res = turn.tester_res
        tester_report = turn.tester_report
        tester_audit = turn.tester_audit
        tester_audit_violation = turn.tester_audit_violation
        locked_issues = turn.locked_issues
        unapplied_requests = turn.unapplied_requests
        coder_diff_for_tester = turn.coder_diff_for_tester
        tester_reasoning_preview = "\n\n".join(tester_res.reasoning_trace[-3:])[:2000]
        if self.config.enforce_chinese_output:
            localized_tester = self._chinese_guard().ensure_chinese_fields(
                {
                    "summary": node.last_tester_summary,
                    "reasoning": tester_reasoning_preview,
                },
                node_id=node.id,
            )
            node.last_tester_summary = localized_tester.get("summary", node.last_tester_summary)
            tester_reasoning_preview = localized_tester.get("reasoning", tester_reasoning_preview)

        gate_report = self._run_gate_with_repairs(run)
        timing_stop = self._check_node_timing(
            state,
            node,
            state_path,
            events_path,
            event_bus,
            breaker,
            phase="gate",
            elapsed_sec=0.0,
            phase_limit=float("inf"),
        )
        if timing_stop is not None:
            return timing_stop, None
        if gate_report.passed:
            event_bus.emit(
                "INTEGRATION_GATE_PASSED",
                node_id=node.id,
                summary=(
                    f"确定性集成门禁通过（{len(gate_report.checks)} 项检查，"
                    f"通过测试 {gate_report.passed_test_count} 个）。"
                ),
                data={"checks": [c.name for c in gate_report.checks]},
            )
        else:
            event_bus.emit(
                "INTEGRATION_GATE_FAILED",
                node_id=node.id,
                summary=f"节点「{node.id}」确定性集成门禁未通过。",
                data={
                    "failed_checks": [c.name for c in gate_report.checks if not c.passed],
                    "failed_test_count": gate_report.failed_test_count,
                },
            )

        node.verification_evidence = gate_report.model_dump()
        no_edit_feedback = (
            "已批准的测试修订尚未完成全部目标文件；请使用工具完成修订并执行测试："
            + ", ".join(p for req in unapplied_requests for p in req.target_test_files)
            if unapplied_requests
            else ""
        )
        tester_claimed_pass = (
            tester_res.status == "completed"
            and tester_report is not None
            and tester_report.passed is True
            and not unapplied_requests
        )
        if (
            not tester_claimed_pass
            and self.config.gate_overrides_tester_environment
            and gate_report.passed
            and tester_res.status == "completed"
            and tester_report is not None
            and not unapplied_requests
        ):
            tester_env_text = f"{tester_report.failure_output}\n{tester_report.summary}"
            if (
                tester_report.failure_origin == "environment"
                or environment_failure(tester_env_text)
            ) and missing_command(tester_env_text) is None:
                # The Tester ran the suite the wrong way (e.g. Django tests under bare pytest);
                # the gate ran the project's own runner and it passed. The gate is the evidence.
                tester_claimed_pass = True
                event_bus.emit(
                    "VERIFICATION_MISMATCH",
                    node_id=node.id,
                    role="tester",
                    summary="Tester 自行运行测试时遇到环境错误；门禁已用项目自身的测试命令验证通过，以门禁结果为准。",
                    data={
                        "reported_passed": False,
                        "verified_passed": True,
                        "evidence_id": gate_report.evidence_id,
                        "gate_overrides_tester": True,
                    },
                )
        if tester_report is not None and tester_report.passed != gate_report.passed:
            event_bus.emit(
                "VERIFICATION_MISMATCH",
                node_id=node.id,
                role="tester",
                summary="测试报告与门禁结果不一致，请同时检查验收判断和执行证据。",
                data={
                    "reported_passed": tester_report.passed,
                    "verified_passed": gate_report.passed,
                    "evidence_id": gate_report.evidence_id,
                },
            )
        if not gate_report.passed:
            node.last_tester_summary = "验证未通过：" + gate_feedback(gate_report)[:600]
        elif no_edit_feedback:
            node.last_tester_summary = no_edit_feedback

        event_bus.emit(
            "TESTER_FINISHED",
            node_id=node.id,
            role="tester",
            summary=(
                f"质量测试第 {round_num} 轮完成"
                f"（{'通过' if gate_report.passed and tester_claimed_pass and not tester_audit_violation else '未通过'}）："
                f"{node.last_tester_summary[:120]}"
            ),
            data={
                "worker_id": tester_worker_id or "station_tester",
                "model_alias": tester_model_override,
                "status": tester_res.status,
                "reported_passed": tester_report.passed if tester_report else False,
                "output_summary": node.last_tester_summary,
                "verified_passed": gate_report.passed
                and tester_claimed_pass
                and not tester_audit_violation,
                "failed_count": gate_report.failed_test_count,
                "passed_count": gate_report.passed_test_count,
                "failure_output": (gate_report.combined_failure_output or no_edit_feedback)[:1000],
                "verification": gate_report.model_dump(),
                "reasoning_preview": tester_reasoning_preview,
                "tool_traces": [t.model_dump() for t in tester_res.tool_traces[-10:]],
                "locked_test_files": node.locked_test_files,
                "debug_test_files": node.debug_test_files,
            },
        )

        # The Tester did not add the requested supplement. Keep the missing evidence
        # as a failure without paying to review the same rejected code again.
        previous = node.last_delivery_rejection
        if (
            gate_report.missing_test_files
            and set(gate_report.missing_test_files).issubset(node.supplemental_test_files)
            and gate_report.output_digest
            and previous.get("key", "").partition("|")[0] == gate_report.output_digest
            and not node.external_repair_validation
        ):
            return self._stop_review_unchanged(
                state,
                node,
                state_path,
                events_path,
                event_bus,
                previous.get("failure", "") + "\n" + gate_feedback(gate_report),
            ), None

        delivery_ok = True
        delivery_failure = ""
        if tester_claimed_pass and gate_report.passed and not tester_audit_violation:
            advance(node, ReviewStarted())
            node.verification_evidence["tester_passed_for_review"] = True
            state.save(state_path)
            critic_started = active_clock()
            delivery_ok, delivery_failure, repair_role, review_stop = self._review_delivery(
                node=node,
                gate_report=gate_report,
                admin_exec=admin_exec,
                node_base_sha=node_base_sha,
                event_bus=event_bus,
                state=state,
            )
            if review_stop == "unchanged":
                return self._stop_review_unchanged(
                    state, node, state_path, events_path, event_bus, delivery_failure
                ), None
            if review_stop is not None:
                if node.external_repair_validation:
                    return self._stop_external_validation(
                        state,
                        node,
                        state_path,
                        events_path,
                        event_bus,
                        round_num,
                        delivery_failure,
                    ), None
                return self._abort_or_escalate_node(
                    state=state,
                    node=node,
                    admin_exec=admin_exec,
                    event_bus=event_bus,
                    state_path=state_path,
                    events_path=events_path,
                    rollback_sha=node_base_sha,
                    role="critic",
                    agent_status=review_stop,
                    reason=delivery_failure,
                ), None
            timing_stop = self._check_node_timing(
                state,
                node,
                state_path,
                events_path,
                event_bus,
                breaker,
                phase="critic",
                elapsed_sec=active_clock() - critic_started,
                phase_limit=self.config.max_critic_phase_sec,
            )
            if timing_stop is not None:
                return timing_stop, None
            if not delivery_ok:
                advance(node, DeliveryRejected("tester" if repair_role == "tester" else "coder"))
        if (
            gate_report.passed
            and manifest_digest(workspace_manifest(self.workspace_root))
            != gate_report.output_digest
        ):
            delivery_ok = False
            delivery_failure = (
                "Verification inputs changed after execution; verification must run again."
            )
            advance(node, ReverifyRequired())
        if (
            tester_claimed_pass
            and gate_report.passed
            and not tester_audit_violation
            and delivery_ok
        ):
            # Squash WIP commits into one atomic verified checkpoint on node_base_sha!
            ckpt_res = self._commit_verified_checkpoint(
                admin_exec, node, node_base_sha, gate_report
            )
            if not ckpt_res.ok:
                return (
                    self._stop_node_preserving_work(
                        state,
                        node,
                        state_path,
                        events_path,
                        event_bus,
                        reason=f"Git checkpoint commit failed: {ckpt_res.error}",
                        category="test_authoring",
                    ),
                    None,
                )
            ckpt_sha = str(ckpt_res.metadata["commit_sha"])
            state.record_checkpoint(
                git_commit_sha=ckpt_sha,
                label=f"node:{node.id}",
                node_id=node.id,
            )
            advance(node, Checkpointed())
            node.retry_checkpoint_base_sha = None
            if not self._pending_merge:
                node.external_test_digests = {}
            node.commit_sha = ckpt_sha
            node.verification_evidence["verified_commit_sha"] = ckpt_sha
            node.last_failure = None
            self._sync_cost_summary(state)
            state.save(state_path)

            event_bus.emit(
                "CHECKPOINT_SAVED",
                node_id=node.id,
                summary=f"已提交节点验证检查点：{ckpt_sha[:10]}",
                data={"git_commit_sha": ckpt_sha, "label": f"node:{node.id}"},
            )
            event_bus.emit(
                "NODE_COMPLETED",
                node_id=node.id,
                summary=f"任务节点「{node.id}」在第 {round_num} 轮通过全部验证。",
                data={"commit_sha": ckpt_sha, "rounds": round_num},
            )
            return None, None

        # Otherwise, assemble deterministic ground-truth failure signal for fingerprinting
        # (avoid mixing LLM free-text summary when deterministic gate output already exists)
        failure_chunks: list[str] = []
        failure_source: str = "tester"
        # The gate passed but the Tester could not run a tool the acceptance criteria name
        # (e.g. pyright not installed): that is an environment gap. Sending it to the Coder
        # only invites changes to code that already verifies green.
        tester_text = (
            f"{tester_report.failure_output}\n{tester_report.summary}" if tester_report else ""
        )
        tool_gap = (
            gate_report.passed
            and tester_report is not None
            and not tester_report.passed
            and (
                tester_report.failure_origin == "environment"
                or missing_command(tester_text) is not None
            )
        )
        advance(
            node,
            VerificationFailed(
                delivery_rejected=not delivery_ok,
                audit_violation=bool(tester_audit_violation),
                unapplied_amendments=bool(unapplied_requests),
                tester_origin=tester_report.failure_origin if tester_report is not None else "none",
                gate_origin=gate_report.failure_origin,
                gate_passed=gate_report.passed,
                tester_claimed_pass=bool(tester_claimed_pass),
                tool_gap=tool_gap,
            ),
        )
        if delivery_failure:
            failure_chunks.append(delivery_failure)
        if no_edit_feedback:
            failure_chunks.append(no_edit_feedback)
        if locked_issues:
            failure_chunks.append(
                "[LOCKED TEST VIOLATION] Locked tests are append-only; restored:\n"
                + "\n".join(f"- {issue}" for issue in locked_issues)
            )
        if tester_audit_violation:
            failure_source = "security_audit"
            failure_chunks.append(
                f"[SECURITY AUDIT VIOLATION] {tester_audit.error}\n{tester_audit.output}"
            )
        if not gate_report.passed:
            failure_source = "integration_gate"
            failure_chunks.append(gate_feedback(gate_report))
        elif tester_report is not None and not tester_report.passed:
            t_msg = tester_report.failure_output or tester_report.summary
            if t_msg:
                failure_chunks.append(f"[TesterReport] {t_msg}")
        elif tester_res.status != "completed":
            failure_chunks.append(
                tester_res.error or f"Tester exited with status={tester_res.status}"
            )

        raw_failure = "\n\n".join(chunk for chunk in failure_chunks if chunk.strip())
        if not raw_failure:
            raw_failure = "Verification failed without diagnostic output."

        if node.external_repair_validation:
            return self._stop_external_validation(
                state,
                node,
                state_path,
                events_path,
                event_bus,
                round_num,
                raw_failure,
            ), None

        if tool_gap:  # routed to the Tester by the kernel
            tool = missing_command(tester_text)
            if tool and tool not in run.tried_packages:
                # Declared -> installed now; otherwise the user is asked, like a permission
                # prompt. Either way only the Tester re-runs; no repair round is spent.
                run.tried_packages.add(tool)
                req = self._dependency_service().request(
                    state,
                    node,
                    package=tool,
                    purpose="tool",
                    requested_by="tester",
                    reason=f"验收需要运行「{tool}」，目标环境未安装。Tester 报告：{tester_text[:600]}",
                    event_bus=event_bus,
                )
                if req.status == "pending":
                    return self._pause_for_dependency(
                        state, node, req, event_bus, state_path, events_path
                    ), None
                if req.status == "installed":
                    state.save(state_path)
                    return _NEXT_ROUND
                tool_note = f"（{req.status}：{req.decision_note or req.install_log[-200:]}）"
            else:
                tool_note = ""
            raw_failure += (
                "\n\n[environment] 确定性门禁已通过，但质量测试无法执行验收所需的工具"
                + (f"「{tool}」" if tool else "")
                + tool_note
                + "（目标环境未安装或不可用）。已保留现场，未交回核心开发修改代码；"
                "请安装该工具或调整验收条件后，选择“手动修复后验证”。"
            )
        if (
            gate_report.failure_origin == "environment"
            or environment_failure(raw_failure)
            or tool_gap
        ):
            failure_source = "environment"
        elif node.next_role == "tester":
            failure_source = "test_authoring"
        src_diff_hash = (
            manifest_digest(workspace_manifest(self.workspace_root))
            if node.next_role == "tester"
            else compute_diff_hash(coder_diff_for_tester)
        )
        failed_cnt = (
            gate_report.failed_test_count
            if gate_report.failed_test_count is not None
            else (tester_report.failed_count if tester_report is not None else None)
        )
        gate_log_path = next(
            (c.log_path for c in gate_report.checks if not c.passed and c.log_path),
            None,
        )

        terminal, replan_fb = self._handle_round_failure(
            state=state,
            node=node,
            breaker=breaker,
            admin_exec=admin_exec,
            event_bus=event_bus,
            state_path=state_path,
            events_path=events_path,
            node_base_sha=node_base_sha,
            round_num=round_num,
            source=failure_source,
            raw_error=raw_failure,
            diff_hash=src_diff_hash,
            failed_count=failed_cnt,
            log_path=gate_log_path,
            preserve_work=(
                not tester_audit_violation
                and not locked_issues
                and not delivery_failure
                and self._only_static_checks_failed(gate_report)
            ),
        )
        if terminal is not None or replan_fb is not None:
            return terminal, replan_fb
        return None

    def _run_gate_with_repairs(self, run: _NodeRun) -> IntegrationGateReport:
        """Run the deterministic gate; fix layout-only lint in node tests and re-run."""
        state, node, gate, event_bus = run.state, run.node, run.gate, run.event_bus
        gate.config.required_test_files = sorted(
            set(self.config.gate.required_test_files).union(required_tests(node))
        )
        scoped_tests = gate.config.required_test_files if self.config.scoped_node_tests else None

        def verify() -> IntegrationGateReport:
            gate.approved_test_files = approved_verification_files(state, node, self.workspace_root)
            return gate.verify(scoped_test_files=scoped_tests)

        gate_report = verify()
        # Layout-only lint findings in node tests are fixed deterministically (no LLM
        # round): whitespace/import order first, then simple long assertions. This runs even
        # when other checks fail too, so the next repair round sees only real problems.
        for _ in range(2):
            linter = next(
                (c for c in gate_report.checks if c.name == "linter" and not c.passed), None
            )
            if not (
                linter is not None
                and self.config.gate.linter_command is None
                and linter.command
                and " -m ruff check " in linter.command
            ):
                break
            repaired = repair_test_formatting(
                self.workspace_root,
                gate._resolve_target_python(),
                linter.output,
                {
                    p.replace("\\", "/")
                    for p in [*node.test_files, *node.locked_test_files]
                    if p not in node.external_test_digests
                },
            )
            if not repaired:
                break
            # A second verification must refer to the repaired Git tree, just like the first.
            snapshot = run.admin_exec.git_snapshot(f"[wip] {node.id} deterministic test formatting")
            if not snapshot.ok:
                return IntegrationGateReport(
                    passed=False,
                    failure_origin="environment",
                    combined_failure_output=f"Could not snapshot repaired tests: {snapshot.error}",
                )
            event_bus.emit(
                "TEST_FORMAT_REPAIRED",
                node_id=node.id,
                summary="已自动修正测试文件的格式问题（不改变测试语义），正在重新执行全部门禁。",
                data={"files": repaired, "original_evidence_id": gate_report.evidence_id},
            )
            gate_report = verify()
        return gate_report

    @staticmethod
    def _only_static_checks_failed(gate_report: IntegrationGateReport) -> bool:
        """All tests ran green; only lint/type checks remain, so the code is worth keeping."""
        failed = {c.name for c in gate_report.checks if not c.passed}
        ran_tests = any(c.name == "regression_tests" and c.passed for c in gate_report.checks)
        return (
            not gate_report.passed
            and bool(failed)
            and failed <= {"linter", "typecheck", "pyright"}
            and ran_tests
            and bool(gate_report.passed_test_count)
            and not gate_report.failed_test_count
        )

    def _usable_partial_cli_work(
        self, coder_executor: LocalExecutor, node: TaskNode, turn_base_sha: str
    ) -> list[str]:
        """In-scope files a timed-out CLI changed, if every changed Python file still parses."""
        paths = list(node.target_files) or list(self.layout.source_roots)
        diff = coder_executor.git_diff(base_ref=turn_base_sha, paths=paths, include_untracked=True)
        if not diff.ok or not diff.metadata.get("has_diff"):
            return []
        tracked = self._run_git(["diff", "--name-only", "-z", turn_base_sha, "--", *paths])
        untracked = self._run_git(
            ["ls-files", "-z", "--others", "--exclude-standard", "--", *paths]
        )
        if tracked.returncode or untracked.returncode:
            return []
        changed = sorted(
            (set(tracked.stdout.split("\0")) | set(untracked.stdout.split("\0"))) - {""}
        )
        for rel in changed:
            path = (self.workspace_root / rel).resolve()
            if not path.is_relative_to(self.workspace_root):
                return []
            if path.suffix == ".py" and path.is_file():
                try:
                    ast.parse(path.read_text(encoding="utf-8"))
                except (OSError, UnicodeError, SyntaxError, ValueError):
                    return []  # A half-written file is not a head start.
        return changed

    def _locked_test_snapshots(self, paths: list[str]) -> dict[str, bytes]:
        """Capture locked node tests before a Tester turn (the reference for append-only)."""
        snapshots: dict[str, bytes] = {}
        for raw in paths:
            rel = raw.replace("\\", "/")
            path = (self.workspace_root / rel).resolve()
            if (
                not self.layout.is_test(rel)
                or is_test_infrastructure(rel)
                or not path.is_relative_to(self.workspace_root)
                or not path.is_file()
            ):
                continue
            try:
                snapshots[rel] = path.read_bytes()
            except OSError:
                continue
        return snapshots

    def _enforce_locked_test_preservation(self, snapshots: dict[str, bytes]) -> list[str]:
        """Restore any locked test whose existing tests were weakened; return the reasons."""
        issues: list[str] = []
        for rel, before in snapshots.items():
            path = self.workspace_root / rel
            try:
                after = path.read_bytes() if path.is_file() else b""
                if after == before:
                    continue
                found = (
                    ["Locked test file was deleted."]
                    if not path.is_file()
                    else locked_test_preservation_issues(
                        before.decode("utf-8"), after.decode("utf-8")
                    )
                )
            except (OSError, UnicodeError):
                found = ["Locked test file is unreadable after the Tester turn."]
            if found:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(before)
                issues.extend(f"{rel}: {issue}" for issue in found)
        return issues

    def _assign_supplemental_test_file(self, node: TaskNode) -> str | None:
        """Give test repair one scoped extra file; locked files stay append-only for fixes."""
        if node.supplemental_test_files:
            return None
        for raw in node.locked_test_files:
            rel = raw.replace("\\", "/")
            path = (self.workspace_root / rel).resolve()
            if (
                not self.layout.is_test(rel)
                or path.suffix != ".py"
                or not path.is_relative_to(self.workspace_root)
            ):
                continue
            prefix = hashlib.sha256(node.id.encode("utf-8")).hexdigest()[:12]
            for index in range(1, 1001):
                candidate = path.parent / f"test_swe_{prefix}_coverage_{index}.py"
                relative = candidate.relative_to(self.workspace_root).as_posix()
                if candidate.exists() or relative in node.test_files:
                    continue
                node.test_files.append(relative)
                node.supplemental_test_files.append(relative)
                return relative
        return None

    @staticmethod
    def _applied_amendment_digests(
        initial: dict[str, str], after: dict[str, str]
    ) -> dict[str, str] | None:
        """An approval is used only when every target file really changed and is readable."""
        if not initial or any(
            initial[p] == "unreadable"
            or after.get(p, "unreadable") == "unreadable"
            or initial[p] == after[p]
            for p in initial
        ):
            return None
        return {p: after[p] for p in initial}

    def _amendment_file_digests(self, paths: list[str]) -> dict[str, str]:
        """Capture exact file content so a narrative cannot consume an editing grant."""
        result: dict[str, str] = {}
        for raw in paths:
            rel = raw.replace("\\", "/")
            try:
                path = (self.workspace_root / rel).resolve()
                if (
                    not self.layout.is_test(rel)
                    or is_test_infrastructure(rel)
                    or not path.is_relative_to(self.workspace_root)
                ):
                    result[raw] = "unreadable"
                elif path.is_file():
                    try:
                        content = path.read_bytes()
                    except OSError:
                        time.sleep(0.1)  # Transient Windows sharing violation; retry once.
                        content = path.read_bytes()
                    result[raw] = "sha256:" + hashlib.sha256(content).hexdigest()
                elif not path.exists():
                    result[raw] = "missing"
                else:
                    result[raw] = "unreadable"
            except (OSError, RuntimeError):
                result[raw] = "unreadable"
        return result

    def _resume_delivery_review(
        self,
        *,
        state: ProjectState,
        node: TaskNode,
        breaker: LoopCircuitBreaker,
        admin_exec: LocalExecutor,
        event_bus: EventBus,
        state_path: Path,
        events_path: Path,
        node_base_sha: str,
    ) -> tuple[PipelineResult | None, str | None, bool]:
        """Reuse a completed gate only if its exact inputs remain unchanged."""
        evidence = node.verification_evidence
        try:
            report = IntegrationGateReport.model_validate(evidence)
        except ValueError:
            report = None
        if (
            not evidence.get("tester_passed_for_review")
            or report is None
            or not report.passed
            or not set(required_tests(node)).issubset(report.verified_test_files)
            or not report.output_digest
            or manifest_digest(workspace_manifest(self.workspace_root)) != report.output_digest
        ):
            advance(node, ReverifyRequired())
            state.save(state_path)
            return None, None, False
        timing_stop = self._check_node_timing(
            state,
            node,
            state_path,
            events_path,
            event_bus,
            breaker,
            phase="critic",
            elapsed_sec=0.0,
            phase_limit=self.config.max_critic_phase_sec,
        )
        if timing_stop is not None:
            return timing_stop, None, True
        started = active_clock()
        delivery_ok, failure, role, review_stop = self._review_delivery(
            node=node,
            gate_report=report,
            admin_exec=admin_exec,
            node_base_sha=node_base_sha,
            event_bus=event_bus,
            state=state,
        )
        if review_stop == "unchanged":
            return (
                self._stop_review_unchanged(
                    state, node, state_path, events_path, event_bus, failure
                ),
                None,
                True,
            )
        if review_stop is not None:
            return (
                self._abort_or_escalate_node(
                    state=state,
                    node=node,
                    admin_exec=admin_exec,
                    event_bus=event_bus,
                    state_path=state_path,
                    events_path=events_path,
                    rollback_sha=node_base_sha,
                    role="critic",
                    agent_status=review_stop,
                    reason=failure,
                ),
                None,
                True,
            )
        timing_stop = self._check_node_timing(
            state,
            node,
            state_path,
            events_path,
            event_bus,
            breaker,
            phase="critic",
            elapsed_sec=active_clock() - started,
            phase_limit=self.config.max_critic_phase_sec,
        )
        if timing_stop is not None:
            return timing_stop, None, True
        if manifest_digest(workspace_manifest(self.workspace_root)) != report.output_digest:
            delivery_ok, role = False, "tester"
            failure = "Verification inputs changed during delivery review; recheck is required."
        if not delivery_ok:
            advance(node, DeliveryRejected("tester" if role == "tester" else "coder"))
            diff = admin_exec.git_diff(base_ref=node_base_sha, paths=list(self.layout.source_roots))
            fingerprint = (
                manifest_digest(workspace_manifest(self.workspace_root))
                if role == "tester"
                else compute_diff_hash(diff.output if diff.ok else "")
            )
            terminal, feedback = self._handle_round_failure(
                state=state,
                node=node,
                breaker=breaker,
                admin_exec=admin_exec,
                event_bus=event_bus,
                state_path=state_path,
                events_path=events_path,
                node_base_sha=node_base_sha,
                round_num=max(1, node.fix_rounds),
                source="test_authoring" if role == "tester" else "tester",
                raw_error=failure,
                diff_hash=fingerprint,
                failed_count=report.failed_test_count,
            )
            return terminal, feedback, False

        checkpoint = self._commit_verified_checkpoint(admin_exec, node, node_base_sha, report)
        if not checkpoint.ok:
            return (
                self._stop_node_preserving_work(
                    state,
                    node,
                    state_path,
                    events_path,
                    event_bus,
                    reason=f"Git checkpoint commit failed: {checkpoint.error}",
                    category="test_authoring",
                ),
                None,
                True,
            )
        sha = str(checkpoint.metadata["commit_sha"])
        state.record_checkpoint(git_commit_sha=sha, label=f"node:{node.id}", node_id=node.id)
        advance(node, Checkpointed())
        node.commit_sha = sha
        node.retry_checkpoint_base_sha = None
        if not self._pending_merge:
            node.external_test_digests = {}
        node.verification_evidence["verified_commit_sha"] = sha
        node.last_failure = None
        self._sync_cost_summary(state)
        state.save(state_path)
        event_bus.emit(
            "CHECKPOINT_SAVED",
            node_id=node.id,
            summary=f"已提交节点验证检查点：{sha[:10]}",
            data={"git_commit_sha": sha, "label": f"node:{node.id}"},
        )
        event_bus.emit(
            "NODE_COMPLETED",
            node_id=node.id,
            summary=f"任务节点「{node.id}」终审通过。",
            data={"commit_sha": sha, "rounds": node.fix_rounds},
        )
        return None, None, True

    def _stop_review_unchanged(
        self,
        state: ProjectState,
        node: TaskNode,
        state_path: Path,
        events_path: Path,
        event_bus: EventBus,
        failure: str,
    ) -> PipelineResult:
        """Workers could not change anything the reviewer objected to: stop, keep the work."""
        event_bus.emit(
            "DELIVERY_REVIEW_FINISHED",
            node_id=node.id,
            role="critic",
            summary="代码和测试仍与上次驳回时相同，保留驳回结论，未再次调用模型。",
            data={"passed": False, "reused": True, "worker_id": "station_critic"},
        )
        return self._stop_node_preserving_work(
            state,
            node,
            state_path,
            events_path,
            event_bus,
            category="review_unchanged",
            reason=(
                "代码和测试自上次终审驳回后没有变化，再次审查只会重复同一结论，"
                "已停止以避免重复花费并保留现场。上次驳回原因：\n" + failure[:1500]
            ),
        )

    def _stop_node_preserving_work(
        self,
        state: ProjectState,
        node: TaskNode,
        state_path: Path,
        events_path: Path,
        event_bus: EventBus,
        *,
        reason: str,
        category: Literal["timeout", "test_authoring", "review_unchanged"],
    ) -> PipelineResult:
        failure = NodeFailureRecord(
            round_num=max(1, node.fix_rounds),
            source="circuit_breaker" if category == "timeout" else "test_authoring",
            category=category,
            summary=reason[:180],
            raw_excerpt=reason[:4000],
        )
        node.last_failure = failure
        node.failure_history.append(failure)
        advance(node, StoppedPreservingWork(category))
        state.status = "escalated"
        state.escalation_summary = reason
        self._sync_cost_summary(state)
        state.save(state_path)
        if category == "timeout":
            event_bus.emit(
                "CIRCUIT_BREAKER_TRIPPED",
                node_id=node.id,
                summary=reason,
                data={"reason": "timeout", "workspace_preserved": True},
            )
        event_bus.emit(
            "PIPELINE_ESCALATED",
            node_id=node.id,
            summary=reason,
            data={"reason": category, "workspace_preserved": True},
        )
        return PipelineResult(
            status=state.status,
            state=state,
            state_path=str(state_path),
            events_path=str(events_path),
            completed_nodes=state.completed_node_ids(),
            message=reason,
        )

    def _check_node_timing(
        self,
        state: ProjectState,
        node: TaskNode,
        state_path: Path,
        events_path: Path,
        event_bus: EventBus,
        breaker: LoopCircuitBreaker,
        *,
        phase: str,
        elapsed_sec: float,
        phase_limit: float,
    ) -> PipelineResult | None:
        if elapsed_sec > phase_limit:
            reason = f"节点「{node.id}」的 {phase} 阶段耗时 {elapsed_sec:.1f} 秒，超过 {phase_limit:.1f} 秒上限；已保留现场。"
        elif breaker.elapsed_sec > self.config.max_node_duration_sec:
            reason = (
                f"节点「{node.id}」总耗时 {breaker.elapsed_sec:.1f} 秒，超过 "
                f"{self.config.max_node_duration_sec:.1f} 秒上限；已保留现场。"
            )
        else:
            return None
        return self._stop_node_preserving_work(
            state,
            node,
            state_path,
            events_path,
            event_bus,
            reason=reason,
            category="timeout",
        )

    def _stop_external_validation(
        self,
        state: ProjectState,
        node: TaskNode,
        state_path: Path,
        events_path: Path,
        event_bus: EventBus,
        round_num: int,
        reason: str,
    ) -> PipelineResult:
        """Return control to the user without reverting externally repaired work."""
        failure = NodeFailureRecord(
            round_num=round_num,
            source="tester",
            category="unknown",
            summary=reason[:180],
            raw_excerpt=reason[:4000],
        )
        node.last_failure = failure
        node.failure_history.append(failure)
        advance(node, StoppedPreservingWork("external_validation"))
        state.status = "escalated"
        state.escalation_summary = (
            "手动修复后的验证未通过，现场已保留；请继续修复或选择软重启。\n" + reason[:1200]
        )
        self._sync_cost_summary(state)
        state.save(state_path)
        event_bus.emit(
            "PIPELINE_ESCALATED",
            node_id=node.id,
            role="tester",
            summary=state.escalation_summary,
            data={"workspace_preserved": True},
        )
        return PipelineResult(
            status=state.status,
            state=state,
            state_path=str(state_path),
            events_path=str(events_path),
            completed_nodes=state.completed_node_ids(),
            message=state.escalation_summary,
        )

    def _resolve_contract_amendment(
        self,
        request: ContractAmendmentRequest,
        *,
        state: ProjectState,
        node: TaskNode,
        event_bus: EventBus,
        state_path: Path,
        events_path: Path,
    ) -> PipelineResult | None:
        """Validate scope before invoking a reviewer; persist pending decisions for resume."""
        if self.config.enforce_chinese_output:
            localized = self._chinese_guard().ensure_chinese_fields(
                {"reason": request.reason, "proposed_change": request.proposed_change},
                node_id=node.id,
            )
            request.reason = localized.get("reason", request.reason)
            request.proposed_change = localized.get("proposed_change", request.proposed_change)
        allowed = set(node.test_files) | set(node.locked_test_files)
        normalized = [p.replace("\\", "/") for p in request.target_test_files]
        valid = bool(normalized) and all(
            p in allowed
            and self.layout.is_test(p)
            and ".." not in p.split("/")
            and not is_test_infrastructure(p)
            and (self.workspace_root / p).resolve().is_relative_to(self.workspace_root)
            and not (self.workspace_root / p).is_dir()
            for p in normalized
        )
        request.target_test_files = normalized
        state.amendment_requests.append(request)
        event_bus.emit(
            "CONTRACT_AMENDMENT_REQUESTED",
            node_id=node.id,
            role=request.requested_by,
            summary=f"申请修订测试：{request.reason[:160]}",
            data=request.model_dump(),
        )
        if not valid:
            decision = ApprovalDecision(
                decision="rejected",
                decided_by="scope_guard",
                note="Only declared contract test files may be amended; test infrastructure is protected.",
            )
        else:
            self._maybe_escalate_topology(
                state,
                event_bus,
                state_path,
                trigger="contract_amendment",
                reason=request.reason,
                node_id=node.id,
            )
            decision = (
                self.amendment_callback(request, state)
                if self.amendment_callback
                else ApprovalDecision(decision="pending", note="Awaiting independent test review.")
            )
        request.status = "pending" if decision.decision == "pending" else decision.decision
        request.decision_note = decision.note
        request.decided_by = decision.decided_by
        if decision.decision == "pending":
            advance(node, AwaitingHuman("amendment"))
            state.status = "waiting_for_approval"
            self._sync_cost_summary(state)
            state.save(state_path)
            event_bus.emit(
                "WAIT_FOR_APPROVAL",
                node_id=node.id,
                role=request.requested_by,
                summary="等待测试修订审查。",
                data=request.model_dump(),
            )
            return PipelineResult(
                status=state.status,
                state=state,
                state_path=str(state_path),
                events_path=str(events_path),
                completed_nodes=state.completed_node_ids(),
                message="等待测试修订审查。",
            )
        event_bus.emit(
            "CONTRACT_AMENDMENT_RESOLVED",
            node_id=node.id,
            role=request.requested_by,
            summary=f"测试修订结果：{request.status}。{decision.note}",
            data=request.model_dump(),
        )
        state.save(state_path)
        return None

    def _review_delivery(
        self,
        *,
        node: TaskNode,
        gate_report: IntegrationGateReport,
        admin_exec: LocalExecutor,
        node_base_sha: str,
        event_bus: EventBus,
        state: ProjectState | None = None,
    ) -> tuple[bool, str, str, str | None]:
        """Review actual code/tests after execution, before the verified checkpoint."""
        if not self.config.review_delivery or not getattr(
            self.config, "enable_critic_review", True
        ):
            return True, "", "coder", None
        profile = self._active_topology_profile(state)
        if profile is not None and not should_review_node_delivery(
            node, delivery_mode=profile.delivery_review_mode
        ):
            return True, "", "coder", None
        diff = admin_exec.git_diff(base_ref=node_base_sha, paths=self.layout.scan_roots())
        if not diff.ok:
            return (
                False,
                "Unable to read final diff for independent review.",
                "tester",
                "verification_error",
            )
        # Same code, tests and gate evidence as a review that already rejected: asking the
        # (expensive) reviewer again can only repeat that verdict. Stop instead of paying.
        review_key = (
            manifest_digest(workspace_manifest(self.workspace_root))
            + "|"
            + ",".join(sorted(f"{c.name}:{int(c.passed)}" for c in gate_report.checks))
        )
        previous = node.last_delivery_rejection
        if previous.get("key") == review_key:
            return (
                False,
                previous.get("failure", ""),
                previous.get("repair_role", "tester"),
                "unchanged",
            )
        event_bus.emit(
            "DELIVERY_REVIEW_STARTED",
            node_id=node.id,
            role="critic",
            summary="开始审查最终代码、测试差异与验收证据。",
        )
        critic = CriticAgent(
            router=self.router,
            max_steps=getattr(self.config, "critic_max_steps", 12),
            executor=self._make_role_executor(
                policy=ExecutorPolicy.for_role("critic"), tool_log_dir=admin_exec.log_dir
            ),
            global_rules_prompt=self.config.global_rules_prompt,
        )
        result = critic.review_delivery(
            node=node,
            git_diff=diff.output,
            verification=gate_report.model_dump_json(),
            steering_callback=self.steering_callback,
            step_callback=self._make_step_emitter(event_bus, role="critic", node_id=node.id),
        )
        review = result.parsed if isinstance(result.parsed, DeliveryReview) else None
        reasoning_preview = "\n\n".join(result.reasoning_trace[-3:])[:2000]
        if review is not None and self.config.enforce_chinese_output:
            loc_rev, reasoning_preview = self._chinese_guard().ensure_chinese_critic_review(
                review, reasoning_preview=reasoning_preview
            )
            review = review.model_copy(
                update={"summary": loc_rev.summary, "findings": loc_rev.findings}
            )
        passed = bool(
            result.status == "completed" and review and review.approved and not review.has_blockers
        )
        detail = review.model_dump() if review else {"status": result.status, "error": result.error}
        node.verification_evidence["delivery_review"] = detail
        if review is not None:
            finding_lines = [
                f"- [{f.severity}] ({f.location or node.id}) {f.claim}"
                + (f"（查证依据：{f.verified_evidence}）" if f.verified_evidence else "")
                + (f" -> 建议：{f.recommendation}" if f.recommendation else "")
                for f in review.findings
            ]
            failure_text = (
                f"[红队终审驳回 · 交由{localize_role_name(review.repair_role)}返工] {review.summary}"
                + ("\n" + "\n".join(finding_lines) if finding_lines else "")
            )
            ev_summary = (
                f"最终交付审查通过：{review.summary[:100]}"
                if passed
                else f"最终交付审查未通过（交由{localize_role_name(review.repair_role)}返工）：{review.summary[:100]}"
            )
        else:
            failure_text = (
                result.error
                or f"最终交付审查异常中止（状态：{localize_status_label(result.status)}）。"
            )
            ev_summary = failure_text[:140]
        event_bus.emit(
            "DELIVERY_REVIEW_FINISHED",
            node_id=node.id,
            role="critic",
            summary=ev_summary,
            data={
                "passed": passed,
                "worker_id": "station_critic",
                "reasoning_preview": reasoning_preview,
                "tool_traces": [t.model_dump() for t in result.tool_traces[-10:]],
                **detail,
            },
        )
        stop = None if result.status == "completed" and review is not None else result.status
        if stop is None:
            node.last_delivery_rejection = (
                {}
                if passed
                else {
                    "key": review_key,
                    "failure": failure_text,
                    "repair_role": review.repair_role if review else "tester",
                }
            )
        return (
            passed,
            ("" if passed else failure_text),
            review.repair_role if review else "tester",
            stop,
        )

    def _update_node_test_tiers(self, node: TaskNode, tester_report: TesterReport | None) -> None:
        """Promote declared contract tests on disk into node.locked_test_files."""
        debug_set = set(node.debug_test_files)
        locked_set = set(node.locked_test_files)

        if tester_report is not None:
            for p in tester_report.debug_test_files:
                norm = p.replace("\\", "/").lstrip("./")
                if norm in node.test_files and not is_test_infrastructure(norm):
                    debug_set.add(norm)
            for p in tester_report.locked_test_files:
                norm = p.replace("\\", "/").lstrip("./")
                if norm in node.test_files and (self.workspace_root / norm).is_file():
                    locked_set.add(norm)

        # A worker cannot downgrade an Architect-declared contract test to an unlocked debug file.
        for p in node.test_files:
            norm = p.replace("\\", "/").lstrip("./")
            if self.layout.is_test(norm) and (self.workspace_root / norm).is_file():
                locked_set.add(norm)

        node.locked_test_files = sorted(locked_set)
        node.debug_test_files = sorted(debug_set - locked_set)

    def _handle_round_failure(
        self,
        *,
        state: ProjectState,
        node: TaskNode,
        breaker: LoopCircuitBreaker,
        admin_exec: LocalExecutor,
        event_bus: EventBus,
        state_path: Path,
        events_path: Path,
        node_base_sha: str,
        round_num: int,
        source: str,
        raw_error: str,
        diff_hash: str,
        failed_count: int | None,
        log_path: str | None = None,
        preserve_work: bool = False,
    ) -> tuple[PipelineResult | None, str | None]:
        return RecoveryService(sync_cost_fn=self._sync_cost_summary).handle_round_failure(
            preserve_work=preserve_work,
            state=state,
            node=node,
            breaker=breaker,
            admin_exec=admin_exec,
            event_bus=event_bus,
            state_path=state_path,
            events_path=events_path,
            node_base_sha=node_base_sha,
            round_num=round_num,
            source=source,
            raw_error=raw_error,
            diff_hash=diff_hash,
            failed_count=failed_count,
            log_path=log_path,
        )

    def _abort_or_escalate_node(
        self,
        *,
        state: ProjectState,
        node: TaskNode,
        admin_exec: LocalExecutor,
        event_bus: EventBus,
        state_path: Path,
        events_path: Path,
        rollback_sha: str,
        role: str,
        agent_status: str,
        reason: str,
    ) -> PipelineResult:
        return RecoveryService(sync_cost_fn=self._sync_cost_summary).abort_or_escalate_node(
            state=state,
            node=node,
            admin_exec=admin_exec,
            event_bus=event_bus,
            state_path=state_path,
            events_path=events_path,
            rollback_sha=rollback_sha,
            role=role,
            agent_status=agent_status,
            reason=reason,
        )
