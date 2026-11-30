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

import hashlib
import os
import subprocess
from collections.abc import Callable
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
from agentic_swe.core.cost_tracker import CostRecord
from agentic_swe.core.event_bus import EventBus
from agentic_swe.core.llm_router import LLMRouter
from agentic_swe.core.state import (
    ApprovalDecision,
    ContractAmendmentRequest,
    NodeFailureRecord,
    PipelineStatus,
    ProjectState,
    ReplanRecord,
    TaskNode,
)
from agentic_swe.knowledge.context_packer import ContextPacker
from agentic_swe.orchestrator.audit_service import ReadOnlyAuditService
from agentic_swe.orchestrator.gates import (
    IntegrationGate,
    IntegrationGateConfig,
    IntegrationGateReport,
)
from agentic_swe.orchestrator.planning_service import PlanningService, build_plan_allocation
from agentic_swe.orchestrator.recovery_service import RecoveryService
from agentic_swe.orchestrator.run_context import ExecutorBackend, RunContext, build_role_executor
from agentic_swe.orchestrator.verification import (
    environment_failure,
    manifest_digest,
    repair_long_test_assertions,
    workspace_manifest,
)
from agentic_swe.tools.executor import LocalExecutor
from agentic_swe.tools.schemas import ExecutorPolicy, is_test_infrastructure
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
    max_node_duration_sec: float = Field(default=600.0, gt=0.0)
    architect_max_steps: int = Field(default=15, ge=1)
    coder_max_steps: int = Field(default=20, ge=1)
    tester_max_steps: int = Field(default=15, ge=1)
    require_plan_approval: bool = False
    coder_context_budget_chars: int = Field(default=24_000, gt=500)
    tester_context_budget_chars: int = Field(default=16_000, gt=500)
    auto_init_git: bool = True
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
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        if not self.workspace_root.exists():
            raise FileNotFoundError(f"Workspace root does not exist: {self.workspace_root}")
        self.router = router
        self.config = config or PipelineConfig()
        self.context_packer = context_packer or ContextPacker(self.workspace_root)
        self._explicit_run_dir = Path(run_dir).resolve() if run_dir is not None else None
        self.venv_path = Path(venv_path).resolve() if venv_path is not None else None
        self._explicit_event_bus = event_bus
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

    def _make_role_executor(
        self,
        *,
        policy: ExecutorPolicy,
        tool_log_dir: Path,
        extra_env: dict[str, str] | None = None,
    ) -> LocalExecutor:
        """Create LocalExecutor or container-hardened DockerExecutor according to PipelineConfig."""
        return build_role_executor(
            self.workspace_root,
            policy=policy,
            backend=self.config.executor_backend,
            docker_image=self.config.docker_image,
            log_dir=tool_log_dir,
            venv_path=self.venv_path,
            extra_env=extra_env if extra_env is not None else self._pythonpath_env(),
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
        owns_repo = top.returncode == 0 and Path(top.stdout.strip()).resolve() == self.workspace_root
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

        run_dir = (
            self._explicit_run_dir
            if self._explicit_run_dir is not None
            else (self.workspace_root / ".agent_swe" / state.run_id).resolve()
        )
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
        retry_node_id: str | None = None,
        retry_mode: Literal["repair", "verify"] = "repair",
    ) -> PipelineResult:
        """Resume a paused or waiting_for_approval pipeline from state.json."""
        spath = Path(state_path).resolve()
        state = ProjectState.load(spath)
        run_dir = self._explicit_run_dir if self._explicit_run_dir is not None else spath.parent

        if retry_node_id is not None:
            self._prepare_node_retry(state, retry_node_id, retry_mode)
            state.save(spath)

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

        if state.pending_amendments():
            state.status = "waiting_for_approval"
            state.save(spath)
            return PipelineResult(status=state.status, state=state, state_path=str(spath),
                                  events_path=str(run_dir / "events.jsonl"),
                                  completed_nodes=state.completed_node_ids(),
                                  message="测试修订仍在等待审查，尚未恢复执行。")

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
        if state.pending_amendments():
            raise ValueError("存在待审批的测试修订，请先处理审批。")
        node = state.nodes.get(node_id)
        if node is None or node_id not in state.execution_order:
            raise ValueError("未找到所选任务节点。")
        if node.status == "completed":
            raise ValueError("该节点已完成，请选择未完成的节点。")
        missing = [dep for dep in node.depends_on
                   if dep not in state.nodes or state.nodes[dep].status != "completed"]
        if missing:
            raise ValueError(f"请先完成前置任务：{', '.join(missing)}")
        if mode not in {"repair", "verify"}:
            raise ValueError("无效的继续执行方式。")
        if not state.last_good_commit_sha:
            raise ValueError("运行记录缺少已验证的 Git 检查点，无法安全续跑。")
        if node.verification_evidence.get("retained_worktree"):
            dirty = self._run_git(["status", "--porcelain"])
            if dirty.returncode or dirty.stdout.strip():
                raise ValueError("该节点使用保留的并行工作区；请在该工作区修复，并先处理主工作区未提交的改动。")
        ancestor = self._run_git(["merge-base", "--is-ancestor", state.last_good_commit_sha, "HEAD"])
        history = self._run_git(["log", "--format=%s", f"{state.last_good_commit_sha}..HEAD"])
        has_external_commits = any(
            not (line.startswith("[wip]") or line == "agentic-swe pipeline baseline")
            for line in history.stdout.splitlines() if line.strip()
        )
        if ancestor.returncode or history.returncode or (
            has_external_commits and node.verification_evidence.get("retained_worktree")
        ):
            raise ValueError("当前 Git 分支已偏离原运行检查点，请先处理其他提交再继续。")
        head = self._run_git(["rev-parse", "--verify", "HEAD"])
        if head.returncode:
            raise ValueError("无法确定当前 Git 版本，无法安全续跑。")
        for item in state.nodes.values():
            if item.status != "completed":
                item.status = "pending"
        node.fix_rounds = 0
        node.next_role = "coder" if mode == "repair" else "tester"
        node.external_repair_validation = mode == "verify"
        node.retry_active = True
        node.external_test_digests = {}
        if mode == "verify":
            retained = node.verification_evidence.get("retained_worktree") or {}
            test_root = Path(retained["worktree_path"]).resolve() if retained else self.workspace_root
            if retained and (self._explicit_run_dir is None or not test_root.is_relative_to(
                (self._explicit_run_dir / "worktrees").resolve()
            )):
                raise ValueError("保留的并行工作区路径无效。")
            for raw in node.test_files:
                rel = raw.replace("\\", "/")
                path = (test_root / rel).resolve()
                if (rel.startswith("tests/") and path.is_relative_to(test_root)
                        and not is_test_infrastructure(rel) and path.is_file()):
                    node.external_test_digests[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
        node.retry_checkpoint_base_sha = (
            None if node.verification_evidence.get("retained_worktree") else head.stdout.strip()
        )
        state.execution_order.remove(node_id)
        state.execution_order.insert(0, node_id)
        state.status = "running"
        state.current_node_id = node_id
        state.escalation_summary = ""
        state.plan_approved = True

    def _preflight_environment(self, state: ProjectState, run_dir: Path) -> PipelineResult | None:
        """Validate the runner before the first planning/model call, preserving the workspace."""
        if self.config.read_only_audit or not self.config.gate.preflight_environment:
            return None
        events_path, state_path = run_dir / "events.jsonl", run_dir / "state.json"
        bus = self._explicit_event_bus or EventBus(run_id=state.run_id, events_path=events_path)
        gate = IntegrationGate(self.workspace_root, config=self.config.gate,
                               venv_path=self.venv_path, log_dir=run_dir / "tool_logs")
        check = gate.preflight()
        bus.emit("ENVIRONMENT_PREFLIGHT", summary="测试环境预检通过" if check.passed else "测试环境预检失败",
                 data=check.model_dump(), log_path=check.log_path)
        if check.passed:
            return None
        state.status = "escalated"
        state.escalation_summary = "测试环境预检失败，尚未调用规划或编码模型。\n" + (check.output or check.error or "")[-1200:]
        state.save(state_path)
        bus.emit("PIPELINE_ESCALATED", summary=state.escalation_summary,
                 data={"failure_origin": "environment"}, log_path=check.log_path)
        return PipelineResult(status=state.status, state=state, state_path=str(state_path),
                              events_path=str(events_path), completed_nodes=state.completed_node_ids(),
                              message=state.escalation_summary)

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

            if self.config.read_only_audit:
                return self._run_read_only_audit(
                    state=state,
                    admin_exec=admin_exec,
                    event_bus=event_bus,
                    state_path=state_path,
                    events_path=events_path,
                )

            replan_feedback = ""
            if state.replan_history:
                last_rp = state.replan_history[-1]
                replan_feedback = (
                    f"Replan #{last_rp.replan_index} after node '{last_rp.triggered_by_node_id}' "
                    f"({last_rp.breaker_reason}): {last_rp.evidence}"
                )

            while True:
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
                            replan_feedback = f"Human reviewer rejected previous plan: {decision.note}"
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
        planner = PlanningService(
            workspace_root=self.workspace_root,
            router=self.router,
            context_packer=self.context_packer,
            architect_max_steps=self.config.architect_max_steps,
            max_plan_validation_retries=self.config.max_plan_validation_retries,
            global_rules_prompt=self.config.global_rules_prompt,
            project_memory_prompt=self.config.project_memory_prompt,
            enforce_chinese_output=self.config.enforce_chinese_output,
            steering_callback=self.steering_callback,
            sync_cost_fn=self._sync_cost_summary,
            step_emitter_factory=self._make_step_emitter,
        )
        return planner.run_architect_and_validate(
            state=state,
            admin_exec=admin_exec,
            event_bus=event_bus,
            state_path=state_path,
            replan_feedback=replan_feedback,
        )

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
    ) -> tuple[CLITurnResult | None, PipelineResult | None]:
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
                        reason=sig.message or f"Operator {sig.action} before CLI turn.",
                    )

            seat_id = seat["seat_id"]
            seat_title = seat["title"]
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
            )
            if outcome.ok:
                # Guard against silent no-op CLI turns (e.g. CLI exits 0 after printing text without editing src/).
                # Check ONLY permitted paths here so Layer-4 audit still detects & reports forbidden test edits.
                diff_paths = list(node.target_files) if node.target_files else ["src"]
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
                summary=(
                    f"{seat_title} 触发保护冷却 ({outcome.failure_kind}): "
                    f"{outcome.error}"
                ),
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
                    summary=(
                        f"零卡死自动接力: {seat_title} → {to_label} "
                        "(Worktree 已原子回滚)"
                    ),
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
        node_base_sha = state.last_good_commit_sha or self._ensure_git_baseline(state, admin_exec)
        state.current_node_id = node.id
        node.status = "in_progress"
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

        breaker = LoopCircuitBreaker(
            CircuitBreakerConfig(
                max_fix_rounds=self.config.max_fix_rounds,
                max_consecutive_same_error=self.config.max_consecutive_same_error,
                oscillation_window=self.config.oscillation_window,
                max_no_progress_rounds=self.config.max_no_progress_rounds,
                max_node_duration_sec=self.config.max_node_duration_sec,
            )
        )
        gate = IntegrationGate(
            self.workspace_root,
            config=self.config.gate,
            log_dir=tool_log_dir,
            venv_path=self.venv_path,
            baseline_sha=node_base_sha,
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
                amendment_notes_for_tester += note_line
                amendment_notes_for_coder += note_line
            elif req.node_id == node.id and req.status == "rejected":
                amendment_notes_for_coder += (
                    f"- Rejected amendment `{req.request_id}`: {req.decision_note}\n"
                )

        round_num = node.fix_rounds
        while True:
            round_num += 1
            node.fix_rounds = round_num

            if node.next_role != "tester":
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
                    diff_res = coder_executor.git_diff(base_ref=node_base_sha, paths=["src"])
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

                # 5-Layer Zero-Stall Dispatch respecting user-selected routing priority:
                # - cli_first: VIP CLIs -> backup VIP CLIs -> API CoderAgent
                # - api_first: API CoderAgent -> (on API/budget failure) backup VIP CLIs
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
                        amendment_notes=amendment_notes_for_coder,
                        coder_worker_id=coder_worker_id,
                        coder_model_override=coder_model_override,
                        preferred_cli_seat_id=preferred_cli_seat_id,
                        has_api_fallback=True,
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
                            amendment_notes=amendment_notes_for_coder,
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
                        amendment_notes=amendment_notes_for_coder,
                        event_bus=event_bus,
                        coder_worker_id=coder_worker_id,
                        coder_model_override=coder_model_override,
                    )
                    if (
                        self.cli_worker_manager is not None
                        and coder_res.status not in ("completed", "paused", "aborted")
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
                                amendment_notes=amendment_notes_for_coder,
                                coder_worker_id=coder_worker_id,
                                coder_model_override=coder_model_override,
                                preferred_cli_seat_id=preferred_cli_seat_id,
                                has_api_fallback=False,
                            )
                            if cli_term is not None:
                                return cli_term, None
                            if cli_outcome is not None:
                                active_coder_wid = cli_outcome.seat_id
                                active_coder_model = cli_outcome.title
                                coder_res = None

                # Layer 4: Deterministic post-Coder file audit (catches any bypass outside src/ or target_files)
                coder_audit = coder_executor.git_audit_changed_files(enforce_restore_forbidden=True)
                if not coder_audit.ok and coder_audit.metadata.get("violations"):
                    event_bus.emit(
                        "AUDIT_VIOLATION",
                        node_id=node.id,
                        role="coder",
                        summary=coder_audit.error or "核心开发尝试修改越权文件，已自动拦截还原。",
                        data=coder_audit.metadata,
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
                    "\n\n".join(coder_res.reasoning_trace[-3:])[:2000]
                    if coder_res is not None
                    else ""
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
                    pending = self._resolve_contract_amendment(
                        amend_req, state=state, node=node, event_bus=event_bus,
                        state_path=state_path, events_path=events_path,
                    )
                    if pending is not None:
                        return pending, None
                    note = f"- {amend_req.status}: {amend_req.proposed_change} ({amend_req.decision_note})\n"
                    amendment_notes_for_tester += note
                    amendment_notes_for_coder += note

                # If Coder failed before producing valid output (e.g. max_steps / validation_failed)
                if coder_res is not None and coder_res.status != "completed":
                    raw_err = coder_res.error or f"Coder failed with status={coder_res.status}"
                    src_diff_res = admin_exec.git_diff(base_ref=node_base_sha, paths=["src"])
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
                    continue

            # ------------------------------------------------------------------
            # 2. TESTER TURN (write-locked to tests/ + locked contract denylist)
            # ------------------------------------------------------------------
            approved_unlocked = state.approved_amendment_files(node.id)
            effective_locked_tests = [
                p for p in sorted(set(node.locked_test_files) | set(node.external_test_digests))
                if p not in approved_unlocked
            ]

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
                    target_files=list(dict.fromkeys([*node.test_files, *approved_unlocked])),
                    write_denylist=effective_locked_tests,
                    shell_timeout_sec=self.config.shell_timeout_sec,
                    shell_allowlist_mode=self.config.shell_allowlist_mode,
                ),
                tool_log_dir=tool_log_dir,
                extra_env=py_env,
            )
            diff_for_tester_res = tester_executor.git_diff(base_ref=node_base_sha, paths=["src"])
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
            tester = TesterAgent(
                router=self.router,
                executor=tester_executor,
                max_steps=self.config.tester_max_steps,
                global_rules_prompt=self.config.global_rules_prompt,
                model_override=tester_model_override,
            )
            tester_res = tester.verify(
                node=node,
                context_packet=tester_context,
                round_num=round_num,
                coder_summary=("" if node.external_repair_validation and round_num == 1
                               else node.last_coder_summary),
                coder_diff=coder_diff_for_tester,
                locked_test_files=effective_locked_tests,
                amendment_notes=amendment_notes_for_tester,
                failure_feedback=(node.last_failure.raw_excerpt if node.last_failure
                                  and not (node.external_repair_validation and round_num == 1) else ""),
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

            if tester_res.status in ("budget_exceeded", "paused", "aborted", "llm_error"):
                if node.external_repair_validation and tester_res.status != "paused":
                    return self._stop_external_validation(
                        state, node, state_path, events_path, event_bus, round_num,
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

            tester_report = (
                tester_res.parsed if isinstance(tester_res.parsed, TesterReport) else None
            )
            node.last_tester_summary = (
                tester_report.summary if tester_report is not None else tester_res.content[:400]
            )

            # Record locked vs debug test tiers so future rounds enforce contract locking
            self._update_node_test_tiers(node, tester_report)

            for req in state.amendment_requests:
                if req.node_id == node.id and req.status == "approved" and not req.applied:
                    req.applied = True  # An approval grants one editing turn, not a permanent unlock.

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

            if tester_report is not None and tester_report.amendment_request is not None:
                if node.external_repair_validation:
                    draft = tester_report.amendment_request
                    return self._stop_external_validation(
                        state, node, state_path, events_path, event_bus, round_num,
                        f"测试需要进一步修订：{draft.reason}\n{draft.proposed_change}",
                    ), None
                request = tester_report.amendment_request.to_request(node.id, requested_by="tester")
                node.next_role = "tester"
                pending = self._resolve_contract_amendment(
                    request, state=state, node=node, event_bus=event_bus,
                    state_path=state_path, events_path=events_path,
                )
                if pending is not None:
                    return pending, None
                amendment_notes_for_tester += (
                    f"- {request.status}: {request.proposed_change} ({request.decision_note})\n"
                )
                # Count amendment iterations too, so an agent cannot loop forever on appeals.
                terminal, feedback = self._handle_round_failure(
                    state=state, node=node, breaker=breaker, admin_exec=admin_exec,
                    event_bus=event_bus, state_path=state_path, events_path=events_path,
                    node_base_sha=node_base_sha, round_num=round_num, source="test_authoring",
                    raw_error=f"Test amendment {request.status}: {request.reason}; {request.decision_note}",
                    diff_hash=manifest_digest(workspace_manifest(self.workspace_root)), failed_count=None,
                )
                if terminal is not None or feedback is not None:
                    return terminal, feedback
                continue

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
                tester_reasoning_preview = localized_tester.get(
                    "reasoning", tester_reasoning_preview
                )

            # ------------------------------------------------------------------
            # 3. DETERMINISTIC INTEGRATION GATE (AST + Lint/Typecheck + Pytest)
            # ------------------------------------------------------------------
            scoped_tests = (
                list(dict.fromkeys([*node.test_files, *node.locked_test_files]))
                if self.config.scoped_node_tests
                else None
            )
            gate.approved_test_files = {
                p for request in state.amendment_requests
                if request.node_id == node.id and request.status == "approved"
                for p in request.target_test_files
            }
            for rel, digest in node.external_test_digests.items():
                path = (self.workspace_root / rel).resolve()
                if (path.is_relative_to(self.workspace_root) and path.is_file()
                        and hashlib.sha256(path.read_bytes()).hexdigest() == digest):
                    gate.approved_test_files.add(rel)
            gate_report = gate.verify(scoped_test_files=scoped_tests)
            failed_checks = [c for c in gate_report.checks if not c.passed]
            if (len(failed_checks) == 1 and failed_checks[0].name == "linter"
                    and self.config.gate.linter_command is None
                    and failed_checks[0].command and " -m ruff check " in failed_checks[0].command):
                repaired = repair_long_test_assertions(
                    self.workspace_root, failed_checks[0].output,
                    {p.replace("\\", "/") for p in node.test_files},
                )
                if repaired:
                    event_bus.emit("TEST_FORMAT_REPAIRED", node_id=node.id,
                                   summary="已安全调整测试断言换行，正在重新执行全部门禁。",
                                   data={"files": repaired, "original_evidence_id": gate_report.evidence_id})
                    gate_report = gate.verify(scoped_test_files=scoped_tests)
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
            tester_claimed_pass = (
                tester_res.status == "completed" and tester_report is not None
                and tester_report.passed is True
            )
            if tester_report is not None and tester_report.passed != gate_report.passed:
                event_bus.emit("VERIFICATION_MISMATCH", node_id=node.id, role="tester",
                               summary="测试报告与门禁结果不一致，请同时检查验收判断和执行证据。",
                               data={"reported_passed": tester_report.passed,
                                     "verified_passed": gate_report.passed,
                                     "evidence_id": gate_report.evidence_id})
            if not gate_report.passed:
                node.last_tester_summary = "验证未通过：" + gate_report.combined_failure_output[:600]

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
                    "verified_passed": gate_report.passed and tester_claimed_pass and not tester_audit_violation,
                    "failed_count": gate_report.failed_test_count,
                    "passed_count": gate_report.passed_test_count,
                    "failure_output": gate_report.combined_failure_output[:1000],
                    "verification": gate_report.model_dump(),
                    "reasoning_preview": tester_reasoning_preview,
                    "tool_traces": [t.model_dump() for t in tester_res.tool_traces[-10:]],
                    "locked_test_files": node.locked_test_files,
                    "debug_test_files": node.debug_test_files,
                },
            )

            delivery_ok = True
            delivery_failure = ""
            if tester_claimed_pass and gate_report.passed and not tester_audit_violation:
                delivery_ok, delivery_failure, repair_role, review_stop = self._review_delivery(
                    node=node, gate_report=gate_report, admin_exec=admin_exec,
                    node_base_sha=node_base_sha, event_bus=event_bus,
                )
                if review_stop is not None:
                    if node.external_repair_validation:
                        return self._stop_external_validation(
                            state, node, state_path, events_path, event_bus, round_num, delivery_failure,
                        ), None
                    return self._abort_or_escalate_node(
                        state=state, node=node, admin_exec=admin_exec, event_bus=event_bus,
                        state_path=state_path, events_path=events_path, rollback_sha=node_base_sha,
                        role="critic", agent_status=review_stop, reason=delivery_failure,
                    ), None
                if not delivery_ok:
                    node.next_role = repair_role
            if gate_report.passed and manifest_digest(workspace_manifest(self.workspace_root)) != gate_report.output_digest:
                delivery_ok = False
                delivery_failure = "Verification inputs changed after execution; verification must run again."
                node.next_role = "tester"
            if tester_claimed_pass and gate_report.passed and not tester_audit_violation and delivery_ok:
                # Squash WIP commits into one atomic verified checkpoint on node_base_sha!
                ckpt_res = admin_exec.git_squash_checkpoint(
                    base_sha=node.retry_checkpoint_base_sha or node_base_sha,
                    message=f"checkpoint({node.id}): {node.title}",
                )
                if not ckpt_res.ok:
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
                            reason=f"Git checkpoint commit failed: {ckpt_res.error}",
                        ),
                        None,
                    )

                ckpt_sha = str(ckpt_res.metadata["commit_sha"])
                state.record_checkpoint(
                    git_commit_sha=ckpt_sha,
                    label=f"node:{node.id}",
                    node_id=node.id,
                )
                node.status = "completed"
                node.external_repair_validation = False
                node.retry_active = False
                node.retry_checkpoint_base_sha = None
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
            node.next_role = (
                "tester" if (not delivery_ok and node.next_role == "tester")
                or tester_audit_violation
                or (tester_report is not None and tester_report.failure_origin == "test")
                or gate_report.failure_origin == "test"
                or (gate_report.passed and not tester_claimed_pass
                    and (tester_report is None or tester_report.failure_origin == "unknown"))
                else "coder"
            )
            if delivery_failure:
                failure_chunks.append(delivery_failure)
            if tester_audit_violation:
                failure_source = "security_audit"
                failure_chunks.append(
                    f"[SECURITY AUDIT VIOLATION] {tester_audit.error}\n{tester_audit.output}"
                )
            if not gate_report.passed:
                failure_source = "integration_gate"
                failure_chunks.append(gate_report.combined_failure_output)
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
                    state, node, state_path, events_path, event_bus, round_num, raw_failure,
                ), None

            if gate_report.failure_origin == "environment" or environment_failure(raw_failure):
                failure_source = "environment"
            elif node.next_role == "tester":
                failure_source = "test_authoring"
            src_diff_hash = (manifest_digest(workspace_manifest(self.workspace_root))
                             if node.next_role == "tester" else compute_diff_hash(coder_diff_for_tester))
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
                source=failure_source,  # type: ignore[arg-type]
                raw_error=raw_failure,
                diff_hash=src_diff_hash,
                failed_count=failed_cnt,
                log_path=gate_log_path,
            )
            if terminal is not None or replan_fb is not None:
                return terminal, replan_fb

    def _stop_external_validation(
        self, state: ProjectState, node: TaskNode, state_path: Path, events_path: Path,
        event_bus: EventBus, round_num: int, reason: str,
    ) -> PipelineResult:
        """Return control to the user without reverting externally repaired work."""
        failure = NodeFailureRecord(round_num=round_num, source="tester", category="unknown",
                                    summary=reason[:180], raw_excerpt=reason[:4000])
        node.last_failure = failure
        node.failure_history.append(failure)
        node.status = "blocked"
        node.verification_evidence["recovery_preserved"] = "external_validation"
        state.status = "escalated"
        state.escalation_summary = "手动修复后的验证未通过，现场已保留；请继续修复或选择软重启。\n" + reason[:1200]
        self._sync_cost_summary(state)
        state.save(state_path)
        event_bus.emit("PIPELINE_ESCALATED", node_id=node.id, role="tester",
                       summary=state.escalation_summary, data={"workspace_preserved": True})
        return PipelineResult(status=state.status, state=state, state_path=str(state_path),
                              events_path=str(events_path), completed_nodes=state.completed_node_ids(),
                              message=state.escalation_summary)

    def _resolve_contract_amendment(
        self, request: ContractAmendmentRequest, *, state: ProjectState, node: TaskNode,
        event_bus: EventBus, state_path: Path, events_path: Path,
    ) -> PipelineResult | None:
        """Validate scope before invoking a reviewer; persist pending decisions for resume."""
        if self.config.enforce_chinese_output:
            localized = self._chinese_guard().ensure_chinese_fields(
                {"reason": request.reason, "proposed_change": request.proposed_change}, node_id=node.id,
            )
            request.reason = localized.get("reason", request.reason)
            request.proposed_change = localized.get("proposed_change", request.proposed_change)
        allowed = set(node.test_files) | set(node.locked_test_files)
        normalized = [p.replace("\\", "/") for p in request.target_test_files]
        valid = bool(normalized) and all(
            p in allowed and p.startswith("tests/") and ".." not in p.split("/")
            and not is_test_infrastructure(p)
            and (self.workspace_root / p).resolve().is_relative_to(self.workspace_root)
            for p in normalized
        )
        request.target_test_files = normalized
        state.amendment_requests.append(request)
        event_bus.emit("CONTRACT_AMENDMENT_REQUESTED", node_id=node.id, role=request.requested_by,
                       summary=f"申请修订测试：{request.reason[:160]}", data=request.model_dump())
        if not valid:
            decision = ApprovalDecision(decision="rejected", decided_by="scope_guard",
                                        note="Only declared contract test files may be amended; test infrastructure is protected.")
        else:
            decision = (self.amendment_callback(request, state) if self.amendment_callback
                        else ApprovalDecision(decision="pending", note="Awaiting independent test review."))
        request.status = "pending" if decision.decision == "pending" else decision.decision
        request.decision_note = decision.note
        request.decided_by = decision.decided_by
        if decision.decision == "pending":
            node.next_role = "tester"
            state.status = "waiting_for_approval"
            self._sync_cost_summary(state)
            state.save(state_path)
            event_bus.emit("WAIT_FOR_APPROVAL", node_id=node.id, role=request.requested_by,
                           summary="等待测试修订审查。", data=request.model_dump())
            return PipelineResult(status=state.status, state=state, state_path=str(state_path),
                                  events_path=str(events_path), completed_nodes=state.completed_node_ids(),
                                  message="等待测试修订审查。")
        event_bus.emit("CONTRACT_AMENDMENT_RESOLVED", node_id=node.id, role=request.requested_by,
                       summary=f"测试修订结果：{request.status}。{decision.note}", data=request.model_dump())
        state.save(state_path)
        return None

    def _review_delivery(
        self, *, node: TaskNode, gate_report: IntegrationGateReport, admin_exec: LocalExecutor,
        node_base_sha: str, event_bus: EventBus,
    ) -> tuple[bool, str, str, str | None]:
        """Review actual code/tests after execution, before the verified checkpoint."""
        if not self.config.review_delivery or not getattr(self.config, "enable_critic_review", True):
            return True, "", "coder", None
        diff = admin_exec.git_diff(base_ref=node_base_sha, paths=["src", "tests"])
        if not diff.ok:
            return False, "Unable to read final diff for independent review.", "tester", "verification_error"
        event_bus.emit("DELIVERY_REVIEW_STARTED", node_id=node.id, role="critic",
                       summary="开始审查最终代码、测试差异与验收证据。")
        critic = CriticAgent(router=self.router,
                             max_steps=getattr(self.config, "critic_max_steps", 12),
                             executor=self._make_role_executor(
                                 policy=ExecutorPolicy.for_role("critic"), tool_log_dir=admin_exec.log_dir),
                             global_rules_prompt=self.config.global_rules_prompt)
        result = critic.review_delivery(
            node=node, git_diff=diff.output, verification=gate_report.model_dump_json(),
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
        passed = bool(result.status == "completed" and review and review.approved and not review.has_blockers)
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
        return passed, ("" if passed else failure_text), review.repair_role if review else "tester", stop

    def _update_node_test_tiers(
        self, node: TaskNode, tester_report: TesterReport | None
    ) -> None:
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
            if (
                norm.startswith("tests/")
                and (self.workspace_root / norm).is_file()
            ):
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
    ) -> tuple[PipelineResult | None, str | None]:
        return RecoveryService(sync_cost_fn=self._sync_cost_summary).handle_round_failure(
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
