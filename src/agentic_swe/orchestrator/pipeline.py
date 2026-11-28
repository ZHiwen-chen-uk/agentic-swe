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

import os
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from agentic_swe.agents.architect import ArchitectAgent, ArchitectPlan
from agentic_swe.agents.base_agent import AgentRunResult, SteeringSignal
from agentic_swe.agents.coder import CoderAgent, CoderReport
from agentic_swe.agents.tester import TesterAgent, TesterReport
from agentic_swe.config import OrchestratorSettings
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
from agentic_swe.orchestrator.gates import IntegrationGate, IntegrationGateConfig
from agentic_swe.orchestrator.validators import validate_task_dag
from agentic_swe.tools.executor import LocalExecutor
from agentic_swe.tools.schemas import ExecutorPolicy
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
    read_only_audit: bool = False
    scoped_node_tests: bool = False
    global_rules_prompt: str = ""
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
        items: list[dict[str, Any]] = []
        lines: list[str] = [f"共拆分为 {len(plan.nodes)} 个任务节点："]
        for idx, n in enumerate(plan.nodes, start=1):
            deps = ", ".join(n.depends_on) if n.depends_on else "无（可直接并行启动）"
            targets = ", ".join(n.target_files) if n.target_files else "（只读/无改动）"
            tests = ", ".join(n.test_files) if n.test_files else "（由测试工位自动补全）"
            items.append(
                {
                    "id": n.id,
                    "title": n.title,
                    "depends_on": list(n.depends_on),
                    "target_files": list(n.target_files),
                    "test_files": list(n.test_files),
                    "acceptance_criteria": list(n.acceptance_criteria[:4]),
                }
            )
            lines.append(
                f"{idx}. [{n.id}] {n.title}\n"
                f"   · 分配给核心开发（Coder）：{targets}\n"
                f"   · 分配给质量测试（Tester）：{tests}\n"
                f"   · 前置依赖：{deps}"
            )
        return items, "\n".join(lines)

    @staticmethod
    def _make_step_emitter(
        event_bus: EventBus,
        *,
        role: str,
        worker_id: str | None = None,
        node_id: str | None = None,
    ) -> Callable[[dict[str, Any]], None]:
        def _emit(info: dict[str, Any]) -> None:
            step = info.get("step")
            max_steps = info.get("max_steps")
            action = str(info.get("action_summary") or "").strip()
            event_bus.emit(
                "AGENT_STEP",
                node_id=node_id or info.get("node_id"),
                role=role,
                summary=f"[{role}] Step {step}/{max_steps}: {action}"[:180],
                data={
                    **info,
                    "worker_id": worker_id or f"station_{role}",
                },
            )

        return _emit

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
        state.status = "planning"
        state.save(state_path)
        list_res = admin_exec.list_dir(".", max_depth=3)
        repo_overview = list_res.output if list_res.ok else ""
        wiki_index = self.context_packer.wiki_repo.list_index()

        event_bus.emit(
            "ARCHITECT_STARTED",
            role="architect",
            summary="Architect read-only audit & consultation started.",
            data={"read_only_audit": True, "worker_id": "station_architect"},
        )
        architect = ArchitectAgent(
            router=self.router,
            executor=admin_exec,
            max_steps=self.config.architect_max_steps,
            global_rules_prompt=self.config.global_rules_prompt,
        )
        res = architect.audit(
            goal=state.goal,
            repo_overview=repo_overview,
            repo_map=repo_map,
            wiki_index=wiki_index,
            steering_callback=self.steering_callback,
            step_callback=self._make_step_emitter(
                event_bus, role="architect", worker_id="station_architect"
            ),
        )
        if res.status in ("paused", "aborted", "budget_exceeded", "llm_error", "self_exited"):
            terminal: PipelineStatus = (
                "paused"
                if res.status == "paused"
                else ("aborted" if res.status == "aborted" else "escalated")
            )
            state.status = terminal
            state.escalation_summary = res.error or f"Architect audit stopped with {res.status}."
            self._sync_cost_summary(state)
            state.save(state_path)
            ev_type = (
                "PIPELINE_PAUSED"
                if terminal == "paused"
                else ("PIPELINE_ABORTED" if terminal == "aborted" else "PIPELINE_ESCALATED")
            )
            event_bus.emit(ev_type, role="architect", summary=state.escalation_summary)
            return PipelineResult(
                status=terminal,
                state=state,
                state_path=str(state_path),
                events_path=str(events_path),
                completed_nodes=[],
                message=state.escalation_summary,
            )

        report_text = res.content.strip() or "只读分析已完成，但模型未返回正文内容。"
        reasoning_preview = "\n\n".join(res.reasoning_trace[-3:])[:2500]
        state.plan_summary = report_text
        state.status = "completed"
        self._sync_cost_summary(state)
        state.save(state_path)
        event_bus.emit(
            "ARCHITECT_PLAN_CREATED",
            role="architect",
            summary=f"只读架构分析完成：{report_text[:120]}",
            data={
                "read_only_audit": True,
                "node_ids": [],
                "summary": report_text,
                "allocation": [],
                "allocation_text": "当前处于「📖 只读分析」模式：仅由方案决策官只读查阅源码并输出报告，未派发任何代码修改任务。",
                "reasoning_preview": reasoning_preview,
                "tool_traces": [t.model_dump() for t in res.tool_traces[-10:]],
                "worker_id": "station_architect",
            },
        )
        event_bus.emit(
            "PIPELINE_COMPLETED",
            role="architect",
            summary="只读架构分析与自检已完成（未对代码仓库进行任何修改）。",
            data={"read_only_audit": True, "cost_summary": state.cost_summary},
        )
        return PipelineResult(
            status="completed",
            state=state,
            state_path=str(state_path),
            events_path=str(events_path),
            completed_nodes=[],
            message="Read-only audit completed successfully.",
        )

    def _make_admin_executor(self, tool_log_dir: Path) -> LocalExecutor:
        return LocalExecutor(
            self.workspace_root,
            policy=ExecutorPolicy(
                role="architect",
                write_allowlist=[],
                allow_shell=False,
                shell_timeout_sec=self.config.shell_timeout_sec,
            ),
            log_dir=tool_log_dir,
            venv_path=self.venv_path,
            extra_env=self._pythonpath_env(),
        )

    def _ensure_git_baseline(self, state: ProjectState, admin_exec: LocalExecutor) -> str:
        """Ensure workspace is a valid Git repository with a clean baseline commit SHA."""
        is_repo = self._run_git(["rev-parse", "--is-inside-work-tree"])
        if is_repo.returncode != 0:
            if not self.config.auto_init_git:
                raise RuntimeError(
                    f"Workspace '{self.workspace_root}' is not a Git repository and auto_init_git=False."
                )
            init_proc = self._run_git(["init"])
            if init_proc.returncode != 0:
                raise RuntimeError(f"git init failed: {init_proc.stderr.strip()}")

        head_check = self._run_git(["rev-parse", "--verify", "HEAD"])
        if head_check.returncode != 0:
            self._run_git(["add", "-A", "--", ".", ":(exclude).agent_logs", ":(exclude).agent_swe"])
            commit_proc = self._run_git(
                [
                    "-c",
                    "user.name=AgenticSWE",
                    "-c",
                    "user.email=agent@local",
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
        return self._execute(state=state, run_dir=run_dir, resumed=False)

    def resume(
        self,
        state_path: str | Path,
        *,
        plan_approval: ApprovalDecision | None = None,
        amendment_decisions: dict[str, ApprovalDecision] | None = None,
    ) -> PipelineResult:
        """Resume a paused or waiting_for_approval pipeline from state.json."""
        spath = Path(state_path).resolve()
        state = ProjectState.load(spath)
        run_dir = self._explicit_run_dir if self._explicit_run_dir is not None else spath.parent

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

        return self._execute(state=state, run_dir=run_dir, resumed=True)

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
            admin_exec = self._make_admin_executor(tool_log_dir)
            baseline_sha = self._ensure_git_baseline(state, admin_exec)

            if resumed:
                event_bus.emit(
                    "PIPELINE_RESUMED",
                    summary=f"Resumed pipeline run '{state.run_id}' from {state.status}.",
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
                            summary="Plan ready and waiting for human approval.",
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
                            message=decision.note or "Waiting for plan approval.",
                        )
                    if decision.decision == "rejected":
                        event_bus.emit(
                            "APPROVAL_DECISION",
                            summary=f"Plan rejected by {decision.decided_by}: {decision.note}",
                            data=decision.model_dump(),
                        )
                        if state.replan_count < state.max_replans:
                            state.replan_count += 1
                            rollback_sha = state.last_good_commit_sha or baseline_sha
                            state.replan_history.append(
                                ReplanRecord(
                                    replan_index=state.replan_count,
                                    reason="Plan rejected during approval gate.",
                                    rollback_to_sha=rollback_sha,
                                    evidence=decision.note,
                                )
                            )
                            replan_feedback = f"Human reviewer rejected previous plan: {decision.note}"
                            state.status = "replanning"
                            state.save(state_path)
                            event_bus.emit(
                                "REPLAN_TRIGGERED",
                                summary=f"Replan #{state.replan_count} triggered by plan rejection.",
                                data={"note": decision.note},
                            )
                            continue
                        state.status = "aborted"
                        state.escalation_summary = f"Plan rejected and max_replans exhausted: {decision.note}"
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
                        summary=f"Plan approved by {decision.decided_by}.",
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
                        f"All {len(state.completed_node_ids())} DAG nodes completed cleanly "
                        f"(HEAD={state.last_good_commit_sha})."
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
        state.status = "planning"
        state.save(state_path)

        events_path = state_path.parent / "events.jsonl"
        list_res = admin_exec.list_dir(".", max_depth=3)
        repo_overview = list_res.output if list_res.ok else ""
        wiki_index = self.context_packer.wiki_repo.list_index()
        completed_nodes = [
            state.nodes[nid]
            for nid in state.completed_node_ids()
            if nid in state.nodes
        ]
        completed_map = {n.id: n for n in completed_nodes}

        validation_errors: list[str] | None = None
        max_attempts = self.config.max_plan_validation_retries + 1

        for attempt in range(1, max_attempts + 1):
            event_bus.emit(
                "ARCHITECT_STARTED",
                role="architect",
                summary=f"方案决策官开始第 {attempt}/{max_attempts} 次规划（重规划次数={state.replan_count}）。",
            )
            architect = ArchitectAgent(
                router=self.router,
                executor=admin_exec,
                max_steps=self.config.architect_max_steps,
                global_rules_prompt=self.config.global_rules_prompt,
            )
            res = architect.plan(
                goal=state.goal,
                repo_overview=repo_overview,
                wiki_index=wiki_index,
                completed_nodes=completed_nodes or None,
                replan_feedback=replan_feedback,
                validation_errors=validation_errors,
                steering_callback=self.steering_callback,
                step_callback=self._make_step_emitter(
                    event_bus, role="architect", worker_id="station_architect"
                ),
            )

            if res.status in ("paused", "aborted", "budget_exceeded", "llm_error", "self_exited"):
                terminal: PipelineStatus = (
                    "paused"
                    if res.status == "paused"
                    else ("aborted" if res.status == "aborted" else "escalated")
                )
                state.status = terminal
                state.escalation_summary = res.error or f"Architect stopped with {res.status}."
                self._sync_cost_summary(state)
                state.save(state_path)
                ev_type = (
                    "PIPELINE_PAUSED"
                    if terminal == "paused"
                    else ("PIPELINE_ABORTED" if terminal == "aborted" else "PIPELINE_ESCALATED")
                )
                event_bus.emit(ev_type, role="architect", summary=state.escalation_summary)
                return PipelineResult(
                    status=terminal,
                    state=state,
                    state_path=str(state_path),
                    events_path=str(events_path),
                    completed_nodes=state.completed_node_ids(),
                    message=state.escalation_summary,
                )

            if res.status != "completed" or not isinstance(res.parsed, ArchitectPlan):
                validation_errors = [
                    res.error or f"Architect failed to produce valid ArchitectPlan (status={res.status})."
                ]
                event_bus.emit(
                    "DAG_VALIDATION_FAILED",
                    role="architect",
                    summary=validation_errors[0],
                    data={"attempt": attempt, "errors": validation_errors},
                )
                continue

            plan: ArchitectPlan = res.parsed
            alloc_items, alloc_text = self._build_plan_allocation(plan)
            event_bus.emit(
                "ARCHITECT_PLAN_CREATED",
                role="architect",
                summary=f"方案决策官提出 {len(plan.nodes)} 个任务节点：{plan.summary[:120]}",
                data={
                    "node_ids": [n.id for n in plan.nodes],
                    "summary": plan.summary,
                    "allocation": alloc_items,
                    "allocation_text": alloc_text,
                    "reasoning_preview": "\n\n".join(res.reasoning_trace[-3:])[:2500],
                    "tool_traces": [t.model_dump() for t in res.tool_traces[-10:]],
                    "worker_id": "station_architect",
                },
            )

            dag_res = validate_task_dag(
                plan,
                workspace_root=self.workspace_root,
                existing_completed_nodes=completed_map,
            )
            if dag_res.valid:
                task_nodes = [spec.to_task_node() for spec in plan.nodes]
                state.apply_plan(
                    summary=plan.summary,
                    nodes=task_nodes,
                    execution_order=dag_res.execution_order,
                    keep_completed=True,
                )
                state.plan_approved = False
                self._sync_cost_summary(state)
                state.save(state_path)
                event_bus.emit(
                    "DAG_VALIDATED",
                    role="architect",
                    summary=f"DAG validated cleanly: order={state.execution_order}",
                    data={"execution_order": state.execution_order, "warnings": dag_res.warnings},
                )
                return None

            validation_errors = dag_res.errors
            event_bus.emit(
                "DAG_VALIDATION_FAILED",
                role="architect",
                summary=f"DAG validation rejected plan ({len(dag_res.errors)} error(s)).",
                data={"attempt": attempt, "errors": dag_res.errors},
            )

        state.status = "escalated"
        state.escalation_summary = (
            f"Architect failed deterministic DAG validation after {max_attempts} attempts: "
            + "; ".join(validation_errors or ["unknown validation error"])
        )
        self._sync_cost_summary(state)
        state.save(state_path)
        event_bus.emit("PIPELINE_ESCALATED", role="architect", summary=state.escalation_summary)
        return PipelineResult(
            status="escalated",
            state=state,
            state_path=str(state_path),
            events_path=str(events_path),
            completed_nodes=state.completed_node_ids(),
            message=state.escalation_summary,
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
                    f"Packed {len(coder_context.slices)} verbatim slices "
                    f"({coder_context.total_chars} chars) for Coder."
                ),
                data={
                    "slice_refs": [f"{s.kind}:{s.ref_id}" for s in coder_context.slices],
                    "unresolved": coder_context.unresolved_refs,
                },
            )

            coder_executor = LocalExecutor(
                self.workspace_root,
                policy=ExecutorPolicy.for_role(
                    "coder",
                    target_files=node.target_files,
                    shell_timeout_sec=self.config.shell_timeout_sec,
                ),
                log_dir=tool_log_dir,
                venv_path=self.venv_path,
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
                    summary=coder_audit.error or "Coder modified forbidden files.",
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

            event_bus.emit(
                "CODER_FINISHED",
                node_id=node.id,
                role="coder",
                summary=f"核心开发第 {round_num} 轮完成（{finished_status}）：{node.last_coder_summary[:120]}",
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
                    "reasoning_preview": (
                        "\n\n".join(coder_res.reasoning_trace[-3:])[:2000]
                        if coder_res is not None
                        else ""
                    ),
                    "tool_traces": (
                        [t.model_dump() for t in coder_res.tool_traces[-10:]]
                        if coder_res is not None
                        else []
                    ),
                },
            )

            # Handle ContractAmendmentRequest protocol if Coder submitted an appeal
            if coder_report is not None and coder_report.amendment_request is not None:
                amend_req = coder_report.amendment_request.to_request(node.id)
                state.amendment_requests.append(amend_req)
                event_bus.emit(
                    "CONTRACT_AMENDMENT_REQUESTED",
                    node_id=node.id,
                    role="coder",
                    summary=f"Coder requested amendment for {amend_req.target_test_files}: {amend_req.reason[:120]}",
                    data=amend_req.model_dump(),
                )
                amend_decision = (
                    self.amendment_callback(amend_req, state)
                    if self.amendment_callback is not None
                    else ApprovalDecision(
                        decision="pending",
                        note="Contract amendment requires Critic/human approval.",
                    )
                )
                if amend_decision.decision == "pending":
                    state.status = "waiting_for_approval"
                    self._sync_cost_summary(state)
                    state.save(state_path)
                    event_bus.emit(
                        "WAIT_FOR_APPROVAL",
                        node_id=node.id,
                        summary=f"Paused for ContractAmendmentRequest '{amend_req.request_id}'.",
                        data=amend_req.model_dump(),
                    )
                    return (
                        PipelineResult(
                            status="waiting_for_approval",
                            state=state,
                            state_path=str(state_path),
                            events_path=str(events_path),
                            completed_nodes=state.completed_node_ids(),
                            message=f"Waiting for approval on amendment '{amend_req.request_id}'.",
                        ),
                        None,
                    )

                amend_req.status = amend_decision.decision
                amend_req.decision_note = amend_decision.note
                amend_req.decided_by = amend_decision.decided_by
                event_bus.emit(
                    "CONTRACT_AMENDMENT_RESOLVED",
                    node_id=node.id,
                    summary=f"Amendment '{amend_req.request_id}' {amend_req.status} by {amend_req.decided_by}.",
                    data=amend_req.model_dump(),
                )
                if amend_req.status == "approved":
                    amendment_notes_for_tester += (
                        f"- Approved amendment `{amend_req.request_id}` for "
                        f"{amend_req.target_test_files}: {amend_req.proposed_change} "
                        f"(reviewer note: {amend_req.decision_note})\n"
                    )
                else:
                    amendment_notes_for_coder += (
                        f"- Amendment `{amend_req.request_id}` REJECTED: {amend_req.decision_note}\n"
                    )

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
                p for p in node.locked_test_files if p not in approved_unlocked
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
                    f"Packed {len(tester_context.slices)} interface-scoped verbatim slices "
                    f"({tester_context.total_chars} chars) for Tester."
                ),
                data={
                    "slice_refs": [f"{s.kind}:{s.ref_id}" for s in tester_context.slices],
                    "unresolved": tester_context.unresolved_refs,
                },
            )

            tester_executor = LocalExecutor(
                self.workspace_root,
                policy=ExecutorPolicy.for_role(
                    "tester",
                    write_denylist=effective_locked_tests,
                    shell_timeout_sec=self.config.shell_timeout_sec,
                ),
                log_dir=tool_log_dir,
                venv_path=self.venv_path,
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
                coder_summary=node.last_coder_summary,
                coder_diff=coder_diff_for_tester,
                locked_test_files=effective_locked_tests,
                amendment_notes=amendment_notes_for_tester,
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
                    summary=tester_audit.error or "Tester modified forbidden or locked files.",
                    data=tester_audit.metadata,
                )

            if tester_res.status in ("budget_exceeded", "paused", "aborted", "llm_error"):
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

            event_bus.emit(
                "TESTER_FINISHED",
                node_id=node.id,
                role="tester",
                summary=(
                    f"质量测试第 {round_num} 轮完成"
                    f"（{'通过' if (tester_report and tester_report.passed) else '未通过'}）："
                    f"{node.last_tester_summary[:120]}"
                ),
                data={
                    "worker_id": tester_worker_id or "station_tester",
                    "model_alias": tester_model_override,
                    "status": tester_res.status,
                    "reported_passed": tester_report.passed if tester_report else False,
                    "output_summary": node.last_tester_summary,
                    "failed_count": tester_report.failed_count if tester_report else 0,
                    "failure_output": (tester_report.failure_output[:1000] if tester_report else ""),
                    "reasoning_preview": "\n\n".join(tester_res.reasoning_trace[-3:])[:2000],
                    "tool_traces": [t.model_dump() for t in tester_res.tool_traces[-10:]],
                    "locked_test_files": node.locked_test_files,
                    "debug_test_files": node.debug_test_files,
                },
            )

            # ------------------------------------------------------------------
            # 3. DETERMINISTIC INTEGRATION GATE (AST + Lint/Typecheck + Pytest)
            # ------------------------------------------------------------------
            scoped_tests = (
                list(dict.fromkeys([*node.test_files, *node.locked_test_files]))
                if self.config.scoped_node_tests
                else None
            )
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

            tester_claimed_pass = (
                tester_res.status == "completed"
                and tester_report is not None
                and tester_report.passed is True
            )

            if tester_claimed_pass and gate_report.passed and not tester_audit_violation:
                # Squash WIP commits into one atomic verified checkpoint on node_base_sha!
                ckpt_res = admin_exec.git_squash_checkpoint(
                    base_sha=node_base_sha,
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
                node.commit_sha = ckpt_sha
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

            src_diff_hash = compute_diff_hash(coder_diff_for_tester)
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

    def _update_node_test_tiers(
        self, node: TaskNode, tester_report: TesterReport | None
    ) -> None:
        """Promote declared contract tests on disk into node.locked_test_files."""
        debug_set = set(node.debug_test_files)
        locked_set = set(node.locked_test_files)

        if tester_report is not None:
            for p in tester_report.debug_test_files:
                norm = p.replace("\\", "/").lstrip("./")
                if norm.startswith("tests/"):
                    debug_set.add(norm)
            for p in tester_report.locked_test_files:
                norm = p.replace("\\", "/").lstrip("./")
                if norm.startswith("tests/") and (self.workspace_root / norm).is_file():
                    locked_set.add(norm)

        # Any Architect-declared test_files that exist on disk (and aren't debug-only) become locked
        for p in node.test_files:
            norm = p.replace("\\", "/").lstrip("./")
            if (
                norm.startswith("tests/")
                and norm not in debug_set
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
        decision = breaker.record_failure(
            raw_error,
            diff_hash=diff_hash,
            failed_count=failed_count,
        )
        fp = decision.fingerprint
        rec = NodeFailureRecord(
            round_num=round_num,
            source=source,  # type: ignore[arg-type]
            fingerprint_id=fp.fingerprint_id if fp else None,
            category=fp.category if fp else "unknown",
            summary=fp.summary if fp else raw_error[:180],
            raw_excerpt=raw_error[:4_000],
            log_path=log_path,
        )
        node.last_failure = rec
        node.failure_history.append(rec)

        event_bus.emit(
            "ERROR_FINGERPRINT",
            node_id=node.id,
            summary=f"Round {round_num} error [{rec.category}] fp={rec.fingerprint_id}: {rec.summary[:120]}",
            log_path=log_path,
            data={
                "round_num": round_num,
                "fingerprint_id": rec.fingerprint_id,
                "category": rec.category,
                "diff_hash": diff_hash,
                "failed_count": failed_count,
            },
        )

        if not decision.tripped:
            self._sync_cost_summary(state)
            state.save(state_path)
            return None, None

        # Breaker tripped -> roll back workspace atomically to last_good_commit_sha!
        event_bus.emit(
            "CIRCUIT_BREAKER_TRIPPED",
            node_id=node.id,
            summary=f"Circuit breaker tripped ({decision.reason}): {decision.evidence}",
            data={
                "reason": decision.reason,
                "recommended_action": decision.recommended_action,
                "fingerprint_id": rec.fingerprint_id,
                "evidence": decision.evidence,
            },
        )
        rb = admin_exec.git_rollback(node_base_sha)
        event_bus.emit(
            "ROLLBACK_EXECUTED",
            node_id=node.id,
            summary=f"Rolled back workspace to {node_base_sha[:10]} (ok={rb.ok}).",
            data={"commit_sha": node_base_sha, "ok": rb.ok, "error": rb.error},
        )

        node.status = "failed"
        event_bus.emit(
            "NODE_FAILED",
            node_id=node.id,
            summary=f"Node '{node.id}' failed after {round_num} round(s): {decision.reason}",
            data={"reason": decision.reason, "evidence": decision.evidence},
        )

        if decision.recommended_action == "replan" and state.replan_count < state.max_replans:
            state.replan_count += 1
            replan_rec = ReplanRecord(
                replan_index=state.replan_count,
                triggered_by_node_id=node.id,
                reason=f"Circuit breaker tripped ({decision.reason}) on node '{node.id}'.",
                breaker_reason=decision.reason,
                fingerprint_id=rec.fingerprint_id,
                rollback_to_sha=node_base_sha,
                evidence=decision.evidence,
            )
            state.replan_history.append(replan_rec)
            state.status = "replanning"
            state.plan_approved = False
            self._sync_cost_summary(state)
            state.save(state_path)

            event_bus.emit(
                "REPLAN_TRIGGERED",
                node_id=node.id,
                summary=f"Triggering Architect REPLAN #{state.replan_count}/{state.max_replans}.",
                data=replan_rec.model_dump(),
            )
            replan_fb = (
                f"Failed node: '{node.id}' ({node.title})\n"
                f"Breaker reason: {decision.reason}\n"
                f"Evidence: {decision.evidence}\n"
                f"Normalized error fingerprint: {rec.fingerprint_id} ({rec.category})\n"
                f"Latest diagnostic:\n{rec.raw_excerpt[:1500]}"
            )
            return None, replan_fb

        # Escalate to human (max_replans exhausted or non-replannable timeout/budget)
        state.status = "escalated"
        state.escalation_summary = (
            f"Escalated on node '{node.id}' ({decision.reason}; "
            f"replans used {state.replan_count}/{state.max_replans}): {decision.evidence}"
        )
        self._sync_cost_summary(state)
        state.save(state_path)
        event_bus.emit(
            "PIPELINE_ESCALATED",
            node_id=node.id,
            summary=state.escalation_summary,
            data={"reason": decision.reason, "rollback_to_sha": node_base_sha},
        )
        return (
            PipelineResult(
                status="escalated",
                state=state,
                state_path=str(state_path),
                events_path=str(events_path),
                completed_nodes=state.completed_node_ids(),
                message=state.escalation_summary,
            ),
            None,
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
        rb = admin_exec.git_rollback(rollback_sha)
        event_bus.emit(
            "ROLLBACK_EXECUTED",
            node_id=node.id,
            role=role,
            summary=f"Rolled back workspace to {rollback_sha[:10]} after {agent_status} (ok={rb.ok}).",
            data={"commit_sha": rollback_sha, "ok": rb.ok},
        )

        if agent_status == "paused":
            terminal: PipelineStatus = "paused"
            ev_type = "PIPELINE_PAUSED"
            node.status = "pending"
        elif agent_status == "aborted":
            terminal = "aborted"
            ev_type = "PIPELINE_ABORTED"
            node.status = "failed"
        else:
            terminal = "escalated"
            ev_type = "PIPELINE_ESCALATED"
            node.status = "failed"

        state.status = terminal
        state.escalation_summary = reason
        self._sync_cost_summary(state)
        state.save(state_path)
        event_bus.emit(ev_type, node_id=node.id, role=role, summary=reason)
        return PipelineResult(
            status=terminal,
            state=state,
            state_path=str(state_path),
            events_path=str(events_path),
            completed_nodes=state.completed_node_ids(),
            message=reason,
        )
