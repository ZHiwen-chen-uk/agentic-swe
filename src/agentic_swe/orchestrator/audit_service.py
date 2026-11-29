"""ReadOnlyAuditService: single-perspective & dual-perspective read-only codebase audits."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from agentic_swe.agents.architect import ArchitectAgent
from agentic_swe.agents.base_agent import SteeringSignal
from agentic_swe.agents.critic import CriticAgent
from agentic_swe.core.chinese_guard import ChineseOutputGuard, localize_status_label
from agentic_swe.core.event_bus import EventBus
from agentic_swe.core.llm_router import LLMRouter
from agentic_swe.core.state import DebateRoundRecord, PipelineStatus, ProjectState
from agentic_swe.knowledge.context_packer import ContextPacker
from agentic_swe.tools.executor import LocalExecutor
from agentic_swe.tools.schemas import ExecutorPolicy

if TYPE_CHECKING:
    from agentic_swe.orchestrator.pipeline import PipelineResult

SteeringCallback = Callable[[int], SteeringSignal | None]
StepEmitterFactory = Callable[..., Callable[[dict[str, Any]], None]]


class ReadOnlyAuditService:
    """Executes pure read-only Architect (and optional Red-Team Critic) architecture audits."""

    def __init__(
        self,
        *,
        workspace_root: Path,
        router: LLMRouter,
        context_packer: ContextPacker,
        architect_max_steps: int,
        critic_max_steps: int = 12,
        shell_timeout_sec: float = 60.0,
        global_rules_prompt: str = "",
        project_memory_prompt: str = "",
        enforce_chinese_output: bool = False,
        steering_callback: SteeringCallback | None = None,
        sync_cost_fn: Callable[[ProjectState], None] | None = None,
        step_emitter_factory: StepEmitterFactory | None = None,
    ) -> None:
        self.workspace_root = workspace_root
        self.router = router
        self.context_packer = context_packer
        self.architect_max_steps = architect_max_steps
        self.critic_max_steps = critic_max_steps
        self.shell_timeout_sec = shell_timeout_sec
        self.global_rules_prompt = global_rules_prompt
        self.project_memory_prompt = project_memory_prompt
        self.enforce_chinese_output = enforce_chinese_output
        self.steering_callback = steering_callback
        self._sync_cost = sync_cost_fn or (lambda _st: None)
        self._step_emitter_factory = step_emitter_factory

    def _make_step_cb(
        self, event_bus: EventBus, *, role: str, worker_id: str
    ) -> Callable[[dict[str, Any]], None] | None:
        if self._step_emitter_factory is None:
            return None
        return self._step_emitter_factory(event_bus, role=role, worker_id=worker_id)

    def run_single_audit(
        self,
        *,
        state: ProjectState,
        admin_exec: LocalExecutor,
        event_bus: EventBus,
        state_path: Path,
        events_path: Path,
        repo_map: str = "",
    ) -> PipelineResult:
        """Execute a pure read-only Architect analysis without modifying repository files."""
        from agentic_swe.orchestrator.pipeline import PipelineResult

        state.status = "planning"
        state.save(state_path)
        list_res = admin_exec.list_dir(".", max_depth=3)
        repo_overview = list_res.output if list_res.ok else ""
        wiki_index = self.context_packer.wiki_repo.list_index()

        event_bus.emit(
            "ARCHITECT_STARTED",
            role="architect",
            summary="方案决策官开始只读架构分析与自检。",
            data={"read_only_audit": True, "worker_id": "station_architect"},
        )
        architect = ArchitectAgent(
            router=self.router,
            executor=admin_exec,
            max_steps=self.architect_max_steps,
            global_rules_prompt=self.global_rules_prompt,
        )
        res = architect.audit(
            goal=state.goal,
            repo_overview=repo_overview,
            repo_map=repo_map,
            wiki_index=wiki_index,
            project_memory=self.project_memory_prompt,
            steering_callback=self.steering_callback,
            step_callback=self._make_step_cb(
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
            state.escalation_summary = (
                res.error or f"方案决策官只读分析中止（状态：{localize_status_label(res.status)}）。"
            )
            self._sync_cost(state)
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
        if self.enforce_chinese_output:
            guard = ChineseOutputGuard(self.router, enabled=True)
            report_text = guard.ensure_chinese_markdown(
                report_text, context_label="方案决策官只读架构分析报告", node_id="architect_audit"
            )
            reasoning_preview = guard.ensure_chinese_text(
                reasoning_preview, context_label="方案决策官推理摘要", node_id="architect_audit"
            )
        state.plan_summary = report_text
        state.status = "completed"
        self._sync_cost(state)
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

    def run_dual_audit(
        self,
        *,
        state: ProjectState,
        admin_exec: LocalExecutor,
        event_bus: EventBus,
        state_path: Path,
        events_path: Path,
        repo_map: str = "",
    ) -> PipelineResult:
        """Run dual-perspective read-only self-audit (Architect + Red-Team Critic)."""
        from agentic_swe.orchestrator.pipeline import PipelineResult

        state.status = "planning"
        state.save(state_path)
        list_res = admin_exec.list_dir(".", max_depth=3)
        repo_overview = list_res.output if list_res.ok else ""
        wiki_index = self.context_packer.wiki_repo.list_index()

        event_bus.emit(
            "ARCHITECT_STARTED",
            role="architect",
            summary="方案决策官开始双视角只读自检分析。",
            data={"read_only_audit": True, "worker_id": "station_architect"},
        )
        architect = ArchitectAgent(
            router=self.router,
            executor=admin_exec,
            max_steps=self.architect_max_steps,
            global_rules_prompt=self.global_rules_prompt,
        )
        a_res = architect.audit(
            goal=state.goal,
            repo_overview=repo_overview,
            repo_map=repo_map,
            wiki_index=wiki_index,
            project_memory=self.project_memory_prompt,
            steering_callback=self.steering_callback,
            step_callback=self._make_step_cb(
                event_bus, role="architect", worker_id="station_architect"
            ),
        )
        if a_res.status in ("paused", "aborted", "budget_exceeded", "llm_error", "self_exited"):
            terminal: PipelineStatus = (
                "paused"
                if a_res.status == "paused"
                else ("aborted" if a_res.status == "aborted" else "escalated")
            )
            state.status = terminal
            state.escalation_summary = (
                a_res.error or f"方案决策官双视角自检中止（状态：{localize_status_label(a_res.status)}）。"
            )
            self._sync_cost(state)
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

        guard = ChineseOutputGuard(self.router, enabled=self.enforce_chinese_output)
        arch_report = a_res.content.strip() or "决策层只读分析已完成，但未返回正文内容。"
        arch_reasoning = "\n\n".join(a_res.reasoning_trace[-3:])[:2500]
        if self.enforce_chinese_output:
            arch_report = guard.ensure_chinese_markdown(
                arch_report, context_label="方案决策官只读自检报告", node_id="architect_audit"
            )
            arch_reasoning = guard.ensure_chinese_text(
                arch_reasoning, context_label="方案决策官推理摘要", node_id="architect_audit"
            )
        event_bus.emit(
            "ARCHITECT_PLAN_CREATED",
            role="architect",
            summary=f"方案决策官只读自检完成：{arch_report[:120]}",
            data={
                "read_only_audit": True,
                "dual_audit": True,
                "node_ids": [],
                "summary": arch_report,
                "allocation": [],
                "allocation_text": "当前处于「📖 只读分析」双视角自检模式：方案决策官已完成源码核查，正在交由红队反方补充修改与优化意见。",
                "reasoning_preview": arch_reasoning,
                "tool_traces": [t.model_dump() for t in a_res.tool_traces[-10:]],
                "worker_id": "station_architect",
            },
        )

        event_bus.emit(
            "CRITIC_REVIEW_STARTED",
            role="critic",
            summary="红队反方 (Critic) 开始独立只读核查并提出修改与优化意见。",
            data={"read_only_audit": True, "worker_id": "station_critic"},
        )
        critic_exec = LocalExecutor(
            self.workspace_root,
            policy=ExecutorPolicy.for_role("critic", shell_timeout_sec=self.shell_timeout_sec),
            log_dir=admin_exec.log_dir,
        )
        critic = CriticAgent(
            router=self.router,
            executor=critic_exec,
            max_steps=self.critic_max_steps,
            global_rules_prompt=self.global_rules_prompt,
        )
        c_res = critic.review_audit(
            goal=state.goal,
            architect_report=arch_report,
            repo_overview=repo_overview,
            repo_map=repo_map,
            steering_callback=self.steering_callback,
            step_callback=self._make_step_cb(event_bus, role="critic", worker_id="station_critic"),
        )
        if c_res.status in ("paused", "aborted", "budget_exceeded", "llm_error", "self_exited"):
            c_term: PipelineStatus = (
                "paused"
                if c_res.status == "paused"
                else ("aborted" if c_res.status == "aborted" else "escalated")
            )
            state.plan_summary = arch_report
            state.status = c_term
            state.escalation_summary = (
                c_res.error or f"红队反方只读复核中止（状态：{localize_status_label(c_res.status)}）。"
            )
            self._sync_cost(state)
            state.save(state_path)
            ev_type = (
                "PIPELINE_PAUSED"
                if c_term == "paused"
                else ("PIPELINE_ABORTED" if c_term == "aborted" else "PIPELINE_ESCALATED")
            )
            event_bus.emit(ev_type, role="critic", summary=state.escalation_summary)
            return PipelineResult(
                status=c_term,
                state=state,
                state_path=str(state_path),
                events_path=str(events_path),
                completed_nodes=[],
                message=state.escalation_summary,
            )

        critic_report = c_res.content.strip() or "红队反方只读复核已完成，未返回补充正文。"
        critic_reasoning = "\n\n".join(c_res.reasoning_trace[-3:])[:2500]
        if self.enforce_chinese_output:
            critic_report = guard.ensure_chinese_markdown(
                critic_report, context_label="红队反方核查与优化意见", node_id="critic_audit"
            )
            critic_reasoning = guard.ensure_chinese_text(
                critic_reasoning, context_label="红队反方推理摘要", node_id="critic_audit"
            )
        rec = DebateRoundRecord(
            round_num=1,
            approved=True,
            blocker_count=0,
            major_count=0,
            minor_count=0,
            summary=critic_report[:1500],
            blocker_details=[],
        )
        state.debate_history.append(rec)
        event_bus.emit(
            "CRITIC_REVIEW_FINISHED",
            role="critic",
            summary=f"红队反方只读自检与优化意见完成：{critic_report[:120]}",
            data={
                **rec.model_dump(),
                "read_only_audit": True,
                "approved": True,
                "summary": critic_report,
                "allocation_text": "当前处于「📖 只读分析」双视角自检：红队反方已完成独立源码核查、修改意见与优化建议评审。",
                "reasoning_preview": critic_reasoning,
                "tool_traces": [t.model_dump() for t in c_res.tool_traces[-10:]],
                "worker_id": "station_critic",
            },
        )

        combined_report = (
            "## 🧭 方案决策官 (Architect) 自检分析\n\n"
            f"{arch_report}\n\n"
            "---\n\n"
            "## ⚔ 红队反方 (Critic) 核查、修改意见与优化建议\n\n"
            f"{critic_report}"
        )
        state.plan_summary = combined_report
        state.status = "completed"
        self._sync_cost(state)
        state.save(state_path)
        event_bus.emit(
            "PIPELINE_COMPLETED",
            role="critic",
            summary="双视角只读自检已完成（方案决策官 + 红队反方均已给出分析与优化意见，未修改代码）。",
            data={
                "read_only_audit": True,
                "dual_audit": True,
                "cost_summary": state.cost_summary,
            },
        )
        return PipelineResult(
            status="completed",
            state=state,
            state_path=str(state_path),
            events_path=str(events_path),
            completed_nodes=[],
            message="Dual-perspective read-only audit completed successfully.",
        )
