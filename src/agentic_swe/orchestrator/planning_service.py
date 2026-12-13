"""PlanningService: Architect DAG synthesis, allocation formatting, and deterministic validation."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from agentic_swe.agents.architect import ArchitectAgent, ArchitectPlan
from agentic_swe.agents.base_agent import SteeringSignal
from agentic_swe.core.chinese_guard import ChineseOutputGuard, localize_status_label
from agentic_swe.core.event_bus import EventBus, terminal_event_type
from agentic_swe.core.llm_router import LLMRouter
from agentic_swe.core.state import PipelineStatus, ProjectState
from agentic_swe.knowledge.context_packer import ContextPacker
from agentic_swe.orchestrator.validators import validate_task_dag
from agentic_swe.tools.executor import LocalExecutor

if TYPE_CHECKING:
    from agentic_swe.orchestrator.pipeline import PipelineResult

SteeringCallback = Callable[[int], SteeringSignal | None]
StepEmitterFactory = Callable[..., Callable[[dict[str, Any]], None]]


def build_plan_allocation(plan: ArchitectPlan) -> tuple[list[dict[str, Any]], str]:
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


class PlanningService:
    """Runs bounded Architect planning and deterministic DAG validation."""

    def __init__(
        self,
        *,
        workspace_root: Path,
        router: LLMRouter,
        context_packer: ContextPacker,
        architect_max_steps: int,
        max_plan_validation_retries: int,
        global_rules_prompt: str = "",
        project_memory_prompt: str = "",
        enforce_chinese_output: bool = False,
        steering_callback: SteeringCallback | None = None,
        sync_cost_fn: Callable[[ProjectState], None] | None = None,
        step_emitter_factory: StepEmitterFactory | None = None,
        verification_tools: list[str] | None = None,
        evidence_check: Callable[[ArchitectPlan, EventBus], list[str]] | None = None,
        architect_model_override: str | None = None,
    ) -> None:
        self.verification_tools = verification_tools
        self.evidence_check = evidence_check
        self.architect_model_override = architect_model_override
        self.workspace_root = workspace_root
        self.router = router
        self.context_packer = context_packer
        self.architect_max_steps = architect_max_steps
        self.max_plan_validation_retries = max_plan_validation_retries
        self.global_rules_prompt = global_rules_prompt
        self.project_memory_prompt = project_memory_prompt
        self.enforce_chinese_output = enforce_chinese_output
        self.steering_callback = steering_callback
        self._sync_cost = sync_cost_fn or (lambda _st: None)
        self._step_emitter_factory = step_emitter_factory

    def run_architect_and_validate(
        self,
        *,
        state: ProjectState,
        admin_exec: LocalExecutor,
        event_bus: EventBus,
        state_path: Path,
        replan_feedback: str,
    ) -> PipelineResult | None:
        from agentic_swe.orchestrator.pipeline import PipelineResult

        state.status = "planning"
        state.save(state_path)

        events_path = state_path.parent / "events.jsonl"
        list_res = admin_exec.list_dir(".", max_depth=3)
        repo_overview = list_res.output if list_res.ok else ""
        wiki_index = self.context_packer.wiki_repo.list_index()
        mcp_resource_index = self.context_packer.list_mcp_resources_index(role="architect")
        known_mcp = self.context_packer.known_mcp_server_aliases()
        completed_nodes = [
            state.nodes[nid] for nid in state.completed_node_ids() if nid in state.nodes
        ]
        completed_map = {n.id: n for n in completed_nodes}

        validation_errors: list[str] | None = None
        max_attempts = self.max_plan_validation_retries + 1

        for attempt in range(1, max_attempts + 1):
            event_bus.emit(
                "ARCHITECT_STARTED",
                role="architect",
                summary=f"方案决策官开始第 {attempt}/{max_attempts} 次规划（重规划次数={state.replan_count}）。",
            )
            architect = ArchitectAgent(
                router=self.router,
                executor=admin_exec,
                max_steps=self.architect_max_steps,
                global_rules_prompt=self.global_rules_prompt,
                model_override=self.architect_model_override,
            )
            step_cb = (
                self._step_emitter_factory(
                    event_bus, role="architect", worker_id="station_architect"
                )
                if self._step_emitter_factory is not None
                else None
            )
            res = architect.plan(
                goal=state.goal,
                repo_overview=repo_overview,
                wiki_index=wiki_index,
                mcp_resource_index=mcp_resource_index or None,
                project_memory=self.project_memory_prompt,
                completed_nodes=completed_nodes or None,
                replan_feedback=replan_feedback,
                validation_errors=validation_errors,
                verification_tools=self.verification_tools,
                steering_callback=self.steering_callback,
                step_callback=step_cb,
            )

            if res.status in ("paused", "aborted", "budget_exceeded", "llm_error", "self_exited"):
                terminal: PipelineStatus = (
                    "paused"
                    if res.status == "paused"
                    else ("aborted" if res.status == "aborted" else "escalated")
                )
                state.status = terminal
                state.escalation_summary = (
                    res.error
                    or f"方案决策官异常中止（状态：{localize_status_label(res.status)}）。"
                )
                self._sync_cost(state)
                state.save(state_path)
                ev_type = terminal_event_type(terminal)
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
                    res.error
                    or f"方案决策官未能生成合法的 ArchitectPlan（状态：{localize_status_label(res.status)}）。"
                ]
                event_bus.emit(
                    "DAG_VALIDATION_FAILED",
                    role="architect",
                    summary=validation_errors[0],
                    data={"attempt": attempt, "errors": validation_errors},
                )
                continue

            plan: ArchitectPlan = res.parsed
            reasoning_preview = "\n\n".join(res.reasoning_trace[-3:])[:2500]
            if self.enforce_chinese_output:
                guard = ChineseOutputGuard(self.router, enabled=True)
                plan, reasoning_preview = guard.ensure_chinese_plan(
                    plan, reasoning_preview=reasoning_preview
                )
            alloc_items, alloc_text = build_plan_allocation(plan)
            event_bus.emit(
                "ARCHITECT_PLAN_CREATED",
                role="architect",
                summary=f"方案决策官提出 {len(plan.nodes)} 个任务节点：{plan.summary[:120]}",
                data={
                    "node_ids": [n.id for n in plan.nodes],
                    "summary": plan.summary,
                    "allocation": alloc_items,
                    "allocation_text": alloc_text,
                    "reasoning_preview": reasoning_preview,
                    "tool_traces": [t.model_dump() for t in res.tool_traces[-10:]],
                    "worker_id": "station_architect",
                },
            )

            dag_res = validate_task_dag(
                plan,
                workspace_root=self.workspace_root,
                existing_completed_nodes=completed_map,
                known_mcp_servers=known_mcp,
            )
            if dag_res.valid and self.evidence_check is not None:
                # Criteria the gate can never prove are a planning defect: fix them now.
                gaps = self.evidence_check(plan, event_bus)
                if gaps:
                    dag_res = dag_res.model_copy(update={"valid": False, "errors": gaps})
            if dag_res.valid:
                task_nodes = [spec.to_task_node() for spec in plan.nodes]
                state.apply_plan(
                    summary=plan.summary,
                    nodes=task_nodes,
                    execution_order=dag_res.execution_order,
                    keep_completed=True,
                )
                state.plan_approved = False
                self._sync_cost(state)
                state.save(state_path)
                event_bus.emit(
                    "DAG_VALIDATED",
                    role="architect",
                    summary=f"DAG 依赖校验通过：执行顺序={state.execution_order}",
                    data={"execution_order": state.execution_order, "warnings": dag_res.warnings},
                )
                return None

            validation_errors = dag_res.errors
            event_bus.emit(
                "DAG_VALIDATION_FAILED",
                role="architect",
                summary=f"DAG 确定性校验驳回该方案（发现 {len(dag_res.errors)} 项问题）。",
                data={"attempt": attempt, "errors": dag_res.errors},
            )

        state.status = "escalated"
        state.escalation_summary = (
            f"方案决策官连续 {max_attempts} 次未能通过 DAG 确定性校验："
            + "；".join(validation_errors or ["未知校验错误"])
        )
        self._sync_cost(state)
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
