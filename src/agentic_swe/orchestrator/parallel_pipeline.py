"""Phase 3 orchestrator: Critic red-team debate, git worktree parallel DAG, and async Librarian.

Extends SerialPipeline with all Phase 3 capabilities:
1. Global & local 1~2 hop AST Repo Map (`RepoMapBuilder`) injected per role.
2. Bounded Architect vs Critic red-team fact-checking debate (`Blocker / Major / Minor`,
   only `Blocker` rejects; exceeding `max_debate_rounds` escalates divergence to human).
3. Critic read-only arbitration for Coder `ContractAmendmentRequest` appeals.
4. Conflict-free parallel DAG execution in isolated `git worktree` sandboxes, followed by
   a serialized **Merge / Integrator Gate** running full-repo regression tests before committing.
5. Asynchronous post-acceptance `LibrarianAgent` distillation into commit-stamped project Wiki,
   JSONL RAG pitfalls, and human-gated global `user_preferences.md` proposals.
"""

from __future__ import annotations

import threading
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

from pydantic import Field

from agentic_swe.agents.architect import ArchitectAgent, ArchitectPlan
from agentic_swe.agents.critic import (
    CriticAgent,
    CriticAmendmentVerdict,
    CriticFinding,
    CriticReview,
)
from agentic_swe.agents.librarian import LibrarianAgent, LibrarianRunOutcome
from agentic_swe.core.cli_workers import CLISubscriptionManager
from agentic_swe.core.event_bus import EventBus
from agentic_swe.core.llm_router import LLMRouter
from agentic_swe.core.state import (
    ApprovalDecision,
    ContractAmendmentRequest,
    DebateRoundRecord,
    PipelineStatus,
    ProjectState,
    ReplanRecord,
    TaskNode,
)
from agentic_swe.knowledge.context_packer import ContextPacker
from agentic_swe.knowledge.repo_map import RepoMapBuilder
from agentic_swe.knowledge.wiki_manager import WikiManager
from agentic_swe.orchestrator.gates import IntegrationGate
from agentic_swe.orchestrator.pipeline import (
    AmendmentApprovalCallback,
    PipelineConfig,
    PipelineResult,
    PlanApprovalCallback,
    SerialPipeline,
    SteeringCallback,
)
from agentic_swe.orchestrator.validators import validate_task_dag
from agentic_swe.orchestrator.worktree import WorktreeHandle, WorktreeManager
from agentic_swe.tools.executor import LocalExecutor
from agentic_swe.tools.schemas import ExecutorPolicy


class ParallelPipelineConfig(PipelineConfig):
    """Phase 3 configuration adding Critic debate, worktree parallelism, Repo Map, and Librarian."""

    enable_repo_map: bool = True
    enable_critic_review: bool = True
    max_debate_rounds: int = Field(default=2, ge=1, le=5)
    critic_max_steps: int = Field(default=12, ge=1)
    enable_critic_arbitration: bool = True
    enable_parallel_worktrees: bool = True
    max_parallel_workers: int = Field(default=2, ge=1, le=8)
    enable_librarian: bool = False
    wait_for_librarian: bool = True
    librarian_max_steps: int = Field(default=8, ge=1)
    # Multi-seat worker pools per role: e.g. {"coder": [{"station_id": "station_coder", "model_alias": "claude-sonnet"}, ...]}
    role_worker_pools: dict[str, list[dict[str, str]]] = Field(default_factory=dict)


def select_conflict_free_wave(state: ProjectState, max_workers: int) -> list[str]:
    """Select up to `max_workers` ready nodes with zero overlapping target/test file ownership."""
    completed = set(state.completed_node_ids())
    ready_candidates: list[TaskNode] = []

    for nid in state.execution_order:
        node = state.nodes.get(nid)
        if node is None or node.status == "completed":
            continue
        if all(dep in completed for dep in node.depends_on):
            ready_candidates.append(node)

    wave: list[str] = []
    claimed_files: set[str] = set()

    for node in ready_candidates:
        if len(wave) >= max_workers:
            break
        node_files = set(node.target_files) | set(node.test_files)
        if claimed_files & node_files:
            continue
        wave.append(node.id)
        claimed_files.update(node_files)

    return wave


class ParallelDAGPipeline(SerialPipeline):
    """Phase 3 orchestrator combining Critic debate, parallel git worktrees, and Librarian."""

    def __init__(
        self,
        *,
        workspace_root: str | Path,
        router: LLMRouter,
        config: ParallelPipelineConfig | None = None,
        context_packer: ContextPacker | None = None,
        wiki_manager: WikiManager | None = None,
        rag_jsonl_path: str | Path | None = None,
        run_dir: str | Path | None = None,
        venv_path: str | Path | None = None,
        event_bus: EventBus | None = None,
        approval_callback: PlanApprovalCallback | None = None,
        amendment_callback: AmendmentApprovalCallback | None = None,
        steering_callback: SteeringCallback | None = None,
        cli_worker_manager: CLISubscriptionManager | None = None,
    ) -> None:
        self.p3_config = config or ParallelPipelineConfig()
        super().__init__(
            workspace_root=workspace_root,
            router=router,
            config=self.p3_config,
            context_packer=context_packer,
            run_dir=run_dir,
            venv_path=venv_path,
            event_bus=event_bus,
            approval_callback=approval_callback,
            amendment_callback=amendment_callback,
            steering_callback=steering_callback,
            cli_worker_manager=cli_worker_manager,
        )
        self.wiki_manager = wiki_manager
        self.rag_jsonl_path = Path(rag_jsonl_path).resolve() if rag_jsonl_path is not None else None
        self.last_librarian_future: Future[LibrarianRunOutcome] | None = None
        self._merge_lock = threading.Lock()
        self._dispatch_cursor = 0

    def _effective_max_workers(self) -> int:
        coder_pool = self.p3_config.role_worker_pools.get("coder") or []
        return min(8, max(self.p3_config.max_parallel_workers, len(coder_pool), 1))

    def _pick_pool_worker(self, role: str, slot_offset: int) -> tuple[str | None, str | None]:
        """Select (station_id, model_alias) via round-robin from the role's multi-seat pool."""
        pool = self.p3_config.role_worker_pools.get(role) or []
        if not pool:
            return f"station_{role}", None
        entry = pool[slot_offset % len(pool)]
        return entry.get("station_id") or f"station_{role}", entry.get("model_alias") or None

    # === Read-Only Dual-Perspective Audit Override (Architect + Red-Team Critic) ===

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
        """Run read-only self-audit with Architect and (when enabled) Red-Team Critic."""
        if not self.p3_config.enable_critic_review:
            return super()._run_read_only_audit(
                state=state,
                admin_exec=admin_exec,
                event_bus=event_bus,
                state_path=state_path,
                events_path=events_path,
                repo_map=repo_map,
            )

        state.status = "planning"
        state.save(state_path)
        list_res = admin_exec.list_dir(".", max_depth=3)
        repo_overview = list_res.output if list_res.ok else ""
        wiki_index = self.context_packer.wiki_repo.list_index()

        # 1. Decision Layer (Architect) read-only self-audit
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
        a_res = architect.audit(
            goal=state.goal,
            repo_overview=repo_overview,
            repo_map=repo_map,
            wiki_index=wiki_index,
            steering_callback=self.steering_callback,
            step_callback=self._make_step_emitter(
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
            state.escalation_summary = a_res.error or f"Architect audit stopped with {a_res.status}."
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

        arch_report = a_res.content.strip() or "决策层只读分析已完成，但未返回正文内容。"
        arch_reasoning = "\n\n".join(a_res.reasoning_trace[-3:])[:2500]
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

        # 2. Red-Team Critic independent read-only audit & optimization critique
        event_bus.emit(
            "CRITIC_REVIEW_STARTED",
            role="critic",
            summary="红队反方 (Critic) 开始独立只读核查并提出修改与优化意见。",
            data={"read_only_audit": True, "worker_id": "station_critic"},
        )
        critic_exec = LocalExecutor(
            self.workspace_root,
            policy=ExecutorPolicy(
                role="critic",
                write_allowlist=[],
                allow_shell=False,
                shell_timeout_sec=self.config.shell_timeout_sec,
            ),
            log_dir=admin_exec.log_dir,
        )
        critic = CriticAgent(
            router=self.router,
            executor=critic_exec,
            max_steps=self.p3_config.critic_max_steps,
            global_rules_prompt=self.config.global_rules_prompt,
        )
        c_res = critic.review_audit(
            goal=state.goal,
            architect_report=arch_report,
            repo_overview=repo_overview,
            repo_map=repo_map,
            steering_callback=self.steering_callback,
            step_callback=self._make_step_emitter(
                event_bus, role="critic", worker_id="station_critic"
            ),
        )
        if c_res.status in ("paused", "aborted", "budget_exceeded", "llm_error", "self_exited"):
            c_term: PipelineStatus = (
                "paused"
                if c_res.status == "paused"
                else ("aborted" if c_res.status == "aborted" else "escalated")
            )
            state.plan_summary = arch_report
            state.status = c_term
            state.escalation_summary = c_res.error or f"Critic audit stopped with {c_res.status}."
            self._sync_cost_summary(state)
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
        self._sync_cost_summary(state)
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

    # === Phase A Override: RepoMap + DAG Validation + Bounded Architect vs Critic Debate ===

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
        repo_map_text = ""
        if self.p3_config.enable_repo_map:
            rmap = RepoMapBuilder(self.workspace_root).build_for_role("architect")
            repo_map_text = rmap.content

        wiki_index = self.context_packer.wiki_repo.list_index()
        completed_nodes = [
            state.nodes[nid] for nid in state.completed_node_ids() if nid in state.nodes
        ]
        completed_map = {n.id: n for n in completed_nodes}

        max_debate = self.p3_config.max_debate_rounds if self.p3_config.enable_critic_review else 1
        critic_feedback = ""
        prior_findings: list[CriticFinding] = []
        last_valid_plan: ArchitectPlan | None = None
        last_exec_order: list[str] = []

        for debate_round in range(1, max_debate + 1):
            plan, exec_order, terminal = self._draft_and_hard_validate(
                state=state,
                admin_exec=admin_exec,
                event_bus=event_bus,
                state_path=state_path,
                events_path=events_path,
                repo_overview=repo_overview,
                repo_map=repo_map_text,
                wiki_index=wiki_index,
                completed_nodes=completed_nodes,
                completed_map=completed_map,
                replan_feedback=replan_feedback,
                critic_feedback=critic_feedback,
            )
            if terminal is not None:
                return terminal
            assert plan is not None
            last_valid_plan = plan
            last_exec_order = exec_order

            if not self.p3_config.enable_critic_review:
                break

            # Red-Team Critic Read-Only Review
            event_bus.emit(
                "CRITIC_REVIEW_STARTED",
                role="critic",
                summary=f"红队反方开始第 {debate_round}/{max_debate} 轮源码查证与评审。",
            )
            critic_exec = LocalExecutor(
                self.workspace_root,
                policy=ExecutorPolicy.for_role("critic"),
                log_dir=admin_exec.log_dir,
            )
            critic = CriticAgent(
                router=self.router,
                executor=critic_exec,
                max_steps=self.p3_config.critic_max_steps,
                global_rules_prompt=self.config.global_rules_prompt,
            )
            c_res = critic.review_plan(
                goal=state.goal,
                plan=plan,
                repo_map=repo_map_text,
                debate_round=debate_round,
                prior_findings=prior_findings or None,
                steering_callback=self.steering_callback,
                step_callback=self._make_step_emitter(
                    event_bus, role="critic", worker_id="station_critic"
                ),
            )

            if c_res.status in ("paused", "aborted", "budget_exceeded", "llm_error", "self_exited"):
                term_status: PipelineStatus = (
                    "paused"
                    if c_res.status == "paused"
                    else ("aborted" if c_res.status == "aborted" else "escalated")
                )
                state.status = term_status
                state.escalation_summary = c_res.error or f"Critic stopped with {c_res.status}."
                self._sync_cost_summary(state)
                state.save(state_path)
                ev_type = (
                    "PIPELINE_PAUSED"
                    if term_status == "paused"
                    else ("PIPELINE_ABORTED" if term_status == "aborted" else "PIPELINE_ESCALATED")
                )
                event_bus.emit(ev_type, role="critic", summary=state.escalation_summary)
                return PipelineResult(
                    status=term_status,
                    state=state,
                    state_path=str(state_path),
                    events_path=str(events_path),
                    completed_nodes=state.completed_node_ids(),
                    message=state.escalation_summary,
                )

            if c_res.status != "completed" or not isinstance(c_res.parsed, CriticReview):
                # Graceful fallback: if Critic output schema fails, do not silently break validated DAG
                event_bus.emit(
                    "CRITIC_REVIEW_FINISHED",
                    role="critic",
                    summary=f"Critic review inconclusive ({c_res.status}); proceeding with validated DAG.",
                )
                break

            review: CriticReview = c_res.parsed
            blockers = review.blockers
            majors = [f for f in review.findings if f.severity == "Major"]
            minors = [f for f in review.findings if f.severity == "Minor"]

            # Enforce invariant: ONLY Blocker findings reject the plan!
            effectively_approved = len(blockers) == 0
            rec = DebateRoundRecord(
                round_num=debate_round,
                approved=effectively_approved,
                blocker_count=len(blockers),
                major_count=len(majors),
                minor_count=len(minors),
                summary=review.summary,
                blocker_details=[
                    f"[{f.node_id or 'global'}] {f.claim} (evidence: {f.verified_evidence})"
                    for f in blockers
                ],
            )
            state.debate_history.append(rec)
            event_bus.emit(
                "CRITIC_REVIEW_FINISHED",
                role="critic",
                summary=(
                    f"红队反方第 {debate_round} 轮评审：{'批准放行' if effectively_approved else '发现阻塞项驳回'} "
                    f"(Blocker={len(blockers)}, Major={len(majors)}, Minor={len(minors)})"
                ),
                data={
                    **rec.model_dump(),
                    "worker_id": "station_critic",
                    "reasoning_preview": "\n\n".join(c_res.reasoning_trace[-3:])[:2000],
                    "findings": [f.model_dump() for f in review.findings[:8]],
                    "tool_traces": [t.model_dump() for t in c_res.tool_traces[-10:]],
                },
            )

            if effectively_approved:
                break

            prior_findings = list(review.findings)
            critic_feedback = "\n".join(
                f"- [Blocker] node={f.node_id or 'global'} ({f.location}): {f.claim}\n"
                f"  Verified Evidence: {f.verified_evidence}\n"
                f"  Recommendation: {f.recommendation}"
                for f in blockers
            )

            if debate_round >= max_debate:
                # Unresolved Blockers after max_debate_rounds -> install latest plan & escalate divergence to human!
                task_nodes = [spec.to_task_node() for spec in plan.nodes]
                state.apply_plan(
                    summary=plan.summary,
                    nodes=task_nodes,
                    execution_order=exec_order,
                    keep_completed=True,
                )
                state.plan_approved = False
                divergence_msg = (
                    f"Architect vs Critic debate reached max_debate_rounds ({max_debate}) "
                    f"with {len(blockers)} unresolved Blocker(s):\n{critic_feedback}"
                )
                state.escalation_summary = divergence_msg
                event_bus.emit(
                    "DEBATE_ESCALATED",
                    role="critic",
                    summary=f"Debate unresolved after {max_debate} rounds; routing divergence to human.",
                    data={"blockers": rec.blocker_details},
                )

                if self.approval_callback is not None:
                    dec = self.approval_callback(state)
                    if dec.decision == "approved":
                        state.plan_approved = True
                        state.escalation_summary = None
                        state.save(state_path)
                        event_bus.emit(
                            "APPROVAL_DECISION",
                            summary=f"Human overrode debate divergence and approved plan: {dec.note}",
                            data=dec.model_dump(),
                        )
                        return None
                    if dec.decision == "rejected":
                        state.status = "aborted"
                        state.save(state_path)
                        event_bus.emit("PIPELINE_ABORTED", summary=divergence_msg)
                        return PipelineResult(
                            status="aborted",
                            state=state,
                            state_path=str(state_path),
                            events_path=str(events_path),
                            completed_nodes=state.completed_node_ids(),
                            message=divergence_msg,
                        )

                state.status = "waiting_for_approval"
                self._sync_cost_summary(state)
                state.save(state_path)
                event_bus.emit(
                    "WAIT_FOR_APPROVAL",
                    summary="Awaiting human resolution for Architect vs Critic debate divergence.",
                    data={"divergence": divergence_msg},
                )
                return PipelineResult(
                    status="waiting_for_approval",
                    state=state,
                    state_path=str(state_path),
                    events_path=str(events_path),
                    completed_nodes=state.completed_node_ids(),
                    message=divergence_msg,
                )

        assert last_valid_plan is not None
        task_nodes = [spec.to_task_node() for spec in last_valid_plan.nodes]
        state.apply_plan(
            summary=last_valid_plan.summary,
            nodes=task_nodes,
            execution_order=last_exec_order,
            keep_completed=True,
        )
        state.plan_approved = False
        self._sync_cost_summary(state)
        state.save(state_path)
        return None

    def _draft_and_hard_validate(
        self,
        *,
        state: ProjectState,
        admin_exec: LocalExecutor,
        event_bus: EventBus,
        state_path: Path,
        events_path: Path,
        repo_overview: str,
        repo_map: str,
        wiki_index: list[str],
        completed_nodes: list[TaskNode],
        completed_map: dict[str, TaskNode],
        replan_feedback: str,
        critic_feedback: str,
    ) -> tuple[ArchitectPlan | None, list[str], PipelineResult | None]:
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
                repo_map=repo_map,
                wiki_index=wiki_index,
                completed_nodes=completed_nodes or None,
                replan_feedback=replan_feedback,
                critic_feedback=critic_feedback,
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
                return (
                    None,
                    [],
                    PipelineResult(
                        status=terminal,
                        state=state,
                        state_path=str(state_path),
                        events_path=str(events_path),
                        completed_nodes=state.completed_node_ids(),
                        message=state.escalation_summary,
                    ),
                )

            if res.status != "completed" or not isinstance(res.parsed, ArchitectPlan):
                validation_errors = [res.error or f"Invalid ArchitectPlan (status={res.status})."]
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
                event_bus.emit(
                    "DAG_VALIDATED",
                    role="architect",
                    summary=f"DAG 依赖校验通过：执行顺序={dag_res.execution_order}",
                    data={"execution_order": dag_res.execution_order},
                )
                return plan, dag_res.execution_order, None

            validation_errors = dag_res.errors
            event_bus.emit(
                "DAG_VALIDATION_FAILED",
                role="architect",
                summary=f"DAG validation rejected plan ({len(dag_res.errors)} error(s)).",
                data={"attempt": attempt, "errors": dag_res.errors},
            )

        state.status = "escalated"
        state.escalation_summary = (
            f"Architect failed DAG validation after {max_attempts} attempts: "
            + "; ".join(validation_errors or [])
        )
        self._sync_cost_summary(state)
        state.save(state_path)
        event_bus.emit("PIPELINE_ESCALATED", role="architect", summary=state.escalation_summary)
        return (
            None,
            [],
            PipelineResult(
                status="escalated",
                state=state,
                state_path=str(state_path),
                events_path=str(events_path),
                completed_nodes=state.completed_node_ids(),
                message=state.escalation_summary,
            ),
        )

    # === Critic Amendment Arbitration Wrapper ===

    def _effective_amendment_callback(
        self, workspace: Path, tool_log_dir: Path
    ) -> AmendmentApprovalCallback | None:
        if not self.p3_config.enable_critic_arbitration:
            return self.amendment_callback

        def _arbitrate(
            request: ContractAmendmentRequest, state: ProjectState
        ) -> ApprovalDecision:
            node = state.nodes[request.node_id]
            critic_exec = LocalExecutor(
                workspace,
                policy=ExecutorPolicy.for_role("critic"),
                log_dir=tool_log_dir,
            )
            diff_res = critic_exec.git_diff(base_ref=state.last_good_commit_sha, paths=["src"])
            critic = CriticAgent(
                router=self.router,
                executor=critic_exec,
                max_steps=self.p3_config.critic_max_steps,
                global_rules_prompt=self.config.global_rules_prompt,
            )
            res = critic.arbitrate_amendment(
                request=request,
                node=node,
                git_diff=diff_res.output if diff_res.ok else "",
                steering_callback=self.steering_callback,
            )
            if res.status == "completed" and isinstance(res.parsed, CriticAmendmentVerdict):
                verdict = res.parsed
                if verdict.decision in ("approved", "rejected"):
                    return ApprovalDecision(
                        decision=verdict.decision,
                        note=f"{verdict.reason} (evidence: {verdict.verified_evidence})",
                        decided_by="critic",
                    )
            if self.amendment_callback is not None:
                return self.amendment_callback(request, state)
            return ApprovalDecision(
                decision="pending",
                note="Critic escalated amendment request for human approval.",
                decided_by="critic",
            )

        return _arbitrate

    # === Core Execution Override: Parallel Git Worktree Waves + Merge Gate + Async Librarian ===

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
        worktrees_dir = run_dir / "worktrees"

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
                    summary=f"Resumed Phase 3 pipeline '{state.run_id}' from {state.status}.",
                )
            else:
                event_bus.emit(
                    "PIPELINE_STARTED",
                    summary=f"启动多 Agent 并行协作流水线「{state.run_id}」：{state.goal[:140]}",
                    data={"baseline_commit_sha": baseline_sha},
                )
                event_bus.emit(
                    "CHECKPOINT_SAVED",
                    summary=f"已绑定本地 Git 基线检查点：{baseline_sha[:10]}",
                    data={"git_commit_sha": baseline_sha, "label": "baseline"},
                )
            state.save(state_path)

            if self.config.read_only_audit:
                repo_map_text = ""
                if self.p3_config.enable_repo_map:
                    rmap = RepoMapBuilder(self.workspace_root).build_for_role("architect")
                    repo_map_text = rmap.content
                return self._run_read_only_audit(
                    state=state,
                    admin_exec=admin_exec,
                    event_bus=event_bus,
                    state_path=state_path,
                    events_path=events_path,
                    repo_map=repo_map_text,
                )

            replan_feedback = ""
            wt_manager = WorktreeManager(self.workspace_root, worktrees_root=worktrees_dir)

            while True:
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

                # Human Plan Approval Gate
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
                            summary="Plan validated and waiting for human approval.",
                            data={"execution_order": state.execution_order},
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
                        state.status = "aborted"
                        state.escalation_summary = f"Plan rejected: {decision.note}"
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
                    state.plan_approved = True
                    event_bus.emit(
                        "APPROVAL_DECISION",
                        summary=f"Plan approved by {decision.decided_by}.",
                        data=decision.model_dump(),
                    )
                    state.save(state_path)

                state.status = "running"
                state.save(state_path)

                triggered_replan = False
                while True:
                    wave = select_conflict_free_wave(
                        state,
                        max_workers=(
                            self._effective_max_workers()
                            if self.p3_config.enable_parallel_worktrees
                            else 1
                        ),
                    )
                    if not wave:
                        break

                    if len(wave) == 1 or not self.p3_config.enable_parallel_worktrees:
                        # Single ready node -> dispatch to next worker in role pool
                        slot_idx = self._dispatch_cursor
                        self._dispatch_cursor += 1
                        coder_wid, coder_model = self._pick_pool_worker("coder", slot_idx)
                        tester_wid, tester_model = self._pick_pool_worker("tester", slot_idx)
                        orig_amend_cb = self.amendment_callback
                        self.amendment_callback = self._effective_amendment_callback(
                            self.workspace_root, tool_log_dir
                        )
                        try:
                            node = state.nodes[wave[0]]
                            outcome, next_fb = self._execute_node(
                                state=state,
                                node=node,
                                admin_exec=admin_exec,
                                event_bus=event_bus,
                                state_path=state_path,
                                events_path=events_path,
                                tool_log_dir=tool_log_dir,
                                coder_model_override=coder_model,
                                tester_model_override=tester_model,
                                coder_worker_id=coder_wid,
                                tester_worker_id=tester_wid,
                            )
                        finally:
                            self.amendment_callback = orig_amend_cb

                        if outcome is not None:
                            return outcome
                        if next_fb is not None:
                            replan_feedback = next_fb
                            triggered_replan = True
                            break
                    else:
                        # Parallel conflict-free wave in isolated git worktrees!
                        wave_outcome, next_fb = self._execute_parallel_wave(
                            state=state,
                            wave_node_ids=wave,
                            wt_manager=wt_manager,
                            admin_exec=admin_exec,
                            event_bus=event_bus,
                            state_path=state_path,
                            events_path=events_path,
                            tool_log_dir=tool_log_dir,
                        )
                        if wave_outcome is not None:
                            return wave_outcome
                        if next_fb is not None:
                            replan_feedback = next_fb
                            triggered_replan = True
                            break

                if triggered_replan:
                    continue

                # All DAG nodes completed! Optionally run async Librarian distillation
                state.current_node_id = None
                state.status = "completed"
                self._sync_cost_summary(state)

                if self.p3_config.enable_librarian and self.wiki_manager is not None:
                    self._trigger_librarian(
                        state=state,
                        admin_exec=admin_exec,
                        event_bus=event_bus,
                        tool_log_dir=tool_log_dir,
                    )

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
                    },
                )
                return PipelineResult(
                    status="completed",
                    state=state,
                    state_path=str(state_path),
                    events_path=str(events_path),
                    completed_nodes=state.completed_node_ids(),
                    message="Phase 3 pipeline completed successfully.",
                )
        finally:
            detach_cost()

    def _execute_parallel_wave(
        self,
        *,
        state: ProjectState,
        wave_node_ids: list[str],
        wt_manager: WorktreeManager,
        admin_exec: LocalExecutor,
        event_bus: EventBus,
        state_path: Path,
        events_path: Path,
        tool_log_dir: Path,
    ) -> tuple[PipelineResult | None, str | None]:
        """Run independent nodes concurrently in isolated git worktrees, then Merge + Regression Gate."""
        wave_base_sha = state.last_good_commit_sha or self._ensure_git_baseline(state, admin_exec)
        handles: dict[str, WorktreeHandle] = {}

        wave_assignments: dict[str, tuple[str | None, str | None, str | None, str | None]] = {}
        for nid in wave_node_ids:
            slot_idx = self._dispatch_cursor
            self._dispatch_cursor += 1
            c_wid, c_model = self._pick_pool_worker("coder", slot_idx)
            t_wid, t_model = self._pick_pool_worker("tester", slot_idx)
            wave_assignments[nid] = (c_wid, c_model, t_wid, t_model)
            handle = wt_manager.create_worktree(
                run_id=state.run_id, node_id=nid, base_sha=wave_base_sha
            )
            handles[nid] = handle
            state.nodes[nid].status = "in_progress"
            event_bus.emit(
                "WORKTREE_CREATED",
                node_id=nid,
                summary=(
                    f"Created isolated git worktree for '{nid}' on branch '{handle.branch_name}' "
                    f"(coder={c_wid}/{c_model or 'default'})."
                ),
                data={
                    **handle.model_dump(),
                    "coder_worker_id": c_wid,
                    "coder_model": c_model,
                    "tester_worker_id": t_wid,
                    "tester_model": t_model,
                },
            )
        state.save(state_path)

        def _run_worker(nid: str) -> tuple[str, PipelineResult | None, str | None, TaskNode]:
            handle = handles[nid]
            c_wid, c_model, t_wid, t_model = wave_assignments[nid]
            wt_path = Path(handle.worktree_path)
            worker_node = state.nodes[nid].model_copy(deep=True)
            worker_state = ProjectState(
                run_id=f"{state.run_id}_{nid}",
                goal=state.goal,
                workspace_root=str(wt_path),
                baseline_commit_sha=wave_base_sha,
                last_good_commit_sha=wave_base_sha,
                max_replans=0,
                nodes={nid: worker_node},
                execution_order=[nid],
            )
            worker_run_dir = tool_log_dir.parent / f"worker_{nid}"
            worker_run_dir.mkdir(parents=True, exist_ok=True)
            worker_packer = ContextPacker(
                wt_path,
                wiki_dirs=self.context_packer.wiki_repo.wiki_dirs,
                rag_store=self.context_packer.rag_store,
                role_default_wiki_sections=self.context_packer.role_default_wiki_sections,
            )
            worker_cfg = self.config.model_copy(update={"scoped_node_tests": True})
            worker_pipeline = SerialPipeline(
                workspace_root=wt_path,
                router=self.router,
                config=worker_cfg,
                context_packer=worker_packer,
                run_dir=worker_run_dir,
                venv_path=self.venv_path,
                event_bus=event_bus,
                amendment_callback=self._effective_amendment_callback(wt_path, tool_log_dir),
                steering_callback=self.steering_callback,
                cli_worker_manager=self.cli_worker_manager,
            )
            wt_admin = worker_pipeline._make_admin_executor(tool_log_dir)
            outcome, fb = worker_pipeline._execute_node(
                state=worker_state,
                node=worker_node,
                admin_exec=wt_admin,
                event_bus=event_bus,
                state_path=worker_run_dir / "state.json",
                events_path=events_path,
                tool_log_dir=tool_log_dir,
                coder_model_override=c_model,
                tester_model_override=t_model,
                coder_worker_id=c_wid,
                tester_worker_id=t_wid,
            )
            return nid, outcome, fb, worker_node

        worker_results: list[tuple[str, PipelineResult | None, str | None, TaskNode]] = []
        try:
            with ThreadPoolExecutor(max_workers=len(wave_node_ids)) as pool:
                futs = [pool.submit(_run_worker, nid) for nid in wave_node_ids]
                for fut in futs:
                    worker_results.append(fut.result())

            # Serialized Merge / Integrator Gate across all finished worktrees
            main_gate = IntegrationGate(
                self.workspace_root,
                config=self.config.gate,
                log_dir=tool_log_dir,
                venv_path=self.venv_path,
            )
            for nid, outcome, fb, worker_node in worker_results:
                state.nodes[nid] = worker_node
                if outcome is not None:
                    # Worker paused/aborted/escalated
                    if outcome.status in ("paused", "aborted", "waiting_for_approval"):
                        state.status = outcome.status
                        state.escalation_summary = outcome.message
                        self._sync_cost_summary(state)
                        state.save(state_path)
                        return (
                            PipelineResult(
                                status=outcome.status,
                                state=state,
                                state_path=str(state_path),
                                events_path=str(events_path),
                                completed_nodes=state.completed_node_ids(),
                                message=outcome.message,
                            ),
                            None,
                        )
                    # Worker failed with breaker -> replan if budget remains, else escalate
                    return self._handle_wave_failure(
                        state=state,
                        failed_node_id=nid,
                        reason=outcome.message,
                        admin_exec=admin_exec,
                        event_bus=event_bus,
                        state_path=state_path,
                        events_path=events_path,
                    )

                if fb is not None:
                    return self._handle_wave_failure(
                        state=state,
                        failed_node_id=nid,
                        reason=fb,
                        admin_exec=admin_exec,
                        event_bus=event_bus,
                        state_path=state_path,
                        events_path=events_path,
                    )

                # Merge verified branch into main repository + full regression gate
                handle = handles[nid]
                with self._merge_lock:
                    pre_merge_sha = state.last_good_commit_sha or wave_base_sha
                    merge_res = wt_manager.merge_branch(
                        handle.branch_name,
                        message=f"merge({nid}): {worker_node.title}",
                    )
                    if not merge_res.ok:
                        event_bus.emit(
                            "WORKTREE_CONFLICT",
                            node_id=nid,
                            summary=f"Merge conflict merging '{nid}': {merge_res.error}",
                            data=merge_res.model_dump(),
                        )
                        return self._handle_wave_failure(
                            state=state,
                            failed_node_id=nid,
                            reason=f"Merge conflict on '{nid}': {merge_res.conflict_files} ({merge_res.error})",
                            admin_exec=admin_exec,
                            event_bus=event_bus,
                            state_path=state_path,
                            events_path=events_path,
                        )

                    # Full-repository regression IntegrationGate after merge!
                    gate_report = main_gate.verify()
                    if not gate_report.passed:
                        event_bus.emit(
                            "INTEGRATION_GATE_FAILED",
                            node_id=nid,
                            summary=f"Post-merge regression gate failed for '{nid}'; rolling back.",
                            data={"failure": gate_report.combined_failure_output[:1000]},
                        )
                        admin_exec.git_rollback(pre_merge_sha)
                        event_bus.emit(
                            "ROLLBACK_EXECUTED",
                            node_id=nid,
                            summary=f"Rolled back main repo to {pre_merge_sha[:10]} after merge regression.",
                        )
                        return self._handle_wave_failure(
                            state=state,
                            failed_node_id=nid,
                            reason=(
                                f"Post-merge integration regression on '{nid}': "
                                f"{gate_report.combined_failure_output[:1200]}"
                            ),
                            admin_exec=admin_exec,
                            event_bus=event_bus,
                            state_path=state_path,
                            events_path=events_path,
                        )

                    merged_sha = merge_res.merged_sha or pre_merge_sha
                    state.record_checkpoint(
                        git_commit_sha=merged_sha,
                        label=f"merge:{nid}",
                        node_id=nid,
                    )
                    state.nodes[nid].status = "completed"
                    state.nodes[nid].commit_sha = merged_sha
                    self._sync_cost_summary(state)
                    state.save(state_path)
                    event_bus.emit(
                        "WORKTREE_MERGED",
                        node_id=nid,
                        summary=f"Merged worktree '{nid}' and passed full regression ({merged_sha[:10]}).",
                        data={"merged_sha": merged_sha, "branch": handle.branch_name},
                    )
            return None, None
        finally:
            for handle in handles.values():
                wt_manager.remove_worktree(handle, delete_branch=True)

    def _handle_wave_failure(
        self,
        *,
        state: ProjectState,
        failed_node_id: str,
        reason: str,
        admin_exec: LocalExecutor,
        event_bus: EventBus,
        state_path: Path,
        events_path: Path,
    ) -> tuple[PipelineResult | None, str | None]:
        rollback_sha = state.last_good_commit_sha or state.baseline_commit_sha or "HEAD"
        admin_exec.git_rollback(rollback_sha)
        state.nodes[failed_node_id].status = "failed"

        if state.replan_count < state.max_replans:
            state.replan_count += 1
            rec = ReplanRecord(
                replan_index=state.replan_count,
                triggered_by_node_id=failed_node_id,
                reason=f"Parallel wave failure on '{failed_node_id}'",
                rollback_to_sha=rollback_sha,
                evidence=reason[:1200],
            )
            state.replan_history.append(rec)
            state.status = "replanning"
            state.plan_approved = False
            self._sync_cost_summary(state)
            state.save(state_path)
            event_bus.emit(
                "REPLAN_TRIGGERED",
                node_id=failed_node_id,
                summary=f"Parallel wave failure triggered REPLAN #{state.replan_count}.",
                data=rec.model_dump(),
            )
            return None, reason

        state.status = "escalated"
        state.escalation_summary = (
            f"Escalated after parallel wave failure on '{failed_node_id}': {reason}"
        )
        self._sync_cost_summary(state)
        state.save(state_path)
        event_bus.emit("PIPELINE_ESCALATED", node_id=failed_node_id, summary=state.escalation_summary)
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

    def _trigger_librarian(
        self,
        *,
        state: ProjectState,
        admin_exec: LocalExecutor,
        event_bus: EventBus,
        tool_log_dir: Path,
    ) -> None:
        assert self.wiki_manager is not None
        diff_res = admin_exec.git_diff(base_ref=state.baseline_commit_sha)
        events_summary = "\n".join(
            f"[{e.event_type}] {e.node_id or '-'} {e.summary}"
            for e in event_bus.events[-60:]
            if e.event_type != "COST_TICK"
        )
        lib_exec = LocalExecutor(
            self.workspace_root,
            policy=ExecutorPolicy(role="librarian", write_allowlist=[], allow_shell=False),
            log_dir=tool_log_dir,
        )
        librarian = LibrarianAgent(
            router=self.router,
            executor=lib_exec,
            wiki_manager=self.wiki_manager,
            rag_jsonl_path=self.rag_jsonl_path,
            workspace_root=self.workspace_root,
            max_steps=self.p3_config.librarian_max_steps,
            global_rules_prompt=self.config.global_rules_prompt,
        )
        fut = librarian.distill_async(
            run_id=state.run_id,
            goal=state.goal,
            commit_sha=state.last_good_commit_sha or state.baseline_commit_sha or "",
            git_diff=diff_res.output if diff_res.ok else "",
            events_summary=events_summary,
            completed_nodes=state.completed_node_ids(),
        )
        self.last_librarian_future = fut
        if self.p3_config.wait_for_librarian:
            outcome = fut.result(timeout=120)
            librarian.shutdown(wait=False)
            state.librarian_summary = outcome.summary or outcome.error
            event_bus.emit(
                "LIBRARIAN_DISTILLED",
                role="librarian",
                summary=f"Librarian updated {outcome.updated_wiki_files}, RAG={outcome.added_rag_ids}, proposals={len(outcome.queued_proposal_ids)}.",
                data=outcome.model_dump(),
            )
