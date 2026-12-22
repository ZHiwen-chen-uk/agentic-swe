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

import subprocess
import threading
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

from pydantic import Field

from agentic_swe.agents.architect import (
    ArchitectAgent,
    ArchitectPlan,
    PlanRevision,
    apply_plan_revision,
)
from agentic_swe.agents.critic import (
    CriticAgent,
    CriticAmendmentVerdict,
    CriticFinding,
    CriticReview,
)
from agentic_swe.agents.librarian import LibrarianAgent, LibrarianRunOutcome
from agentic_swe.core.chinese_guard import localize_status_label
from agentic_swe.core.cli_workers import CLISubscriptionManager
from agentic_swe.core.event_bus import EventBus, terminal_event_type
from agentic_swe.core.llm_router import LLMRouter
from agentic_swe.core.state import (
    ApprovalDecision,
    ContractAmendmentRequest,
    DebateDisputeItem,
    DebateRoundRecord,
    NodeFailureRecord,
    PipelineStatus,
    ProjectState,
    ReplanRecord,
    TaskNode,
)
from agentic_swe.knowledge.context_packer import ContextPacker
from agentic_swe.knowledge.repo_map import RepoMapBuilder
from agentic_swe.knowledge.wiki_manager import WikiManager
from agentic_swe.orchestrator.debate_arbiter import (
    CachingReadExecutor,
    DebateArbiter,
    ExplorationCache,
    attach_advisory_notes,
    filter_critic_findings,
    validate_plan_revision,
)
from agentic_swe.orchestrator.dependency_service import DependencyApprovalCallback
from agentic_swe.orchestrator.gates import IntegrationGate, IntegrationGateReport
from agentic_swe.orchestrator.lifecycle import (
    Checkpointed,
    MergePending,
    Started,
    WaveFailed,
    WorktreeRetained,
    advance,
)
from agentic_swe.orchestrator.pipeline import (
    AmendmentApprovalCallback,
    PipelineConfig,
    PipelineResult,
    PlanApprovalCallback,
    SerialPipeline,
    SteeringCallback,
    gate_feedback,
)
from agentic_swe.orchestrator.recovery_service import preserves_work, preserving_failure_origin
from agentic_swe.orchestrator.topology import (
    annotate_plan_node_risk_metadata,
    select_fast_model_override,
)
from agentic_swe.orchestrator.validators import validate_task_dag
from agentic_swe.orchestrator.verification import approved_verification_files, required_tests
from agentic_swe.orchestrator.worktree import WorktreeHandle, WorktreeManager
from agentic_swe.tools.executor import BaseExecutor, LocalExecutor
from agentic_swe.tools.schemas import ExecutorPolicy
from agentic_swe.tools.scrubber import scrub_secrets


class ParallelPipelineConfig(PipelineConfig):
    """Phase 3 configuration adding Critic debate, worktree parallelism, Repo Map, and Librarian."""

    enable_repo_map: bool = True
    review_delivery: bool = True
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
        dependency_callback: DependencyApprovalCallback | None = None,
        mcp_bridge: Any = None,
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
            dependency_callback=dependency_callback,
            mcp_bridge=mcp_bridge,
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
        if self.p3_config.enable_repo_map and not repo_map:
            repo_map = RepoMapBuilder(self.workspace_root).build_for_role("architect").content
        if not self.p3_config.enable_critic_review:
            return super()._run_read_only_audit(
                state=state,
                admin_exec=admin_exec,
                event_bus=event_bus,
                state_path=state_path,
                events_path=events_path,
                repo_map=repo_map,
            )
        return self._make_audit_service(
            critic_max_steps=self.p3_config.critic_max_steps
        ).run_dual_audit(
            state=state,
            admin_exec=admin_exec,
            event_bus=event_bus,
            state_path=state_path,
            events_path=events_path,
            repo_map=repo_map,
        )

    # === Phase A Override: Triage + RepoMap + Anti-Capitulation Debate + Stateless Arbiter ===

    def _finalize_plan_into_state(
        self,
        *,
        plan: ArchitectPlan,
        exec_order: list[str],
        state: ProjectState,
        state_path: Path,
    ) -> None:
        tagged = (
            annotate_plan_node_risk_metadata(plan, state.difficulty_assessment)
            if state.difficulty_assessment is not None
            else plan
        )
        task_nodes = [spec.to_task_node() for spec in tagged.nodes]
        state.apply_plan(
            summary=tagged.summary,
            nodes=task_nodes,
            execution_order=exec_order,
            keep_completed=True,
        )
        state.pending_disputes = []
        state.plan_approved = False
        self._sync_cost_summary(state)
        state.save(state_path)

    def _escalate_debate_to_human(
        self,
        *,
        plan: ArchitectPlan,
        exec_order: list[str],
        state: ProjectState,
        state_path: Path,
        events_path: Path,
        event_bus: EventBus,
        blocker_lines: list[str],
        disputes: list[DebateDisputeItem] | None = None,
    ) -> PipelineResult | None:
        tagged = (
            annotate_plan_node_risk_metadata(plan, state.difficulty_assessment)
            if state.difficulty_assessment is not None
            else plan
        )
        state.apply_plan(
            summary=tagged.summary,
            nodes=[spec.to_task_node() for spec in tagged.nodes],
            execution_order=exec_order,
            keep_completed=True,
        )
        state.plan_approved = False
        state.pending_disputes = list(disputes or [])
        divergence_msg = (
            f"方案决策官与红队反方经反妥协审查与中立裁决后仍有 {len(blocker_lines)} 项分歧待人工拍板：\n"
            + "\n".join(blocker_lines)
        )
        state.escalation_summary = divergence_msg
        event_bus.emit(
            "DEBATE_ESCALATED",
            role="critic",
            summary="红蓝结构化辩论与中立裁决后仍存核心契约分歧，已转交人工拍板。",
            data={
                "blockers": blocker_lines,
                "disputes": [d.model_dump() for d in state.pending_disputes],
            },
        )

        if self.approval_callback is not None:
            dec = self.approval_callback(state)
            if dec.decision == "approved":
                state.plan_approved = True
                state.pending_disputes = []
                state.escalation_summary = None
                state.save(state_path)
                event_bus.emit(
                    "APPROVAL_DECISION",
                    summary=f"人工已裁决并批准当前方案：{dec.note}",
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
            summary="等待人工裁决方案决策官与红队反方的分歧。",
            data={
                "divergence": divergence_msg,
                "disputes": [d.model_dump() for d in state.pending_disputes],
            },
        )
        return PipelineResult(
            status="waiting_for_approval",
            state=state,
            state_path=str(state_path),
            events_path=str(events_path),
            completed_nodes=state.completed_node_ids(),
            message=divergence_msg,
        )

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
        profile = self._active_topology_profile(state)

        # L0 Direct Fast-Track: skip Architect & Critic completely when localized cleanly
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

        exp_cache = ExplorationCache()
        cached_arch_exec = CachingReadExecutor(admin_exec, exp_cache)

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
        seq_hint = (
            "\n\n[Topology Guidance] This task involves tight sequential reasoning: keep the DAG "
            "compact (1-2 sequential nodes) rather than splitting across many tiny nodes."
            if (profile is not None and profile.compact_sequential_dag)
            else ""
        )

        # 1. Draft v1 + Hard Deterministic DAG & Evidence Validation
        plan, exec_order, terminal = self._draft_and_hard_validate(
            state=state,
            admin_exec=cached_arch_exec,
            event_bus=event_bus,
            state_path=state_path,
            events_path=events_path,
            repo_overview=repo_overview,
            repo_map=repo_map_text,
            wiki_index=wiki_index,
            completed_nodes=completed_nodes,
            completed_map=completed_map,
            replan_feedback=(replan_feedback + seq_hint).strip(),
            critic_feedback="",
            architect_max_steps=arch_steps,
            architect_model_override=arch_override,
        )
        if terminal is not None:
            return terminal
        assert plan is not None

        enable_debate = self.p3_config.enable_critic_review and (
            profile.enable_plan_debate if profile is not None else True
        )
        if not enable_debate:
            self._finalize_plan_into_state(
                plan=plan, exec_order=exec_order, state=state, state_path=state_path
            )
            return None

        # Planning Budget Guard before launching Critic debate
        capped, spent_plan, cap_plan = self._planning_budget_exceeded(profile)
        if capped:
            event_bus.emit(
                "PLANNING_BUDGET_CAPPED",
                role="architect",
                summary=f"规划阶段花费 (${spent_plan:.4f}) 已达规划预算上限 (${cap_plan:.4f})，跳过后续辩论直接进入执行。",
                data={"planning_spent_usd": spent_plan, "planning_cap_usd": cap_plan},
            )
            self._finalize_plan_into_state(
                plan=plan, exec_order=exec_order, state=state, state_path=state_path
            )
            return None

        # 2. Single-Pass Critic Counterexample Review + Deterministic Blocker Admission Gate
        max_debate = self.p3_config.max_debate_rounds
        event_bus.emit(
            "CRITIC_REVIEW_STARTED",
            role="critic",
            summary="红队反方开始反例查证与契约边界评审。",
        )
        raw_critic_exec = LocalExecutor(
            self.workspace_root,
            policy=ExecutorPolicy.for_role("critic"),
            log_dir=admin_exec.log_dir,
            mcp_bridge=self.mcp_bridge,
        )
        cached_critic_exec = CachingReadExecutor(raw_critic_exec, exp_cache)
        critic_steps = (
            min(self.p3_config.critic_max_steps, profile.critic_max_steps)
            if (profile is not None and profile.critic_max_steps > 0)
            else self.p3_config.critic_max_steps
        )
        verification_tools = self._gate_verification_tools()
        critic = CriticAgent(
            router=self.router,
            executor=cached_critic_exec,
            max_steps=critic_steps,
            global_rules_prompt=self.config.global_rules_prompt,
        )
        c_res = critic.review_plan(
            goal=state.goal,
            plan=plan,
            repo_map=repo_map_text,
            debate_round=1,
            cached_explorations=exp_cache.render_prompt_digest(),
            verification_tools=verification_tools,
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
            state.escalation_summary = (
                c_res.error or f"红队反方异常中止（状态：{localize_status_label(c_res.status)}）。"
            )
            self._sync_cost_summary(state)
            state.save(state_path)
            ev_type = terminal_event_type(term_status)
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
            event_bus.emit(
                "CRITIC_REVIEW_FINISHED",
                role="critic",
                summary=f"红队反方未返回标准评审结论（{localize_status_label(c_res.status)}），继续沿用已通过校验的 DAG 方案。",
            )
            self._finalize_plan_into_state(
                plan=plan, exec_order=exec_order, state=state, state_path=state_path
            )
            return None

        review: CriticReview = c_res.parsed
        critic_reasoning = "\n\n".join(c_res.reasoning_trace[-3:])[:2000]
        if self.config.enforce_chinese_output:
            review, critic_reasoning = self._chinese_guard().ensure_chinese_critic_review(
                review, reasoning_preview=critic_reasoning
            )

        filtered = filter_critic_findings(
            review,
            goal=state.goal,
            plan=plan,
            workspace_root=self.workspace_root,
            verification_tools=verification_tools,
        )
        blockers = filtered.surviving_blockers
        effectively_approved = len(blockers) == 0
        blocker_lines = [
            f"[{f.node_id or '全局'}] {f.claim}"
            + (f" | 反例：{f.counterexample}" if f.counterexample else "")
            + f"（查证依据：{f.verified_evidence}）"
            for f in blockers
        ]
        rec_r1 = DebateRoundRecord(
            round_num=1,
            approved=effectively_approved,
            blocker_count=len(blockers),
            major_count=len(filtered.majors),
            minor_count=len(filtered.minors),
            downgraded_blocker_count=len(filtered.downgraded_blockers),
            summary=review.summary,
            blocker_details=blocker_lines,
        )
        state.debate_history.append(rec_r1)
        event_bus.emit(
            "CRITIC_REVIEW_FINISHED",
            role="critic",
            summary=(
                f"红队反方首轮评审：{'批准放行' if effectively_approved else '提出待核实阻塞项'} "
                f"(存活Blocker={len(blockers)}, 自动降级={len(filtered.downgraded_blockers)}, "
                f"Major={len(filtered.majors)}, Minor={len(filtered.minors)})"
            ),
            data={
                **rec_r1.model_dump(),
                "worker_id": "station_critic",
                "reasoning_preview": critic_reasoning,
                "findings": [f.model_dump() for f in (blockers + filtered.majors)[:8]],
                "downgraded_reasons": [
                    {"finding_id": df.finding_id, "claim": df.claim, "reason": rsn}
                    for df, rsn in filtered.downgraded_blockers
                ],
                "tool_traces": [t.model_dump() for t in c_res.tool_traces[-10:]],
            },
        )

        if effectively_approved:
            enriched_plan = attach_advisory_notes(
                plan,
                node_notes=filtered.node_notes,
                global_notes=filtered.global_notes,
            )
            self._finalize_plan_into_state(
                plan=enriched_plan, exec_order=exec_order, state=state, state_path=state_path
            )
            return None

        if max_debate <= 1:
            return self._escalate_debate_to_human(
                plan=plan,
                exec_order=exec_order,
                state=state,
                state_path=state_path,
                events_path=events_path,
                event_bus=event_bus,
                blocker_lines=blocker_lines,
            )

        # Planning Budget Guard before revision & arbitration
        capped, spent_plan, cap_plan = self._planning_budget_exceeded(profile)
        if capped:
            event_bus.emit(
                "PLANNING_BUDGET_CAPPED",
                role="architect",
                summary=f"规划阶段花费 (${spent_plan:.4f}) 触及上限 (${cap_plan:.4f})，停止继续拉锯。",
                data={"planning_spent_usd": spent_plan, "planning_cap_usd": cap_plan},
            )
            if profile is not None and profile.tier == "L3":
                return self._escalate_debate_to_human(
                    plan=plan,
                    exec_order=exec_order,
                    state=state,
                    state_path=state_path,
                    events_path=events_path,
                    event_bus=event_bus,
                    blocker_lines=blocker_lines,
                )
            fallback_notes = dict(filtered.node_notes)
            for b in blockers:
                target_nid = b.node_id or plan.nodes[0].id
                fallback_notes.setdefault(target_nid, []).append(f"[Budget-Capped Note] {b.claim}")
            enriched_plan = attach_advisory_notes(
                plan, node_notes=fallback_notes, global_notes=filtered.global_notes
            )
            self._finalize_plan_into_state(
                plan=enriched_plan, exec_order=exec_order, state=state, state_path=state_path
            )
            return None

        # 3. Architect Anti-Capitulation Structured Disposition + Incremental Node Patch
        revised_plan, revised_order, revision_obj, unchanged_stubborn, rev_terminal = (
            self._revise_and_hard_validate(
                state=state,
                base_plan=plan,
                blockers=blockers,
                cached_exec=cached_arch_exec,
                exp_cache=exp_cache,
                event_bus=event_bus,
                state_path=state_path,
                events_path=events_path,
                completed_map=completed_map,
                verification_tools=verification_tools,
                max_steps=4,
            )
        )
        if rev_terminal is not None:
            return rev_terminal

        if unchanged_stubborn or revised_plan is None or revision_obj is None:
            rec_stubborn = DebateRoundRecord(
                round_num=2,
                approved=False,
                blocker_count=len(blockers),
                summary="方案未发生变化且未提供结构化反驳证据，转交人工裁决。",
                blocker_details=blocker_lines,
            )
            state.debate_history.append(rec_stubborn)
            return self._escalate_debate_to_human(
                plan=plan,
                exec_order=exec_order,
                state=state,
                state_path=state_path,
                events_path=events_path,
                event_bus=event_bus,
                blocker_lines=blocker_lines,
            )

        dispositions = revision_obj.dispositions
        patch_cnt = sum(1 for d in dispositions if d.disposition == "accept_patch")
        note_cnt = sum(1 for d in dispositions if d.disposition == "accept_note")
        rebut_cnt = sum(1 for d in dispositions if d.disposition == "rebut")
        blockers_by_id = {b.finding_id: b for b in blockers}

        needs_arbiter = (
            rebut_cnt > 0
            or note_cnt > 0
            or not dispositions
            or (profile is None)
            or profile.always_invoke_arbiter
        )

        # In L2 when all blockers were explicitly resolved via `accept_patch` & validated, skip Arbiter!
        if not needs_arbiter:
            enriched_plan = attach_advisory_notes(
                revised_plan,
                node_notes=filtered.node_notes,
                global_notes=filtered.global_notes,
                dispositions=dispositions,
                blockers_by_id=blockers_by_id,
            )
            rec_r2 = DebateRoundRecord(
                round_num=2,
                approved=True,
                blocker_count=0,
                accepted_patch_count=patch_cnt,
                arbiter_invoked=False,
                summary="方案决策官已对全部阻塞反例完成节点级增量补丁并通过确定性校验。",
            )
            state.debate_history.append(rec_r2)
            event_bus.emit(
                "CRITIC_REVIEW_FINISHED",
                role="critic",
                summary=rec_r2.summary,
                data={**rec_r2.model_dump(), "worker_id": "station_critic"},
            )
            self._finalize_plan_into_state(
                plan=enriched_plan, exec_order=revised_order, state=state, state_path=state_path
            )
            return None

        # 4. Zero-Tool Stateless Neutral Arbiter
        arbiter = DebateArbiter(self.router, self.workspace_root)
        verdict, disputes = arbiter.adjudicate(
            goal=state.goal,
            prev_plan=plan,
            merged_plan=revised_plan,
            blockers=blockers,
            dispositions=dispositions,
        )
        sustained_critic = [d for d in disputes if d.arbiter_ruling == "sustain_critic"]
        event_bus.emit(
            "DEBATE_ARBITER_RULED",
            role="critic",
            summary=(
                f"中立裁决完成：支持决策官 {len(disputes) - len(sustained_critic)} 项，"
                f"支持反方 {len(sustained_critic)} 项。"
            ),
            data={
                "summary": verdict.summary,
                "sustained_critic_count": len(sustained_critic),
                "disputes": [d.model_dump() for d in disputes],
                "worker_id": "station_critic",
            },
        )

        if not sustained_critic:
            enriched_plan = attach_advisory_notes(
                revised_plan,
                node_notes=filtered.node_notes,
                global_notes=filtered.global_notes,
                dispositions=dispositions,
                blockers_by_id=blockers_by_id,
            )
            rec_ok = DebateRoundRecord(
                round_num=2,
                approved=True,
                blocker_count=0,
                accepted_patch_count=patch_cnt,
                accepted_note_count=note_cnt,
                rebutted_count=rebut_cnt,
                arbiter_invoked=True,
                arbiter_sustained_critic_count=0,
                summary=verdict.summary,
                disputes=disputes,
            )
            state.debate_history.append(rec_ok)
            event_bus.emit(
                "CRITIC_REVIEW_FINISHED",
                role="critic",
                summary=f"中立裁决批准放行：{verdict.summary[:120]}",
                data={**rec_ok.model_dump(), "worker_id": "station_critic"},
            )
            self._finalize_plan_into_state(
                plan=enriched_plan, exec_order=revised_order, state=state, state_path=state_path
            )
            return None

        # Choice 1A: On L2, grant Architect 1 final <=2-step minimal node patch on sustained items
        allow_final_patch = (
            profile.allow_final_patch_on_sustain_critic if profile is not None else False
        )
        if allow_final_patch:
            sustained_ids = {d.finding_id for d in sustained_critic}
            sustained_blockers = [b for b in blockers if b.finding_id in sustained_ids]
            directive = "\n".join(
                f"- `{d.finding_id}` (node={d.node_id or 'global'}): {d.arbiter_rationale}"
                for d in sustained_critic
            )
            final_plan, final_order, _, final_stubborn, final_term = self._revise_and_hard_validate(
                state=state,
                base_plan=revised_plan,
                blockers=sustained_blockers,
                cached_exec=cached_arch_exec,
                exp_cache=exp_cache,
                event_bus=event_bus,
                state_path=state_path,
                events_path=events_path,
                completed_map=completed_map,
                verification_tools=verification_tools,
                arbiter_directive=directive,
                max_steps=2,
                max_attempts=1,
            )
            if final_term is not None:
                return final_term
            if (
                not final_stubborn
                and final_plan is not None
                and final_plan.model_dump() != revised_plan.model_dump()
            ):
                enriched_final = attach_advisory_notes(
                    final_plan,
                    node_notes=filtered.node_notes,
                    global_notes=filtered.global_notes,
                    dispositions=dispositions,
                    blockers_by_id=blockers_by_id,
                )
                rec_patched = DebateRoundRecord(
                    round_num=2,
                    approved=True,
                    blocker_count=0,
                    accepted_patch_count=patch_cnt + len(sustained_critic),
                    accepted_note_count=note_cnt,
                    rebutted_count=rebut_cnt,
                    arbiter_invoked=True,
                    arbiter_sustained_critic_count=len(sustained_critic),
                    summary=f"中立裁决确认 {len(sustained_critic)} 项反例成立，方案决策官已完成最小节点补丁并通过校验。",
                    disputes=disputes,
                )
                state.debate_history.append(rec_patched)
                event_bus.emit(
                    "CRITIC_REVIEW_FINISHED",
                    role="critic",
                    summary=rec_patched.summary,
                    data={**rec_patched.model_dump(), "worker_id": "station_critic"},
                )
                self._finalize_plan_into_state(
                    plan=enriched_final,
                    exec_order=final_order,
                    state=state,
                    state_path=state_path,
                )
                return None

        unresolved_lines = [
            f"[{d.node_id or '全局'}] {d.critic_claim}（裁决意见：{d.arbiter_rationale}）"
            for d in sustained_critic
        ]
        rec_escalated = DebateRoundRecord(
            round_num=2,
            approved=False,
            blocker_count=len(sustained_critic),
            accepted_patch_count=patch_cnt,
            accepted_note_count=note_cnt,
            rebutted_count=rebut_cnt,
            arbiter_invoked=True,
            arbiter_sustained_critic_count=len(sustained_critic),
            summary=verdict.summary,
            blocker_details=unresolved_lines,
            disputes=disputes,
        )
        state.debate_history.append(rec_escalated)
        return self._escalate_debate_to_human(
            plan=revised_plan,
            exec_order=revised_order,
            state=state,
            state_path=state_path,
            events_path=events_path,
            event_bus=event_bus,
            blocker_lines=unresolved_lines,
            disputes=sustained_critic,
        )

    def _revise_and_hard_validate(
        self,
        *,
        state: ProjectState,
        base_plan: ArchitectPlan,
        blockers: list[CriticFinding],
        cached_exec: BaseExecutor,
        exp_cache: ExplorationCache,
        event_bus: EventBus,
        state_path: Path,
        events_path: Path,
        completed_map: dict[str, TaskNode],
        verification_tools: list[str],
        arbiter_directive: str = "",
        max_steps: int = 4,
        max_attempts: int | None = None,
    ) -> tuple[ArchitectPlan | None, list[str], PlanRevision | None, bool, PipelineResult | None]:
        validation_errors: list[str] | None = None
        attempts = (
            max_attempts
            if max_attempts is not None
            else (self.config.max_plan_validation_retries + 1)
        )

        for attempt in range(1, attempts + 1):
            event_bus.emit(
                "ARCHITECT_STARTED",
                role="architect",
                summary=f"方案决策官开始第 {attempt}/{attempts} 次结构化增量修订（工具步数上限={max_steps}）。",
            )
            architect = ArchitectAgent(
                router=self.router,
                executor=cached_exec,
                max_steps=max_steps,
                global_rules_prompt=self.config.global_rules_prompt,
            )
            res = architect.revise_plan(
                goal=state.goal,
                current_plan=base_plan,
                blockers=blockers,
                cached_explorations=exp_cache.render_prompt_digest(),
                verification_tools=verification_tools,
                validation_errors=validation_errors,
                arbiter_directive=arbiter_directive,
                max_steps_override=max_steps,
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
                state.escalation_summary = (
                    res.error
                    or f"方案决策官增量修订异常中止（状态：{localize_status_label(res.status)}）。"
                )
                self._sync_cost_summary(state)
                state.save(state_path)
                ev_type = terminal_event_type(terminal)
                event_bus.emit(ev_type, role="architect", summary=state.escalation_summary)
                return (
                    None,
                    [],
                    None,
                    False,
                    PipelineResult(
                        status=terminal,
                        state=state,
                        state_path=str(state_path),
                        events_path=str(events_path),
                        completed_nodes=state.completed_node_ids(),
                        message=state.escalation_summary,
                    ),
                )

            if res.status != "completed" or not isinstance(res.parsed, PlanRevision):
                validation_errors = [
                    res.error
                    or f"方案决策官未输出合法的 PlanRevision（状态：{localize_status_label(res.status)}）。"
                ]
                event_bus.emit(
                    "DAG_VALIDATION_FAILED",
                    role="architect",
                    summary=validation_errors[0],
                    data={"attempt": attempt, "errors": validation_errors},
                )
                continue

            revision: PlanRevision = res.parsed
            merged_plan = apply_plan_revision(base_plan, revision)
            hygiene = validate_plan_revision(
                prev_plan=base_plan,
                merged_plan=merged_plan,
                revision=revision,
                surviving_blockers=blockers,
            )
            if hygiene.unchanged_without_rebuttal:
                return None, [], revision, True, None
            if not hygiene.valid:
                validation_errors = hygiene.errors
                event_bus.emit(
                    "DAG_VALIDATION_FAILED",
                    role="architect",
                    summary=f"防膨胀/反妥协护栏拦截该修订（{len(hygiene.errors)} 项问题）。",
                    data={"attempt": attempt, "errors": hygiene.errors},
                )
                continue

            if self.config.enforce_chinese_output:
                merged_plan, _ = self._chinese_guard().ensure_chinese_plan(merged_plan)

            dag_res = validate_task_dag(
                merged_plan,
                workspace_root=self.workspace_root,
                existing_completed_nodes=completed_map,
                known_mcp_servers=self.context_packer.known_mcp_server_aliases(),
            )
            if dag_res.valid:
                gaps = self._plan_evidence_gaps(merged_plan, event_bus)
                if gaps:
                    dag_res = dag_res.model_copy(update={"valid": False, "errors": gaps})
            if dag_res.valid:
                alloc_items, alloc_text = self._build_plan_allocation(merged_plan)
                event_bus.emit(
                    "PLAN_REVISION_APPLIED",
                    role="architect",
                    summary=(
                        f"增量方案修订通过确定性校验（处置项={len(revision.dispositions)}，"
                        f"局部更新节点={[n.id for n in revision.upsert_nodes]}）。"
                    ),
                    data={
                        "dispositions": [d.model_dump() for d in revision.dispositions],
                        "upserted_node_ids": [n.id for n in revision.upsert_nodes],
                        "removed_node_ids": list(revision.remove_node_ids),
                        "allocation": alloc_items,
                        "allocation_text": alloc_text,
                        "worker_id": "station_architect",
                    },
                )
                event_bus.emit(
                    "DAG_VALIDATED",
                    role="architect",
                    summary=f"DAG 依赖校验通过：执行顺序={dag_res.execution_order}",
                    data={"execution_order": dag_res.execution_order},
                )
                return merged_plan, dag_res.execution_order, revision, False, None

            validation_errors = dag_res.errors
            event_bus.emit(
                "DAG_VALIDATION_FAILED",
                role="architect",
                summary=f"DAG 确定性校验驳回增量方案（发现 {len(dag_res.errors)} 项问题）。",
                data={"attempt": attempt, "errors": dag_res.errors},
            )

        return None, [], None, False, None

    def _draft_and_hard_validate(
        self,
        *,
        state: ProjectState,
        admin_exec: BaseExecutor,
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
        architect_max_steps: int | None = None,
        architect_model_override: str | None = None,
    ) -> tuple[ArchitectPlan | None, list[str], PipelineResult | None]:
        validation_errors: list[str] | None = None
        max_attempts = self.config.max_plan_validation_retries + 1
        verification_tools = self._gate_verification_tools()
        eff_steps = architect_max_steps or self.config.architect_max_steps
        mcp_resource_index = self.context_packer.list_mcp_resources_index(role="architect")
        known_mcp = self.context_packer.known_mcp_server_aliases()

        for attempt in range(1, max_attempts + 1):
            event_bus.emit(
                "ARCHITECT_STARTED",
                role="architect",
                summary=f"方案决策官开始第 {attempt}/{max_attempts} 次规划（重规划次数={state.replan_count}）。",
            )
            architect = ArchitectAgent(
                router=self.router,
                executor=admin_exec,
                max_steps=eff_steps,
                global_rules_prompt=self.config.global_rules_prompt,
                model_override=architect_model_override,
            )
            res = architect.plan(
                goal=state.goal,
                repo_overview=repo_overview,
                repo_map=repo_map,
                wiki_index=wiki_index,
                mcp_resource_index=mcp_resource_index or None,
                project_memory=self.config.project_memory_prompt,
                completed_nodes=completed_nodes or None,
                replan_feedback=replan_feedback,
                critic_feedback=critic_feedback,
                validation_errors=validation_errors,
                verification_tools=verification_tools,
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
                state.escalation_summary = (
                    res.error
                    or f"方案决策官异常中止（状态：{localize_status_label(res.status)}）。"
                )
                self._sync_cost_summary(state)
                state.save(state_path)
                ev_type = terminal_event_type(terminal)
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
                validation_errors = [
                    res.error
                    or f"方案决策官未输出合法的 ArchitectPlan（状态：{localize_status_label(res.status)}）。"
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
            if self.config.enforce_chinese_output:
                plan, reasoning_preview = self._chinese_guard().ensure_chinese_plan(
                    plan, reasoning_preview=reasoning_preview
                )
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
            if dag_res.valid:
                gaps = self._plan_evidence_gaps(plan, event_bus)
                if gaps:
                    dag_res = dag_res.model_copy(update={"valid": False, "errors": gaps})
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
                summary=f"DAG 确定性校验驳回该方案（发现 {len(dag_res.errors)} 项问题）。",
                data={"attempt": attempt, "errors": dag_res.errors},
            )

        state.status = "escalated"
        state.escalation_summary = (
            f"方案决策官连续 {max_attempts} 次未能通过 DAG 确定性校验："
            + "；".join(validation_errors or [])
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

        def _arbitrate(request: ContractAmendmentRequest, state: ProjectState) -> ApprovalDecision:
            node = state.nodes[request.node_id]
            critic_exec = LocalExecutor(
                workspace,
                policy=ExecutorPolicy.for_role("critic"),
                log_dir=tool_log_dir,
                mcp_bridge=self.mcp_bridge,
            )
            diff_res = critic_exec.git_diff(
                base_ref=state.last_good_commit_sha, paths=self.layout.scan_roots()
            )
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
                if self.config.enforce_chinese_output:
                    verdict = self._chinese_guard().ensure_chinese_amendment_verdict(verdict)
                if verdict.decision in ("approved", "rejected"):
                    return ApprovalDecision(
                        decision=verdict.decision,
                        note=f"{verdict.reason}（查证依据：{verdict.verified_evidence}）",
                        decided_by="critic",
                    )
            if self.amendment_callback is not None:
                return self.amendment_callback(request, state)
            return ApprovalDecision(
                decision="pending",
                note="红队反方将契约修订申请转交人工审批。",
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
            if self.config.read_only_audit:
                return self._execute_audit(state, run_dir, event_bus, resumed=resumed)

            admin_exec = self._make_admin_executor(tool_log_dir)
            baseline_sha = self._ensure_git_baseline(state, admin_exec)

            if resumed:
                event_bus.emit(
                    "PIPELINE_RESUMED",
                    summary=f"已恢复并行协作流水线「{state.run_id}」（当前状态：{localize_status_label(state.status)}）。",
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

            replan_feedback = ""
            wt_manager = WorktreeManager(self.workspace_root, worktrees_root=worktrees_dir)

            while True:
                self._ensure_topology_selected(state, event_bus, state_path)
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
                            summary="方案已通过校验，正在等待人工审批确认。",
                            data={"execution_order": state.execution_order},
                        )
                        return PipelineResult(
                            status="waiting_for_approval",
                            state=state,
                            state_path=str(state_path),
                            events_path=str(events_path),
                            completed_nodes=state.completed_node_ids(),
                            message=decision.note or "等待人工审批方案。",
                        )
                    if decision.decision == "rejected":
                        state.status = "aborted"
                        state.escalation_summary = f"方案已驳回：{decision.note}"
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
                        summary=f"方案已由 {decision.decided_by} 批准放行。",
                        data=decision.model_dump(),
                    )
                    state.save(state_path)

                state.status = "running"
                state.save(state_path)

                triggered_replan = False
                while True:
                    active_profile = self._active_topology_profile(state)
                    allow_parallel = self.p3_config.enable_parallel_worktrees and (
                        active_profile.enable_parallel_worktrees
                        if active_profile is not None
                        else True
                    )
                    wave = select_conflict_free_wave(
                        state,
                        max_workers=(self._effective_max_workers() if allow_parallel else 1),
                    )
                    if not wave:
                        break

                    has_retained_workspace = any(
                        state.nodes[nid].verification_evidence.get("retained_worktree")
                        for nid in wave
                    )
                    if (len(wave) == 1 or not allow_parallel) and not has_retained_workspace:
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
                            self._maybe_escalate_topology(
                                state,
                                event_bus,
                                state_path,
                                trigger="circuit_breaker_replan",
                                reason=next_fb,
                                node_id=wave[0],
                            )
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
                            self._maybe_escalate_topology(
                                state,
                                event_bus,
                                state_path,
                                trigger="circuit_breaker_replan",
                                reason=next_fb,
                                node_id=wave[0],
                            )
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
        wave_base_sha = self._execution_base(state, admin_exec)
        handles: dict[str, WorktreeHandle] = {}
        merged_nodes: set[str] = set()
        resumed_nodes: set[str] = set()

        wave_assignments: dict[str, tuple[str | None, str | None, str | None, str | None]] = {}
        for nid in wave_node_ids:
            slot_idx = self._dispatch_cursor
            self._dispatch_cursor += 1
            c_wid, c_model = self._pick_pool_worker("coder", slot_idx)
            t_wid, t_model = self._pick_pool_worker("tester", slot_idx)
            wave_assignments[nid] = (c_wid, c_model, t_wid, t_model)
            retained = state.nodes[nid].verification_evidence.get("retained_worktree")
            if retained:
                resumed_nodes.add(nid)
                handle = WorktreeHandle.model_validate(retained)
                retained_path = Path(handle.worktree_path).resolve()
                if (
                    handle.node_id != nid
                    or not retained_path.is_dir()
                    or not retained_path.is_relative_to(wt_manager.worktrees_root)
                ):
                    raise RuntimeError(
                        f"Retained worktree is unavailable or outside the run directory: {nid}"
                    )
            else:
                handle = wt_manager.create_worktree(
                    run_id=f"{state.run_id}_{uuid.uuid4().hex[:8]}",
                    node_id=nid,
                    base_sha=wave_base_sha,
                )
            handles[nid] = handle
            advance(state.nodes[nid], Started())
            event_bus.emit(
                "WORKTREE_CREATED",
                node_id=nid,
                summary=(
                    f"已为节点「{nid}」创建隔离 Git Worktree（分支：{handle.branch_name}，"
                    f"开发工位={c_wid}/{c_model or '默认'}）。"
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

        def _worker_state(nid: str) -> ProjectState:
            handle = handles[nid]
            worker_node = state.nodes[nid].model_copy(deep=True)
            return ProjectState(
                run_id=f"{state.run_id}_{nid}",
                goal=state.goal,
                workspace_root=handle.worktree_path,
                baseline_commit_sha=handle.base_sha,
                last_good_commit_sha=handle.base_sha,
                topology_mode=state.topology_mode,
                active_tier=state.active_tier,
                difficulty_assessment=state.difficulty_assessment,
                max_replans=0,
                nodes={nid: worker_node},
                execution_order=[nid],
                amendment_requests=[
                    r.model_copy(deep=True) for r in state.amendment_requests if r.node_id == nid
                ],
                dependency_requests=[
                    r.model_copy(deep=True) for r in state.dependency_requests if r.node_id == nid
                ],
            )

        def _run_worker(
            nid: str, worker_state: ProjectState
        ) -> tuple[PipelineResult | None, str | None]:
            c_wid, c_model, t_wid, t_model = wave_assignments[nid]
            wt_path = Path(worker_state.workspace_root)
            worker_node = worker_state.nodes[nid]
            worker_run_dir = tool_log_dir.parent / f"worker_{nid}"
            worker_run_dir.mkdir(parents=True, exist_ok=True)
            worker_packer = ContextPacker(
                wt_path,
                wiki_dirs=self.context_packer.wiki_repo.wiki_dirs,
                rag_store=self.context_packer.rag_store,
                role_default_wiki_sections=self.context_packer.role_default_wiki_sections,
                mcp_bridge=self.mcp_bridge,
            )
            worker_cfg = self.config.model_copy(deep=True, update={"scoped_node_tests": True})
            worker_pipeline = SerialPipeline(
                workspace_root=wt_path,
                router=self.router,
                config=worker_cfg,
                context_packer=worker_packer,
                run_dir=worker_run_dir,
                # Worktrees have no venv of their own; tools install into the main one.
                venv_path=self.venv_path
                or IntegrationGate(
                    self.workspace_root, config=self.config.gate
                )._effective_venv_path(),
                event_bus=event_bus,
                amendment_callback=self._effective_amendment_callback(wt_path, tool_log_dir),
                steering_callback=self.steering_callback,
                cli_worker_manager=self.cli_worker_manager,
                dependency_callback=self.dependency_callback,
                mcp_bridge=self.mcp_bridge,
            )
            worker_pipeline._pending_merge = True
            wt_admin = worker_pipeline._make_admin_executor(tool_log_dir)
            if worker_node.verification_evidence.get("retained_worktree"):
                # Snapshot manual edits before role-scoped audits compare against HEAD.
                if worker_node.retry_active:
                    head = worker_pipeline._run_git(["rev-parse", "--verify", "HEAD"])
                    if head.returncode:
                        raise RuntimeError(f"无法读取保留工作区的 Git 版本：{nid}")
                    worker_node.retry_checkpoint_base_sha = head.stdout.strip()
                worker_pipeline._ensure_git_baseline(worker_state, wt_admin)
            return worker_pipeline._execute_node(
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

        worker_results: list[tuple[str, PipelineResult | None, str | None, ProjectState]] = []

        def fail_wave(
            nid: str, reason: str, origin: str = "environment"
        ) -> tuple[PipelineResult | None, str | None]:
            # A failed worker never owns the main checkout. Only a known merge may be
            # undone, at the point where its exact parents and working tree can be checked.
            if resumed_nodes - merged_nodes and not preserves_work(origin, reason):
                origin = "retry_failure"
            return self._handle_wave_failure(
                state=state,
                failed_node_id=nid,
                reason=reason,
                event_bus=event_bus,
                state_path=state_path,
                events_path=events_path,
                failure_origin=origin,
            )

        try:
            errors: dict[str, str] = {}
            with ThreadPoolExecutor(max_workers=len(wave_node_ids)) as pool:
                workers = {nid: _worker_state(nid) for nid in wave_node_ids}
                futs = {nid: pool.submit(_run_worker, nid, ws) for nid, ws in workers.items()}
                for nid, fut in futs.items():
                    worker_state = workers[nid]
                    exc = fut.exception()
                    if isinstance(exc, Exception):
                        # Collect every sibling's result before deciding whether to merge.
                        detail = scrub_secrets(f"{type(exc).__name__}: {exc}")[:1200]
                        errors[nid] = detail
                        node = worker_state.nodes[nid]
                        node.last_failure = NodeFailureRecord(
                            round_num=max(1, node.fix_rounds), source="environment", summary=detail
                        )
                        node.failure_history.append(node.last_failure)
                        outcome, fb = None, None
                    else:
                        outcome, fb = fut.result()
                    worker_results.append((nid, outcome, fb, worker_state))

            # Preserve every worker's review state, including workers not yet merged.
            for nid, _, _, worker_state in worker_results:
                state.nodes[nid] = worker_state.nodes[nid]
                if state.nodes[nid].status == "completed":
                    # A worker checkpoint is not yet a completed main-repository node.
                    advance(state.nodes[nid], MergePending())
                state.amendment_requests = [r for r in state.amendment_requests if r.node_id != nid]
                state.amendment_requests.extend(worker_state.amendment_requests)
                state.dependency_requests = [
                    r for r in state.dependency_requests if r.node_id != nid
                ]
                state.dependency_requests.extend(worker_state.dependency_requests)

            if errors:
                reason = "\n".join(
                    f"节点「{key}」工作线程异常：{detail}" for key, detail in errors.items()
                )
                return fail_wave(next(iter(errors)), reason)

            # Serialized Merge / Integrator Gate across all finished worktrees
            for nid, outcome, fb, worker_state in worker_results:
                worker_node = worker_state.nodes[nid]
                pre_merge_sha = state.last_good_commit_sha if merged_nodes else wave_base_sha
                if not pre_merge_sha or not wt_manager.clean_at(pre_merge_sha):
                    return fail_wave(nid, "主工作区已偏离检查点，未执行合并或回滚。")
                if outcome is not None:
                    failure_origin = preserving_failure_origin(worker_node)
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
                    return fail_wave(nid, outcome.message, failure_origin)

                if fb is not None:
                    return fail_wave(nid, fb, "unknown")

                # Merge verified branch into main repository + full regression gate
                handle = handles[nid]
                with self._merge_lock:
                    if worker_node.commit_sha and not wt_manager.clean_at(
                        worker_node.commit_sha, cwd=Path(handle.worktree_path)
                    ):
                        return fail_wave(nid, "节点工作区在验收后已变化，请重新验证。")
                    merge_res = wt_manager.merge_branch(
                        handle.branch_name,
                        message=f"merge({nid}): {worker_node.title}",
                    )
                    if not merge_res.ok:
                        event_bus.emit(
                            "WORKTREE_CONFLICT",
                            node_id=nid,
                            summary=f"合并节点「{nid}」分支时发生冲突：{merge_res.error}",
                            data=merge_res.model_dump(),
                        )
                        if not wt_manager.clean_at(pre_merge_sha):
                            return fail_wave(nid, "合并冲突后主工作区已变化，未自动回滚。")
                        return fail_wave(
                            nid,
                            f"合并节点「{nid}」发生代码冲突：{merge_res.conflict_files}（{merge_res.error}）",
                            "unknown",
                        )

                    # Re-check the same approved bytes and required files on the merged tree.
                    try:
                        gate_report = self._verify_merged_node(
                            worker_state,
                            worker_node,
                            tool_log_dir,
                            state.last_good_commit_sha or pre_merge_sha,
                        )
                    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
                        gate_report = IntegrationGateReport(
                            passed=False,
                            failure_origin="environment",
                            combined_failure_output=scrub_secrets(f"{type(exc).__name__}: {exc}"),
                        )
                    if worker_node.commit_sha and not wt_manager.clean_at(
                        worker_node.commit_sha, cwd=Path(handle.worktree_path)
                    ):
                        gate_report.passed = False
                        gate_report.failure_origin = "environment"
                        gate_report.combined_failure_output += (
                            "\n回归期间节点工作区发生变化，请重新验证。"
                        )
                    worker_node.verification_evidence["merge_verification"] = (
                        gate_report.model_dump()
                    )
                    if not wt_manager.clean_at(merge_res.merged_sha):
                        return fail_wave(nid, "回归验证期间主工作区已变化，未验收或回滚。")
                    if not gate_report.passed:
                        reason = (
                            f"节点「{nid}」合并后集成回归失败：{gate_feedback(gate_report)[:1200]}"
                        )
                        event_bus.emit(
                            "INTEGRATION_GATE_FAILED",
                            node_id=nid,
                            summary=f"节点「{nid}」合并后全量回归门禁未通过。",
                            data={"failure": gate_report.combined_failure_output[:1000]},
                        )
                        if not wt_manager.undo_unverified_merge(merge_res, pre_merge_sha):
                            return fail_wave(nid, f"无法安全撤销合并，请检查主工作区。\n{reason}")
                        event_bus.emit(
                            "ROLLBACK_EXECUTED",
                            node_id=nid,
                            summary=f"已撤销未验收的合并，主工作区恢复至 {pre_merge_sha[:10]}。",
                        )
                        return fail_wave(nid, reason, gate_report.failure_origin)

                    merged_sha = merge_res.merged_sha or pre_merge_sha
                    state.record_checkpoint(
                        git_commit_sha=merged_sha,
                        label=f"merge:{nid}",
                        node_id=nid,
                    )
                    advance(state.nodes[nid], Checkpointed())
                    state.nodes[nid].commit_sha = merged_sha
                    state.nodes[nid].verification_evidence["verified_commit_sha"] = merged_sha
                    state.nodes[nid].verification_evidence.pop("retained_worktree", None)
                    state.nodes[nid].external_test_digests = {}
                    merged_nodes.add(nid)
                    self._sync_cost_summary(state)
                    state.save(state_path)
                    event_bus.emit(
                        "WORKTREE_MERGED",
                        node_id=nid,
                        summary=f"节点「{nid}」分支已合并并通过全量回归验证（{merged_sha[:10]}）。",
                        data={"merged_sha": merged_sha, "branch": handle.branch_name},
                    )
            return None, None
        finally:
            # Preserve by default, including unexpected exceptions before a result exists.
            retained_ids = set(handles) - merged_nodes if state.status != "replanning" else set()
            if retained_ids:
                for nid in retained_ids:
                    node = state.nodes[nid]
                    advance(node, WorktreeRetained(escalated=state.status == "escalated"))
                    node.commit_sha = None
                    node.verification_evidence["retained_worktree"] = handles[nid].model_dump()
                state.save(state_path)
                event_bus.emit(
                    "WORKTREE_RETAINED",
                    summary="已保留未验收的并行工作区及审查状态，恢复时继续使用。",
                    data={
                        "retained_worktrees": [
                            h.model_dump() for nid, h in handles.items() if nid not in merged_nodes
                        ]
                    },
                )
            for nid, handle in handles.items():
                if nid not in retained_ids:
                    wt_manager.remove_worktree(handle, delete_branch=True)

    def _verify_merged_node(
        self, state: ProjectState, node: TaskNode, log_dir: Path, baseline_sha: str
    ) -> IntegrationGateReport:
        gate = IntegrationGate(
            self.workspace_root,
            config=self.config.gate.model_copy(
                update={"required_test_files": required_tests(node)}
            ),
            log_dir=log_dir,
            venv_path=self.venv_path,
            baseline_sha=baseline_sha,
        )
        gate.approved_test_files = approved_verification_files(state, node, self.workspace_root)
        changed = node.external_test_digests.keys() - gate.approved_test_files
        if changed:
            return IntegrationGateReport(
                passed=False,
                failure_origin="test",
                combined_failure_output=f"人工确认的测试版本在合并前已变化：{sorted(changed)}",
            )
        return gate.verify()

    def _handle_wave_failure(
        self,
        *,
        state: ProjectState,
        failed_node_id: str,
        reason: str,
        event_bus: EventBus,
        state_path: Path,
        events_path: Path,
        failure_origin: str = "unknown",
    ) -> tuple[PipelineResult | None, str | None]:
        state.current_node_id = failed_node_id
        stop = advance(
            state.nodes[failed_node_id], WaveFailed(preserve=preserves_work(failure_origin, reason))
        )
        if not stop.rolls_back:
            state.status = "escalated"
            state.escalation_summary = (
                f"并行节点「{failed_node_id}」停止，已保留工作现场；未触发重规划。\n{reason[:1200]}"
            )
            self._sync_cost_summary(state)
            state.save(state_path)
            event_bus.emit(
                "PIPELINE_ESCALATED",
                node_id=failed_node_id,
                summary=state.escalation_summary,
                data={"failure_origin": failure_origin},
            )
            return PipelineResult(
                status=state.status,
                state=state,
                state_path=str(state_path),
                events_path=str(events_path),
                completed_nodes=state.completed_node_ids(),
                message=state.escalation_summary,
            ), None
        if state.replan_count < state.max_replans:
            state.replan_count += 1
            rec = ReplanRecord(
                replan_index=state.replan_count,
                triggered_by_node_id=failed_node_id,
                reason=f"并行波次节点「{failed_node_id}」执行失败",
                rollback_to_sha=state.last_good_commit_sha or state.baseline_commit_sha or "HEAD",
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
                summary=f"并行波次执行失败，触发第 {state.replan_count} 次重新规划。",
                data=rec.model_dump(),
            )
            return None, reason

        state.status = "escalated"
        state.escalation_summary = (
            f"并行波次节点「{failed_node_id}」失败且已耗尽重规划次数：{reason}"
        )
        self._sync_cost_summary(state)
        state.save(state_path)
        event_bus.emit(
            "PIPELINE_ESCALATED", node_id=failed_node_id, summary=state.escalation_summary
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
            lib_summary = outcome.summary or outcome.error or ""
            if self.config.enforce_chinese_output and lib_summary:
                lib_summary = self._chinese_guard().ensure_chinese_text(
                    lib_summary, context_label="记忆蒸馏摘要", node_id="librarian"
                )
            state.librarian_summary = lib_summary
            event_bus.emit(
                "LIBRARIAN_DISTILLED",
                role="librarian",
                summary=(
                    f"记忆蒸馏完成：更新 Wiki {outcome.updated_wiki_files}，"
                    f"新增 RAG={outcome.added_rag_ids}，待确认偏好提案={len(outcome.queued_proposal_ids)}。"
                ),
                data={**outcome.model_dump(), "summary": lib_summary},
            )
