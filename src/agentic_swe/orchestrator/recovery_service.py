"""RecoveryService: circuit-breaker evaluation, atomic Git rollback, replanning, and escalation."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Literal, get_args

from agentic_swe.core.chinese_guard import (
    localize_breaker_reason,
    localize_error_category,
    localize_status_label,
)
from agentic_swe.core.circuit_breaker import LoopCircuitBreaker
from agentic_swe.core.event_bus import EventBus, EventType
from agentic_swe.core.state import (
    NodeFailureRecord,
    PipelineStatus,
    ProjectState,
    ReplanRecord,
    TaskNode,
)
from agentic_swe.orchestrator.verification import environment_failure
from agentic_swe.tools.executor import LocalExecutor

if TYPE_CHECKING:
    from agentic_swe.orchestrator.pipeline import PipelineResult

RecoveryPreserved = Literal[
    "timeout", "retry_failure", "external_validation", "static_checks", "test_authoring",
    "review_unchanged",
]
"""Why a stopped node kept its workspace (``verification_evidence["recovery_preserved"]``)."""

PRESERVED_RECOVERY_MARKERS: frozenset[str] = frozenset(get_args(RecoveryPreserved))
PRESERVING_FAILURE_ORIGINS: frozenset[str] = PRESERVED_RECOVERY_MARKERS | {"environment"}


def preserving_failure_origin(node: TaskNode) -> str:
    """The reason a stopped node's work is kept, else the source of its last failure."""
    preserved = node.verification_evidence.get("recovery_preserved")
    if isinstance(preserved, str) and preserved in PRESERVED_RECOVERY_MARKERS:
        return preserved
    return node.last_failure.source if node.last_failure else "unknown"


def preserves_work(failure_origin: str, reason: str = "") -> bool:
    """Single rule for serial and parallel recovery: keep the work instead of replanning."""
    return failure_origin in PRESERVING_FAILURE_ORIGINS or environment_failure(reason)


class RecoveryService:
    """Encapsulates failure fingerprinting, breaker tripping, rollback, and terminal transitions."""

    def __init__(self, *, sync_cost_fn: Callable[[ProjectState], None] | None = None) -> None:
        self._sync_cost = sync_cost_fn or (lambda _st: None)

    def handle_round_failure(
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
        """Record a failed round; on a breaker trip roll back + replan, or preserve the work.

        ``preserve_work`` marks a round whose tests all passed and only static checks failed:
        that code is closer to done than any replan, so it is kept for a soft restart.
        """
        from agentic_swe.orchestrator.pipeline import PipelineResult

        if source == "environment" or environment_failure(raw_error):
            # Preserve useful code and tests; an environment outage cannot justify a replan/reset.
            node.status = "blocked"
            node.last_failure = NodeFailureRecord(round_num=round_num, source="environment",
                                                  category="environment", summary=raw_error[-600:],
                                                  raw_excerpt=raw_error[-4000:], log_path=log_path)
            node.failure_history.append(node.last_failure)
            state.status = "escalated"
            state.escalation_summary = "测试环境故障，已保留当前改动；修复环境后可恢复运行。\n" + raw_error[-1200:]
            self._sync_cost(state)
            state.save(state_path)
            event_bus.emit("PIPELINE_ESCALATED", node_id=node.id,
                           summary=state.escalation_summary, log_path=log_path,
                           data={"failure_origin": "environment", "replan_count": state.replan_count})
            return PipelineResult(status=state.status, state=state, state_path=str(state_path),
                                  events_path=str(events_path), completed_nodes=state.completed_node_ids(),
                                  message=state.escalation_summary), None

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

        cat_zh = localize_error_category(rec.category)
        event_bus.emit(
            "ERROR_FINGERPRINT",
            node_id=node.id,
            summary=f"第 {round_num} 轮失败［{cat_zh}］指纹={rec.fingerprint_id}：{rec.summary[:120]}",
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
            self._sync_cost(state)
            state.save(state_path)
            return None, None

        reason_zh = localize_breaker_reason(decision.reason)
        event_bus.emit(
            "CIRCUIT_BREAKER_TRIPPED",
            node_id=node.id,
            summary=f"触发防死循环保护熔断（{reason_zh}）：{decision.evidence}",
            data={
                "reason": decision.reason,
                "recommended_action": decision.recommended_action,
                "fingerprint_id": rec.fingerprint_id,
                "evidence": decision.evidence,
            },
        )
        if decision.reason == "timeout" or node.retry_active or preserve_work:
            node.status = "blocked"
            preserved: RecoveryPreserved = (
                "timeout" if decision.reason == "timeout"
                else "retry_failure" if node.retry_active else "static_checks"
            )
            node.verification_evidence["recovery_preserved"] = preserved
            state.status = "escalated"
            state.escalation_summary = (
                f"节点「{node.id}」测试已全部通过，仅剩代码规范/类型检查未通过；已保留当前工作区，"
                f"可软重启继续修复或手动修复后验证：{decision.evidence}"
                if preserved == "static_checks"
                else f"节点「{node.id}」停止执行，已保留当前工作区供检查或恢复：{decision.evidence}"
            )
            self._sync_cost(state)
            state.save(state_path)
            event_bus.emit("PIPELINE_ESCALATED", node_id=node.id, summary=state.escalation_summary,
                           data={"reason": decision.reason, "workspace_preserved": True})
            return PipelineResult(status=state.status, state=state, state_path=str(state_path),
                                  events_path=str(events_path), completed_nodes=state.completed_node_ids(),
                                  message=state.escalation_summary), None
        rb = admin_exec.git_rollback(node_base_sha)
        event_bus.emit(
            "ROLLBACK_EXECUTED",
            node_id=node.id,
            summary=f"已原子回滚工作区至 {node_base_sha[:10]}（{'成功' if rb.ok else '失败'}）。",
            data={"commit_sha": node_base_sha, "ok": rb.ok, "error": rb.error},
        )

        node.status = "failed"
        event_bus.emit(
            "NODE_FAILED",
            node_id=node.id,
            summary=f"任务节点「{node.id}」在经历 {round_num} 轮后失败：{reason_zh}",
            data={"reason": decision.reason, "evidence": decision.evidence},
        )

        if (source != "test_authoring" and decision.recommended_action == "replan"
                and state.replan_count < state.max_replans):
            state.replan_count += 1
            replan_rec = ReplanRecord(
                replan_index=state.replan_count,
                triggered_by_node_id=node.id,
                reason=f"节点「{node.id}」触发熔断（{reason_zh}）。",
                breaker_reason=decision.reason,
                fingerprint_id=rec.fingerprint_id,
                rollback_to_sha=node_base_sha,
                evidence=decision.evidence,
            )
            state.replan_history.append(replan_rec)
            state.status = "replanning"
            state.plan_approved = False
            self._sync_cost(state)
            state.save(state_path)

            event_bus.emit(
                "REPLAN_TRIGGERED",
                node_id=node.id,
                summary=f"触发方案决策官重新规划 REPLAN #{state.replan_count}/{state.max_replans}。",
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

        state.status = "escalated"
        state.escalation_summary = (
            f"节点「{node.id}」触发熔断已停止执行（原因：{reason_zh}；"
            f"重规划已用 {state.replan_count}/{state.max_replans} 次）：{decision.evidence}"
        )
        self._sync_cost(state)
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

    def abort_or_escalate_node(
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
        from agentic_swe.orchestrator.pipeline import PipelineResult

        if agent_status != "paused" and not node.retry_active and role != "critic":
            rb = admin_exec.git_rollback(rollback_sha)
            event_bus.emit(
                "ROLLBACK_EXECUTED",
                node_id=node.id,
                role=role,
                summary=f"因{localize_status_label(agent_status)}已原子回滚工作区至 {rollback_sha[:10]}（{'成功' if rb.ok else '失败'}）。",
                data={"commit_sha": rollback_sha, "ok": rb.ok},
            )
        if (node.retry_active or role == "critic") and agent_status != "paused":
            node.verification_evidence["recovery_preserved"] = "retry_failure"

        if agent_status == "paused":
            terminal: PipelineStatus = "paused"
            ev_type: EventType = "PIPELINE_PAUSED"
            node.status = "pending"
            node.next_role = "tester" if role in {"tester", "critic"} else "coder"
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
        self._sync_cost(state)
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
