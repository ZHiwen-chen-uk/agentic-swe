"""Structured event sourcing bus writing scrubbed JSONL streams with pub/sub hooks."""

from __future__ import annotations

import json
import logging
import threading
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from agentic_swe.core.cost_tracker import CostRecord, TokenUsage
from agentic_swe.tools.scrubber import scrub_secrets

logger = logging.getLogger(__name__)

EventType = Literal[
    "PIPELINE_STARTED",
    "PIPELINE_RESUMED",
    "PIPELINE_COMPLETED",
    "PIPELINE_PAUSED",
    "PIPELINE_ESCALATED",
    "PIPELINE_ABORTED",
    "ARCHITECT_STARTED",
    "ARCHITECT_PLAN_CREATED",
    "PLAN_REVISION_APPLIED",
    "CRITIC_REVIEW_STARTED",
    "CRITIC_REVIEW_FINISHED",
    "DEBATE_ARBITER_RULED",
    "DEBATE_ESCALATED",
    "PLANNING_BUDGET_CAPPED",
    "TOPOLOGY_SELECTED",
    "TOPOLOGY_ESCALATED",
    "DAG_VALIDATED",
    "DAG_VALIDATION_FAILED",
    "WAIT_FOR_APPROVAL",
    "APPROVAL_DECISION",
    "NODE_STARTED",
    "NODE_COMPLETED",
    "NODE_FAILED",
    "WORKTREE_CREATED",
    "WORKTREE_RETAINED",
    "WORKTREE_MERGED",
    "WORKTREE_CONFLICT",
    "CONTEXT_PACKED",
    "CODER_STARTED",
    "CODER_FINISHED",
    "CLI_WORKER_COOLDOWN",
    "WORKER_FAILOVER",
    "CLI_PARTIAL_WORK_KEPT",
    "TESTER_STARTED",
    "TESTER_FINISHED",
    "TEST_FORMAT_REPAIRED",
    "SUPPLEMENTAL_TEST_ASSIGNED",
    "VERIFICATION_MISMATCH",
    "ENVIRONMENT_PREFLIGHT",
    "DELIVERY_REVIEW_STARTED",
    "DELIVERY_REVIEW_FINISHED",
    "AUDIT_VIOLATION",
    "CONTRACT_AMENDMENT_REQUESTED",
    "CONTRACT_AMENDMENT_RESOLVED",
    "AMENDMENT_READY",
    "AMENDMENT_NOT_APPLIED",
    "AMENDMENT_RESTORED",
    "INTEGRATION_GATE_PASSED",
    "INTEGRATION_GATE_FAILED",
    "ERROR_FINGERPRINT",
    "CIRCUIT_BREAKER_TRIPPED",
    "CHECKPOINT_SAVED",
    "ROLLBACK_EXECUTED",
    "REPLAN_TRIGGERED",
    "LIBRARIAN_DISTILLED",
    "STEERING_SIGNAL",
    "AGENT_STEP",
    "BUDGET_WARNING",
    "BUDGET_SET",
    "BUDGET_INCREASED",
    "COST_TICK",
    "DEPENDENCY_REQUESTED",
    "DEPENDENCY_RESOLVED",
    "ENVIRONMENT_REPAIRED",
    "ENVIRONMENT_REPAIR_FAILED",
]


def terminal_event_type(status: str) -> EventType:
    """Pipeline event that announces a terminal paused/aborted/escalated status."""
    if status == "paused":
        return "PIPELINE_PAUSED"
    if status == "aborted":
        return "PIPELINE_ABORTED"
    return "PIPELINE_ESCALATED"


def _scrub_nested(value: Any, extra_secrets: list[str] | None = None) -> Any:
    if isinstance(value, str):
        return scrub_secrets(value, extra_secrets=extra_secrets)
    if isinstance(value, dict):
        return {str(k): _scrub_nested(v, extra_secrets) for k, v in value.items()}
    if isinstance(value, list):
        return [_scrub_nested(v, extra_secrets) for v in value]
    if isinstance(value, tuple):
        return [_scrub_nested(v, extra_secrets) for v in value]
    return value


class PipelineEvent(BaseModel):
    """Compact, secret-scrubbed event persisted to events.jsonl and streamed to subscribers."""

    event_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    event_type: EventType
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    run_id: str
    node_id: str | None = None
    role: str | None = None
    summary: str = ""
    log_path: str | None = None
    cost_usd: float | None = None
    tokens: dict[str, int] | None = None
    data: dict[str, Any] = Field(default_factory=dict)


EventListener = Callable[[PipelineEvent], None]


class EventBus:
    """Thread-safe event bus backing events.jsonl and Phase 3 live WebSocket subscribers."""

    def __init__(
        self,
        run_id: str = "default",
        events_path: str | Path | None = None,
        extra_secrets: list[str] | None = None,
    ) -> None:
        self.run_id = run_id
        self.events_path = Path(events_path) if events_path is not None else None
        self.extra_secrets = list(extra_secrets or [])
        self._lock = threading.Lock()
        self._events: list[PipelineEvent] = []
        self._listeners: list[EventListener] = []

    @property
    def events(self) -> list[PipelineEvent]:
        with self._lock:
            return list(self._events)

    def subscribe(self, listener: EventListener) -> Callable[[], None]:
        """Register a real-time event subscriber and return an unsubscribe callback."""
        with self._lock:
            self._listeners.append(listener)

        def _unsubscribe() -> None:
            with self._lock:
                if listener in self._listeners:
                    self._listeners.remove(listener)

        return _unsubscribe

    def emit(
        self,
        event_type: EventType,
        *,
        summary: str = "",
        node_id: str | None = None,
        role: str | None = None,
        log_path: str | None = None,
        cost_usd: float | None = None,
        tokens: dict[str, int] | None = None,
        data: dict[str, Any] | None = None,
    ) -> PipelineEvent:
        scrubbed_summary = scrub_secrets(summary, extra_secrets=self.extra_secrets)
        scrubbed_data = _scrub_nested(data or {}, self.extra_secrets)

        event = PipelineEvent(
            event_type=event_type,
            run_id=self.run_id,
            node_id=node_id,
            role=role,
            summary=scrubbed_summary,
            log_path=log_path,
            cost_usd=cost_usd,
            tokens=tokens,
            data=scrubbed_data,
        )

        with self._lock:
            self._events.append(event)
            if self.events_path is not None:
                self.events_path.parent.mkdir(parents=True, exist_ok=True)
                with self.events_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(event.model_dump(), ensure_ascii=False) + "\n")
            listeners = list(self._listeners)

        for listener in listeners:
            try:
                listener(event)
            except Exception:
                # Never allow a UI/monitoring listener to crash pipeline execution
                logger.debug("EventBus listener raised an exception.", exc_info=True)

        return event

    def emit_cost_record(self, record: CostRecord) -> PipelineEvent:
        """Bridge CostTracker ticks into the unified events.jsonl stream."""
        return self.emit(
            "COST_TICK",
            node_id=record.node_id,
            role=record.role,
            summary=(
                f"{record.role} via {record.model_alias} "
                f"({'ok' if record.success else 'err'}, {record.latency_ms}ms, "
                f"${record.cost_usd:.6f})"
            ),
            cost_usd=record.cost_usd,
            tokens={
                "input": record.usage.input_tokens,
                "cache_read": record.usage.cache_read_tokens,
                "cache_write": record.usage.cache_write_tokens,
                "output": record.usage.output_tokens,
                "reasoning": record.usage.reasoning_tokens,
            },
            data={
                "phase": record.phase,
                "model_alias": record.model_alias,
                "provider": record.provider,
                "model_id": record.model_id,
                "latency_ms": record.latency_ms,
                "success": record.success,
                "error": record.error,
            },
        )

    @classmethod
    def read_cost_history(
        cls, events_path: str | Path, run_id: str
    ) -> tuple[list[CostRecord], float | None]:
        """Recover a single run's original charges and latest explicit budget change."""
        records: list[CostRecord] = []
        limit = None
        seen: set[str] = set()
        for event in cls.read_events(events_path):
            if event.run_id != run_id or event.event_id in seen:
                continue
            seen.add(event.event_id)
            data = event.data
            if event.event_type in ("BUDGET_SET", "BUDGET_INCREASED"):
                if data.get("new_budget_usd") is not None:
                    limit = float(data["new_budget_usd"])
            elif event.event_type == "COST_TICK":
                tokens = event.tokens or {}
                records.append(
                    CostRecord(
                        run_id=run_id,
                        timestamp=event.timestamp,
                        role=event.role or "unknown",
                        node_id=event.node_id,
                        phase=data.get("phase", ""),
                        model_alias=data.get("model_alias", "unknown"),
                        provider=data.get("provider", "unknown"),
                        model_id=data.get("model_id", "unknown"),
                        latency_ms=data.get("latency_ms", 0),
                        success=data.get("success", True),
                        error=data.get("error"),
                        cost_usd=event.cost_usd or 0.0,
                        usage=TokenUsage(
                            input_tokens=tokens.get("input", 0),
                            cache_read_tokens=tokens.get("cache_read", 0),
                            cache_write_tokens=tokens.get("cache_write", 0),
                            output_tokens=tokens.get("output", 0),
                            reasoning_tokens=tokens.get("reasoning", 0),
                        ),
                    )
                )
        return records, limit

    @classmethod
    def read_events(cls, events_path: str | Path) -> list[PipelineEvent]:
        """Load persisted events from a JSONL file for replay or inspection."""
        path = Path(events_path)
        if not path.is_file():
            return []
        loaded: list[PipelineEvent] = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                loaded.append(PipelineEvent.model_validate_json(stripped))
        return loaded
