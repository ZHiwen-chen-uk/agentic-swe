"""Thread-safe real-time human steering and live approval controller (Phase 3)."""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel

from agentic_swe.core.event_bus import EventBus
from agentic_swe.core.human_wait import human_wait
from agentic_swe.core.state import (
    ApprovalDecision,
    ContractAmendmentRequest,
    DependencyRequest,
    ProjectState,
)


class SteeringSignal(BaseModel):
    """Real-time human-in-the-loop control signal shared between Cockpit UI and BaseAgent."""

    action: Literal["continue", "inject_hint", "pause", "abort"] = "continue"
    hint: str | None = None


class BudgetDecision(BaseModel):
    """Human decision in response to a live near-budget-limit pause prompt."""

    approved: bool
    add_usd: float = 0.0
    note: str = ""
    decided_by: str = "human"


class SteeringController:
    """Bridges live Dashboard UI hot-intervention controls with running agent loops.

    Supports:
    - Real-time `PAUSE` / `RESUME` (blocks agent loop cleanly between steps until resumed)
    - Real-time `INJECT_HINT` (FIFO queue injected directly into Dynamic Tail)
    - Real-time `ABORT` (unblocks pause and terminates loop cleanly with Git rollback)
    - Live `WAIT_FOR_APPROVAL` and `ContractAmendmentRequest` resolution from UI
    """

    def __init__(self, *, block_on_pause: bool = True) -> None:
        self._lock = threading.Lock()
        self._block_on_pause = block_on_pause
        self._paused = False
        self._aborted = False
        self._abort_reason = "Aborted by human operator."
        self._resume_event = threading.Event()
        self._resume_event.set()
        self._hints: deque[str] = deque()

        # Live approval gates
        self._waiting_plan_approval = False
        self._plan_decision: ApprovalDecision | None = None
        self._plan_event = threading.Event()

        self._pending_amendments: dict[str, ContractAmendmentRequest] = {}
        self._amendment_decisions: dict[str, ApprovalDecision] = {}
        self._amendment_events: dict[str, threading.Event] = {}

        self._pending_dependencies: dict[str, DependencyRequest] = {}
        self._dependency_decisions: dict[str, ApprovalDecision] = {}
        self._dependency_events: dict[str, threading.Event] = {}

        self._pending_budget_request: dict[str, Any] | None = None
        self._budget_decision: BudgetDecision | None = None
        self._budget_event = threading.Event()

    @property
    def is_paused(self) -> bool:
        with self._lock:
            return self._paused

    @property
    def is_aborted(self) -> bool:
        with self._lock:
            return self._aborted

    def pause(self) -> None:
        with self._lock:
            if not self._aborted:
                self._paused = True
                self._resume_event.clear()

    def resume(self) -> None:
        with self._lock:
            self._paused = False
            self._resume_event.set()

    def inject_hint(self, hint: str) -> None:
        cleaned = hint.strip()
        if not cleaned:
            return
        with self._lock:
            self._hints.append(cleaned)

    def abort(self, reason: str = "Aborted by human operator.") -> None:
        with self._lock:
            self._aborted = True
            self._abort_reason = reason
            self._paused = False
            self._resume_event.set()
            # Unblock any pending approval waits with rejection
            if self._waiting_plan_approval and self._plan_decision is None:
                self._plan_decision = ApprovalDecision(
                    decision="rejected", note=reason, decided_by="abort"
                )
                self._plan_event.set()
            for req_id, ev in self._amendment_events.items():
                if req_id not in self._amendment_decisions:
                    self._amendment_decisions[req_id] = ApprovalDecision(
                        decision="rejected", note=reason, decided_by="abort"
                    )
                    ev.set()
            for req_id, ev in self._dependency_events.items():
                if req_id not in self._dependency_decisions:
                    self._dependency_decisions[req_id] = ApprovalDecision(
                        decision="rejected", note=reason, decided_by="abort"
                    )
                    ev.set()
            if self._pending_budget_request is not None and self._budget_decision is None:
                self._budget_decision = BudgetDecision(
                    approved=False, add_usd=0.0, note=reason, decided_by="abort"
                )
                self._budget_event.set()

    def reset(self) -> None:
        with self._lock:
            self._paused = False
            self._aborted = False
            self._resume_event.set()
            self._hints.clear()
            self._waiting_plan_approval = False
            self._plan_decision = None
            self._plan_event.clear()
            self._pending_amendments.clear()
            self._amendment_decisions.clear()
            self._amendment_events.clear()
            self._pending_dependencies.clear()
            self._dependency_decisions.clear()
            self._dependency_events.clear()
            self._pending_budget_request = None
            self._budget_decision = None
            self._budget_event.clear()

    def poll(self, _step: int, *, event_bus: EventBus | None = None) -> SteeringSignal:
        """Called by BaseAgent before each LLM invocation."""
        while True:
            with self._lock:
                if self._aborted:
                    if event_bus is not None:
                        event_bus.emit(
                            "STEERING_SIGNAL",
                            summary=f"ABORT signal delivered: {self._abort_reason}",
                            data={"action": "abort"},
                        )
                    return SteeringSignal(action="abort", hint=self._abort_reason)

                if self._paused:
                    if not self._block_on_pause:
                        return SteeringSignal(action="pause", hint="Paused by steering controller.")
                    wait_ev = self._resume_event
                else:
                    if self._hints:
                        hint = self._hints.popleft()
                        if event_bus is not None:
                            event_bus.emit(
                                "STEERING_SIGNAL",
                                summary=f"INJECT_HINT delivered: {hint[:120]}",
                                data={"action": "inject_hint", "hint": hint},
                            )
                        return SteeringSignal(action="inject_hint", hint=hint)
                    return SteeringSignal(action="continue")

            with human_wait():  # operator pause: not agent time
                wait_ev.wait(timeout=0.25)

    def as_callback(
        self, *, event_bus: EventBus | None = None
    ) -> Callable[[int], SteeringSignal | None]:
        return lambda step: self.poll(step, event_bus=event_bus)

    # === Live Approval Channels ===

    def wait_for_plan_approval(
        self, _state: ProjectState, *, timeout_sec: float | None = None
    ) -> ApprovalDecision:
        """Block pipeline until human approves/rejects plan via dashboard (or returns pending on timeout)."""
        with self._lock:
            if self._aborted:
                return ApprovalDecision(
                    decision="rejected", note=self._abort_reason, decided_by="abort"
                )
            self._waiting_plan_approval = True
            self._plan_decision = None
            self._plan_event.clear()
            ev = self._plan_event

        with human_wait():
            signaled = ev.wait(timeout=timeout_sec)
        with self._lock:
            self._waiting_plan_approval = False
            if signaled and self._plan_decision is not None:
                return self._plan_decision
            return ApprovalDecision(decision="pending", note="Approval wait timed out.")

    def submit_plan_approval(self, decision: ApprovalDecision) -> bool:
        with self._lock:
            self._plan_decision = decision
            self._waiting_plan_approval = False
            self._plan_event.set()
            return True

    def wait_for_amendment_approval(
        self,
        request: ContractAmendmentRequest,
        _state: ProjectState,
        *,
        timeout_sec: float | None = None,
    ) -> ApprovalDecision:
        with self._lock:
            if self._aborted:
                return ApprovalDecision(
                    decision="rejected", note=self._abort_reason, decided_by="abort"
                )
            ev = threading.Event()
            self._pending_amendments[request.request_id] = request
            self._amendment_events[request.request_id] = ev

        with human_wait():
            signaled = ev.wait(timeout=timeout_sec)
        with self._lock:
            self._pending_amendments.pop(request.request_id, None)
            self._amendment_events.pop(request.request_id, None)
            dec = self._amendment_decisions.pop(request.request_id, None)
            if signaled and dec is not None:
                return dec
            return ApprovalDecision(decision="pending", note="Amendment wait timed out.")

    def submit_amendment_approval(self, request_id: str, decision: ApprovalDecision) -> bool:
        with self._lock:
            ev = self._amendment_events.get(request_id)
            if ev is None:
                return False
            self._amendment_decisions[request_id] = decision
            ev.set()
            return True

    def wait_for_dependency_approval(
        self,
        request: DependencyRequest,
        _state: ProjectState,
        *,
        timeout_sec: float | None = None,
    ) -> ApprovalDecision:
        """Block the worker like a permission prompt until the user decides on an install."""
        with self._lock:
            if self._aborted:
                return ApprovalDecision(
                    decision="rejected", note=self._abort_reason, decided_by="abort"
                )
            ev = threading.Event()
            self._pending_dependencies[request.request_id] = request
            self._dependency_events[request.request_id] = ev

        with human_wait():
            signaled = ev.wait(timeout=timeout_sec)
        with self._lock:
            self._pending_dependencies.pop(request.request_id, None)
            self._dependency_events.pop(request.request_id, None)
            dec = self._dependency_decisions.pop(request.request_id, None)
            if signaled and dec is not None:
                return dec
            return ApprovalDecision(decision="pending", note="Dependency approval wait timed out.")

    def submit_dependency_approval(self, request_id: str, decision: ApprovalDecision) -> bool:
        with self._lock:
            ev = self._dependency_events.get(request_id)
            if ev is None:
                return False
            self._dependency_decisions[request_id] = decision
            ev.set()
            return True

    def has_pending_budget_request(self, request_id: str | None = None) -> bool:
        with self._lock:
            req = self._pending_budget_request
            return (
                req is not None
                and self._budget_decision is None
                and (request_id is None or req.get("request_id") == request_id)
            )

    def wait_for_budget_decision(
        self,
        request_info: dict[str, Any],
        *,
        timeout_sec: float | None = None,
        on_ready: Callable[[], None] | None = None,
    ) -> BudgetDecision:
        """Pause the active pipeline and wait for human approval to increase token budget."""
        with self._lock:
            if self._aborted:
                return BudgetDecision(
                    approved=False, add_usd=0.0, note=self._abort_reason, decided_by="abort"
                )
            was_paused = self._paused
            self._paused = True
            self._resume_event.clear()
            self._pending_budget_request = dict(request_info)
            self._budget_decision = None
            self._budget_event.clear()
            ev = self._budget_event

        try:
            if on_ready is not None:
                on_ready()
            with human_wait():
                ev.wait(timeout=timeout_sec)
        finally:
            with self._lock:
                # Settle or expire under the same lock as submit, even if showing the dialog failed.
                self._pending_budget_request = None
                dec = self._budget_decision
                self._budget_decision = None
                if not was_paused and not self._aborted:
                    self._paused = False
                    self._resume_event.set()
        if dec is not None:
            return dec
        return BudgetDecision(approved=False, add_usd=0.0, note="Budget approval timed out.")

    def submit_budget_decision(
        self, decision: BudgetDecision, *, request_id: str | None = None
    ) -> bool:
        """Accept only the first answer to this particular dialog, under the same lock."""
        with self._lock:
            if (
                self._pending_budget_request is None
                or self._pending_budget_request.get("request_id") != request_id
                or self._budget_decision is not None
                or self._aborted
            ):
                return False
            self._budget_decision = decision
            self._budget_event.set()
            return True

    def status_snapshot(self) -> dict[str, Any]:
        with self._lock:
            pending = self._pending_budget_request if self._budget_decision is None else None
            return {
                "paused": self._paused,
                "aborted": self._aborted,
                "queued_hints": list(self._hints),
                "waiting_plan_approval": self._waiting_plan_approval,
                "pending_amendments": [
                    req.model_dump() for req in self._pending_amendments.values()
                ],
                "pending_dependencies": [
                    req.model_dump() for req in self._pending_dependencies.values()
                ],
                "waiting_budget_approval": pending is not None,
                "pending_budget_request": dict(pending) if pending is not None else None,
            }
