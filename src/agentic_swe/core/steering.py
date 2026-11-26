"""Thread-safe real-time human steering and live approval controller (Phase 3)."""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel

from agentic_swe.core.event_bus import EventBus
from agentic_swe.core.state import ApprovalDecision, ContractAmendmentRequest, ProjectState


class SteeringSignal(BaseModel):
    """Real-time human-in-the-loop control signal shared between Cockpit UI and BaseAgent."""

    action: Literal["continue", "inject_hint", "pause", "abort"] = "continue"
    hint: str | None = None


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

    def status_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "paused": self._paused,
                "aborted": self._aborted,
                "queued_hints": list(self._hints),
                "waiting_plan_approval": self._waiting_plan_approval,
                "pending_amendments": [
                    req.model_dump() for req in self._pending_amendments.values()
                ],
            }
