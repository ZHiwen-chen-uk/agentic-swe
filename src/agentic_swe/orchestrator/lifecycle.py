"""Pure node-lifecycle kernel: typed states, events and one ``transition`` function.

Historically a node's lifecycle was spread over six loosely coupled fields
(``status``, ``next_role``, ``resume_stage``, ``retry_active``,
``external_repair_validation`` and ``verification_evidence["recovery_preserved"]``)
written from ~50 places in the serial, parallel and recovery code. Most routing bugs
were illegal combinations of those fields (a Coder turn during "verify after manual
repair", a rollback of preserved work, a failure no role owned, a stale preservation
marker).

This module makes the lifecycle explicit:

* :data:`NodeState` is a closed sum type. Every value names who acts next and in which
  retry mode, so "nobody owns this failure" is not representable.
* :class:`Event` subclasses describe *what happened* (facts, not decisions).
* :func:`transition` is pure: ``(state, event) -> Transition(state, effects)``. It
  never touches git, the LLM or the filesystem, raises :class:`IllegalTransition` for
  impossible sequences and returns the side effects the caller must perform
  (:class:`Rollback`, :class:`Preserve`, :class:`AwaitHuman`).
* :func:`read_state` / :func:`write_state` project to and from the persisted
  :class:`~agentic_swe.core.state.TaskNode` fields, so ``state.json`` stays compatible.

Pipelines call :func:`advance`; they never assign the lifecycle fields themselves
(``tests/test_lifecycle_kernel.py`` enforces this).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal, get_args

if TYPE_CHECKING:
    from agentic_swe.core.state import TaskNode

Role = Literal["coder", "tester", "critic"]
"""Who acts next. ``critic`` = delivery review of an already verified workspace."""

WorkRole = Literal["coder", "tester"]

Mode = Literal["normal", "retry", "verify"]
"""``retry``: soft-restarted repair. ``verify``: the user repaired the code; only Tester
and Critic may run, and any failure returns control to the user."""

RecoveryPreserved = Literal[
    "timeout",
    "retry_failure",
    "external_validation",
    "static_checks",
    "test_authoring",
    "review_unchanged",
]
"""Why a stopped node kept its workspace (``verification_evidence["recovery_preserved"]``)."""

PRESERVED_KEY = "recovery_preserved"


# ---------------------------------------------------------------------------
# States
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Pending:
    """Queued; ``role`` acts first when the node starts."""

    role: Role = "coder"
    mode: Mode = "normal"


@dataclass(frozen=True)
class Active:
    """Running; ``role`` is the phase currently (or next) executing."""

    role: Role = "coder"
    mode: Mode = "normal"


@dataclass(frozen=True)
class Blocked:
    """Stopped with the workspace kept for a soft restart or manual repair."""

    role: Role = "coder"
    mode: Mode = "normal"
    preserved: RecoveryPreserved | None = None


@dataclass(frozen=True)
class Failed:
    """Stopped; the workspace was rolled back unless ``preserved`` says otherwise."""

    role: Role = "coder"
    mode: Mode = "normal"
    preserved: RecoveryPreserved | None = None


@dataclass(frozen=True)
class Completed:
    """Verified and checkpointed. Absorbing except for parallel merge bookkeeping."""


@dataclass(frozen=True)
class Skipped:
    """Excluded from execution. Absorbing."""


type NodeState = Pending | Active | Blocked | Failed | Completed | Skipped
type Live = Pending | Active | Blocked | Failed


# ---------------------------------------------------------------------------
# Effects
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Rollback:
    """Reset the node's workspace to its base commit."""


@dataclass(frozen=True)
class Preserve:
    """Keep the workspace exactly as it is for inspection or a soft restart."""


@dataclass(frozen=True)
class AwaitHuman:
    """Hand control to a person; time spent waiting never counts against budgets."""

    kind: Literal["amendment", "dependency"]


type Effect = Rollback | Preserve | AwaitHuman


@dataclass(frozen=True)
class Transition:
    state: NodeState
    effects: tuple[Effect, ...] = ()

    @property
    def rolls_back(self) -> bool:
        return any(isinstance(e, Rollback) for e in self.effects)


class IllegalTransition(RuntimeError):
    """An event that cannot happen in the given state: an orchestration bug."""

    def __init__(self, state: NodeState, event: Event) -> None:
        super().__init__(f"illegal node transition: {event!r} in state {state!r}")
        self.state = state
        self.event = event


# ---------------------------------------------------------------------------
# Events (facts reported by the pipelines)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Event:
    """Base class for lifecycle events."""


@dataclass(frozen=True)
class Started(Event):
    """The scheduler picked the node up (fresh, resumed or after approval)."""


@dataclass(frozen=True)
class SoftRestarted(Event):
    """The user asked to continue a stopped node, keeping its work."""

    verify: bool  # "手动修复后验证" (True) vs "软重启修复" (False)
    approved_amendment: bool = False  # an approved test amendment not yet applied


@dataclass(frozen=True)
class Requeued(Event):
    """Another node was soft-restarted; this unfinished one returns to the queue."""


@dataclass(frozen=True)
class CoderTurnStarted(Event):
    pass


@dataclass(frozen=True)
class CoderTurnFinished(Event):
    produced_work: bool


@dataclass(frozen=True)
class TesterTurnStarted(Event):
    pass


@dataclass(frozen=True)
class ReviewStarted(Event):
    """Tester claimed a pass and the deterministic gate agreed."""


@dataclass(frozen=True)
class DeliveryRejected(Event):
    repair_role: WorkRole


@dataclass(frozen=True)
class ReverifyRequired(Event):
    """Verification inputs changed (or stored evidence is stale): Tester must re-run."""


@dataclass(frozen=True)
class FastTrackGateFailed(Event):
    """The L0 direct gate failed after a Coder turn; the Coder repairs."""


@dataclass(frozen=True)
class VerificationFailed(Event):
    """A verify round ended without delivery. The kernel decides who repairs."""

    delivery_rejected: bool = False
    audit_violation: bool = False
    unapplied_amendments: bool = False
    tester_origin: str = "none"  # TesterReport.failure_origin, or "none" without a report
    gate_origin: str = "unknown"  # IntegrationGateReport.failure_origin
    gate_passed: bool = False
    tester_claimed_pass: bool = False
    tool_gap: bool = False  # gate green but an acceptance tool is missing


@dataclass(frozen=True)
class AwaitingHuman(Event):
    """A test amendment or a dependency needs a decision; Tester verifies afterwards."""

    kind: Literal["amendment", "dependency"]


@dataclass(frozen=True)
class DependencyDeclined(Event):
    """The Coder's package was not installed: the Coder must work without it."""


@dataclass(frozen=True)
class BreakerTripped(Event):
    timeout: bool = False
    preserve_work: bool = False  # only static checks failed; tests are green


@dataclass(frozen=True)
class EnvironmentFailed(Event):
    """The environment, not the code, failed: never reset useful work."""


@dataclass(frozen=True)
class AgentStopped(Event):
    role: Role
    outcome: Literal["paused", "aborted", "escalated"]


@dataclass(frozen=True)
class StoppedPreservingWork(Event):
    reason: RecoveryPreserved


@dataclass(frozen=True)
class Checkpointed(Event):
    """A verified checkpoint commit exists for the node."""


@dataclass(frozen=True)
class ExternallyVerified(Event):
    """Verified outside the pipeline (MCP workbench hand-off)."""


@dataclass(frozen=True)
class MergePending(Event):
    """Parallel: a worker checkpointed in its worktree; the main repo still must merge."""


@dataclass(frozen=True)
class WorktreeRetained(Event):
    """Parallel: an unmerged worktree is kept for the next resume."""

    escalated: bool


@dataclass(frozen=True)
class WaveFailed(Event):
    """Parallel: the wave stopped on this node."""

    preserve: bool


@dataclass(frozen=True)
class Crashed(Event):
    """The process died mid-node (uncaught exception)."""


# ---------------------------------------------------------------------------
# Kernel
# ---------------------------------------------------------------------------


def route_verification_failure(state: Active, event: VerificationFailed) -> WorkRole:
    """Who repairs a failed verify round: the test side (Tester) or the source (Coder).

    Test-side evidence wins: locked-test/audit violations, unapplied amendments, a
    failure attributed to the tests, a green gate the Tester did not confirm, and an
    environment gap (a missing acceptance tool) never send already-green code back to
    the Coder.
    """
    test_side = (
        event.tool_gap
        or (event.delivery_rejected and state.role != "coder")  # Tester/Critic sent it back
        or event.audit_violation
        or event.unapplied_amendments
        or event.tester_origin == "test"
        or event.gate_origin == "test"
        or (
            event.gate_passed
            and not event.tester_claimed_pass
            and event.tester_origin in {"none", "unknown"}
        )
    )
    return "tester" if test_side else "coder"


def _live(state: NodeState, event: Event) -> Live:
    if isinstance(state, (Completed, Skipped)):
        raise IllegalTransition(state, event)
    return state


def _active(state: NodeState, event: Event, *roles: Role) -> Active:
    if not isinstance(state, Active) or (roles and state.role not in roles):
        raise IllegalTransition(state, event)
    return state


def _preserved(state: NodeState) -> RecoveryPreserved | None:
    return state.preserved if isinstance(state, (Blocked, Failed)) else None


def transition(state: NodeState, event: Event) -> Transition:
    """The single source of truth for node lifecycle changes. Pure and total."""
    match event:
        case Started():
            s = _live(state, event)
            return Transition(Active(s.role, s.mode))

        case SoftRestarted(verify=verify, approved_amendment=approved):
            s = _live(state, event)
            role: Role = "tester" if verify or approved else s.role
            return Transition(Pending(role, "verify" if verify else "retry"))

        case Requeued():
            s = _live(state, event)
            return Transition(Pending(s.role, s.mode))

        case CoderTurnStarted():
            s = _active(state, event, "coder")
            if s.mode == "verify":  # verifying a manual repair never edits source
                raise IllegalTransition(state, event)
            return Transition(s)

        case CoderTurnFinished(produced_work=produced):
            s = _active(state, event, "coder")
            return Transition(replace(s, role="tester") if produced else s)

        case TesterTurnStarted():
            s = _active(state, event)
            return Transition(replace(s, role="tester"))

        case ReviewStarted():
            s = _active(state, event, "tester")
            return Transition(replace(s, role="critic"))

        case DeliveryRejected(repair_role=repair):
            s = _active(state, event, "critic")
            return Transition(replace(s, role=repair))

        case ReverifyRequired():
            s = _active(state, event)
            return Transition(replace(s, role="tester"))

        case FastTrackGateFailed():
            s = _active(state, event, "coder", "tester")
            return Transition(replace(s, role="coder"))

        case VerificationFailed():
            s = _active(state, event)
            return Transition(replace(s, role=route_verification_failure(s, event)))

        case AwaitingHuman(kind=kind):
            s = _active(state, event)
            return Transition(replace(s, role="tester"), (AwaitHuman(kind),))

        case DependencyDeclined():
            s = _live(state, event)
            return Transition(replace(s, role="coder"))

        case BreakerTripped(timeout=timeout, preserve_work=preserve_work):
            s = _live(state, event)  # stopping is always allowed before completion
            if timeout or s.mode != "normal" or preserve_work:
                reason: RecoveryPreserved = (
                    "timeout"
                    if timeout
                    else "retry_failure"
                    if s.mode != "normal"
                    else "static_checks"
                )
                return Transition(Blocked(s.role, s.mode, reason), (Preserve(),))
            return Transition(Failed(s.role, s.mode), (Rollback(),))

        case EnvironmentFailed():
            s = _live(state, event)  # stopping is always allowed before completion
            return Transition(Blocked(s.role, s.mode, None), (Preserve(),))

        case AgentStopped(role=role, outcome=outcome):
            s = _live(state, event)  # stopping is always allowed before completion
            if outcome == "paused":  # resume exactly where it stopped (a review stays a review)
                return Transition(Pending(role, s.mode))
            keep = s.mode != "normal" or role == "critic"
            return Transition(
                Failed(s.role, s.mode, "retry_failure" if keep else None),
                (Preserve(),) if keep else (Rollback(),),
            )

        case StoppedPreservingWork(reason=reason):
            s = _live(state, event)  # stopping is always allowed before completion
            return Transition(Blocked(s.role, s.mode, reason), (Preserve(),))

        case Checkpointed():
            _active(state, event)
            return Transition(Completed())

        case ExternallyVerified():
            if isinstance(state, Skipped):
                raise IllegalTransition(state, event)
            return Transition(Completed())

        case MergePending():
            if not isinstance(state, Completed):
                raise IllegalTransition(state, event)
            return Transition(Active("tester", "normal"))

        case WorktreeRetained(escalated=escalated):
            if isinstance(state, Skipped):
                raise IllegalTransition(state, event)
            kept_role: Role = "tester" if isinstance(state, Completed) else state.role
            kept_mode: Mode = mode_of(state)
            if escalated:
                return Transition(Blocked(kept_role, kept_mode, _preserved(state)), (Preserve(),))
            return Transition(Pending(kept_role, kept_mode), (Preserve(),))

        case WaveFailed(preserve=preserve):
            s = _live(state, event)
            if preserve or s.mode != "normal":  # same rule as the serial breaker
                kept = _preserved(s) or ("retry_failure" if s.mode != "normal" else None)
                return Transition(Blocked(s.role, s.mode, kept), (Preserve(),))
            return Transition(Failed(s.role, s.mode), (Rollback(),))

        case Crashed():
            s = _active(state, event)
            return Transition(Failed(s.role, s.mode, _preserved(s)))

    raise IllegalTransition(state, event)  # pragma: no cover - unknown event type


def next_actor(state: NodeState) -> Role | None:
    """Who acts when the node (re)starts; ``None`` once it is finished."""
    return None if isinstance(state, (Completed, Skipped)) else state.role


def mode_of(state: NodeState) -> Mode:
    return "normal" if isinstance(state, (Completed, Skipped)) else state.mode


# ---------------------------------------------------------------------------
# Projection to the persisted TaskNode fields (state.json compatibility)
# ---------------------------------------------------------------------------

_PRESERVED_VALUES: frozenset[str] = frozenset(get_args(RecoveryPreserved))


def read_state(node: TaskNode) -> NodeState:
    """Decode the legacy fields. Non-canonical combinations normalize to their meaning."""
    if node.status == "completed":
        return Completed()
    if node.status == "skipped":
        return Skipped()
    role: Role = "critic" if node.resume_stage == "critic" else node.next_role
    mode: Mode = (
        "verify" if node.external_repair_validation else "retry" if node.retry_active else "normal"
    )
    if node.status == "pending":
        return Pending(role, mode)
    if node.status == "in_progress":
        return Active(role, mode)
    raw = node.verification_evidence.get(PRESERVED_KEY)
    preserved: RecoveryPreserved | None = (
        raw if isinstance(raw, str) and raw in _PRESERVED_VALUES else None  # type: ignore[assignment]
    )
    return (
        Blocked(role, mode, preserved)
        if node.status == "blocked"
        else Failed(role, mode, preserved)
    )


def write_state(node: TaskNode, state: NodeState) -> None:
    """Encode ``state`` into the legacy fields; the only writer of those fields."""
    match state:
        case Completed():
            node.status = "completed"
            role: Role = "coder"
            mode: Mode = "normal"
        case Skipped():
            node.status = "skipped"
            role, mode = "coder", "normal"
        case Pending():
            node.status = "pending"
            role, mode = state.role, state.mode
        case Active():
            node.status = "in_progress"
            role, mode = state.role, state.mode
        case Blocked():
            node.status = "blocked"
            role, mode = state.role, state.mode
        case Failed():
            node.status = "failed"
            role, mode = state.role, state.mode
    node.next_role = "tester" if role == "critic" else role
    node.resume_stage = role
    node.retry_active = mode != "normal"
    node.external_repair_validation = mode == "verify"
    preserved = _preserved(state)
    if preserved is None:
        node.verification_evidence.pop(PRESERVED_KEY, None)
    else:
        node.verification_evidence[PRESERVED_KEY] = preserved


@dataclass
class LifecycleTrace:
    """Optional in-memory record of applied transitions (tests, debugging)."""

    steps: list[tuple[NodeState, Event, Transition]] = field(default_factory=list)


def advance(node: TaskNode, event: Event, *, trace: LifecycleTrace | None = None) -> Transition:
    """Apply ``event`` to ``node`` through the kernel and persist the result to its fields."""
    before = read_state(node)
    result = transition(before, event)
    write_state(node, result.state)
    if trace is not None:
        trace.steps.append((before, event, result))
    return result
