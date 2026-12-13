"""Node-lifecycle kernel: exhaustive, property-based and differential checks.

The invariants below are the rules that 23 of the 66 historical fixes (CHANGELOG batches
1-11) restored one bug at a time. Here they are checked over every reachable state and
thousands of random event sequences instead of one hand-written scenario each.
"""

from __future__ import annotations

import ast
import itertools
from collections import deque
from pathlib import Path
from typing import get_args

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule

from agentic_swe.core.state import TaskNode
from agentic_swe.orchestrator.lifecycle import (
    PRESERVED_KEY,
    Active,
    AgentStopped,
    AwaitHuman,
    AwaitingHuman,
    Blocked,
    BreakerTripped,
    Checkpointed,
    CoderTurnFinished,
    CoderTurnStarted,
    Completed,
    Crashed,
    DeliveryRejected,
    DependencyDeclined,
    EnvironmentFailed,
    Event,
    ExternallyVerified,
    Failed,
    FastTrackGateFailed,
    IllegalTransition,
    MergePending,
    Mode,
    NodeState,
    Pending,
    Preserve,
    RecoveryPreserved,
    Requeued,
    ReverifyRequired,
    ReviewStarted,
    Role,
    Rollback,
    Skipped,
    SoftRestarted,
    Started,
    StoppedPreservingWork,
    Transition,
    VerificationFailed,
    WaveFailed,
    WorktreeRetained,
    advance,
    mode_of,
    next_actor,
    read_state,
    transition,
    write_state,
)
from agentic_swe.orchestrator.lifecycle import (
    TesterTurnStarted as StartTesterTurn,  # aliased: pytest collects Test* names
)
from agentic_swe.orchestrator.recovery_service import preserving_failure_origin

ROLES: tuple[Role, ...] = get_args(Role)
MODES: tuple[Mode, ...] = get_args(Mode)
PRESERVED: tuple[RecoveryPreserved | None, ...] = (None, *get_args(RecoveryPreserved))
TESTER_ORIGINS = ("none", "unknown", "test", "source", "environment")
GATE_ORIGINS = ("unknown", "test", "source", "environment")

ALL_STATES: list[NodeState] = [
    *(Pending(r, m) for r in ROLES for m in MODES),
    *(Active(r, m) for r in ROLES for m in MODES),
    *(Blocked(r, m, p) for r in ROLES for m in MODES for p in PRESERVED),
    *(Failed(r, m, p) for r in ROLES for m in MODES for p in PRESERVED),
    Completed(),
    Skipped(),
]

SIMPLE_EVENTS: list[Event] = [
    Started(),
    Requeued(),
    CoderTurnStarted(),
    StartTesterTurn(),
    ReviewStarted(),
    ReverifyRequired(),
    FastTrackGateFailed(),
    DependencyDeclined(),
    EnvironmentFailed(),
    Checkpointed(),
    ExternallyVerified(),
    MergePending(),
    Crashed(),
    *(SoftRestarted(v, a) for v in (False, True) for a in (False, True)),
    *(CoderTurnFinished(p) for p in (False, True)),
    *(DeliveryRejected(r) for r in ("coder", "tester")),
    *(AwaitingHuman(k) for k in ("amendment", "dependency")),
    *(BreakerTripped(t, p) for t in (False, True) for p in (False, True)),
    *(AgentStopped(r, o) for r in ROLES for o in ("paused", "aborted", "escalated")),
    *(StoppedPreservingWork(r) for r in get_args(RecoveryPreserved)),
    *(WorktreeRetained(e) for e in (False, True)),
    *(WaveFailed(p) for p in (False, True)),
]

VERIFICATION_EVENTS: list[Event] = [
    VerificationFailed(dr, av, ua, to, go, gp, tc, tg)
    for dr, av, ua, gp, tc, tg in itertools.product((False, True), repeat=6)
    for to in TESTER_ORIGINS
    for go in GATE_ORIGINS
]

ALL_EVENTS = SIMPLE_EVENTS + VERIFICATION_EVENTS

MODE_CHANGING = (SoftRestarted, Checkpointed, ExternallyVerified, MergePending, WorktreeRetained)
FROM_COMPLETED = (ExternallyVerified, MergePending, WorktreeRetained)


def _try(state: NodeState, event: Event) -> Transition | None:
    try:
        return transition(state, event)
    except IllegalTransition:
        return None


def _check_step(before: NodeState, event: Event, result: Transition) -> None:
    """Every invariant one transition must satisfy."""
    after = result.state
    effects = result.effects
    # A soft-restarted or manually repaired node is never reset: its work is the point.
    if mode_of(before) != "normal":
        assert not result.rolls_back, (before, event)
    # Rollback only ever ends in Failed; a kept workspace is never also reset.
    if result.rolls_back:
        assert isinstance(after, Failed) and after.preserved is None
        assert not any(isinstance(e, Preserve) for e in effects)
    if isinstance(after, Blocked) and not isinstance(before, Blocked):
        assert any(isinstance(e, Preserve) for e in effects), (before, event)  # stopping keeps work
    # The retry mode survives every event except the ones that define it.
    if not isinstance(event, MODE_CHANGING) and not isinstance(after, (Completed, Skipped)):
        assert mode_of(after) == mode_of(before), (before, event)
    # A human decision always resumes with the Tester verifying the kept work.
    if any(isinstance(e, AwaitHuman) for e in effects):
        assert next_actor(after) == "tester"
    # Completed is absorbing apart from parallel merge bookkeeping.
    if isinstance(before, Completed):
        assert isinstance(event, FROM_COMPLETED)
    assert not isinstance(before, Skipped), f"Skipped accepted {event!r}"
    # Verifying a manual repair never edits source code.
    if isinstance(event, CoderTurnStarted):
        assert mode_of(before) != "verify", before
    # A pause hands control back without losing the role or resetting anything.
    if isinstance(event, AgentStopped) and event.outcome == "paused":
        assert isinstance(after, Pending) and effects == ()


# ---------------------------------------------------------------------------
# Exhaustive checks over the finite state x event space
# ---------------------------------------------------------------------------


def test_every_state_event_pair_is_decided_and_satisfies_invariants() -> None:
    legal = 0
    for state in ALL_STATES:
        for event in ALL_EVENTS:
            result = _try(state, event)
            if result is None:
                continue
            legal += 1
            assert result == transition(state, event)  # deterministic
            _check_step(state, event, result)
    assert legal > 10_000


def test_verify_mode_never_runs_the_coder() -> None:
    for role in ROLES:
        with pytest.raises(IllegalTransition):
            transition(Active(role, "verify"), CoderTurnStarted())


def test_completion_is_reachable_from_every_live_state() -> None:
    """No dead ends: a stopped node can always be restarted and finished."""
    for start in ALL_STATES:
        if isinstance(start, Skipped):
            continue
        seen = {start}
        queue = deque([start])
        while queue:
            state = queue.popleft()
            if isinstance(state, Completed):
                break
            for event in SIMPLE_EVENTS:
                result = _try(state, event)
                if result is not None and result.state not in seen:
                    seen.add(result.state)
                    queue.append(result.state)
        assert Completed() in seen, start


@pytest.mark.parametrize("state", ALL_STATES, ids=repr)
def test_projection_round_trips(state: NodeState) -> None:
    node = TaskNode(id="n", title="t", description="d")
    write_state(node, state)
    assert read_state(node) == state
    snapshot = node.model_dump()
    write_state(node, read_state(node))
    assert node.model_dump() == snapshot  # idempotent
    # Legacy-field coherence that older code assumed but never enforced.
    if node.resume_stage == "critic":
        assert node.next_role == "tester"
    if node.external_repair_validation:
        assert node.retry_active
    if node.status == "completed":
        assert not node.retry_active and PRESERVED_KEY not in node.verification_evidence


# ---------------------------------------------------------------------------
# Differential test: the kernel's routing equals the legacy inline expression
# ---------------------------------------------------------------------------


def _legacy_route(next_role: str, e: VerificationFailed) -> str:
    """Verbatim logic of pipeline.py before the kernel (incl. the later tool-gap override)."""
    tester_report = None if e.tester_origin == "none" else e.tester_origin
    delivery_ok = not e.delivery_rejected
    routed = (
        "tester"
        if (not delivery_ok and next_role == "tester")
        or e.audit_violation
        or e.unapplied_amendments
        or (tester_report is not None and tester_report == "test")
        or e.gate_origin == "test"
        or (
            e.gate_passed
            and not e.tester_claimed_pass
            and (tester_report is None or tester_report == "unknown")
        )
        else "coder"
    )
    return "tester" if e.tool_gap else routed


@pytest.mark.parametrize("role", ROLES)
def test_failure_routing_matches_legacy_behaviour(role: Role) -> None:
    legacy_next_role = "tester" if role == "critic" else role
    for event in VERIFICATION_EVENTS:
        assert isinstance(event, VerificationFailed)
        result = transition(Active(role, "normal"), event)
        assert next_actor(result.state) == _legacy_route(legacy_next_role, event), event


# ---------------------------------------------------------------------------
# Stateful property test: random event sequences against a real TaskNode
# ---------------------------------------------------------------------------

events_strategy = st.one_of(
    st.sampled_from(SIMPLE_EVENTS),
    st.builds(
        VerificationFailed,
        delivery_rejected=st.booleans(),
        audit_violation=st.booleans(),
        unapplied_amendments=st.booleans(),
        tester_origin=st.sampled_from(TESTER_ORIGINS),
        gate_origin=st.sampled_from(GATE_ORIGINS),
        gate_passed=st.booleans(),
        tester_claimed_pass=st.booleans(),
        tool_gap=st.booleans(),
    ),
)


class NodeLifecycleMachine(RuleBasedStateMachine):
    def __init__(self) -> None:
        super().__init__()
        self.node = TaskNode(id="n", title="t", description="d")
        self.state: NodeState = Pending()

    @rule(event=events_strategy)
    def apply(self, event: Event) -> None:
        before_fields = self.node.model_dump()
        try:
            result = advance(self.node, event)
        except IllegalTransition:
            assert self.node.model_dump() == before_fields  # rejected events change nothing
            return
        _check_step(self.state, event, result)
        self.state = result.state

    @invariant()
    def persisted_fields_encode_the_state(self) -> None:
        assert read_state(self.node) == self.state
        marker = self.node.verification_evidence.get(PRESERVED_KEY)
        expected = self.state.preserved if isinstance(self.state, (Blocked, Failed)) else None
        assert marker == expected


TestNodeLifecycleMachine = NodeLifecycleMachine.TestCase
TestNodeLifecycleMachine.settings = settings(
    max_examples=300, stateful_step_count=40, deadline=None
)


@given(st.lists(events_strategy, max_size=60))
@settings(max_examples=200, deadline=None)
def test_transition_never_mutates_its_input(events: list[Event]) -> None:
    state: NodeState = Pending()
    for event in events:
        frozen = repr(state)
        result = _try(state, event)
        assert repr(state) == frozen
        if result is not None:
            state = result.state


# ---------------------------------------------------------------------------
# Regression scenarios from real runs (CHANGELOG batches)
# ---------------------------------------------------------------------------


def _node_in(state: NodeState) -> TaskNode:
    node = TaskNode(id="n", title="t", description="d")
    write_state(node, state)
    return node


def test_static_checks_only_failure_keeps_work_instead_of_rollback() -> None:
    result = transition(Active("coder", "normal"), BreakerTripped(preserve_work=True))
    assert result.state == Blocked("coder", "normal", "static_checks")
    assert not result.rolls_back


def test_plain_breaker_trip_in_a_fresh_run_rolls_back() -> None:
    result = transition(Active("coder", "normal"), BreakerTripped())
    assert result.state == Failed("coder", "normal") and result.rolls_back


def test_pause_during_review_resumes_the_review() -> None:
    result = transition(Active("critic", "retry"), AgentStopped("critic", "paused"))
    assert result.state == Pending("critic", "retry") and result.effects == ()
    node = _node_in(result.state)
    assert (node.next_role, node.resume_stage) == ("tester", "critic")  # legacy encoding


def test_critic_stop_keeps_reviewed_work() -> None:
    result = transition(Active("critic", "normal"), AgentStopped("critic", "escalated"))
    assert result.state == Failed("critic", "normal", "retry_failure") and not result.rolls_back


def test_repair_restart_resumes_pending_delivery_review() -> None:
    result = transition(Blocked("critic", "normal", "timeout"), SoftRestarted(verify=False))
    assert result.state == Pending("critic", "retry")


def test_verify_restart_goes_to_tester_and_failures_return_to_user() -> None:
    state = transition(Failed("coder", "normal"), SoftRestarted(verify=True)).state
    state = transition(state, Started()).state
    assert state == Active("tester", "verify")
    stop = transition(state, StoppedPreservingWork("external_validation"))
    assert stop.state == Blocked("tester", "verify", "external_validation")


def test_green_gate_with_missing_tool_never_goes_back_to_coder() -> None:
    event = VerificationFailed(gate_passed=True, tester_origin="environment", tool_gap=True)
    assert next_actor(transition(Active("tester"), event).state) == "tester"


def test_stale_preservation_marker_is_cleared_once_the_node_runs_again() -> None:
    """Fixed by the kernel: a marker from an earlier stop used to survive into later runs."""
    node = _node_in(Blocked("coder", "normal", "static_checks"))
    advance(node, SoftRestarted(verify=False))
    advance(node, Started())
    assert PRESERVED_KEY not in node.verification_evidence
    node.last_failure = None
    assert preserving_failure_origin(node) == "unknown"


def test_externally_verified_node_is_completed_without_a_dangling_verify_flag() -> None:
    """Fixed by the kernel: the MCP hand-off used to leave verify mode set on a completed node."""
    node = _node_in(Blocked("tester", "verify", "external_validation"))
    advance(node, ExternallyVerified())
    assert node.status == "completed"
    assert not node.external_repair_validation and not node.retry_active


def test_legacy_non_canonical_fields_normalize_to_their_meaning() -> None:
    node = TaskNode(
        id="n",
        title="t",
        description="d",
        status="pending",
        next_role="tester",
        resume_stage="coder",
    )  # written by old parallel code
    assert read_state(node) == Pending("tester", "normal")
    node = TaskNode(
        id="n", title="t", description="d", status="completed", external_repair_validation=True
    )
    assert read_state(node) == Completed()


# ---------------------------------------------------------------------------
# Architecture fitness: only the kernel writes lifecycle fields
# ---------------------------------------------------------------------------

LIFECYCLE_FIELDS = {"next_role", "resume_stage", "retry_active", "external_repair_validation"}
SRC = Path(__file__).resolve().parents[1] / "src" / "agentic_swe"


def _lifecycle_writes(tree: ast.AST) -> list[int]:
    hits: list[int] = []
    for node in ast.walk(tree):
        targets: list[ast.expr] = []
        if isinstance(node, ast.Assign):
            targets = list(node.targets)
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
            targets = [node.target]
        for target in targets:
            if isinstance(target, ast.Attribute):
                base = ast.unparse(target.value)
                if target.attr in LIFECYCLE_FIELDS or (
                    target.attr == "status"
                    and ("node" in base or "nodes[" in base or base == "item")
                ):
                    hits.append(target.lineno)
            if (
                isinstance(target, ast.Subscript)
                and isinstance(target.slice, ast.Constant)
                and target.slice.value == PRESERVED_KEY
            ):
                hits.append(target.lineno)
    return hits


def test_only_the_kernel_writes_node_lifecycle_fields() -> None:
    offenders = []
    for path in SRC.rglob("*.py"):
        if path.name == "lifecycle.py":
            continue
        for line in _lifecycle_writes(ast.parse(path.read_text(encoding="utf-8"))):
            offenders.append(f"{path.relative_to(SRC)}:{line}")
    assert offenders == [], "use orchestrator.lifecycle.advance():\n" + "\n".join(offenders)


def test_fitness_check_detects_a_direct_write() -> None:
    tree = ast.parse(
        "node.next_role = 'tester'\nstate.nodes[n].status = 'failed'\n"
        "node.verification_evidence['recovery_preserved'] = 'x'\nstate.status = 'ok'\n"
    )
    assert _lifecycle_writes(tree) == [1, 2, 3]


def test_every_transition_target_is_a_known_state() -> None:
    known = (Pending, Active, Blocked, Failed, Completed, Skipped)
    for state in ALL_STATES:
        for event in SIMPLE_EVENTS:
            result = _try(state, event)
            if result is not None:
                assert isinstance(result.state, known)
                assert all(isinstance(e, (Rollback, Preserve, AwaitHuman)) for e in result.effects)
