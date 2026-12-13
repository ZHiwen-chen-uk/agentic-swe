"""Regressions for the post-evaluation hardening pass (typing, fingerprints, amendments)."""

from __future__ import annotations

from pathlib import Path

from agentic_swe.core.circuit_breaker import classify_error_category
from agentic_swe.core.event_bus import EventBus, terminal_event_type
from agentic_swe.core.state import ContractAmendmentRequest, ProjectState, TaskNode
from agentic_swe.orchestrator.pipeline import PipelineConfig, SerialPipeline
from tests.test_serial_pipeline import _init_workspace, _make_multi_role_router

MYPY = (
    "[typecheck] Command exited with code 1.\n"
    'src\\pkg\\timed.py:243: error: Signature of "loads" incompatible with supertype '
    '"pkg.Serializer"  [override]\n'
    "Found 4 errors in 1 file (checked 8 source files)\n"
)
RUFF = (
    "[linter] Command exited with code 1.\n"
    "I001 [*] Import block is un-sorted or un-formatted\n"
    "  --> tests\\test_timed.py:1:1\nFound 1 error.\n"
)


def test_static_check_failures_get_their_own_categories() -> None:
    assert classify_error_category(MYPY) == "type"
    assert classify_error_category(RUFF) == "lint"
    # The run that motivated this: lint and typecheck together are a typing problem first.
    assert classify_error_category(RUFF + MYPY) == "type"
    assert classify_error_category("E       AssertionError: assert 1 == 2\n1 failed") == "assertion"


def test_terminal_event_type_maps_each_terminal_status() -> None:
    assert terminal_event_type("paused") == "PIPELINE_PAUSED"
    assert terminal_event_type("aborted") == "PIPELINE_ABORTED"
    assert terminal_event_type("escalated") == "PIPELINE_ESCALATED"


def test_amendment_counts_as_applied_only_when_every_target_really_changed() -> None:
    applied = SerialPipeline._applied_amendment_digests
    before = {"tests/a.py": "sha256:1", "tests/b.py": "missing"}
    assert applied(before, {"tests/a.py": "sha256:2", "tests/b.py": "sha256:3"}) == {
        "tests/a.py": "sha256:2",
        "tests/b.py": "sha256:3",
    }
    assert applied(before, {"tests/a.py": "sha256:2", "tests/b.py": "missing"}) is None
    assert applied({"tests/a.py": "unreadable"}, {"tests/a.py": "sha256:2"}) is None
    assert applied({"tests/a.py": "sha256:1"}, {"tests/a.py": "unreadable"}) is None
    assert applied({}, {}) is None


def test_amendment_scope_guard_rejects_a_directory_target(tmp_path: Path) -> None:
    root, run_dir = _init_workspace(tmp_path)
    (root / "tests" / "pkg").mkdir()
    router, _, _ = _make_multi_role_router(
        architect_responses=[], coder_responses=[], tester_responses=[]
    )
    approvals: list[str] = []

    def approve(request, state):  # pragma: no cover - must not be reached
        approvals.append(request.request_id)
        raise AssertionError("an out-of-scope amendment reached the reviewer")

    pipeline = SerialPipeline(
        workspace_root=root,
        router=router,
        run_dir=run_dir,
        config=PipelineConfig(),
        amendment_callback=approve,
    )
    node = TaskNode(id="n", title="N", description="D", test_files=["tests/pkg"])
    state = ProjectState(
        goal="g", workspace_root=str(root), nodes={"n": node}, execution_order=["n"]
    )
    request = ContractAmendmentRequest(
        node_id="n", target_test_files=["tests/pkg"], reason="r", proposed_change="p"
    )
    result = pipeline._resolve_contract_amendment(
        request,
        state=state,
        node=node,
        event_bus=EventBus(),
        state_path=tmp_path / "state.json",
        events_path=tmp_path / "events.jsonl",
    )
    assert result is None and request.status == "rejected" and approvals == []
