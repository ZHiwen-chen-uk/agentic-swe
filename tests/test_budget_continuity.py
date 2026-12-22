"""A task's spending limit survives failover, concurrent calls and node retries."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import pytest

from agentic_swe.config import ModelConfig, ModelPricing, ModelsRegistry, RoleRouteConfig
from agentic_swe.core.billing import BillingService
from agentic_swe.core.cost_tracker import BudgetExceededError, CostTracker, TokenUsage
from agentic_swe.core.event_bus import EventBus
from agentic_swe.core.llm_router import (
    LLMMessage,
    LLMRequest,
    LLMResponse,
    LLMRouter,
    NonRetryableLLMError,
    RetryableLLMError,
)
from agentic_swe.core.state import ProjectState, TaskNode
from agentic_swe.dashboard.run_manager import CockpitRuntime
from agentic_swe.orchestrator.parallel_pipeline import ParallelDAGPipeline
from agentic_swe.orchestrator.pipeline import PipelineResult
from tests.test_cli_budget_and_recovery_rules import _pipeline
from tests.test_mcp_server import _init_mini_git_repo, _make_app_config


def _charge(tracker: CostTracker, tokens: int = 900_000, role: str = "coder") -> None:
    tracker.record(
        role=role,
        model=ModelConfig(provider="openai", model_id="mock", pricing_per_1m=ModelPricing(input=1)),
        usage=TokenUsage(input_tokens=tokens),
        latency_ms=1,
        enforce_budget=False,
    )


def test_decline_stops_all_workers_until_an_explicit_increase() -> None:
    entered, release = threading.Event(), threading.Event()

    def decline(_):
        entered.set()
        assert release.wait(5)

    callback = Mock(side_effect=decline)
    tracker = CostTracker(budget_usd=1, budget_approval_callback=callback)
    _charge(tracker)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(tracker.check_budget)
        assert entered.wait(5)
        second = pool.submit(tracker.check_budget)
        # A provider call already in flight can still incur a charge during approval.
        _charge(tracker, 10_000)
        release.set()
        for worker in (first, second):
            with pytest.raises(BudgetExceededError, match="declined"):
                worker.result(timeout=5)
    tracker.set_budget(1)
    with pytest.raises(BudgetExceededError):
        tracker.check_budget()
    callback.assert_called_once()
    tracker.increase_budget(0.5)
    tracker.check_budget()
    assert tracker.remaining_budget_usd == pytest.approx(0.59)


@pytest.mark.parametrize("failure", [RetryableLLMError, NonRetryableLLMError])
def test_retry_and_fallback_recheck_budget_before_sending(failure) -> None:
    tracker = CostTracker(budget_usd=1, budget_approval_callback=lambda _: None)
    registry = ModelsRegistry(
        models={name: ModelConfig(provider="openai", model_id=name) for name in ("a", "b")},
        roles={"coder": RoleRouteConfig(primary="a", fallbacks=["b"])},
    )

    def fail(*args, **kwargs):
        _charge(tracker)
        with pytest.raises(BudgetExceededError):
            tracker.check_budget()
        raise failure("provider failure")

    adapter = Mock()
    adapter.complete.side_effect = fail
    router = LLMRouter(registry, tracker, adapters={"openai": adapter}, sleep_fn=lambda _: None)
    request = LLMRequest(messages=[LLMMessage(role="user", content="code")])
    for _ in range(2):
        with pytest.raises(BudgetExceededError):
            router.complete_for_role("coder", request)
    adapter.complete.assert_called_once()


@pytest.mark.parametrize("mode", ["api_first", "cli_first"])
def test_cli_cannot_bypass_a_budget_stop(tmp_path: Path, mode: str) -> None:
    runner = Mock(side_effect=AssertionError("No CLI allowed after budget stop"))
    pipeline, adapter, bus, _ = _pipeline(tmp_path, runner)
    pipeline.cli_worker_manager.set_routing_mode(mode)
    tracker = CostTracker(run_id="r", budget_usd=1, budget_approval_callback=lambda _: None)
    pipeline.router.cost_tracker = tracker
    bus.subscribe(lambda event: _charge(tracker) if event.event_type == "NODE_STARTED" else None)
    result = pipeline.run("Implement calc.add", run_id="r")
    assert result.status == "escalated"
    assert not adapter.api_coder_called
    runner.assert_not_called()
    assert not any(e.event_type == "WORKER_FAILOVER" for e in bus.events)


def test_summary_preserves_charges_when_event_history_is_incomplete() -> None:
    first = CostTracker(budget_usd=1)
    _charge(first, 300_000, "architect")
    _charge(first, 500_000)
    resumed = CostTracker(
        budget_usd=1, prior_records=first.records[:1], prior_summary=first.summary()
    )
    assert resumed.summary() == first.summary()
    _charge(resumed, 200_000)
    with pytest.raises(BudgetExceededError):
        resumed.check_budget()
    assert resumed.planning_cost_usd == 0.3
    assert resumed.summary()["calls"] == 3


def test_soft_restart_replays_cost_once_and_requires_approval_before_model_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_app_config(tmp_path)
    repo = tmp_path / "repo"
    sha = _init_mini_git_repo(repo)
    node = TaskNode(id="n", title="Calc", description="Repair", status="failed")
    state = ProjectState(
        goal="Repair",
        workspace_root=str(repo),
        status="escalated",
        plan_approved=True,
        nodes={"n": node},
        execution_order=["n"],
        current_node_id="n",
        baseline_commit_sha=sha,
        last_good_commit_sha=sha,
    )
    path = cfg.paths.workspace_root / "runs" / state.run_id / "state.json"
    events = path.with_name("events.jsonl")
    bus = EventBus(run_id=state.run_id, events_path=events)
    first = CostTracker(run_id=state.run_id, budget_usd=1, on_record=bus.emit_cost_record)
    _charge(first, 100_000, "architect")
    state.cost_summary = first.summary()
    state.save(path)
    # A late worker charge has reached the ledger but not the saved snapshot.
    _charge(first, 800_000)
    EventBus(run_id="unrelated", events_path=events).emit("COST_TICK", cost_usd=5)
    cfg.safety.default_budget_usd = 5
    cfg.registry.get_model("mock-primary").pricing_per_1m = ModelPricing(input=1)
    dialog = Mock(side_effect=[(False, 0), (True, 0.5)])
    adapter = Mock()
    adapter.complete.return_value = LLMResponse(content="ok", usage=TokenUsage(input_tokens=50_000))
    runtime = CockpitRuntime(
        app_config=cfg,
        billing_service=BillingService.from_app_config(cfg),
        budget_dialog_fn=dialog,
        router_factory=lambda app, tracker: LLMRouter(
            app.registry, tracker, adapters={"openai_compatible": adapter}
        ),
    )
    runtime._active_workspace = str(repo)
    runtime._active_run_id = state.run_id
    runtime._active_state_path = path
    runtime._active_events_path = events
    observed = []

    def resume(pipeline, *args, **kwargs):
        tracker = pipeline.router.cost_tracker
        observed.append((tracker.total_cost_usd, tracker.budget_usd, tracker.planning_cost_usd))
        detach = pipeline._attach_cost_bridge(pipeline._explicit_event_bus)
        try:
            pipeline.router.complete_for_role(
                "coder", LLMRequest(messages=[LLMMessage(role="user", content="code")])
            )
        except BudgetExceededError:
            pass
        finally:
            detach()
        return PipelineResult(
            status=state.status, state=state, state_path=str(path), events_path=str(events)
        )

    monkeypatch.setattr(ParallelDAGPipeline, "resume", resume)
    for calls in (0, 1, 2):
        runtime.retry_node(run_id=state.run_id, node_id="n", mode="repair")
        runtime._run_thread.join(timeout=10)
        assert not runtime._run_thread.is_alive()
        assert runtime._last_error is None
        assert adapter.complete.call_count == calls
    assert observed == [(0.9, 1, 0.1), (0.9, 1, 0.1), (0.95, 1.5, 0.1)]
    assert dialog.call_count == 2
    assert runtime.cockpit_status()["live_budget"]["remaining_usd"] == 0.5
    own_ticks = [
        e.cost_usd
        for e in EventBus.read_events(events)
        if e.event_type == "COST_TICK" and e.run_id == state.run_id
    ]
    assert own_ticks == [0.1, 0.8, 0.05, 0.05]
