"""Run ownership, launch failure recovery and budget approval regressions."""

from __future__ import annotations

import json
import threading
from unittest.mock import Mock, patch

import httpx
import pytest

from agentic_swe.core.billing import BillingService
from agentic_swe.core.event_bus import EventBus
from agentic_swe.core.state import ProjectState, TaskNode
from agentic_swe.core.steering import BudgetDecision, SteeringController
from agentic_swe.dashboard.run_manager import CockpitRuntime
from agentic_swe.dashboard.server import DashboardApp
from agentic_swe.mcp.workbench import MCPWorkbenchService
from agentic_swe.orchestrator.parallel_pipeline import ParallelDAGPipeline
from agentic_swe.orchestrator.pipeline import PipelineResult
from tests.test_budget_continuity import _charge
from tests.test_mcp_server import _init_mini_git_repo, _make_app_config


def _post(app, route, **payload):
    return app.handle("POST", route, json.dumps(payload).encode())


def _stop(pipeline, goal, *, run_id, sha=None):
    path = pipeline._explicit_run_dir / "state.json"
    state = ProjectState(
        run_id=run_id,
        goal=goal,
        workspace_root=str(pipeline.workspace_root),
        status="escalated",
        nodes={"n": TaskNode(id="n", title="Calc", description="Repair", status="failed")},
        execution_order=["n"],
        current_node_id="n",
        baseline_commit_sha=sha,
        last_good_commit_sha=sha,
        cost_summary=pipeline.router.cost_tracker.summary(),
    )
    state.save(path)
    return PipelineResult(
        status=state.status,
        state=state,
        state_path=str(path),
        events_path=str(path.with_name("events.jsonl")),
    )


def _join(runtime):
    runtime._run_thread.join(timeout=15)
    assert not runtime._run_thread.is_alive()
    assert runtime._last_error is None
    assert not runtime.cockpit_status()["running"]


@pytest.mark.parametrize("entry", ["dialog", "approval", "manual"])
def test_approval_uses_the_applied_limit_across_retries(tmp_path, monkeypatch, entry):
    cfg = _make_app_config(tmp_path)
    repo = tmp_path / "repo"
    sha = _init_mini_git_repo(repo)
    ready, finish = threading.Event(), threading.Event()
    observed = []

    def dialog(info, **kwargs):
        ready.set()
        if entry == "dialog" and finish.wait(10):
            return True, 0.5
        return None

    def run(pipeline, goal, *, run_id):
        tracker = pipeline.router.cost_tracker
        _charge(tracker)
        tracker.check_budget()
        return _stop(pipeline, goal, run_id=run_id, sha=sha)

    def resume(pipeline, path, **kwargs):
        tracker = pipeline.router.cost_tracker
        observed.append((tracker.budget_usd, tracker.total_cost_usd))
        return _stop(pipeline, "Repair", run_id=tracker.run_id, sha=sha)

    monkeypatch.setattr(ParallelDAGPipeline, "run", run)
    monkeypatch.setattr(ParallelDAGPipeline, "resume", resume)
    billing = BillingService.from_app_config(cfg)
    rt = CockpitRuntime(app_config=cfg, billing_service=billing, budget_dialog_fn=dialog)
    app = DashboardApp(billing, runtime=rt)
    started = rt.start_run(goal="Repair", workspace_root=str(repo), budget_usd=1)
    approval = "/api/approvals/budget"
    manual = "/api/runs/budget"
    try:
        assert ready.wait(10)
        req = rt.cockpit_status()["steering"]["pending_budget_request"]
        target = {key: req[key] for key in ("workspace_root", "run_id", "request_id")}
        assert target["run_id"] == started["run_id"] and target["workspace_root"] == str(repo)
        for stale in [
            {},
            {**target, "run_id": "old"},
            {**target, "workspace_root": str(tmp_path)},
            {**target, "request_id": "previous"},
        ]:
            assert _post(app, approval, approved=True, add_usd=7, **stale).status == 400
            assert _post(app, manual, add_usd=7, **stale).status == 400
            assert rt.steering.has_pending_budget_request(target["request_id"])
        assert _post(app, manual, budget_usd=0.7, **target).status == 200
        assert rt._active_cost_tracker.budget_usd == 0.7
        if entry == "manual":
            assert _post(app, manual, budget_usd=1.2, **target).status == 200
        elif entry == "approval":
            assert _post(app, approval, approved=True, add_usd=0.5, **target).status == 200
        finish.set()
        _join(rt)
    finally:
        finish.set()
        if rt._run_thread.is_alive():
            rt.steering.abort()
            rt._run_thread.join(timeout=5)

    assert _post(app, approval, approved=True, add_usd=7, **target).status == 400
    assert _post(app, manual, add_usd=7, **target).status == 400
    assert rt._active_cost_tracker.budget_usd == cfg.safety.default_budget_usd == 1.2
    assert ProjectState.load(rt._active_state_path).cost_summary["budget_usd"] == 1.2
    changes = [
        e.data
        for e in EventBus.read_events(rt._active_events_path)
        if e.event_type in ("BUDGET_SET", "BUDGET_INCREASED")
    ]
    assert [c["new_budget_usd"] for c in changes] == [1.0, 0.7, 1.2]
    assert changes[-1]["old_budget_usd"] == 0.7
    assert changes[-1]["request_id"] == target["request_id"]
    for _ in range(2):
        rt.retry_node(run_id=started["run_id"], node_id="n", mode="repair")
        _join(rt)
    assert observed == [(1.2, 0.9), (1.2, 0.9)]


def test_old_or_repeated_dialog_answer_cannot_settle_another_request():
    ctrl = SteeringController()
    decision = BudgetDecision(approved=True, add_usd=0.5)
    decline = BudgetDecision(approved=False)

    def answer():
        assert ctrl.submit_budget_decision(decision, request_id="first")
        assert not ctrl.status_snapshot()["waiting_budget_approval"]
        assert not ctrl.submit_budget_decision(decline, request_id="first")

    def answer_next():
        assert not ctrl.has_pending_budget_request("first")
        assert not ctrl.submit_budget_decision(decision, request_id="first")
        assert not ctrl.submit_budget_decision(decision)
        assert ctrl.submit_budget_decision(decline, request_id="second")

    for key, callback, expected in [("first", answer, decision), ("second", answer_next, decline)]:
        result = ctrl.wait_for_budget_decision(
            {"run_id": "same", "request_id": key}, timeout_sec=1, on_ready=callback
        )
        assert result == expected


def test_failed_budget_dialog_does_not_leave_a_pending_request():
    ctrl = SteeringController()
    with pytest.raises(OSError):
        ctrl.wait_for_budget_decision(
            {"request_id": "first"}, timeout_sec=1, on_ready=Mock(side_effect=OSError("offline"))
        )
    assert not ctrl.status_snapshot()["paused"]
    assert not ctrl.submit_budget_decision(
        BudgetDecision(approved=True, add_usd=7), request_id="first"
    )


@pytest.mark.parametrize("failure", ["session_write", "append", "worker"])
def test_launch_failure_restores_previous_session_and_allows_retry(tmp_path, monkeypatch, failure):
    cfg = _make_app_config(tmp_path)
    billing = BillingService.from_app_config(cfg)
    rt = CockpitRuntime(app_config=cfg, billing_service=billing)
    app = DashboardApp(billing, runtime=rt)
    repo = tmp_path / "repo"
    repo.mkdir()
    first = rt.workspace_memory.create_session(repo, title="first")
    second = rt.workspace_memory.create_session(repo, title="second", activate=False)
    rt.select_workspace(str(repo), session_id=first.session_id)
    goal = {
        "workspace_root": str(repo),
        "goal": "try",
        "session_id": second.session_id,
        "force_workspace": True,
    }
    previous = rt.steering
    monkeypatch.setattr(ParallelDAGPipeline, "run", _stop)
    where = {
        "session_write": (rt.workspace_memory, "update_live_pointers"),
        "append": (rt.workspace_memory, "append_chat_bubble"),
        "worker": (threading.Thread, "start"),
    }
    with patch.object(*where[failure], side_effect=PermissionError("temporary failure")):
        assert _post(app, "/api/runs/start", **goal).status == 403
    assert rt._run_thread is None and rt.steering is previous
    assert rt._active_run_id is None and not rt.cockpit_status()["running"]
    assert rt._active_session_id == first.session_id
    stored = rt.workspace_memory.load_session(repo)
    assert stored.active_session_id == first.session_id
    assert not stored.resolve_session(second.session_id).chat_messages
    assert stored.resolve_session(second.session_id).last_run_id is None
    assert _post(app, "/api/runs/start", **goal).status == 200
    _join(rt)
    assert rt.workspace_memory.load_session(repo).active_session_id == second.session_id


def test_rejected_busy_launch_keeps_workspace_and_session(tmp_path):
    cfg = _make_app_config(tmp_path)
    billing = BillingService.from_app_config(cfg)
    rt = CockpitRuntime(app_config=cfg, billing_service=billing)
    app = DashboardApp(billing, runtime=rt)
    repo = cfg.paths.project_root
    first = rt.workspace_memory.create_session(repo, title="first")
    second = rt.workspace_memory.create_session(repo, title="second", activate=False)
    rt.select_workspace(str(repo), session_id=first.session_id)
    rt._running = True
    rt._active_run_id = "live"
    assert _post(app, "/api/runs/reset").status == 409
    assert rt._running and rt._active_run_id == "live"
    for ws, sid in [(repo, second.session_id), (tmp_path, None)]:
        response = _post(
            app,
            "/api/runs/start",
            workspace_root=str(ws),
            goal="try",
            session_id=sid,
            force_workspace=True,
        )
        assert response.status == 409
    assert rt._active_workspace == str(repo)
    assert rt._active_session_id == first.session_id
    assert rt.workspace_memory.load_session(repo).active_session_id == first.session_id


def test_failed_thread_start_does_not_change_workspace_on_reopen(tmp_path):
    cfg = _make_app_config(tmp_path)
    billing = BillingService.from_app_config(cfg)
    rt = CockpitRuntime(app_config=cfg, billing_service=billing)
    original, other = tmp_path / "first", tmp_path / "second"
    original.mkdir()
    other.mkdir()
    rt.select_workspace(str(original))
    with (
        patch.object(threading.Thread, "start", side_effect=RuntimeError("launch failed")),
        pytest.raises(RuntimeError, match="launch failed"),
    ):
        rt.start_run(goal="second", workspace_root=str(other), force_workspace=True)
    reopened = CockpitRuntime(app_config=cfg, billing_service=billing)
    assert reopened.cockpit_status()["workspace_root"] == str(original)


def test_online_cockpit_takes_over_after_offline_run_finishes(tmp_path, monkeypatch):
    cfg = _make_app_config(tmp_path)
    repo = cfg.paths.project_root
    wb = MCPWorkbenchService(cfg, default_workspace=repo, cockpit_token="")
    monkeypatch.setattr(ParallelDAGPipeline, "run", _stop)
    monkeypatch.setattr(httpx, "get", Mock(side_effect=httpx.ConnectError("offline")))
    local = wb.control_pipeline("start", goal="offline", force_workspace=True)
    _join(wb._standalone_runtime)
    assert wb.control_pipeline("status")["live_cockpit"]["active_run_id"] == local["run_id"]
    wb.cockpit_token = "test"
    remote = {"running": True, "active_run_id": "new", "workspace_root": str(repo)}
    get = Mock(return_value=httpx.Response(200, json=remote))
    post = Mock(
        side_effect=[
            httpx.Response(200, json={"ok": True, "run_id": "new"}),
            httpx.Response(200, json={"ok": True}),
        ]
    )
    monkeypatch.setattr(httpx, "get", get)
    monkeypatch.setattr(httpx, "post", post)
    assert wb.control_pipeline("start", goal="online")["delegated_to_cockpit"]
    assert wb.control_pipeline("status")["live_cockpit"] == remote
    assert wb.control_pipeline("abort")["delegated_to_cockpit"]
    assert post.call_args_list[0].args[0].endswith("/api/runs/start")
    assert post.call_args_list[1].args[0].endswith("/api/steering")
    assert post.call_args_list[1].kwargs["json"]["run_id"] == "new"
