"""Restart interrupted tasks without replaying completed work."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from agentic_swe.config import AppConfig
from agentic_swe.core.billing import BillingCalibrationStore, BillingService
from agentic_swe.core.state import ProjectState, TaskNode
from agentic_swe.dashboard.run_manager import CockpitRuntime
from agentic_swe.dashboard.server import DashboardApp
from agentic_swe.orchestrator.gates import IntegrationGateConfig
from agentic_swe.orchestrator.pipeline import PipelineConfig, SerialPipeline
from tests.test_serial_pipeline import _make_multi_role_router
from tests.test_verification_integrity import _repo


def _state(root: Path, sha: str) -> ProjectState:
    return ProjectState(
        run_id="run_retry",
        goal="three tasks",
        workspace_root=str(root),
        status="escalated",
        baseline_commit_sha=sha,
        last_good_commit_sha=sha,
        nodes={
            "one": TaskNode(
                id="one", title="one", description="done", status="completed", commit_sha=sha
            ),
            "two": TaskNode(
                id="two",
                title="two",
                description="failed",
                status="failed",
                depends_on=["one"],
                fix_rounds=3,
            ),
            "three": TaskNode(id="three", title="three", description="waiting", depends_on=["two"]),
        },
        execution_order=["one", "two", "three"],
    )


@pytest.mark.parametrize("mode, expected", [("repair", "coder"), ("verify", "tester")])
def test_retry_preserves_completed_node_and_continues_remaining_plan(
    tmp_path: Path, monkeypatch, mode: str, expected: str
) -> None:
    root, sha = _repo(tmp_path)
    state = _state(root, sha)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    state_path = run_dir / "state.json"
    state.save(state_path)
    router, adapter, _ = _make_multi_role_router(
        architect_responses=[], coder_responses=[], tester_responses=[]
    )
    pipe = SerialPipeline(
        workspace_root=root,
        router=router,
        run_dir=run_dir,
        config=PipelineConfig(gate=IntegrationGateConfig(preflight_environment=False)),
    )
    calls = []

    def execute_node(**kwargs):
        node = kwargs["node"]
        calls.append((node.id, node.next_role))
        node.status = "completed"
        return None, None

    monkeypatch.setattr(pipe, "_execute_node", execute_node)
    (root / "src/calc.py").write_text("value = 'manual change'\n")
    result = pipe.resume(state_path, retry_node_id="two", retry_mode=mode)
    assert result.status == "completed"
    assert calls == [("two", expected), ("three", "coder")]
    assert result.state.nodes["one"].commit_sha == sha
    assert "manual change" in (root / "src/calc.py").read_text()
    assert all(not calls for calls in adapter.seen_requests.values())


def test_retry_refuses_unmet_dependency_completed_node_and_unrelated_commit(tmp_path: Path) -> None:
    root, sha = _repo(tmp_path)
    state = _state(root, sha)
    router, _, _ = _make_multi_role_router(
        architect_responses=[], coder_responses=[], tester_responses=[]
    )
    pipe = SerialPipeline(workspace_root=root, router=router)
    with pytest.raises(ValueError, match="前置"):
        pipe._prepare_node_retry(state, "three", "repair")
    with pytest.raises(ValueError, match="已完成"):
        pipe._prepare_node_retry(state, "one", "repair")
    (root / "src/calc.py").write_text("other = True\n")
    subprocess.run(["git", "add", "."], cwd=root, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "unrelated user commit"], cwd=root, check=True, capture_output=True
    )
    with pytest.raises(ValueError, match="偏离"):
        pipe._prepare_node_retry(state, "two", "repair")
    assert state.nodes["two"].status == "failed"


def test_dashboard_retry_api_reuses_selected_run_and_executes_remaining_nodes(
    tmp_path: Path, monkeypatch
) -> None:
    root, sha = _repo(tmp_path)
    cfg = AppConfig.load(project_root=Path(__file__).resolve().parents[1])
    cfg.paths.workspace_root = tmp_path / "runtime"
    cfg.paths.log_dir = cfg.paths.workspace_root / "logs"
    cfg.paths.rag_dir = cfg.paths.workspace_root / "rag"
    cfg.paths.global_wiki_dir = cfg.paths.workspace_root / "global_wiki"
    cfg.paths.ensure_dirs()
    state = _state(root, sha)
    state_path = cfg.paths.workspace_root / "runs" / state.run_id / "state.json"
    state_path.parent.mkdir(parents=True)
    state.save(state_path)
    router, _, _ = _make_multi_role_router(
        architect_responses=[], coder_responses=[], tester_responses=[]
    )
    billing = BillingService(
        cfg.registry,
        calibration_store=BillingCalibrationStore(tmp_path / "billing.json"),
        scan_roots=[tmp_path],
    )
    runtime = CockpitRuntime(
        app_config=cfg, billing_service=billing, router_factory=lambda cfg, tracker: router
    )
    runtime._active_workspace = str(root)
    runtime._active_run_id = state.run_id
    runtime._active_state_path = state_path
    runtime._active_events_path = state_path.parent / "events.jsonl"
    calls = []

    def execute_node(self, **kwargs):
        node = kwargs["node"]
        calls.append((node.id, node.next_role))
        node.status = "completed"
        return None, None

    monkeypatch.setattr(SerialPipeline, "_execute_node", execute_node)
    app = DashboardApp(billing, runtime=runtime)
    invalid = app.handle(
        "POST",
        "/api/runs/retry-node",
        json.dumps({"run_id": state.run_id, "node_id": "three", "mode": "verify"}).encode(),
    )
    assert invalid.status == 400
    response = app.handle(
        "POST",
        "/api/runs/retry-node",
        json.dumps({"run_id": state.run_id, "node_id": "two", "mode": "verify"}).encode(),
    )
    assert response.status == 200, response.json()
    runtime._run_thread.join(timeout=40)
    assert not runtime._run_thread.is_alive()
    final = ProjectState.load(state_path)
    assert final.status == "completed"
    assert calls == [("two", "tester"), ("three", "coder")]
    assert final.nodes["one"].commit_sha == sha
