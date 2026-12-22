"""Regressions for run_594e5c5229's last two resumes ($2.27, 98% spent on final reviews).

1. The criteria required pyright, the gate never ran it, so every review rejected for
   "missing pyright evidence" forever.
2. A 29-minute wait on the budget prompt was counted as Critic time -> false phase timeout.
3. Identical code + evidence was re-reviewed by an expensive model again and again.
4. Out-of-credit Gemini models (HTTP 402) were retried before every single call.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from agentic_swe.agents.base_agent import AgentRunResult
from agentic_swe.agents.critic import CriticAgent, DeliveryReview
from agentic_swe.config import ModelsRegistry
from agentic_swe.core.circuit_breaker import CircuitBreakerConfig, LoopCircuitBreaker
from agentic_swe.core.event_bus import EventBus
from agentic_swe.core.human_wait import active_clock, human_wait, total_waited_sec
from agentic_swe.core.llm_router import (
    LLMRequest,
    LLMResponse,
    LLMRouter,
    LLMRouterError,
    NonRetryableLLMError,
    ToolCall,
)
from agentic_swe.core.model_health import ModelHealthRegistry, is_billing_error
from agentic_swe.core.steering import SteeringController
from agentic_swe.orchestrator.gates import (
    GateCheckResult,
    IntegrationGate,
    IntegrationGateConfig,
    IntegrationGateReport,
)
from agentic_swe.orchestrator.pipeline import PipelineConfig, SerialPipeline
from agentic_swe.orchestrator.verification import failure_digest
from tests.test_serial_pipeline import _init_workspace, _make_multi_role_router
from tests.test_verification_integrity import _repo

# --- 1. pyright evidence --------------------------------------------------------------

PYRIGHT_OUT = (
    "D:\\repo\\src\\calc.py\n"
    '  D:\\repo\\src\\calc.py:12:5 - error: "foo" is not a known attribute (reportAttributeAccessIssue)\n'
    "  D:\\repo\\src\\calc.py:20:1 - warning: Import is unused (reportUnusedImport)\n"
    "1 error, 1 warning, 0 informations\n"
)


def test_gate_runs_pyright_and_reports_it_as_a_static_check(tmp_path: Path) -> None:
    root, sha = _repo(tmp_path)
    fake = f'"{sys.executable}" -c "import sys; print({PYRIGHT_OUT!r}); sys.exit(1)"'
    report = IntegrationGate(
        root, config=IntegrationGateConfig(pyright_command=fake), baseline_sha=sha
    ).verify()
    [check] = [c for c in report.checks if c.name == "pyright"]
    assert not check.passed and not report.passed
    digest = failure_digest(report.checks)
    assert "[pyright]" in digest
    assert "calc.py:12 error:" in digest and "is not a known attribute" in digest
    assert "1 error, 1 warning" in digest
    assert SerialPipeline._only_static_checks_failed(report)  # tests green -> keep the work


def test_gate_auto_adds_pyright_when_the_project_configures_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, sha = _repo(tmp_path)
    (root / "pyproject.toml").write_text(
        "[tool.pyright]\ntypeCheckingMode = 'standard'\n", encoding="utf-8"
    )
    monkeypatch.setattr(
        IntegrationGate, "_target_has_module", lambda self, py, mod: mod == "pyright"
    )
    report = IntegrationGate(root, baseline_sha=sha).verify()
    [check] = [c for c in report.checks if c.name == "pyright"]
    assert check.command and check.command.endswith("-m pyright")


def test_gate_skips_pyright_when_not_installed(tmp_path: Path, monkeypatch) -> None:
    root, sha = _repo(tmp_path)
    (root / "pyproject.toml").write_text("[tool.pyright]\n", encoding="utf-8")
    monkeypatch.setattr(IntegrationGate, "_target_has_module", lambda self, py, mod: False)
    report = IntegrationGate(root, baseline_sha=sha).verify()
    assert all(c.name != "pyright" for c in report.checks)


# --- 2. human waits do not count against agent time limits -----------------------------


def test_human_waits_are_excluded_from_the_agent_clock() -> None:
    before_total, before_clock = total_waited_sec(), active_clock()
    with human_wait():
        time.sleep(0.25)
    assert total_waited_sec() - before_total >= 0.25
    assert active_clock() - before_clock < 0.15

    breaker = LoopCircuitBreaker(
        CircuitBreakerConfig(max_node_duration_sec=1.0), clock_fn=active_clock
    )
    with human_wait():
        time.sleep(0.3)
    assert breaker.elapsed_sec < 0.15


def test_budget_and_dependency_prompts_count_as_human_wait() -> None:
    steering = SteeringController()
    start = total_waited_sec()
    steering.wait_for_budget_decision({"run_id": "r"}, timeout_sec=0.2)
    assert total_waited_sec() - start >= 0.2


# --- 3. no repeated review of unchanged inputs -------------------------------------------


def test_unchanged_inputs_are_not_reviewed_twice(tmp_path: Path, monkeypatch) -> None:
    root, run_dir = _init_workspace(tmp_path)
    plan = {
        "summary": "f",
        "nodes": [
            {
                "id": "n",
                "title": "F",
                "description": "Implement add",
                "target_files": ["src/calc.py"],
                "test_files": ["tests/test_calc.py"],
            }
        ],
    }
    test_body = "from calc import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n"
    router, _, _ = _make_multi_role_router(
        architect_responses=[LLMResponse(content=json.dumps(plan))],
        coder_responses=[
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="c",
                        name="create_file",
                        arguments={
                            "path": "src/calc.py",
                            "content": "def add(a, b):\n    return a + b\n",
                        },
                    )
                ]
            ),
            LLMResponse(content='{"summary":"done"}'),
        ],
        tester_responses=[
            LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="t",
                        name="create_file",
                        arguments={"path": "tests/test_calc.py", "content": test_body},
                    )
                ]
            ),
            LLMResponse(content='{"passed":true,"summary":"green"}'),
            LLMResponse(content='{"passed":true,"summary":"nothing I can change"}'),
        ],
    )
    reviews: list[int] = []

    def review(self, **kwargs):
        reviews.append(1)
        return AgentRunResult(
            status="completed",
            role="critic",
            parsed=DeliveryReview(
                approved=False,
                summary="pyright evidence missing",
                repair_role="tester",
                findings=[],
            ),
        )

    monkeypatch.setattr(CriticAgent, "review_delivery", review)
    result = SerialPipeline(
        workspace_root=root,
        router=router,
        run_dir=run_dir,
        config=PipelineConfig(review_delivery=True),
    ).run("f")
    assert result.status == "escalated", result.message
    assert len(reviews) == 1  # the second, identical review was never paid for
    node = result.state.nodes["n"]
    assert node.verification_evidence["recovery_preserved"] == "review_unchanged"
    assert node.supplemental_test_files
    assert node.verification_evidence["missing_test_files"] == node.supplemental_test_files
    assert not node.verification_evidence["passed"]
    assert "pyright evidence missing" in result.state.escalation_summary
    events = EventBus.read_events(result.events_path)
    assert any(e.event_type == "DELIVERY_REVIEW_FINISHED" and e.data.get("reused") for e in events)
    assert "return a + b" in (root / "src" / "calc.py").read_text(encoding="utf-8")


# --- 4. out-of-credit models are suspended, user can override ------------------------------


class _Adapter:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def complete(self, model, request, *, timeout_sec):
        self.calls.append(model.alias)
        if model.provider == "gemini":
            raise NonRetryableLLMError(
                '[gemini] HTTP 402: {"error": {"message": "Your prepayment credits are depleted."}}',
                status_code=402,
            )
        return LLMResponse(content="ok")


def _router(tmp_path: Path, health: ModelHealthRegistry) -> tuple[LLMRouter, _Adapter]:
    registry = ModelsRegistry.model_validate(
        {
            "models": {
                "g1": {"provider": "gemini", "model_id": "g1"},
                "g2": {"provider": "gemini", "model_id": "g2"},
                "o1": {"provider": "openai", "model_id": "o1"},
            },
            "roles": {"critic": {"primary": "g1", "fallbacks": ["g2", "o1"]}},
        }
    )
    adapter = _Adapter()
    return LLMRouter(
        registry=registry, adapters={"gemini": adapter, "openai": adapter}, model_health=health
    ), adapter


def _ask(router: LLMRouter) -> LLMResponse:
    return router.complete_for_role("critic", LLMRequest(messages=[]))


def test_out_of_credit_models_are_skipped_after_the_first_failure(tmp_path: Path) -> None:
    health = ModelHealthRegistry(tmp_path / "health.json")
    router, adapter = _router(tmp_path, health)
    assert _ask(router).content == "ok"
    assert adapter.calls == ["g1", "g2", "o1"]
    adapter.calls.clear()
    assert _ask(router).content == "ok"
    assert adapter.calls == ["o1"]  # no more 402 round-trips
    snap = health.snapshot()
    assert snap["g1"]["suspended"] and not snap["g1"]["usable"] and "402" in snap["g1"]["reason"]
    # Persisted for the next run / dashboard restart.
    assert ModelHealthRegistry(tmp_path / "health.json").snapshot()["g2"]["suspended"]


def test_manual_switches_override_automatic_suspension(tmp_path: Path) -> None:
    health = ModelHealthRegistry(tmp_path / "health.json")
    router, adapter = _router(tmp_path, health)
    _ask(router)
    adapter.calls.clear()

    health.set_manual("g1", "enabled")  # e.g. just topped up
    _ask(router)
    assert adapter.calls[0] == "g1"

    adapter.calls.clear()
    health.set_manual("o1", "disabled")
    health.set_manual("g1", "auto", clear_suspension=True)
    with pytest.raises(LLMRouterError):
        _ask(router)  # g1 retried (402 again), g2 suspended but still tried, o1 never
    assert "o1" not in adapter.calls

    for alias in ("g1", "g2", "o1"):
        health.set_manual(alias, "disabled")
    with pytest.raises(LLMRouterError, match="disabled in the cockpit"):
        _ask(router)


def test_suspension_expires(tmp_path: Path) -> None:
    now = [datetime(2026, 12, 1, tzinfo=UTC)]
    health = ModelHealthRegistry(None, now_fn=lambda: now[0])
    health.suspend("g1", "HTTP 402", seconds=60)
    assert not health.is_usable("g1")
    now[0] += timedelta(seconds=61)
    assert health.is_usable("g1") and health.snapshot() == {}
    assert is_billing_error(None, "insufficient_quota") and not is_billing_error(429, "slow down")


def test_static_check_set_includes_pyright() -> None:
    report = IntegrationGateReport(
        passed=False,
        passed_test_count=3,
        failed_test_count=0,
        checks=[
            GateCheckResult(name="pyright", passed=False),
            GateCheckResult(name="regression_tests", passed=True),
        ],
    )
    assert SerialPipeline._only_static_checks_failed(report)


def test_cockpit_status_exposes_model_health_and_switch(tmp_path: Path) -> None:
    from agentic_swe.config import AppConfig
    from agentic_swe.core.billing import BillingService
    from agentic_swe.dashboard.run_manager import CockpitRuntime
    from agentic_swe.dashboard.server import DashboardApp

    models_yaml = Path(__file__).resolve().parents[1] / "models.yaml"
    cfg = AppConfig.load(project_root=tmp_path, models_yaml=models_yaml)
    billing = BillingService.from_app_config(cfg)
    runtime = CockpitRuntime(app_config=cfg, billing_service=billing)
    app = DashboardApp(billing, runtime=runtime)
    alias = next(iter(cfg.registry.models))
    runtime.model_health.suspend(alias, "HTTP 402: credits depleted")
    status = app.handle("GET", "/api/cockpit/status").json()
    assert status["model_health"][alias]["suspended"]

    token = app.auth_token
    headers = {"X-Cockpit-Token": token} if token else {}
    resp = app.handle(
        "POST",
        "/api/models/usage",
        body=json.dumps({"alias": alias, "mode": "disabled"}).encode(),
        headers=headers,
    )
    assert resp.status == 200, resp.json()
    assert resp.json()["model_health"][alias]["manual"] == "disabled"
    bad = app.handle(
        "POST",
        "/api/models/usage",
        body=json.dumps({"alias": "no-such-model", "mode": "auto"}).encode(),
        headers=headers,
    )
    assert bad.status == 400
    audit = (cfg.paths.workspace_root / "control_audit.jsonl").read_text(encoding="utf-8")
    assert '"model_usage"' in audit


def test_threads_do_not_corrupt_the_wait_total() -> None:
    start = total_waited_sec()

    def wait() -> None:
        with human_wait():
            time.sleep(0.05)

    threads = [threading.Thread(target=wait) for _ in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert total_waited_sec() - start >= 0.05 * 8 * 0.9
